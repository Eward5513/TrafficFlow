"""Paired, independently reset training trajectories. The data view ends at validation."""
import hashlib
import io
import math
import resource
import time
import traceback
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from MSTT.model.input_router import InputRouter
from ..frozen.classifiers import classification, ce
from ..frozen.fit import monitor, stop_reason
from ..frozen.store import atomic, checked, progress, ref, seal, stopped, tag, unseal
from ..protocol import GRID, N, SIZE, digest, read, require, write
from ..samples import array_sha
from .design import MAE, METHODS, plan
from .inference import BATCH_SIZE, Batches, predict
from .source import context, prefetch, unchanged


def materialize(req, view):
    ctx = context(view)
    data = {}
    grid = np.zeros(len(GRID))
    for split in ("train", "validation"):
        blocks = [b for b in view["blocks"] if b["split"] == split]
        require(len(blocks) == len(set(map(tag, blocks))) == 20, split)
        n = SIZE*20
        a = data[split] = dict(x=np.empty((n, 12, 6), np.float32), error=np.empty((n, 2)),
                               kinds=np.array([b["daytype"] for b in blocks]), inflow=np.empty(n, np.int64),
                               production=np.empty(n, np.int64), observed=np.empty((n, 3), np.float32))
        for i, (x, labels) in enumerate(prefetch(req, view, ctx, blocks)):
            block = blocks[i]
            if stopped(req):
                raise InterruptedError("STOP")
            progress(req, phase="load", split=split, completed=i)
            require(array_sha(x) == block["sequence_sha"] and
                    array_sha(np.abs(labels["delta"])) == block["gap_sha"], "sequence/supervision")
            sl = slice(i*SIZE, (i+1)*SIZE)
            a["x"][sl] = x
            a["observed"][sl] = labels["x"]
            for k in ("error", "inflow", "production"):
                a[k][sl] = labels[k]
            if split == "validation":
                p = labels["final"][:, :, 0].astype(float)
                for j, w in enumerate(GRID):
                    grid[j] += np.abs((1-w)*p[:, 0]+w*p[:, 1]-labels["y"][:, 0]).sum()
        a["gap"] = np.abs(a["error"][:, 1]-a["error"][:, 0])
    train, val = data["train"], data["validation"]
    c = view["constants"]
    scale = float(train["gap"].mean())
    cuts = np.quantile(val["gap"], [.25, .5, .75])
    require(c["gbar"] == scale and c["scale"] == (scale or None)
            and c["cuts"] == np.unique(cuts).tolist() and cuts[-1] == c["gap_q75"]
            and c["fixed"] == val["error"].mean(0).argmin() and c["blend"] == GRID[grid.argmin()]
            and all(np.bincount(train[k], minlength=2).tolist() == c["train_counts"][k]
                    for k in ("inflow", "production")), "v3 targets or calibration differ")
    obs_cuts = {name: np.unique(np.quantile(train["observed"][:, j], [.25, .5, .75])).tolist()
                for j, name in enumerate(("inflow", "speed", "count"))}
    return train, val, obs_cuts


def groups(model):
    base = model.base
    return {**{f"value{i}": list(m.parameters()) for i, m in enumerate(base.value_mlps)},
            "gate": list(base.auxiliary_gate.parameters()), "NID": [base.node_embedding.weight],
            "TOD": [base.time_tables.tod], "JointHour": [base.time_tables.jointhour],
            "Adaptive": list(model.adaptive.parameters()), "head": list(model.head.parameters())}


@torch.no_grad()
def vector(params):
    return torch.nn.utils.parameters_to_vector(params)


@torch.inference_mode()
def gate_panel(model, train, batches, initial=False):
    # Fixed, equally spaced train42 rows, all 12 steps and 32 coefficients.
    ids = np.linspace(0, len(train["x"])-1, 4096, dtype=np.int64)
    model.eval()
    args = batches.inputs(train, ids)
    z, gate = model.encode(*args)
    g = gate.cpu().numpy()
    if initial:
        require((g == 1).all(), "gate failed identity initialization")
        full = batches.inputs(train, np.arange(N))
        x = full[0].transpose(0, 1).unsqueeze(0)
        base = model.base(x, time_of_day=full[2][:1], day_type=full[3][:1])
        expected = model.adaptive(base)[0].transpose(0, 1)
        require(torch.allclose(model.encode(*full)[0], expected, rtol=1e-5, atol=1e-6), "road gather")
    require(torch.isfinite(z).all().item() and np.isfinite(g).all(), "gate panel")
    return dict(mean=float(g.mean(dtype=float)), q05=float(np.quantile(g, .05)),
                q50=float(np.median(g)), q95=float(np.quantile(g, .95)),
                near_zero=float((g < .02).mean()), near_two=float((g > 1.98).mean()),
                mean_abs_change=float(np.abs(g-1).mean(dtype=float)))


def fresh(train, batches):
    torch.manual_seed(42)
    model = InputRouter().float().to("cuda:0")
    cfg = plan()["neural"]
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    parts = groups(model)
    ids = [id(p) for v in parts.values() for p in v]
    opt = [id(p) for group in optimizer.param_groups for p in group["params"]]
    require(sorted(ids) == sorted(opt) == sorted(set(map(id, model.parameters())))
            and all(p.requires_grad for p in model.parameters()), "optimizer coverage")
    origin = {k: vector(v) for k, v in parts.items()}
    names = {id(p): name for name, p in model.named_parameters()}
    inventory = {k: dict(count=t.numel(), trainable=True, covered=True, sha256=array_sha(t.cpu().numpy()),
                         tensors={names[id(p)]: list(p.shape) for p in parts[k]}) for k, t in origin.items()}
    total = sum(t.numel() for t in origin.values())
    require(total == 585074 and origin["head"].numel() == 18482, inventory)
    initial = dict(groups=inventory, count=total, init_sha=digest(inventory),
                   gate=gate_panel(model, train, batches, True), gather_checked=True)
    return model, optimizer, origin, initial


def epoch(model, optimizer, train, method, scale, rng, origin, batches):
    model.train()
    parts = groups(model)
    stats = torch.zeros((len(parts), 2), device="cuda:0", dtype=torch.float64)
    count, loss_sum = 0, 0.
    carry = np.empty(0, np.int64)
    order = hashlib.sha256()
    total = len(train["x"])
    for d in rng.permutation(total//SIZE):
        indices = np.concatenate((carry, d*SIZE+rng.permutation(SIZE)))
        full = len(indices) if count+len(indices) == total else len(indices)//BATCH_SIZE*BATCH_SIZE
        carry = indices[full:]
        order.update(indices[:full].astype("<i8", copy=False))
        for start in range(0, full, BATCH_SIZE):
            ids = indices[start:min(start+BATCH_SIZE, full)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(*batches.inputs(train, ids))
            target = torch.from_numpy(train["inflow"][ids]).to("cuda:0")
            losses = F.cross_entropy(logits, target, reduction="none")
            if method == METHODS[1]:
                weight = (train["gap"][ids]/scale).astype(np.float32)
                losses = losses * torch.from_numpy(weight).to("cuda:0")
            loss = losses.mean()
            loss.backward()
            require(all(p.grad is not None for p in model.parameters()), "disconnected parameter")
            before = [vector(v) for v in parts.values()]
            optimizer.step()
            for i, v in enumerate(parts.values()):
                stats[i, 0] += vector([p.grad for p in v]).norm()*len(ids)
                stats[i, 1] += (vector(v)-before[i]).norm()*len(ids)
            count += len(ids)
            loss_sum += loss.item()*len(ids)
    require(count == total and not len(carry) and math.isfinite(loss_sum)
            and torch.isfinite(stats).all().item(), "incomplete epoch or nonfinite update")
    learning = {}
    for (name, params), (grad, update) in zip(parts.items(), (stats/count).tolist()):
        displacement = (vector(params)-origin[name]).norm().item()
        learning[name] = dict(gradient_norm=grad, update_norm=update, displacement=displacement,
                              relative=displacement/origin[name].norm().item())
    return dict(shuffle_sha=order.hexdigest(), rows=count, online_loss=loss_sum/count, learning=learning)


def score(model, data, method, scale, batches):
    _, p, route = predict(model, data, batches)
    y, gap, e = data["inflow"], data["gap"], data["error"]
    def metrics(target):
        matrix = np.bincount(2*target+route, minlength=4).reshape(2, 2)
        return classification(matrix, ce(p, target))
    prod = metrics(data["production"])
    inflow = metrics(y)
    cost = float((gap*(route != y)).sum())
    loss = -np.log(np.maximum(p[np.arange(len(y)), y], np.finfo(float).tiny))
    if method == METHODS[1]:
        loss *= gap/scale
    return dict(inflow_mae=float(e[np.arange(len(y)), route].mean()), objective_loss=float(loss.mean()),
                balanced_accuracy=prod["balanced_accuracy"], production=prod, inflow=inflow,
                saturation=float(((p[:, 1] <= .001) | (p[:, 1] >= .999)).mean()),
                regret=cost/len(y), weighted_error=float(cost/gap.sum()) if gap.sum() else None)


def save(path, value):
    buf = io.BytesIO()
    torch.save(value, buf)
    with atomic(path) as stream:
        stream.write(buf.getbuffer())
    return ref(path)


def validate_history(state):
    replay = dict(anchors={}, stale={}, best={})
    cfg = plan()
    for step, row in enumerate(state["history"], 1):
        require(row["step"] == step and row["rows"] == 20*SIZE, "epoch sequence")
        monitor(replay, step, row["validation"], cfg, lambda: None)
        replay["step"] = step
        require(replay["stale"] == row["stale"] and row["best"] ==
                {k: v["step"] for k, v in replay["best"].items()}, "patience or best trajectory")
        if step < state["step"]:
            require(not stop_reason(replay, cfg["neural"], cfg["maximum"]), "epoch beyond stop")
    require(replay["anchors"] == state["anchors"] and replay["stale"] == state["stale"]
            and replay["best"] == {k: dict(v, file=None) for k, v in state["best"].items()}, "monitor state")


def recover(root, identity, train, batches, folder):
    rng = np.random.default_rng(42)
    model, opt, origin, init = fresh(train, batches)
    for marker in sorted(root.glob("*/epoch_*.json"), key=lambda p: (p.name, p.stat().st_mtime_ns), reverse=True):
        try:
            receipt = unseal(marker, identity)
            saved = torch.load(checked(receipt["last"]), map_location="cpu", weights_only=True)
            require(saved["identity"] == identity and saved["initial"] == init, marker)
            state = saved["state"]
            require(state["step"] == len(state["history"]) == receipt["step"] and 1 <= state["step"] <= 50,
                    "checkpoint history")
            validate_history(state)
            for best in state["best"].values():
                checked(best["file"])
            model.load_state_dict(saved["model"], strict=True)
            opt.load_state_dict(saved["adam"])
            steps = state["step"]*math.ceil(len(train["x"])/BATCH_SIZE)
            require(len(opt.state) == len(list(model.parameters())) and all(
                torch.isfinite(p).all().item() and opt.state[p]["step"].item() == steps and
                all(opt.state[p][k].shape == p.shape and torch.isfinite(opt.state[p][k]).all().item()
                    for k in ("exp_avg", "exp_avg_sq")) for p in model.parameters()), "Adam/model state")
            rng.bit_generator.state = saved["shuffle"]
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            return model, opt, origin, init, rng, state, receipt["last"]
        except Exception as exc:
            write(folder/("invalid_"+uuid4().hex+".json"), dict(marker=str(marker), reason=repr(exc)))
            rng = np.random.default_rng(42)
            model, opt, origin, init = fresh(train, batches)
    state = dict(history=[], step=0, anchors={}, stale={}, best={})
    return model, opt, origin, init, rng, state, None


def trajectory(req, folder, method, train, val, scale, batches):
    identity = dict(key=req["key"], method=method, signature=req["signature"])
    root = folder.parent/"epochs"/method
    path = root/req["generation"]
    model, opt, origin, init, rng, state, last = recover(root, identity, train, batches, folder)
    config = plan()
    while not state["step"] or not stop_reason(state, config["neural"], config["maximum"]):
        if stopped(req):
            raise InterruptedError("STOP")
        step = state["step"]+1
        previous = state["history"][-1] if state["history"] else {}
        progress(req, phase="fit", method=method, epoch=step, completed=step-1,
                 last_seconds=previous.get("seconds"), eta_seconds_to_budget=previous.get("eta_seconds_to_budget"),
                 gpu_peak_bytes=previous.get("gpu_peak_bytes"), rss_kib=previous.get("rss_kib"))
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = epoch(model, opt, train, method, scale, rng, origin, batches)
        for split, data in (("train", train), ("validation", val)):
            row[split] = score(model, data, method, scale, batches)
        row.update(step=step, gate=gate_panel(model, train, batches), init_sha=init["init_sha"])
        monitor(state, step, row["validation"], config,
                lambda: save(path/f"best_{step:02d}.pt", model.state_dict()))
        row.update(best={k: v["step"] for k, v in state["best"].items()}, stale=state["stale"].copy(),
                   seconds=time.monotonic()-start, gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        row["eta_seconds_to_budget"] = (50-step)*row["seconds"]
        state["step"] = step
        state["history"].append(row)
        last = save(path/f"epoch_{step:02d}.pt",
                    dict(identity=identity, initial=init, model=model.state_dict(), adam=opt.state_dict(),
                         state=state, shuffle=rng.bit_generator.state, cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state()))
        seal(path/f"epoch_{step:02d}.json", dict(**identity, last=last, step=step))
        write(folder/(method+"_progress.json"), row)
    validate_history(state)
    for group in origin:
        require(any(r["learning"][group]["gradient_norm"] > 0 for r in state["history"])
                and state["history"][-1]["learning"][group]["displacement"] > 0, f"no learning {group}")
    require(state["history"][-1]["gate"]["mean_abs_change"] > 0, "unchanged gate")
    stop = stop_reason(state, config["neural"], config["maximum"])
    return dict(status="trained", initial=init, last=last, stop=stop, **state)


def fit(req, folder):
    view = read(checked(req["inputs"]["view"]))
    require(view["key"] == req["key"] and len(view["blocks"]) == 40
            and all(b["split"] in ("train", "validation") for b in view["blocks"]), "fit view")
    train, val, cuts = materialize(req, view)
    c = view["constants"]
    batches = Batches()
    methods = {}
    for m in METHODS:
        if stopped(req):
            raise InterruptedError("STOP")
        if not min(c["train_counts"]["inflow"]) or (m == METHODS[1] and not c["scale"]):
            methods[m] = dict(status="degenerate_target" if min(c["train_counts"]["inflow"]) == 0
                              else "no_cost_signal", step=0, best={}, history=[])
            continue
        try:
            methods[m] = trajectory(req, folder, m, train, val, c["scale"], batches)
        except (InterruptedError, OSError):
            raise
        except Exception as exc:
            traceback.print_exc()
            methods[m] = dict(status="blocked", step=0, error=repr(exc), best={}, history=[])
        seal(folder/(m+".json"), methods[m])
    trained = [m for m in METHODS if methods[m]["status"] == "trained"]
    winner = None
    if len(trained) == 2:
        a, b = methods.values()
        require(a["initial"] == b["initial"] and all(x["shuffle_sha"] == y["shuffle_sha"]
                for x, y in zip(a["history"], b["history"])), "unpaired trajectories")
        winner = min(METHODS, key=lambda m: methods[m]["best"][MAE]["validation"]["inflow_mae"])
    tod = (np.arange(277)[:, None]+np.arange(12)).reshape(-1)
    # Complete permutations guarantee these per-epoch lookup multiplicities.
    hits = dict(NID=[len(train["x"])//N]*N, Adaptive_per_position_road=len(train["x"])//N,
                TOD=(np.bincount(tod)*N*20).tolist(),
                JointHour=(np.bincount((train["kinds"][:, None]*24+tod//12).ravel(), minlength=48)*N).tolist())
    lock = dict(key=req["key"], signature=req["signature"], generation=req["generation"],
                dataset_sha=view["dataset_sha"], checkpoint_sha=view["checkpoint_sha"],
                constants=c, observed_cuts=cuts, methods=methods, deployment=winner, table_access=hits,
                fit_blocks=[tag(b) for b in view["blocks"]])
    unchanged(view["assets"])
    for b in view["blocks"]:
        unchanged([b["file"], *b["inputs"].values()])
    write(folder/"selection_lock.json", lock)
    return len(trained) != 2
