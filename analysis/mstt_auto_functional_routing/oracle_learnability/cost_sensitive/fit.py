"""One resident train/validation panel, independent paired Adam trajectories."""
import hashlib
from pathlib import Path
import random
import time
import traceback
from uuid import uuid4

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from ..frozen.classifiers import classification
from ..frozen.fit import initialize, monitor, recover, save_best, stop_reason
from ..frozen.store import atomic, checked, progress, ref, seal, stopped, tag
from ..protocol import GRID, SIZE, digest, read, require, write
from .design import MAE, NEW, REFERENCE, REPAIR
from .source import validated


def materialize(req, blocks, split):
    group = [b for b in blocks if b["split"] == split]
    require(len(group) == 20 and len({tag(b) for b in group}) == 20, split)
    n = SIZE*20
    data = dict(h=np.empty((n, 96), np.float32), error=np.empty((n, 2), np.float64),
                production=np.empty(n, np.int64), inflow=np.empty(n, np.int64))
    grid = np.zeros(len(GRID))
    for i, block in enumerate(group):
        if stopped(req):
            raise InterruptedError("STOP")
        progress(req, phase="materialize", split=split, completed=i, total=len(group))
        x = validated(block)
        sl = slice(i*SIZE, (i+1)*SIZE)
        for field, dest in data.items():
            dest[sl] = x["mean96" if field == "h" else field]
        if split == "validation":
            p = x["final"][:, :, 0].astype(float)
            for j, a in enumerate(GRID):
                grid[j] += np.abs((1-a)*p[:, 0]+a*p[:, 1]-x["y"][:, 0]).sum()
    data["gap"] = np.abs(data["error"][:, 1]-data["error"][:, 0])
    return data, grid/n


def loss_for(method, logits, target, gap, scale):
    require(logits.shape == (len(target), 2) and target.shape == gap.shape == (len(target),)
            and logits.dtype == torch.float32 and target.dtype == torch.long
            and gap.dtype == torch.float64 and not gap.requires_grad, "supervision schema")
    if method in (REFERENCE, "I_CE"):
        return F.cross_entropy(logits, target)
    require(scale is not None and scale > 0, "no_cost_signal")
    weight = (gap/scale).float()
    if method == "I_GAP_CE":
        values = F.cross_entropy(logits, target, reduction="none")
    else:
        require(method == "I_EXPECTED_REGRET", method)
        values = logits.softmax(-1).gather(1, (1-target).unsqueeze(1)).squeeze(1)
    return (weight*values).mean()


def epoch(req, model, optimizer, data, generator, method, scale, step):
    model.train()
    batch = req["plan"]["neural"]["batch_size"]
    target = data[req["plan"]["targets"][method]]
    total = len(target)
    carry = np.empty(0, np.int64)
    order = hashlib.sha256()
    stats = np.zeros(3, float)
    count = 0
    params = list(model.parameters())
    for day in generator.permutation(total//SIZE):
        indices = np.concatenate((carry, day*SIZE+generator.permutation(SIZE)))
        full = len(indices) if count+len(indices) == total else len(indices)//batch*batch
        carry = indices[full:]
        order.update(indices[:full].astype("<i8", copy=False))
        for start in range(0, full, batch):
            ids = indices[start:start+batch]
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(data["h"][ids]))
            loss = loss_for(method, logits, torch.from_numpy(target[ids]), torch.from_numpy(data["gap"][ids]), scale)
            require(torch.isfinite(loss).item(), "nonfinite optimization loss")
            loss.backward()
            before = torch.nn.utils.parameters_to_vector([p.detach() for p in params])
            grad = torch.nn.utils.parameters_to_vector([p.grad for p in params]).norm()
            optimizer.step()
            after = torch.nn.utils.parameters_to_vector([p.detach() for p in params])
            stats += len(ids)*np.array([loss.item(), grad.item(), (after-before).norm().item()])
            count += len(ids)
        progress(req, phase="train", objective=method, epoch=step, completed=count, total=total,
                 online_loss=float(stats[0]/count))
    require(count == total and not len(carry) and np.isfinite(stats).all(), "epoch coverage or gradients")
    return dict(shuffle_sha=order.hexdigest(), online_loss=float(stats[0]/count),
                gradient_norm=float(stats[1]/count), update_norm=float(stats[2]/count))


@torch.inference_mode()
def score(model, data, method, scale, high):
    model.eval()
    n = len(data["gap"])
    p = np.empty((n, 2), float)
    route = np.empty(n, np.int64)
    ce = {k: np.empty(n, float) for k in ("production", "inflow")}
    objective = 0.
    for start in range(0, n, SIZE):
        for pos in range(start, start+SIZE, 65536):
            sl = slice(pos, min(pos+65536, start+SIZE))
            z = model(torch.from_numpy(data["h"][sl]))
            route[sl] = z.argmax(1).numpy()
            p[sl] = z.double().softmax(-1).numpy()
            for k in ce:
                ce[k][sl] = F.cross_entropy(z.double(), torch.from_numpy(data[k][sl]), reduction="none").numpy()
            target = data["production" if method == REFERENCE else "inflow"][sl]
            objective += len(target)*loss_for(method, z, torch.from_numpy(target),
                                             torch.from_numpy(data["gap"][sl]), scale).item()
    gap, e, y = data["gap"], data["error"], data["inflow"]
    cost = gap*(route != y)
    big = gap > high
    expected = (p*e).sum(1)
    regret = gap*p[np.arange(n), 1-y]
    require(np.allclose(expected, e.min(1)+regret, atol=1e-10, rtol=1e-10), "expected error identity")
    result = {}
    for k in ce:
        matrix = np.bincount(2*data[k]+route, minlength=4).reshape(2, 2)
        metrics = classification(matrix, float(ce[k].sum()))
        if k == "production":
            result.update(metrics)  # The v2 BA monitor always uses production.
        result.update({k+"_"+a: v for a, v in metrics.items()})
    result.update(inflow_mae=float(e[np.arange(n), route].mean()), objective_loss=objective/n,
                  gap_ce=float((gap*ce["inflow"]).mean()/scale) if scale else None,
                  expected_error=float(expected.mean()), expected_regret=float(regret.mean()),
                  regret=float(cost.mean()), high_n=int(big.sum()),
                  high_regret=float(cost[big].mean()) if big.any() else None,
                  high_contribution=float(cost[big].sum()/n),
                  gap_weighted_accuracy=float(1-cost.sum()/gap.sum()) if gap.sum() else None,
                  saturation=float(((p[:, 1] <= .001) | (p[:, 1] >= .999)).mean()))
    require(all(v is None or np.isfinite(v) for v in result.values()), "nonfinite epoch score")
    return result


def trajectory(req, folder, objective, train, val, constants):
    plan = req["plan"]
    cfg = plan["neural"]
    initial, _, _ = initialize(req, "mlp96")
    weights = torch.nn.utils.parameters_to_vector(initial.parameters()).detach().numpy()
    require(weights.size == 1586, "MLP parameter count")
    identity = dict(method="mlp96", objective=objective, dataset_sha=req["dataset_sha"],
                    signature=req["signature"], plan_sha=digest(plan), scale=constants["scale"],
                    seed=plan["seed"], init_sha=hashlib.sha256(weights).hexdigest())
    model, opt, rng, state, snap = recover(req, folder, "mlp96", identity, cfg, len(train["h"]))
    started, prior = time.monotonic(), state["step"]
    while not state["stop"]:
        if stopped(req):
            raise InterruptedError("STOP")
        step = state["step"]+1
        start = time.monotonic()
        online = epoch(req, model, opt, train, rng, objective, constants["scale"], step)
        metrics = {}
        for side, data in (("train", train), ("validation", val)):
            progress(req, phase="score", split=side, objective=objective, epoch=step, **online)
            metrics[side] = score(model, data, objective, constants["scale"], constants["gap_q75"])
        monitor(state, step, metrics["validation"], plan, lambda: save_best(folder, "mlp96", model, step))
        state["step"] = step
        state["stop"] = stop_reason(state, cfg, plan["maximum"])
        row = dict(step=step, **online, **metrics, rss=psutil.Process().memory_info().rss,
                   seconds=time.monotonic()-start, anchors=state["anchors"].copy(), stale=state["stale"].copy(),
                   best_steps={k: v["step"] for k, v in state["best"].items()})
        state["history"].append(row)
        path = folder/f"resume_{step:02d}_{time.time_ns()}_{uuid4().hex}.pt"
        with atomic(path) as file:
            torch.save(dict(state=state, model=model.state_dict(), optimizer=opt.state_dict(),
                            shuffle=rng.bit_generator.state, torch=torch.get_rng_state(),
                            random=random.getstate(), numpy=np.random.get_state()), file)
        snap = dict(**identity, generation=req["generation"], step=step, resume=ref(path), state_sha=digest(state))
        seal(path.with_suffix(".json"), snap)
        seal(folder/"latest.json", snap)
        summary = dict(objective=objective, epoch=step, loss=row["online_loss"], stop_reason=state["stop"],
                       best={k: dict(step=v["step"], value=v["validation"][k.removeprefix("best_")])
                             for k, v in state["best"].items()},
                       eta_to_budget_seconds=(time.monotonic()-started)*(plan["maximum"]-step)/(step-prior))
        progress(req, phase="saved", **summary)
        write(Path(req["attempt"])/(objective+".json"), summary)
        print(summary, flush=True)
    path = folder/("history_"+req["generation"]+".json")
    write(path, state["history"])
    return dict(origin="v3_replication" if objective == REFERENCE else "v3", status="trained",
                step=state["step"], stop=state["stop"], history=ref(path), resume=snap["resume"],
                best=state["best"], step_receipt=snap, init_sha=identity["init_sha"])


def fit(req, folder):
    view = read(checked(req["fit_view"]))
    require(view["key"] == req["key"] and view["dataset_sha"] == req["dataset_sha"] and len(view["blocks"]) == 40
            and all(b["split"] in ("train", "validation") and Path(b["file"]["path"]).name.startswith(tag(b)+"_")
                    for b in view["blocks"]), "train and validation only")
    train, _ = materialize(req, view["blocks"], "train")
    val, grid = materialize(req, view["blocks"], "validation")
    gbar = float(train["gap"].mean(dtype=np.float64))
    require(np.isfinite(gbar) and gbar >= 0, "invalid train gap")
    labels = {k: np.bincount(train[k], minlength=2).tolist() for k in ("inflow", "production")}
    cuts = np.quantile(val["gap"], [.25, .5, .75])
    constants = dict(gbar=gbar, scale=gbar if gbar > 0 else None, support=len(train["gap"]),
                     positive_gap=int((train["gap"] > 0).sum()), train_counts=labels,
                     majority=int(np.argmax(labels["production"])), inflow_majority=int(np.argmax(labels["inflow"])),
                     fixed=int(val["error"].mean(0).argmin()), blend=GRID[int(grid.argmin())],
                     gap_q75=float(cuts[-1]), cuts=np.unique(cuts).tolist())
    slots, orders, initial = {}, {}, set()
    if req["key"] != REPAIR:
        previous = view["reference"]
        require(all(constants[k] == previous["constants"][k] for k in ("majority", "fixed", "gap_q75", "blend")),
                "v2 validation controls")
        slots[REFERENCE] = previous["slot"]
    for method in NEW + ([REFERENCE] if req["key"] == REPAIR else []):
        if stopped(req):
            raise InterruptedError("STOP")
        counts = labels[req["plan"]["targets"][method]]
        if (not gbar and method in NEW[1:]) or not min(counts):
            status = "no_cost_signal" if not gbar and method in NEW[1:] else "degenerate_target"
            slots[method] = dict(status=status, constant=int(np.argmax(counts)), best={}, stop=status, step=0)
            continue
        try:
            slot = trajectory(req, folder/method, method, train, val, constants)
            initial.add(slot["init_sha"])
            for row in read(checked(slot["history"])):
                require(orders.setdefault(row["step"], row["shuffle_sha"]) == row["shuffle_sha"], "paired shuffle")
            slots[method] = slot
        except InterruptedError:
            raise
        except Exception as exc:
            traceback.print_exc()
            slots[method] = dict(status="blocked", best={}, step=0, error=repr(exc), stop="error")
            seal(Path(req["attempt"])/(method+"_failure.json"), slots[method])
    require(len(initial) <= 1, "unpaired initialization")
    complete = all(slots[m]["status"] == "trained" for m in NEW)
    choice = min(NEW, key=lambda m: slots[m]["best"][MAE]["validation"]["inflow_mae"]) if complete else None
    lock = dict(key=req["key"], generation=req["generation"], signature=req["signature"],
                plan_sha=digest(req["plan"]), dataset_sha=req["dataset_sha"], checkpoint_sha=view["checkpoint_sha"],
                constants=constants, methods=slots, deployment=choice, complete_comparison=complete,
                fit_blocks=[tag(b) for b in view["blocks"]])
    path = Path(req["attempt"])/"selection_lock.json"
    write(path, lock)
    return dict(product=ref(path), partial=any(v["status"] == "blocked" for v in slots.values()))
