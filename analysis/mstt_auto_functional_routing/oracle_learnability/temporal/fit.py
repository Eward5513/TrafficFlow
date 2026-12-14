"""Train independent trajectories from the same ordered train/validation blocks."""
from collections import defaultdict
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

from MSTT.model.functional_routing import digest as tensor_digest
from MSTT.model.temporal_router import TemporalRouter, flatten, objective, tensors
from MSTT.trainer import _day_type, build_optimizer, build_scheduler, time_features
from ..frozen.fit import monitor, stop_reason
from ..frozen.store import atomic, checked, progress, ref, seal, unseal
from ..protocol import N, SIZE, W, digest, read, require, write
from ..samples import array_sha
from .budget import boundary
from .cache import candidates, frozen_identity, original_inputs, predictor, read_flat
from .design import LIGHT, MAE


def windows(ctx, view, b, row):
    batch, _, _, h = original_inputs(ctx, view, b)
    require(h == row["sequence_sha"], "window input differs from cached prediction")
    tod, dow = time_features(batch, 12)
    return dict(values=batch["x"], tod=tod, dow=dow, kind=_day_type(ctx.model, batch))


def day(ctx, view, b, row, temporal, light):
    labels = candidates(row, b)
    data = {k: torch.from_numpy(labels[k]) for k in ("raw", "final", "production", "y", "error", "inflow")}
    if light:
        data.update(mean=torch.from_numpy(labels["mean96"]), flat=torch.from_numpy(read_flat(row)))
    if temporal:
        data.update(windows(ctx, view, b, row))
    return data


def inputs(method, data, ids):
    if method.startswith("T-"):
        return tuple(data[k][ids].cuda() for k in ("values", "tod", "dow", "kind"))
    return (data["mean" if method.startswith("M") else "flat"][ids].cuda(),)


def module_groups(model):
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        prefix = name.removeprefix("encoder.")
        if prefix.startswith("embedding."):
            group = ".".join(prefix.split(".")[:2])
        elif prefix.startswith("blocks."):
            group = prefix.split(".")[2]
        else:
            group = prefix.split(".")[0]
        groups[group].append((name, p))
    return groups


def vector(named):
    return torch.nn.utils.parameters_to_vector([p.detach() for _, p in named])


def fresh(req, method, ctx, train, flat):
    torch.manual_seed(42)
    model = TemporalRouter(method, ctx.model).cuda()
    tsf = model.encoder is not None
    cfg = req["plan"]["tsf" if tsf else "light"]
    if tsf:
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        scheduler = None
    ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    require(sorted(ids) == sorted(set(map(id, model.parameters()))) and
            all(p.requires_grad for p in model.parameters()), "optimizer coverage")
    groups = module_groups(model)
    origin = {k: vector(v) for k, v in groups.items()}
    initial = dict(count=sum(t.numel() for t in origin.values()), optimizer_coverage=True,
                   mlp_sha=tensor_digest(model.mlp.named_parameters()), frozen_sha=frozen_identity(ctx.model),
                   groups={k: dict(count=origin[k].numel(), sha256=tensor_digest(v),
                                   tensors={n: list(t.shape) for n, t in v}) for k, v in groups.items()})
    if tsf:
        model.eval()
        # Use exactly the first extraction batch, including its full node axis and calendar.
        actual = flatten(model.encoder(*inputs(method, train, slice(16))))
        target = torch.from_numpy(flat[:16*N]).cuda().view_as(actual)
        require(actual.requires_grad and torch.allclose(actual, target, atol=1e-6, rtol=1e-5), "prefix mismatch")
        initial.update(prefix_max=float((actual.detach()-target).abs().max()), prefix_sha=model.encoder.copy_sha,
                       independent_storage=True, source={n: list(t.shape) for n, t in tensors(model.encoder).items()})
    return model, optimizer, scheduler, origin, initial


def epoch(req, method, model, optimizer, train, step, origin):
    model.train()
    tsf = model.encoder is not None
    cfg = req["plan"]["tsf" if tsf else "light"]
    size = cfg["batch_size"]
    # A fresh deterministic epoch stream makes the permutation independent of retry boundaries.
    rng = np.random.default_rng([req["plan"]["shuffle_seed"], step])
    order = (rng.permutation(W*20) if tsf else
             np.concatenate([d*SIZE+rng.permutation(SIZE) for d in rng.permutation(20)]))
    groups = module_groups(model)
    grad = torch.zeros((len(groups), 2), dtype=torch.float64, device="cuda")
    totals = torch.zeros(4, dtype=torch.float64, device="cuda")
    batches = 0
    for i in range(0, len(order), size):
        idx = torch.from_numpy(order[i:i+size])
        args = inputs(method, train, idx)
        optimizer.zero_grad(set_to_none=True)
        logits = model(*args).reshape(-1, 2)
        if tsf:
            idx = (idx[:, None]*N + torch.arange(N)).reshape(-1)
        if method.endswith("-MAE"):
            loss = objective(logits, *(train[k][idx].cuda() for k in ("raw", "final", "y")), verify=i == 0)
        else:
            loss = F.cross_entropy(logits, train["production"][idx].cuda().long())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{method} epoch {step} nonfinite loss at {i}")
        loss.backward()
        for j, (name, items) in enumerate(groups.items()):
            require(all(p.grad is not None for _, p in items), f"missing gradient {name}")
            norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for _, p in items]))
            grad[j, 0] += norm
            grad[j, 1] += norm == 0
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("clip_grad_norm", float("inf")),
                                               error_if_nonfinite=True)
        optimizer.step()
        batches += 1
        totals += torch.stack((loss.detach()*len(idx), total, (total == 0).float(), logits.argmax(1).sum().float()))
    loss_sum, grad_sum, zeros, usage = totals.tolist()
    learning = {}
    for (name, items), (norm, count) in zip(groups.items(), grad.tolist(), strict=True):
        current = vector(items)
        require(torch.isfinite(current).all().item(), f"nonfinite {name}")
        learning[name] = dict(gradient_norm=norm/batches, zero_batches=int(count), steps=batches,
                              displacement=float((current-origin[name]).norm()), sha256=tensor_digest(items))
    return dict(online_loss=loss_sum/(20*SIZE), gradient_norm=grad_sum/batches, zero_batches=int(zeros),
                nonfinite=0, train_route1=usage/(20*SIZE), learning=learning, shuffle_sha=array_sha(order))


@torch.inference_mode()
def logits_for(model, method, data, size):
    model.eval()
    length = len(data["values"] if model.encoder is not None else data["mean"])
    logits = torch.cat([model(*inputs(method, data, slice(i, i+size))).reshape(-1, 2)
                        for i in range(0, length, size)])
    require(torch.isfinite(logits).all().item(), "nonfinite logits")
    return logits


def validation(model, method, val, cfg):
    # Keep last batches identical to final per-day replay.
    length = W if model.encoder is not None else SIZE
    size = cfg.get("eval_batch_size", cfg["batch_size"])
    fields = ("values", "tod", "dow", "kind") if model.encoder is not None else (
        ("mean",) if method.startswith("M") else ("mean", "flat"))
    logits = torch.cat([logits_for(model, method, {k: val[k][i:i+length] for k in fields}, size)
                        for i in range(0, 20*length, length)])
    p = logits.softmax(1)[:, 1]
    route = logits.argmax(1)
    inflow = val["error"].gather(1, route.cpu()[:, None]).reshape(5, -1).mean(1)
    share = float(route.double().mean())
    return dict(inflow_mae=float(inflow.mean()), seeds=inflow.tolist(), route1=share,
                collapse=min(share, 1-share) < .01, saturation=float(((p <= .001) | (p >= .999)).float().mean()),
                **{name+"_"+stat: float(getattr(x, stat)()) for name, x in
                   (("p1", p), ("logit0", logits[:, 0]), ("logit1", logits[:, 1]))
                   for stat in ("min", "max", "mean", "std")})


def save(path, value):
    with atomic(path) as stream:
        torch.save(value, stream)
    return ref(path)


def recover(root, identity):
    for marker in sorted(root.glob("*_*/epoch.json"), reverse=True):
        try:
            receipt = unseal(marker, identity)
            payload = torch.load(checked(receipt["last"]), map_location="cpu", weights_only=True)
            state = payload["state"]
            require(payload["identity"] == identity and state["step"] == receipt["step"] == len(state["history"])
                    and state["best"][MAE]["step"] == min(state["history"],
                    key=lambda r: r["validation"]["inflow_mae"])["step"], "invalid epoch")
            checked(state["best"][MAE]["file"])
            return payload, receipt["last"]
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError) as exc:
            print("invalid epoch", marker, repr(exc), flush=True)
    return None, None


def trajectory(req, root, method, ctx, data, flat):
    model, opt, scheduler, origin, init = fresh(req, method, ctx, data["train"], flat)
    cfg = req["plan"]["tsf" if scheduler else "light"]
    identity = dict(key=req["key"], signature=req["signature"], method=method, init_sha=digest(init))
    state = dict(step=0, stale={}, anchors={}, history=[], best={}, stop=None)
    payload, last = recover(root, identity)
    if payload:
        state = payload["state"]
        model.load_state_dict(payload["model"], strict=True)
        opt.load_state_dict(payload["optimizer"])
        if scheduler:
            scheduler.load_state_dict(payload["scheduler"])
        torch.set_rng_state(payload["cpu_rng"])
        torch.cuda.set_rng_state(payload["cuda_rng"])
    while not state["stop"]:
        estimate = state["history"][-1]["seconds"]*1.4 if state["history"] else 120
        boundary(req, estimate)
        step = state["step"]+1
        progress(req, phase="train", method=method, epoch=step)
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        row = epoch(req, method, model, opt, data["train"], step, origin)
        val = validation(model, method, data["validation"], cfg)
        if scheduler:
            scheduler.step(step)
        require(frozen_identity(ctx.model) == init["frozen_sha"], "predictor drift")
        dest = root/f"{step:03d}_{uuid4().hex}"
        monitor(state, step, val, dict(min_delta={"inflow_mae": req["plan"]["light"]["delta"]}),
                lambda: save(dest/"best_checkpoint.pt", model.state_dict()))
        row.update(step=step, validation=val, lr=lr, seconds=time.monotonic()-start, frozen_sha=init["frozen_sha"],
                   frozen_grads_none=True, gpu_peak=torch.cuda.max_memory_allocated(), best_step=state["best"][MAE]["step"])
        state["history"].append(row)
        state["step"] = step
        state["stop"] = (("epoch_limit" if step == cfg["epochs"] else None) if scheduler else
                         stop_reason(state, cfg, cfg["epochs"]))
        last = save(dest/"resume.pt", dict(identity=identity, state=state, model=model.state_dict(),
                    optimizer=opt.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
        seal(dest/"epoch.json", dict(**identity, step=step, last=last))
        print(method, step, lr, row["online_loss"], val, flush=True)
    require(any(r["learning"]["mlp"]["gradient_norm"] > 0 for r in state["history"]), "zero MLP gradients")
    if scheduler:
        require(any(s["gradient_norm"] > 0 for r in state["history"] for k, s in r["learning"].items()
                    if k != "mlp"), "zero TSF gradients")
    checked(last)
    checked(state["best"][MAE]["file"])
    # The paths point at CPU2 originals. Preserve a method-local log even for grouped light fits.
    archive = root/"completed"/req["generation"]
    write(archive/"history.json", state["history"])
    write(archive/"resolved_config.json", dict(**identity, config=cfg, protocol=req["plan"], initial=init))
    write(archive/"source_manifest.json", dict(**req["inputs"], implementation=req["code"],
          versions=req["versions"], request=ref(Path(req["attempt"])/"request.json")))
    write(archive/"selection.json", dict(best=state["best"], resume=last, stop=state["stop"]))
    files = {p.name: ref(p) for p in sorted(archive.iterdir())}
    for item in files.values():
        checked(item)
    return dict(**state, **identity, initial=init, status="trained", last=last, archive=files,
                archive_verified=True, config=cfg, checkpoint_sha=req["inputs"]["checkpoint_sha"])


def fit(req, folder):
    inp = req["inputs"]
    cache = read(checked(inp["cache"]))
    view = read(checked(inp["dataset"]))
    require(cache["dataset"] == inp["dataset"] and len(cache["blocks"]) == 40, "fit cache")
    ctx = predictor(view)
    require(cache["frozen_sha"] == frozen_identity(ctx.model), "frozen identity")
    tsf = req["stage"] != "light"
    methods = [req["stage"]] if tsf else LIGHT
    data = {}
    for i, (b, row) in enumerate(zip(view["blocks"][:40], cache["blocks"], strict=True)):
        boundary(req, 90)
        progress(req, phase="load", completed=i)
        split = b["split"]
        require(split == ("train" if i < 20 else "validation"), "fit view")
        values = day(ctx, view, b, row, tsf, not tsf)
        portion = data.setdefault(split, {})
        for k, value in values.items():
            n = len(value)
            if k not in portion:
                portion[k] = value.new_empty((20*n, *value.shape[1:]))
            portion[k][i%20*n:(i%20+1)*n].copy_(value)
        del values
    flat = read_flat(cache["blocks"][0]) if tsf else None
    from .scheduler import verify_slot
    for method in methods:
        root = folder.parent/"epochs"/method
        for marker in sorted(root.glob("trained_*.json")):
            try:
                slot = unseal(marker, dict(signature=req["signature"], method=method, key=req["key"]))
                verify_slot(slot)
                break
            except (OSError, KeyError, ValueError) as exc:
                print("invalid training record", marker, repr(exc), flush=True)
        else:
            slot = trajectory(req, root, method, ctx, data, flat)
            seal(root/("trained_"+req["generation"]+".json"), slot)
        write(folder/(method+".json"), slot)
