"""Daily FP32 taps, physical candidates and input identities. Test needs a sealed selection."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import torch

from MSTT.functional_routing import dual, losses, winners
from MSTT.model.functional_routing import choose, digest as tensor_digest
from MSTT.model.temporal_router import flatten, hard_st, tensors
from ..cost_sensitive.repair import adjudicate, daily
from ..cost_sensitive.source import validate_arrays, validated
from ..evidence import locate
from ..frozen.extract import METRICS, restore, windows
from ..frozen.inventory import SHARD, file_stamp
from ..frozen.store import arrays, atomic, checked, progress, ref, seal, tag, unseal
from ..full_representation.source import unchanged
from ..protocol import GRID, N, SIZE, W, digest, read, require, sha, write
from ..samples import array_sha, errors, evaluate, near, winner
from .budget import boundary
from .design import v4


def frozen_identity(model):
    require(not any(m.training for m in model.modules()) and
            all(not p.requires_grad and p.grad is None for p in model.parameters()), "predictor not frozen")
    return tensor_digest(tensors(model).items())


def predictor(view):
    source = view["expert"]
    run = locate(source["job"])
    for name in ("best_checkpoint.pt", "resolved_config.json", "training_history.json", "run_metadata.json"):
        require(sha(run/name) == source["identity"]["files"][name], name)
    info = read(v4.review()/"source_manifest.json")["history"]["gpu"]
    ctx = restore(dict(source, local_run=str(run)), info)
    require(ctx.train_sha == read(v4.review()/"dataset_manifest.json")[view["key"]]["train_sha"],
            "checkpoint training SHA")
    ctx.model.cuda()
    ctx.criterion.cuda()
    return ctx


def original_inputs(ctx, view, b):
    items = list(b["inputs"].values())
    unchanged(items)
    for item in items:
        checked(item)
    batch, y, last = windows(ctx, view["job"], b, view)
    unchanged(items)
    h = array_sha(batch["x"].numpy().transpose(0, 2, 1, 3))
    require(h == b.get("sequence_sha", h) and array_sha(y.reshape(SIZE, 4)) == b["target_sha"]
            and array_sha(last.reshape(SIZE, 3)) == b["observed_sha"], "window pairing")
    return batch, y, last, h


@torch.inference_mode()
def extract(ctx, batch, y, last):
    model = ctx.model
    c = ctx.cfg["functional_routing"] == "ffn_competition"
    tap = model.blocks[0].ffn_norm if c else model.head.norm
    inputs, means, chunks = [], [], []
    flat = np.empty((SIZE, 1152), np.float32)
    hook = tap.register_forward_hook(lambda m, args, z: inputs.append(z))
    try:
        for i in range(0, W, 16):
            data = {k: v[i:i+16].cuda() for k, v in batch.items()}
            with model.router.register_forward_pre_hook(lambda m, args: means.append(args[0])):
                pair = dual(model, data)
            require(len(inputs) == len(means) == 1, "tap multiplicity")
            seq, mean = inputs.pop(), means.pop()
            z = flatten(seq)
            n = len(z)
            require(seq.dtype == torch.float32 and torch.equal(z.reshape(n, N, 12, 96).transpose(1, 2), seq)
                    and torch.equal(mean, seq.mean(1)) and torch.equal(model.router(mean), pair.logits)
                    and torch.equal(pair.logits.argmax(-1), pair.route), "router replay")
            flat[i*N:(i+n)*N] = z.flatten(0, 1).cpu().numpy()
            fixed = data["fixed_route_ids"]
            loss = losses(ctx, pair, {"y_raw": torch.from_numpy(y[i:i+n]).cuda()})[0]
            production, tied = winners(loss, fixed)
            fields = dict(mean96=mean, fixed=fixed, route=pair.route.byte(), logits=pair.logits,
                          loss=loss, production=production.byte(), task_near=tied)
            # Mix complete roads before the head/projection and compare to the two dense paths.
            hidden = torch.where(fixed[:, None, :, None].bool(), pair.hidden[1], pair.hidden[0])
            raw = (model.head(hidden) if c else
                   choose(tuple(linear(z) for linear in model.head.linears), fixed))
            selected = model.projection(hidden, raw)
            for name in ("raw", "final"):
                key = name+"_pred"
                values = tuple(o[key] for o in pair.outputs)
                require(torch.allclose(selected[key], choose(values, fixed), rtol=1e-5, atol=1e-6),
                        "non-roadwise projection")
                fields[name] = torch.stack([ctx.criterion.denormalize(t) for t in values], 2)
                hard_st(pair.logits, fields[name], verify=True)
            chunks.append({k: v.cpu().numpy().reshape(n*N, *v.shape[2:]) for k, v in fields.items()})
    finally:
        hook.remove()
    x = {k: np.concatenate([part[k] for part in chunks]) for k in chunks[0]}
    x.update(y=y.reshape(SIZE, 4), x=last.reshape(SIZE, 3))
    e = errors(x)
    x.update(error=e, delta=e[:, 1]-e[:, 0], inflow=winner(e, x["fixed"]), exact=winner(x["loss"], x["fixed"]),
             inflow_near=near(e), inflow_tie=e[:, 0] == e[:, 1], task_tie=x["loss"][:, 0] == x["loss"][:, 1])
    require(np.isfinite(flat).all(), "nonfinite sequence")
    return x, flat


def replay(x, old, view):
    # v3 adjudication labels "gpu" = reference, "cpu" = replay. Here these are v3 and v5 respectively.
    reference = evaluate(old, old["route"])
    metrics = {col: reference[k] for k, col in METRICS.items()}
    detail = daily(x, old, metrics, view["nodes"])
    qc = adjudicate([detail], metrics)
    diff = np.abs(x["mean96"]-old["mean96"])
    qc.update(mean_max=float(diff.max()), point=detail["original"], margin_flips=detail["flips"],
              flatten_reversible=True, router_exact=True, st_choose=True, roadwise=True)
    if (diff > .0005+.00002*np.abs(old["mean96"])).any():
        qc["issues"].append("mean96")
    for name in ("exact", "inflow"):
        a, b = [evaluate(v, v[name]) for v in (x, old)]
        metric = "objective" if name == "exact" else "inflow_mae"
        qc[name+"_oracle_diff"] = a[metric]-b[metric]
        if not np.isclose(a[metric], b[metric], atol=1e-5, rtol=1e-5):
            qc["issues"].append(name)
    return qc


def stamp(item):
    return dict(item, gpu4_stamp=file_stamp(Path(item["path"])))


def read_flat(row):
    item = row["flat"]
    unchanged([item])
    a = np.load(item["path"], allow_pickle=False)
    require(a.shape == (SIZE, 1152) and a.dtype == np.float32 and array_sha(a) == row["flat_sha"], "flat SHA")
    return a


def candidates(row, b):
    require(row["block"] == tag(b) and row["source"] == digest(b), "candidate alignment")
    return validated(dict(b, file=row["file"]))


def previous(base, identity):
    for marker in sorted(base.glob("*/done.json"), reverse=True):
        try:
            row = unseal(marker, identity)
            for item in ("flat", "file"):
                checked(row[item])
            unchanged([row["flat"], row["file"]])
            return row
        except (ValueError, KeyError, FileNotFoundError) as exc:
            print("invalid day", marker, repr(exc), flush=True)


def persist_day(dest, identity, h, flat, x, qc, start):
    with atomic(dest/"flat.npy") as f:
        np.save(f, flat, allow_pickle=False)
    flat_file = stamp(ref(dest/"flat.npy"))
    row = dict(**identity, sequence_sha=h, flat_sha=array_sha(flat), flat=flat_file, qc=qc,
               file=stamp(arrays(dest/"physical.npz", x)))
    require(row["file"]["arrays"] == SHARD, "day schema")
    read_flat(row)
    checked(row["file"])
    row["seconds"] = time.monotonic()-start
    row["write_and_replay_mib_s"] = (flat_file["bytes"]+row["file"]["bytes"])/(2**20*row["seconds"])
    seal(dest/"done.json", row)
    return row


def cache(req, folder):
    # The single writer holds at most one previous day alongside the current extraction.
    with ThreadPoolExecutor(max_workers=1) as writer:
        extract_days(req, folder, writer)


def extract_days(req, folder, writer):
    pending = None
    test = req["stage"] == "test"
    inp = req["inputs"]
    view = read(checked(inp["dataset"]))
    if test:
        lock = read(checked(inp["selection"]))
        require(lock["methods"] and lock["dataset"] == inp["dataset"], "test before lock")
    blocks = [b for b in view["blocks"] if (b["split"] == "test") == test]
    require(len(blocks) == (25 if test else 40), "split")
    ctx = predictor(view)
    initial = frozen_identity(ctx.model)
    rows, observations = [], []
    grid = np.zeros(len(GRID))
    task_gaps = []
    for i, b in enumerate(blocks):
        boundary(req, 120)
        progress(req, phase="cache", completed=i, block=tag(b))
        identity = dict(signature=req["signature"], block=tag(b), source=digest(b))
        root = folder.parent/"days"/tag(b)
        row = previous(root, identity)
        if row is None:
            start = time.monotonic()
            batch, y, last, h = original_inputs(ctx, view, b)
            old = validated(b)
            x, flat = extract(ctx, batch, y, last)
            validate_arrays(x, b)
            qc = replay(x, old, view)
            dest = root/uuid4().hex
            write(dest/"replay.json", qc)
            require(not qc["issues"], f"failed replay {dest}")
            if pending is not None:
                rows.append(pending.result())
            pending = writer.submit(persist_day, dest, identity, h, flat, x, qc, start)
            del flat, old, batch
        else:
            if pending is not None:
                rows.append(pending.result())
                pending = None
            x = candidates(row, b)
            rows.append(row)
        if b["split"] == "train":
            observations.append(x["x"])
        elif b["split"] == "validation":
            task_gaps.append(np.abs(np.diff(x["loss"].astype(float), axis=1)).ravel())
            a, z = x["final"][:, :, 0].astype(float).T
            for j, p in enumerate(GRID):
                grid[j] += np.abs((1-p)*a+p*z-x["y"][:, 0]).sum()
    if pending is not None:
        rows.append(pending.result())
    require([r["block"] for r in rows] == list(map(tag, blocks)), "writer order")
    require(initial == frozen_identity(ctx.model), "predictor changed")
    doc = dict(dataset=inp["dataset"], frozen_sha=initial, blocks=rows, schema=req["plan"]["cache"],
               physical=SHARD, target_scaler=[np.asarray(t).tolist() for t in ctx.target])
    if not test:
        obs = np.concatenate(observations)
        doc["observed_cuts"] = {k: np.unique(np.quantile(obs[:, j], [.25, .5, .75])).tolist()
                                for j, k in enumerate(("inflow", "speed", "count"))}
        doc["constants"] = dict(view["constants"], fixed=int(np.argmin(grid[[0, -1]])),
                                blend=GRID[grid.argmin()], task_cuts=np.unique(np.quantile(
                                    np.concatenate(task_gaps), [.25, .5, .75])).tolist())
    write(folder/"cache.json", doc)
