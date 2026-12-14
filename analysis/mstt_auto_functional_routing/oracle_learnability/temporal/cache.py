"""Daily FP32 taps, physical candidates and input identities. Test needs a sealed selection."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import time

import numpy as np
import torch

from MSTT.functional_routing import dual, losses, winners
from MSTT.model.functional_routing import choose, digest as tensor_digest
from MSTT.model.temporal_router import flatten, hard_st, tensors
from ..cost_sensitive.repair import adjudicate, daily
from ..cost_sensitive.source import validate_arrays
from ..evidence import locate
from ..frozen.extract import METRICS, restore, windows
from ..frozen.inventory import SHARD, file_stamp
from ..frozen.store import atomic, checked, progress, ref, seal, tag
from ..full_representation.source import context, unchanged
from ..protocol import GRID, N, SIZE, W, digest, read, require, sha, write
from ..samples import array_sha, errors, evaluate, near, winner
from .design import boundary, methods, test_score_root, v4
from .resident import CALENDAR, FLAT, batch_from, mapping, portion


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
def extract(ctx, batch, y, last, flat):
    model = ctx.model
    c = ctx.cfg["functional_routing"] == "ffn_competition"
    tap = model.blocks[0].ffn_norm if c else model.head.norm
    inputs, means, chunks = [], [], []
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
    return x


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


def archive_arrays(path, values):
    """Hash the serialized buffer locally. The CPU audit verifies the stored bytes on consumption."""
    schema = {}
    for k, v in values.items():
        require(len(v) == SIZE and v.dtype.kind in "fiub" and np.isfinite(v).all(), k)
        schema[k] = [list(v.shape), str(v.dtype)]
    with io.BytesIO() as buf:
        np.savez(buf, **values)
        with buf.getbuffer() as payload:
            checksum = hashlib.sha256(payload).hexdigest()
            with atomic(path) as f:
                require(f.write(payload) == len(payload), "short archive write")
            require(path.stat().st_size == len(payload), "archive size")
            return stamp(dict(path=str(path), bytes=len(payload), sha256=checksum, arrays=schema))


def verified_arrays(item):
    """Hash and decode the very same bytes, including on a cold NFS read."""
    unchanged([item])
    buf = Path(item["path"]).read_bytes()
    require(len(buf) == item["bytes"] and hashlib.sha256(buf).hexdigest() == item["sha256"], "archive SHA")
    with np.load(io.BytesIO(buf), allow_pickle=False) as z:
        values = {k: z[k] for k in z.files}
    unchanged([item])
    return values


def candidates(row, b):
    require(row["block"] == tag(b) and row["source"] == digest(b), "candidate alignment")
    x = verified_arrays(row["file"])
    validate_arrays(x, b)
    return x


def inputs_for_day(ctx, view, b):
    batch, y, last, h = original_inputs(ctx, view, b)
    old = verified_arrays(b["file"])
    validate_arrays(old, b)
    require(np.array_equal(old["fixed"], batch["fixed_route_ids"].numpy().reshape(-1))
            and np.array_equal(old["y"], y.reshape(SIZE, 4))
            and np.array_equal(old["x"], last.reshape(SIZE, 3)), "sample order")
    return batch, old, h


def prepare(req, folder):
    """Stage windows and historical replay inputs before requesting a card."""
    view = read(checked(req["inputs"]["dataset"]))
    ctx = context(view)
    memory = mapping(req)
    for i, b in enumerate(view["blocks"][:40]):
        boundary(req)
        require(b["split"] == ("train" if i < 20 else "validation"), "split order")
        progress(req, phase="prepare", completed=i, block=tag(b))
        batch, old, h = inputs_for_day(ctx, view, b)
        require(h == b["sequence_sha"] and array_sha(np.abs(old["delta"])) == b["gap_sha"], "reference identity")
        part = portion(memory, i)
        for k, v in old.items():
            part[k][:] = v
        for k in CALENDAR:
            part[k][:] = batch[k].numpy()
        part["values"][:] = batch["x"].numpy()
        del old, batch
    write(folder/"prepared.json", dict(dataset=req["inputs"]["dataset"], blocks=40, shared=req["shared_identity"]))


def persist_day(dest, identity, h, flat, x, qc, start, expected, scored):
    # Hash the actual resident representation once. Never give a temporary
    # feature a permanent archive reference.
    row = dict(**identity, sequence_sha=h, flat_sha=array_sha(flat), flat_schema=FLAT,
               physical_sha={k: array_sha(v) for k, v in x.items()}, qc=qc)
    if expected is not None:
        require(all(row[k] == expected[k] for k in ("source", "block", "sequence_sha", "flat_sha", "physical_sha")),
                "recomputed features or candidates differ")
        return expected, None
    row["file"] = archive_arrays(dest/"physical.npz", x)
    require(row["file"]["arrays"] == SHARD, "day schema")
    row["seconds"] = time.monotonic()-start
    seal(dest/"done.json", row)
    entry = None
    if scored:
        from .score import persist_decisions
        score_dest, b, outputs, effects = scored
        entry = persist_decisions(score_dest, identity["signature"], row, b, outputs, effects)
    return row, entry


def cache(req, folder):
    # At most one pending archive and one prefetched test input.
    with ThreadPoolExecutor(max_workers=1) as reader, ThreadPoolExecutor(max_workers=1) as writer:
        extract_days(req, folder, reader, writer)


def extract_days(req, folder, reader, writer):
    test = req["stage"] == "test"
    inp = req["inputs"]
    view = read(checked(inp["dataset"]))
    blocks = [b for b in view["blocks"] if (b["split"] == "test") == test]
    require(len(blocks) == (25 if test else 40), "split")
    if test:
        from .score import load_models, score_day
        lock = read(checked(inp["selection"]))
        require(set(lock["methods"]) == set(methods(view["key"])) and lock["dataset"] == inp["dataset"]
                and lock["key"] == view["key"] and not lock["missing"], "test before complete selection")
        host = context(view)
        ready = reader.submit(inputs_for_day, host, view, blocks[0])
    else:
        memory = mapping(req)
    ctx = predictor(view)
    initial = frozen_identity(ctx.model)
    if test:
        models = load_models(ctx, lock)
        require(initial == read(checked(lock["cache"]))["frozen_sha"], "test predictor")
    prior = read(checked(inp["cache"])) if req["stage"] == "rebuild" else None
    if prior:
        require(prior["dataset"] == inp["dataset"] and initial == prior["frozen_sha"], "resident source")
    rows, observations, entries = [], [], []
    grid = np.zeros(len(GRID))
    task_gaps = []
    pending = None
    for i, b in enumerate(blocks):
        boundary(req)
        progress(req, phase=req["stage"], completed=i, block=tag(b))
        start = time.monotonic()
        identity = dict(signature=req["signature"], block=tag(b), source=digest(b))
        dest = folder.parent/"days"/tag(b)/req["generation"]
        if test:
            batch, old, h = ready.result()
            ready = (reader.submit(inputs_for_day, host, view, blocks[i+1]) if i+1 < len(blocks) else None)
            flat = np.empty((SIZE, 1152), np.float32)
        else:
            part = portion(memory, i)
            batch = batch_from(part)
            old = {k: part[k] for k in SHARD}
            h, flat = b["sequence_sha"], part["flat"]
        x = extract(ctx, batch, old["y"].reshape(W, 1, N, 4), old["x"], flat)
        validate_arrays(x, b)
        qc = replay(x, old, view)
        if qc["issues"]:
            write(dest/"replay.json", qc)
            raise ValueError(f"failed replay {dest}")
        if not test:
            # After comparison the reference storage becomes the one shared
            # copy of the v5 candidates and compact mean.
            for k in SHARD:
                old[k][:] = x[k]
            x = old
        scored = None
        if test:
            score_dest = test_score_root(req)/"days"/tag(b)/req["generation"]
            scored = (score_dest, b, *score_day(req, ctx, models, batch, x, flat))
        if pending is not None:
            row, entry = pending.result()
            rows.append(row)
            if test:
                entries.append(entry)
        expected = prior["blocks"][i] if prior else None
        pending = writer.submit(persist_day, dest, identity, h, flat, x, qc, start, expected, scored)
        del flat, old, batch, scored
        if b["split"] == "train":
            observations.append(x["x"])
        elif b["split"] == "validation":
            task_gaps.append(np.abs(np.diff(x["loss"].astype(float), axis=1)).ravel())
            a, z = x["final"][:, :, 0].astype(float).T
            for j, p in enumerate(GRID):
                grid[j] += np.abs((1-p)*a+p*z-x["y"][:, 0]).sum()
        del x
    row, entry = pending.result()
    rows.append(row)
    require([r["block"] for r in rows] == list(map(tag, blocks)), "writer order")
    require(initial == frozen_identity(ctx.model), "predictor changed")
    if prior:
        write(folder/"recomputed.json", dict(cache=inp["cache"], verified=len(rows)))
        return
    doc = dict(dataset=inp["dataset"], frozen_sha=initial, blocks=rows, schema=req["plan"]["cache"],
               tap=req["plan"]["positions"][view["key"][0]], checkpoint_sha=view["checkpoint_sha"],
               implementation=req["code"], feature_storage="streamed_test" if test else "shared_tmpfs",
               flat_archived=False, physical=SHARD, target_scaler=[np.asarray(t).tolist() for t in ctx.target])
    if not test:
        doc.update(resident_log=req["resident_log"], shared_identity=req["shared_identity"])
        obs = np.concatenate(observations)
        doc["observed_cuts"] = {k: np.unique(np.quantile(obs[:, j], [.25, .5, .75])).tolist()
                                for j, k in enumerate(("inflow", "speed", "count"))}
        doc["constants"] = dict(view["constants"], fixed=int(np.argmin(grid[[0, -1]])),
                                blend=GRID[grid.argmin()], task_cuts=np.unique(np.quantile(
                                    np.concatenate(task_gaps), [.25, .5, .75])).tolist())
    else:
        doc["lifetime"] = "one scoring day plus at most one archive in flight, drained before receipt"
    write(folder/"cache.json", doc)
    if test:
        entries.append(entry)
        write(test_score_root(req)/req["generation"]/"decision_manifest.json",
              dict(selection=inp["selection"], split="test", cache=ref(folder/"cache.json"), files=entries))
