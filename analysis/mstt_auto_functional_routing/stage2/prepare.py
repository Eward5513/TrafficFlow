"""CPU verification and compact day files. No predictor or checkpoint deserialization."""
import hashlib
import io
from pathlib import Path

import numpy as np

from data_root import xuancheng26_shared_root
from MSTT.config import AFR_STACK
from ..oracle_learnability.evidence import locate
from ..oracle_learnability.expert_function import design as evidence
from ..oracle_learnability.expert_function.source import inventory, local, static
from ..oracle_learnability.frozen.inventory import SHARD, day_dir
from ..oracle_learnability.frozen.store import atomic, ref, tag
from ..oracle_learnability.full_representation.source import context, unchanged
from ..oracle_learnability.protocol import N, SIZE, STATES, W, digest, read, require, sha, write
from ..oracle_learnability.samples import array_sha
from ..oracle_learnability.temporal.cache import original_inputs
from .design import PHYSICAL, PROTOCOL


def physical(block, row):
    """Same whole-file verification as v5, decompress only the required fields."""
    item = local(row["file"])
    path = Path(item["path"])
    require(row["block"] == tag(block) and row["source"] == digest(block)
            and path.name == "physical.npz" and item["arrays"] == SHARD, path)
    buf = path.read_bytes()
    require(len(buf) == item["bytes"] and hashlib.sha256(buf).hexdigest() == item["sha256"], path)
    fields = ["final", "fixed", "y", "x"]
    if block["split"] != "train":
        fields.append("route")
    with np.load(io.BytesIO(buf), allow_pickle=False) as data:
        require(set(data.files) == set(SHARD), path)
        values = {k: data[k] for k in fields}
    unchanged([item])
    for k, v in values.items():
        require([list(v.shape), str(v.dtype)] == SHARD[k] and np.isfinite(v).all()
                and array_sha(v) == row["physical_sha"][k], f"{path} {k}")
    return values


def extract(view, ctx, block, row, folder):
    name = tag(block)
    inputs = {n: local(v, "input") for n, v in block["inputs"].items()}
    directory = day_dir(view["job"], block)
    require(all(Path(v["path"]) == (directory/n).resolve() for n, v in inputs.items()), name)
    batch, target, last, sequence = original_inputs(ctx, view, dict(block, inputs=inputs))
    x = physical(block, row)
    require(sequence == row["sequence_sha"] and x["final"].shape == (SIZE, 2, 4)
            and array_sha(x["x"]) == block["observed_sha"] and array_sha(x["y"]) == block["target_sha"]
            and np.array_equal(x["fixed"], batch["fixed_route_ids"].numpy().reshape(-1))
            and np.array_equal(x["y"], target.reshape(SIZE, 4))
            and np.array_equal(x["x"], last.reshape(SIZE, 3)), name)
    i = STATES.index("inflow")
    z = np.concatenate((last[:, :, :1], x["final"][:, :, i].reshape(W, N, 2)), axis=2)
    y = target[:, 0, :, i:i+1]
    require(z.shape == (W, N, 3) and np.isfinite(z).all() and y.shape == (W, N, 1), name)
    path = folder/(name+".npz")
    with atomic(path) as stream:
        np.savez(stream, z=z, y=y)
    result = dict(block=name, split=block["split"], seed=block["seed"], date=block["date"],
                  day_type=block["daytype"], weekday=int(batch["day_index"][0]),
                  windows=266, rows=266*N, sha256=sha(path), final_sha=row["physical_sha"]["final"],
                  physical=row["file"]["sha256"], sequence=sequence, observed=block["observed_sha"],
                  target=block["target_sha"], origin=block["origin"])
    if block["split"] != "train":
        # Separate comparison file. The training dataset never opens this path.
        route = folder/"comparison"/(name+".npy")
        with atomic(route) as stream:
            np.save(stream, x["route"].reshape(W, N), allow_pickle=False)
        result["router_sha"] = sha(route)
    return result, z


def prepare(job, folder, tick, *, selection=None, package=None):
    key = job["key"]
    test = selection is not None
    if test:
        view = read(evidence.review()/"dataset_manifest.json")[key]
        static(view)
        require(digest(view) == package["view_sha"] and package["job"] == job, key)
    else:
        view = inventory(key, folder)
    expert = view["expert"]["job"]
    cfg = read(locate(expert)/"resolved_config.json")
    require(expert["name"] == cfg["functional_routing"] == job["expert"]
            and cfg["task"] == "AllSpC2All" and cfg["conservation_mode"] == "projected"
            and cfg["dataset_id"] == job["dataset_id"] and cfg["run_id"] == expert["run_id"]
            and cfg["physical_definition_version"] == PHYSICAL and cfg["model_seed"] == 42, key)
    ctx = context(view)
    stage = "test" if test else "cache"
    cache = read(evidence.review()/"cache_manifest.json")[stage+"/"+key]
    target_path = xuancheng26_shared_root()/"target_normalization.json"
    shared = read(target_path)
    target = shared["target"]["inflow"]
    require(tuple(shared["channels"]) == STATES and shared["physical_definition_version"] == PHYSICAL
            and np.array_equal(ctx.target, cache["target_scaler"])
            and [float(a[0]) for a in ctx.target] == [target["mean"], target["std"]]
            and cache["checkpoint_sha"] == view["checkpoint_sha"], "target or checkpoint")
    lookup = {row["block"]: row for row in cache["blocks"]}
    blocks = [b for b in view["blocks"] if (b["split"] == "test") == test]
    require(len(lookup) == len(blocks) == len(cache["blocks"]) == (25 if test else 40), key)
    total, square = np.zeros(3), np.zeros(3)
    count = 0
    days = []
    for b in blocks:
        name = tag(b)
        tick(name)
        try:
            day, z = extract(view, ctx, b, lookup[name], folder)
        except Exception as exc:
            raise ValueError(f"{key} {name} {lookup[name]['file']['path']}: {exc}") from exc
        days.append(day)
        if b["split"] == "train":
            require(b["seed"] == 42, name)
            v = z.reshape(-1, 3).astype(np.float64)
            total += v.sum(0)
            square += np.square(v).sum(0)
            count += len(v)
    manifest = dict(protocol=PROTOCOL, job=job, view_sha=digest(view), days=days,
                    checkpoint_sha=view["checkpoint_sha"], cache_sha=digest(cache),
                    feature_slots=[11, 287], target_slots=[22, 287], units="vehicles",
                    node_order_sha256=sha(xuancheng26_shared_root()/"node_mapping.csv"))
    if test:
        manifest.update(selection=selection, package_sha=digest(package), scaler_sha256=package["scaler_sha256"])
    else:
        require(count == 20*SIZE, "train scaler coverage")
        mean = total/count
        std = np.sqrt(np.maximum(0., square/count-mean**2))
        require(np.isfinite(std).all() and (std > 0).all(), "zero or invalid training std")
        scaler = dict(mode="zscore", channels=list(AFR_STACK.input_channels), mean=mean.tolist(), std=std.tolist(),
                      fit_split="train", sampling_seed=42, count_per_channel=count, slots=[11, 287],
                      ddof=0, include_zeros=True, zero_std="reject", target=target, target_sha256=sha(target_path))
        write(folder/"scaler.json", scaler)
        manifest.update(nodes=view["nodes"], hashes=view["job"]["hashes"], source=ref(folder/"source.json"),
                        schedule_sha256=ctx.cfg["schedule_sha256"], scaler=scaler,
                        scaler_sha256=sha(folder/"scaler.json"),
                        dates={s: v["dates"] for s, v in expert["samples"].items() if s in ("train", "validation", "test")})
    write(folder/"package.json", manifest)
    return ref(folder/"package.json")
