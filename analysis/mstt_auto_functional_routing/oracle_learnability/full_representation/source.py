"""Verify historical JSON in its original namespace, resolve file locations separately."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_root import code_root, data_root, output_root, xuancheng26_training_3s_root
from MSTT.config import task_spec
from MSTT.data.dataset import input_scaler, target_scaler
from ..cost_sensitive.design import FAILED, GEN as V2_GEN, OLD, REPAIR
from ..cost_sensitive.source import validate_arrays, validate_order
from ..evidence import history_dir, locate
from ..frozen.extract import windows
from ..frozen.inventory import day_dir, file_stamp, input_paths
from ..frozen.store import checked, load, progress, ref, stopped, tag, unseal
from ..protocol import CHANNELS, N, NAME, SIZE, STATES, digest, read, records, require, sha, write
from ..samples import array_sha
from .design import V3, mapping, review


def resolve(original, mounts, local=False):
    relative = Path(original).relative_to(mounts["canonical"])
    prefix = "training_data_3s" if local else "training_results_3s"
    require(".." not in relative.parts and relative.parts[:2] == ("xuancheng26", prefix), original)
    root = data_root() if local else output_root()
    path = root/relative
    require(path.resolve() == path, f"noncanonical mapping {path}")
    return path


def bind(item, mounts, local=False):
    path = resolve(item["path"], mounts, local)
    stamp = file_stamp(path)
    require(stamp[2] == item["bytes"], path)
    return dict(item, canonical=item["path"], path=str(path), gpu4_stamp=stamp)


def unchanged(items):
    for item in items:
        path = Path(item["path"])
        require(file_stamp(path) == item["gpu4_stamp"], f"changed source {path}")


def historical(key, mounts, ds, lock, decisions):
    manifest = read(review()/"source_manifest.json")
    info = manifest["history"]["gpu"]
    validate_order(ds, info)
    require(ds["key"] == lock["key"] == key and digest(ds) == lock["dataset_sha"] == decisions["dataset_sha"]
            and digest(read(review()/"plan.json")) == lock["plan_sha"], key)
    proof = {}
    for stage in ("repair" if key == REPAIR else "source", "fit", "evaluate"):
        receipt = manifest["upstream"][stage][key]
        attempt = resolve(receipt["attempt"], mounts)
        expected = output_root()/"xuancheng26/training_results_3s/audits"/NAME/V3/"operations"
        require(attempt == expected/receipt["generation"]/stage/key and receipt["status"] == "complete"
                and unseal(attempt/"receipt.json", {}) == receipt, attempt)
        request = read(attempt/"request.json")
        # Only the original CPU2 request fields preceding signature participated in digest().
        unsigned = ["key", "stage", "protocol", "code", "versions", "review"]
        unsigned += (["item", "info", "source_stamp"] if stage in ("source", "repair") else
                     ["dataset_sha", "checkpoint_sha", "plan"] +
                     (["view_sha"] if stage == "fit" else ["selection", "controls"]))
        require(request["key"] == key and request["stage"] == stage and request["attempt"] == receipt["attempt"]
                and request["generation"] == receipt["generation"]
                and request["signature"] == receipt["signature"] == digest({k: request[k] for k in unsigned}),
                f"original request signature {stage}")
        product = checked(bind(receipt["product"], mounts))
        value = read(product)
        if stage == "fit":
            require(value == lock and receipt["product"] == decisions["selection"], "v3 selection")
        elif stage == "evaluate":
            entry = next(r for r in value["files"] if r["path"] == "decision_manifest.json")
            path = checked(dict(entry, path=str(product.parent/entry["path"])))
            require(read(path) == decisions and request["selection"] == decisions["selection"], path)
        else:
            require(value["dataset"] == ds and value["dataset_sha"] == digest(ds)
                    and request["source_stamp"] == manifest["history"]["stamps"][key], "v3 dataset")
        proof[stage] = dict(receipt=receipt, request=ref(attempt/"request.json"), product=ref(product))
    # V2 extraction stamps are part of the historical signature, never rebuilt
    # with an NFS inode. C_1h has a failed extraction and no complete V2 index.
    folder = output_root()/"xuancheng26/training_results_3s/audits"/NAME/OLD/"operations"/V2_GEN/"extract"/key
    request = read(folder/"request.json")
    keys = ("key", "stage", "code", "protocol", "item", "info", "schema", "stamp", "environment")
    signature = ds.get("old_signature", ds["signature"])
    require(digest({k: request[k] for k in keys}) == request["signature"] == signature
            and request["item"]["job"] == ds["source"]["job"] and request["info"] == info
            and request["stamp"] == manifest["history"]["stamps"][key]
            and resolve(request["attempt"], mounts) == folder, "v2 extraction request")
    receipt = unseal(folder/"receipt.json", dict(key=key, signature=signature, generation=V2_GEN,
                     status="blocked" if key == REPAIR else "complete"))
    product = folder/"receipt.json" if key == REPAIR else checked(bind(receipt["product"], mounts))
    proof["v2_extract"] = dict(receipt=receipt, request=ref(folder/"request.json"), product=ref(product))
    return info, proof


def context(view):
    root = history_dir(view["job"], 42)
    task = task_spec("AllSpC2All")
    require(tuple(task.input_channels) == CHANNELS and tuple(task.output_channels) == STATES, "channel order")
    return SimpleNamespace(cfg=view["job"]["config"], scaler_sha=view["scaler_sha"],
                           scaler=input_scaler(root, "p5_p15", task), target=target_scaler(root, task))


def day(view, ctx, b):
    items = [b["file"], *b["inputs"].values()]
    unchanged(items)
    for item in items:
        checked(item)
    batch, y, last = windows(ctx, view["job"], b, view)
    frozen = load(b)
    validate_arrays(frozen, b)
    del frozen["mean96"]
    require(np.array_equal(frozen["fixed"], batch["fixed_route_ids"].numpy().reshape(-1))
            and np.array_equal(frozen["x"], last.reshape(SIZE, 3))
            and np.array_equal(frozen["y"], y.reshape(SIZE, 4)), f"sample order {tag(b)}")
    # Window start slots were checked by windows(). Each row is [12,6], no second z-score.
    x = batch["x"].numpy().transpose(0, 2, 1, 3).reshape(SIZE, 12, 6)
    unchanged(items)
    return x, frozen


def prefetch(req, view, ctx, blocks):
    """Read a bounded number of days ahead and consume them in manifest order."""
    depth = min(3, len(req["cpus"]))
    pending = deque()
    with ThreadPoolExecutor(max_workers=depth) as pool:
        for block in blocks:
            if stopped(req):
                raise InterruptedError("STOP")
            pending.append(pool.submit(day, view, ctx, block))
            if len(pending) == depth:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def prepare(req, folder):
    mounts, key = mapping(), req["key"]
    require(mounts == req["inputs"]["mapping"], "storage identity")
    ds, lock, decisions = [read(review()/(n+".json"))[key] for n in
                           ("dataset_manifest", "selection_lock", "decision_manifest")]
    info, proof = historical(key, mounts, ds, lock, decisions)
    source = ds["source"]
    job = source["job"]
    group, freq = key.split("_")
    require(job["key"] == key and job["group"] == group and job["frequency"] == freq
            and job["dataset"] == f"variable_{freq}_p5_p15" and
            job["name"] == ("ffn_competition" if group == "C" else "head_competition"), key)
    run = resolve(source["local_run"], mounts)
    require(run == locate(job) and run.name == job["run_id"]
            and run.parent.name == "seed_42", run)
    assets = []
    for name in ("best_checkpoint.pt", "training_history.json", "resolved_config.json"):
        path = run/name
        require(sha(path) == source["identity"]["files"][name], path)
        assets.append(dict(**ref(path), gpu4_stamp=file_stamp(path)))
    history = read(run/"training_history.json")
    require(len(history) == 100 and min(history, key=lambda r: r["selection_value"])["epoch"]+1
            == source["selected_epoch"] and lock["checkpoint_sha"] == assets[0]["sha256"], "best inflow")
    root = xuancheng26_training_3s_root()
    shared = root/"shared"
    calendar = code_root()/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"
    paths = [shared/name for name in ("split_manifest.json", "node_mapping.csv", "target_normalization.json",
                                      "physical_definition.json")] + [calendar, *input_paths(job)]
    for path in paths:
        if path.name in job["hashes"]:
            before = file_stamp(path)
            entry = ref(path)
            require(entry["sha256"] == job["hashes"][path.name] and before == file_stamp(path), path)
            assets.append(dict(**entry, gpu4_stamp=before))
    nodes = [r["edge_id"] for r in records(shared/"node_mapping.csv")]
    kinds = {r["date"]: int(r["arranged_rest"]) for r in records(calendar)}
    split = read(shared/"split_manifest.json")
    require(len(set(nodes)) == N and nodes == ds["nodes"] and kinds == info["daytypes"]
            and all(split[s] == v["dates"] for s, v in job["samples"].items()), "calendar / road order")
    schedule = read(root/"datasets"/job["dataset"]/"penetration_schedule.json")
    scaler = read(history_dir(job, 42)/"state_normalization.json")
    require(schedule["schedule_seed"] == 42 and schedule["schedule_sha256"] == job["config"]["schedule_sha256"]
            and scaler["dataset_id"] == job["dataset"] and scaler["fit_sampling_seed"] == 42
            and scaler["target_source_sha256"] == job["hashes"]["target_normalization.json"], "schedule/scaler")
    view = dict(key=key, nodes=nodes, job={n: job[n] for n in ("dataset", "hashes")},
                scaler_sha=digest({k: scaler[k] for k in ("input", "target", "definition_sha256")}),
                schedule_seed=schedule["schedule_seed"], constants=lock["constants"], dataset_sha=digest(ds),
                checkpoint_sha=lock["checkpoint_sha"], daytypes=kinds, blocks=[])
    view["job"]["config"] = {k: job["config"][k] for k in ("definition_sha256", "schedule_sha256")}
    ctx = context(view)
    blocks = []
    require(sum(b.get("origin") == "v3" for b in ds["blocks"]) == (9 if key == REPAIR else 0), "repair count")
    for i, (b, decision) in enumerate(zip(ds["blocks"], decisions["files"], strict=True)):
        if stopped(req):
            raise InterruptedError("STOP")
        progress(req, phase="inventory", completed=i, block=tag(b))
        old = b.get("origin", "v2") == "v2"
        signature = FAILED if key == REPAIR and old else ds["signature"]
        file = bind(b["file"], mounts)
        parent = output_root()/"xuancheng26/training_results_3s/audits"/NAME/(OLD if old else V3)
        parent = parent/"features"/key/signature
        marker = parent/(tag(b)+".json")
        require(Path(file["path"]) == parent/(tag(b)+"_"+b["generation"]+".npz")
                and unseal(marker, dict(signature=signature)) == {k: v for k, v in b.items() if k != "origin"}
                and decision["block"] == tag(b), marker)
        assets.append(dict(**ref(marker), gpu4_stamp=file_stamp(marker)))
        inputs = {name: bind(item, mounts, True) for name, item in b["inputs"].items()}
        require(set(inputs) == {"all_sp_c.npz", "all.npz", "day_identity.json"} and
                all(Path(v["path"]) == day_dir(job, b)/n for n, v in inputs.items()), tag(b))
        block = {k: b[k] for k in ("split", "date", "seed", "rows", "target_sha", "observed_sha",
                                   "daytype", "signature", "generation")}
        block.update(file=file, inputs=inputs, origin="v2" if old else "v3")
        if b["split"] != "test":
            x, frozen = day(view, ctx, block)
            block.update(sequence_sha=array_sha(x), gap_sha=array_sha(np.abs(frozen["delta"])))
            view["blocks"].append(block)
        blocks.append(block)
    h = hashlib.sha256()
    for kind in ("all_sp_c", "all"):
        for b in blocks[:20]:
            require(b["split"] == "train" and b["seed"] == 42, "train order")
            h.update(f"{kind}/{b['date']}:".encode())
            h.update(b["inputs"][kind+".npz"]["sha256"].encode())
    require(h.hexdigest() == ds["train_sha"] and len(view["blocks"]) == 40, "train identity")
    unchanged(assets)
    fit_assets = [a for a in assets if not Path(a["path"]).name.startswith("test_")
                  and not Path(a["path"]).is_relative_to(run)]
    write(folder/"fit_view.json", dict(view, assets=fit_assets,
          daytypes={b["date"]: kinds[b["date"]] for b in view["blocks"]}))
    write(folder/"dataset.json", dict(view, blocks=blocks, mapping=mounts, assets=assets, proof=proof,
                                      expert=source, historical_decisions=digest(decisions)))
