"""Read v5 manifests in their signed namespace. Rebind only at the I/O boundary."""
from pathlib import Path

import numpy as np

from data_root import code_root, resolve_role_path, xuancheng26_training_3s_root
from ..evidence import locate
from ..frozen.inventory import day_dir, file_stamp, input_paths
from ..frozen.store import SIDES, checked, layout, tag, unseal
from ..full_representation.source import context, unchanged
from ..protocol import N, SIZE, digest, read, records, require, sha, write
from ..samples import array_sha
from ..temporal.cache import candidates, original_inputs, verified_arrays
from ..temporal.design import MAE, methods
from .design import review


def local(item, role="output"):
    path = resolve_role_path(item["path"], role=role, parameter="v5")
    return dict(item, path=str(path), gpu4_stamp=file_stamp(path))


def document(item):
    return read(checked(local(item)))


def receipts(key, upstream):
    results = {}
    for name, result in upstream["results"].items():
        if result["key"].split(".")[0] != key or result["stage"] in ("prepare", "rebuild"):
            continue
        attempt = resolve_role_path(result["attempt"], role="output", parameter="v5 attempt")
        require(result["status"] == "complete" and name == result["stage"]+"/"+result["key"]
                and attempt.parts[-2:] == (result["signature"], result["generation"])
                and unseal(attempt/"receipt.json", {}) == result, name)
        req = document(result["request"])
        fields = ("key", "stage", "protocol", "code", "versions", "inputs", "plan")
        require(digest({k: req[k] for k in fields}) == req["signature"] == result["signature"]
                and all(req[k] == result[k] for k in ("key", "stage", "attempt", "folder", "generation")), name)
        results[name] = result
    for stage in ("source", "cache", "light", "T-MAE", "test", "threshold"):
        require(stage+"/"+key in results, stage)
    return results


def static(view):
    job = view["expert"]["job"]
    key, nodes = view["key"], view["nodes"]
    group, freq = key.split("_")
    require(job["key"] == key and job["dataset"] == view["job"]["dataset"] == f"variable_{freq}_p5_p15"
            and job["name"] == {"C": "ffn_competition", "E": "head_competition"}[group], key)
    run = locate(job)
    files = view["expert"]["identity"]["files"]
    for name in ("best_checkpoint.pt", "resolved_config.json", "training_history.json", "run_metadata.json"):
        require(sha(run/name) == files[name], run/name)
    history = read(run/"training_history.json")
    require(len(history) == 100 and min(history, key=lambda x: x["selection_value"])["epoch"]+1
            == view["expert"]["selected_epoch"] and files["best_checkpoint.pt"] == view["checkpoint_sha"], run)
    root = xuancheng26_training_3s_root()
    shared = root/"shared"
    calendar = code_root()/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"
    paths = [calendar, *(shared/f for f in ("node_mapping.csv", "split_manifest.json",
                                            "target_normalization.json", "physical_definition.json"))]
    for path in [*paths, *input_paths(job)]:
        if path.name in job["hashes"]:
            require(sha(path) == job["hashes"][path.name], path)
    dates = read(shared/"split_manifest.json")
    require(all(dates[s] == job["samples"][s]["dates"] for s in SIDES)
            and {r["date"]: int(r["arranged_rest"]) for r in records(calendar)} == view["daytypes"]
            and [r["edge_id"] for r in records(shared/"node_mapping.csv")] == nodes
            and len(set(nodes)) == len(nodes) == N, "calendar or nodes")
    with np.load(root/"graph/r_graph.npz", allow_pickle=False) as graph:
        a = graph["adjacency"]
        require(graph["edge_ids"].tolist() == nodes and a.shape == (N, N)
                and np.isin(a, [0, 1]).all() and not a.diagonal().any(), "directed graph")
    schedule = read(root/"datasets"/job["dataset"]/"penetration_schedule.json")
    require(schedule["schedule_seed"] == 42 and schedule["schedule_sha256"] ==
            view["job"]["config"]["schedule_sha256"], "schedule")
    return dict(indegree=a.sum(0).astype(int).tolist(), outdegree=a.sum(1).astype(int).tolist(),
                schedule=schedule["segments"])


def inventory(key, folder):
    def get(name, index=key):
        return read(review()/(name+".json"))[index]

    view = get("dataset_manifest")
    require(view["key"] == key, key)
    topology = static(view)
    up = get("source_manifest", "upstream")
    results = receipts(key, up)
    def product(stage, filename, obj=key):
        return results[stage+"/"+obj]["files"][filename+".json"]

    lock_ref = up["selections"][key]
    lock = document(lock_ref)
    expanded = get("selection_lock")
    require(lock_ref["path"].endswith("/"+digest(lock)+".json") and not lock["missing"]
            and lock["dataset"] == product("source", "dataset") and document(lock["dataset"]) == view
            and lock["cache"] == product("cache", "cache") and set(lock["methods"]) == set(methods(key)),
            "v5 selection")
    snapshots = {r["method"]: r for r in records(review()/"snapshot_selection.csv") if r["key"] == key}
    slots = {}
    for m, item in lock["methods"].items():
        slot = document(item)
        best = slot["best"][MAE]
        stage = m if m.startswith("T-") else "light"
        require(item == product(stage, m) and slot == expanded["methods"][m]
                and slot["checkpoint_sha"] == view["checkpoint_sha"] and slot["archive_verified"]
                and best["step"] == min(slot["history"], key=lambda r: r["validation"]["inflow_mae"])["step"]
                and slot["signature"] == results[stage+"/"+key]["signature"]
                and best["step"] == int(snapshots[m]["best_epoch"])
                and best["file"]["sha256"] == snapshots[m]["best_sha"], m)
        checked(local(best["file"]))
        slots[m] = dict(epoch=best["step"], sha=best["file"]["sha256"],
                        validation=float(snapshots[m]["validation_mae"]))
    threshold = get("threshold_lock")
    require(threshold == document(product("threshold", "threshold_lock"))
            and threshold["selection"] == lock_ref, "threshold source")
    days, targets = [], {}
    for b, spec in zip(view["blocks"], layout(view["expert"]["job"]), strict=True):
        require(all(spec[k] == b[k] for k in ("split", "seed", "date", "rows"))
                and b["daytype"] == view["daytypes"][b["date"]]
                and targets.setdefault(b["date"], b["target_sha"]) == b["target_sha"], tag(b))
    require(sum(b["origin"] == "v3" for b in view["blocks"]) == (9 if key == "C_1h" else 0)
            and all(b["origin"] in ("v2", "v3") for b in view["blocks"]), "v3 repairs")
    cache = document(lock["cache"])
    require(cache["constants"] == lock["constants"] and cache == get("cache_manifest", "cache/"+key),
            "cache constants")
    for split in SIDES:
        test = split == "test"
        obj = key+"."+split
        src = "test/"+key if test else "score/"+obj
        decision_ref = results[src]["files"]["decision_manifest.json"]
        doc = document(decision_ref)
        stage = "test" if test else "cache"
        cached = document(doc["cache"]) if test else cache
        require(doc == get("decision_manifest", obj) and doc["split"] == split and doc["selection"] == lock_ref
                and doc["cache"] == product(stage, "cache") and cached["dataset"] == lock["dataset"]
                and cached["checkpoint_sha"] == view["checkpoint_sha"] and cached["frozen_sha"] == cache["frozen_sha"]
                and cached == get("cache_manifest", stage+"/"+key) and "audit/"+obj in results, obj)
        rows = {r["block"]: r for r in cached["blocks"]}
        for b, entry in zip((b for b in view["blocks"] if b["split"] == split), doc["files"], strict=True):
            row = rows[tag(b)]
            require(row["source"] == digest(b) and not row["qc"]["issues"]
                    and row["sequence_sha"] == b.get("sequence_sha", row["sequence_sha"])
                    and entry["block"] == tag(b) and entry["sequence_sha"] == row["sequence_sha"]
                    and entry["target_sha"] == b["target_sha"] and entry["candidate_sha"] == row["file"]["sha256"],
                    tag(b))
            for part, owner in ((row, results[stage+"/"+key]), (entry, results[src])):
                path = Path(local(part["file"])["path"])
                require(path.parent.parts[-2:] == (tag(b), owner["generation"])
                        and part["signature"] == owner["signature"]
                        and unseal(path.parent/"done.json", {}) == part, path)
            days.append(dict(block=tag(b), origin=b["origin"], target=b["target_sha"], observed=b["observed_sha"],
                             sequence=row["sequence_sha"], inputs={n: v["sha256"] for n, v in b["inputs"].items()},
                             physical=row["file"]["sha256"], decisions=entry["file"]["sha256"]))
    write(folder/"source.json", dict(key=key, checkpoint=view["checkpoint_sha"], nodes=view["nodes"],
          frozen_sha=cache["frozen_sha"], target_scaler=cache["target_scaler"], daytypes=view["daytypes"],
          run=view["expert"]["job"]["relative"], observed_cuts=lock["observed_cuts"],
          scaler=view["scaler_sha"], hashes=view["job"]["hashes"], days=days, snapshots=slots,
          receipts={k: [r["signature"], r["generation"], digest(r)] for k, r in results.items()},
          selection=lock_ref, constants=lock["constants"], thresholds=threshold["thresholds"], **topology))
    return view


def observables(raw):
    x = raw.transpose(0, 2, 1, 3).reshape(SIZE, 12, 6)
    flow, count = x[:, :, 0], x[:, :, 5]
    require((count >= 0).all() and not x[:, :, 4][count == 0].any(), "missing speed convention")
    return np.column_stack([x[:, -1], count[:, -1] > 0, (count > 0).mean(1), (flow == 0).mean(1),
                            count.sum(1), count.mean(1), count.std(1), count[:, -1]-count[:, :-1].mean(1),
                            flow[:, -1]-flow[:, :-1].mean(1), flow[:, -3:].mean(1)-flow[:, :3].mean(1),
                            flow.std(1), flow[:, -1]-x[:, -1, 1]]).astype(np.float32)


def daily(view, split, tick):
    key = view["key"]
    ctx = context(view)
    side = "test" if split == "test" else "cache"
    cache = read(review()/"cache_manifest.json")[side+"/"+key]
    doc = read(review()/"decision_manifest.json")[key+"."+split]
    require(np.array_equal(np.asarray(ctx.target), cache["target_scaler"]), "target scaler")
    rows = {r["block"]: r for r in cache["blocks"]}
    blocks = [b for b in view["blocks"] if b["split"] == split]
    for b, entry in zip(blocks, doc["files"], strict=True):
        tick(tag(b))
        row = rows[tag(b)]
        inputs = {n: local(v, "input") for n, v in b["inputs"].items()}
        directory = day_dir(view["job"], b)
        require(all(Path(v["path"]) == (directory/n).resolve() for n, v in inputs.items()), directory)
        batch, y, last, h = original_inputs(ctx, view, dict(b, inputs=inputs))
        with np.load(directory/"all_sp_c.npz", allow_pickle=False) as z:
            obs = observables(z["x_raw"])
        unchanged(inputs.values())
        x = candidates(dict(row, file=local(row["file"])), b)
        saved = verified_arrays(local(entry["file"]))
        require(h == row["sequence_sha"] == entry["sequence_sha"] and entry["block"] == tag(b)
                and np.array_equal(x["fixed"], batch["fixed_route_ids"].numpy().reshape(-1))
                and np.array_equal(x["y"], y.reshape(SIZE, 4)) and np.array_equal(x["x"], last.reshape(SIZE, 3))
                and all(array_sha(x[k]) == v for k, v in row["physical_sha"].items())
                and all(np.array_equal(saved[k], x[k]) for k in ("error", "inflow", "delta")), tag(b))
        fields = {k: x[k] for k in ("raw", "final", "loss", "y", "exact", "production", "fixed", "inflow")}
        for m in [*methods(key), "router"]:
            prefix = m+"_"+MAE+"_"
            logits = x["logits"] if m == "router" else saved[prefix+"logits"]
            route = x["route"] if m == "router" else saved[prefix+"route"]
            margin = logits[:, 1].astype(float)-logits[:, 0]
            p = np.exp(-np.logaddexp(0., -margin))
            if m != "router":
                prob = saved[prefix+"probability"]
                require(np.allclose(prob.sum(1), 1.) and np.allclose(p, prob[:, 1], atol=1e-14, rtol=1e-12), m)
                p = prob[:, 1].copy()
            p[(p == .5) & (margin > 0)] = np.nextafter(.5, 1.)
            require(np.array_equal(p > .5, route) and np.array_equal(logits.argmax(1), route), m)
            fields["score_"+m] = p
        yield dict(fields, obs=obs)


def prepare(key, folder, tick):
    view = inventory(key, folder)
    for split in SIDES[:2]:
        for i, data in enumerate(daily(view, split, tick)):
            np.savez(folder/f"{split}-{i}.npz", **data)


def load(key, split, folder, tick):
    view = read(review()/"dataset_manifest.json")[key]
    blocks = [b for b in view["blocks"] if b["split"] == split]
    def cached():
        for i in range(len(blocks)):
            with np.load(folder/f"{split}-{i}.npz", allow_pickle=False) as z:
                yield {k: z[k] for k in z.files}
    stream = daily(view, split, tick) if split == "test" else cached()
    values = {}
    for i, data in enumerate(stream):
        for k, v in data.items():
            if k not in values:
                values[k] = np.empty((len(blocks)*SIZE, *v.shape[1:]), dtype=v.dtype)
            values[k][i*SIZE:(i+1)*SIZE] = v
    require(len(blocks) == (25 if split == "test" else 20) and values, split)
    return blocks, values
