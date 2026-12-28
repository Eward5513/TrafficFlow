"""Generate one immutable physical Q per slot. Labels enter only the paired index check."""
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
from experiment_archive import identifier, read, require, sha
from MSTT import run_timee_forecast as native
from MSTT.data import base_h1 as h1, four_h1 as paired
from MSTT.model.reconstruction import residual, close
from MSTT.reconstruction import data, bundle, panels
from MSTT.reconstruction.preprocessing import digest, zscore
from MSTT.reconstruction.protocol import product, immutable, check_fields
from .plan import work, marker, event


def context(plan, job):
    up = plan["upstream"]
    case = up["cases"][job["case"]]
    info = panels.metadata(up, case)
    folder = bundle.package(up, case)
    path = folder/"manifest.json"
    manifest = read(path)
    base = h1.manifest(job["binding"])
    check_fields(info, {k:base[k] for k in ("calendar", "days", "edges", "counts", "target_sha", "target_scaler",
                 "inputs", "outputs", "input_scaler", "normalization_sha", "schedule_sha", "graph_sha")}, folder)
    require(manifest["main"] == "four" and manifest["case"] == case and case["variants"] == ["four"]
            and manifest["inference_sha256"] == plan["inference_sha256"]
            and manifest["calibration"] == sha(panels.area(up,case,"validation")/"calibration.json"), path)
    source = dict(dataset_id=job["dataset_id"], batch=plan["batch"], case=case["key"], frequency=job["frequency"],
                  version=plan["version"], endpoint="four", physical=plan["physical"], opening=bundle.verify_opening(up),
                  manifest=sha(path), package=str(folder.relative_to(dr.data_root())), edges=identifier(info["edges"]),
                  jobs=case["jobs"], params=manifest["params"], calibration=manifest["calibration"],
                  inference_sha256=manifest["inference_sha256"], channels=info["outputs"], dtype="float64",
                  input_scaler=info["input_scaler"], target_scaler=info["target_scaler"], target_sha=info["target_sha"],
                  calendar_sha=info["calendar_sha"], units=info["unit"], labels=job["binding"], fit_id=info["fit_id"])
    return up, case, info, base, source


def fingerprint(method):
    result = {}
    for role, model in method.models.items():
        require(not model.training and all(not p.requires_grad and p.grad is None for p in model.parameters()), role)
        result[role] = identifier({k:digest(x.detach().cpu().numpy()) for k,x in model.state_dict().items()})
    return dict(models=result, params=identifier(method.params), groups=digest(method.classes))


def predict(method, raw, day, slots):
    meta = method.meta
    return method.predict(raw, date=day, target_slot=slots, dataset_id=meta["dataset_id"],
                          channels=meta["inputs"], edge_ids=meta["edges"])


def endpoint(states, method):
    p = method.params
    t, r, x = [states[k].astype("f8") for k in "TRX"]
    high = method.classes >= 2
    a = np.where(high, p["alpha_H"], p["alpha_L"])[:, None]
    m = np.where(high[:, None], states["H"], states["L"])
    base = (1-a)*t + a*m
    delta = p["lambda"]*(r-base) + p["b"]*(x-p["p"]*r)
    close(base, states["four_P"], "two halves")
    close(delta[..., :2], states["four_delta"], "dual increments")
    base[..., :2] += (delta[..., :1]+delta[..., 1:2])/2
    q = states["four"]
    require(np.array_equal(q, states["four_Q"]) and q.dtype == np.float64 and np.isfinite(q).all(), "endpoint")
    return q, close(base, q, "independent four")


def paired_index(base, row, info, key):
    day = h1.read_day(h1.root(base["version_id"]), base, row)
    date, split = key["date"], key["split"]
    index = paired.axes(base, split, date)
    ix = index["base_row"]
    for field in ("day_index", "day_type", "history_end_slot", "target_slot", "window_start_slot"):
        require(np.array_equal(day[field][ix], index[field]), (key, field))
    require(np.array_equal(day["sample_index"][ix], index["base_sample_index"]), key)
    source = dr.xuancheng26_training_3s_root()
    with np.load(h1.checked_path(source, row["reference"])) as z:
        j = index["source_label_row"]
        require(np.array_equal(z["target_slot"].reshape(-1)[j], index["target_slot"])
                and all(np.array_equal(day[k][ix], z[k][j]) for k in ("y", "y_raw")), key)
    with np.load(h1.checked_path(source, base["targets"][date]["source"])) as z:
        y = z["full_raw"][index["target_slot"], None]
        require(z["edge_ids"].tolist() == info["edges"] and np.array_equal(day["y_raw"][ix], y)
                and np.array_equal(day["y"][ix], zscore(y, info, "target")), key)
    u = index["target_slot"]
    rows = index["first_q_row"][:,None] + np.arange(12)
    slots = rows+11
    require(rows.min() == 0 and rows.max() == 275 and np.array_equal(rows[:,-1], index["last_q_row"])
            and np.array_equal(slots, u[:,None]+np.arange(-12,0))
            and np.array_equal(slots[:,0]-11, index["first_observation"])
            and np.array_equal(slots[:,-1], index["last_observation"])
            and np.all(index["last_observation"] == u-1), key)
    return index


def publish_file(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    # begin_task pins the temporary directory to this batch on the same CPU2 export.
    with tempfile.NamedTemporaryFile(delete=False) as out:
        np.savez(out, **arrays)
        out.flush()
        os.fsync(out.fileno())
    tmp = Path(out.name)
    with np.load(tmp, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays) and all(np.array_equal(saved[k], v) for k,v in arrays.items()), tmp)
    if path.exists():
        require(sha(tmp) == sha(path), f"conflicting day {path}")
        tmp.unlink()
    else:
        os.replace(tmp, path)


def opening(job):
    directory = native.temp(job)
    return paired.verify_selection(directory, read(directory/"resolved_config.json"),
                                   read(directory/"forecast_selection.json"), opened=True)


def daily(plan, case, info, base, source, method, access, key, folder):
    name, split, seed, date = (key[k] for k in ("name", "split", "seed", "date"))
    row, = [r for r in base["rows"] if (r["split"],r["seed"],r["date"]) == (split,seed,date)]
    check_fields(info["files"][name], dict(all_sp_c=row["source"]["sha256"], all=row["reference"]["sha256"]), name)
    require(row["identity"]["sha256"] == info["identities"][name]
            and row["source"]["path"] == str((data.directory(case,key)/"all_sp_c.npz").relative_to(
                dr.xuancheng26_training_3s_root())), name)
    identity = dict(name=name, seed=seed, date=date, split=split, observation=row["source"],
                    index=row["index"], label=base["targets"][date]["file"])
    path = folder/(name+".npz")
    marker_path = path.with_suffix(".json")
    if not marker_path.exists() or not path.exists():
        raw = data.observations(case, info, key, access)
        require(np.array_equal(raw[:-1,1:], raw[1:,:-1]), f"non-causal observation sequence {name}")
        slots = np.arange(11, 288)
        if split == "validation":
            states = panels.load_block(plan,case,info,key,"replay")
        else:
            states = predict(method, raw, date, slots)
        require(np.array_equal(states["X"], raw[:, -1, :, :4]), name)
        q, gap = endpoint(states, method)
        index = paired_index(base, row, info, key)
        publish_file(path, dict(**index, slots=slots, Q=q, channels=np.array(info["outputs"]),
                     edge_ids=np.array(info["edges"]), binding=identifier([source,identity])))
        immutable(marker_path, dict(source=identifier(source), key=identity, content=digest(q), dtype=str(q.dtype),
                  four_Q=digest(states["four_Q"]), bytes=path.stat().st_size, sha256=sha(path), gap=gap,
                  max_residual=float(np.abs(residual(q)).max()), negative=int((q<0).sum()),
                  observations=digest(raw), origin="sealed replay" if split=="validation" else "Method.predict"))
    item = read(marker_path)
    reread, _ = paired.load_day(path, item, source, base, identity)
    require(item["max_residual"] == float(np.abs(residual(reread)).max()) <= 1e-3 and item["gap"] < 1e-10, name)
    return item


@torch.inference_mode()
def generate(plan, job, split):
    gate = opening(job) if split == "test" else None
    up, case, info, base, source = context(plan, job)
    folder = paired.root(source["version"], job["dataset_id"])/split
    access = bundle._Access(up,case,info) if gate else None
    method = bundle.Method.load(bundle.package(up, case), device="cpu" if split=="validation" else "cuda:0")
    before = fingerprint(method)
    items = {}
    for key in data.panel(case,info,split):
        items[key["name"]] = daily(up,case,info,base,source,method,access,key,folder)
        print("Q", key["name"], len(items), flush=True)
    require(before == fingerprint(method) and len(items) == (25 if gate else 20), split)
    immutable(folder/"ready.json", dict(source=source, split=split, days=items, opening=gate,
              frozen=before, day_type=paired.labels(base)[split], windows=len(items)*265))


def accept(plan, job, split):
    gate = opening(job) if split == "test" else None
    _, _, _, base, source = context(plan,job)
    folder = paired.root(source["version"], job["dataset_id"])/split
    receipt = ar.archive(folder, folder.relative_to(dr.data_root()),
                         dict(four=identifier(source), split=split, opening=gate))
    require(ar.verify(receipt) == folder, folder)
    ready = read(folder/"ready.json")
    check_fields(ready, dict(source=source, split=split, opening=gate), folder)
    require(receipt["files"] == 2*len(ready["days"])+1, folder)
    event(plan, split+"_Q", job, receipt, f"已回读 {len(ready['days'])} 日块，来源 {source['manifest']}")
    return receipt


def learning(plan, job):
    info = h1.manifest(job["binding"])
    archive = ar.verify(job["base"])
    check_fields(read(archive/"qc.json"), dict(binding=job["binding"], missing=0, invalid=0, duplicate=0,
                 combinations=145, windows=40020, label_max=0), archive)
    require(read(archive/"manifest.json") == info, archive)
    generate(plan,job,"validation")
    receipts = {s:accept(plan,job,s) for s in ("train","validation")}
    source = context(plan, job)[-1]
    immutable(marker(plan,job,"learning"), dict(**job["binding"], four=source, learning=receipts))


@torch.inference_mode()
def trace(plan, job):
    """Repeat the real first batch from observations in the original inference batch geometry."""
    directory = native.temp(job)
    up, case, info, base, source = context(plan, job)
    method = bundle.Method.load(bundle.package(up, case), device="cuda:0")
    before = fingerprint(method)
    folder = paired.root(source["version"], job["dataset_id"])/"train"
    first = read(directory/"first_batch.json")
    require(first["sampling_seed"] == 42 and len(first["records"]) == 16, job["frequency"])
    records = []
    for key in data.panel(case,info,"train"):
        date = key["date"]
        selected = [s for s in first["records"] if s["date"] == date]
        if not selected:
            continue
        raw = data.observations(case,info,key)
        row, = [r for r in base["rows"] if r["seed"] == 42 and r["date"] == date]
        targets = h1.read_day(h1.root(base["version_id"]), base, row)
        name = key["name"]
        meta = read(folder/(name+".json"))
        q, _ = paired.load_day(folder/(name+".npz"), meta, source, base, meta["key"])
        require(digest(raw) == meta["observations"], name)
        for sample in selected:
            day, i = divmod(sample["sample_index"],265)
            u = i+23
            slots = np.arange(u-12,u)
            rest = info["calendar"][date]["arranged_rest"]
            require(h1.DAYS["train"][day] == date, sample)
            start, end = i//32*32, min(277, ((i+11)//32+1)*32)
            states = predict(method, raw[start:end], date, np.arange(start+11,end+11))
            replay, _ = endpoint(states, method)
            gap = close(replay, q[start:end], "first batch Q", 2e-4)
            x = q[slots-11]
            mean, std = info["target_scaler"]
            check_fields(sample, dict(history=slots.tolist(), target=u, day_type=rest,
                         jointhour=(24*rest+slots//12).tolist(), x_raw=digest(x.astype("f4")),
                         x=digest(((x-mean)/std).astype("f4")), y=digest(targets["y"][u-12]),
                         y_raw=digest(targets["y_raw"][u-12])), name)
            records.append(dict(sample=sample, observation_windows=digest(raw[i:i+12]), q=[digest(v) for v in x],
                                block=meta["sha256"], replay_max=gap, first_observation=i, last_observation=u-1))
    require(len(records)==16 and before==fingerprint(method), "first batch lost")
    immutable(directory/"paired_trace.json", dict(frozen=before, records=records))
