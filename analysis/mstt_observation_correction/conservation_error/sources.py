"""Read the accepted review DAG and original published training bundles, without model imports."""
import re
import struct
import zipfile
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import read, require, sha
from experiment_delivery import training_info
from . import BASE, DATES, FREQ, MAIN, NAME, OLD, PAIR, PROJECT, SEEDS, SIGNED

E_IDS = ("d053eed0", "cb11c8bc", "925ad5a3", "c53c3cc0")
D_IDS = {"MAE": ("1e0955e2", "4361df93", "12c97223", "c9a19f09"),
         "MSE": ("aa726cbb", "fb6ce3a7", "a8643512", "9f4dd625")}
REVIEW = "review_574ad32af6e48b962d9a038c"
PAIRED = "paired_9c80eb37eb8a47a8a98926107a3bbb64"
PHYSICAL = "independent_fcd_v1"


def verify(receipt):
    folder = ar.verify(receipt)
    files = read(dr.output_root()/receipt["receipt"])["files"]
    require(len(files) == receipt["files"] and sum(v["bytes"] for v in files.values()) == receipt["bytes"], folder)
    return folder


def review(batch, generation):
    root = dr.xuancheng26_training_results_3s_root()
    file = root/"operations"/NAME/batch/"review.json"
    item = read(file)
    folder = verify(item["archive"])
    require(folder == root/"audits"/NAME/batch/"products/report/all"/generation, folder)
    for name, digest in item["reports"].items():
        require(generation in name and sha(ar.safe(dr.code_root(), name)) == digest
                and idx.blob_at(BASE, name) == (dr.code_root()/name).read_bytes(), name)
    require(item["archive"]["receipt"] in (dr.code_root()/idx.INDEX).read_text(), generation)
    return folder, dict(**item, review_sha=sha(file))


def plan():
    folder, final = review(SIGNED, REVIEW)
    paired, previous = review(PAIR, PAIRED)
    data = read(folder/"batch.json")
    accepted = read(folder/"acceptance.json")
    records = accepted["records"]
    require(len(records) == 78 and read(folder/"status.json")["done"] ==
            {k: v["sha256"] for k, v in records.items()}, "review graph")
    products = {}
    for name, row in records.items():
        path = folder/"attempts"/name/row["attempt"]/"result.json"
        require(read(folder/"receipts"/(name+".json")) == row and row["exit_code"] == 0
                and sha(path) == row["sha256"] and row["batch"] == SIGNED
                and all(records[k]["sha256"] == h for k, h in row["parents"].items()), name)
        products[name] = read(path)
    summary = verify(final["summary"])
    require(products["summary/all"]["archive"] == final["summary"] and
            read(summary/"summary.json")["pins"] == {f: products["score/"+f]["archive"] for f in FREQ}, summary)
    controls = read(paired/"models.json")
    spec = read(dr.code_root()/"MSTT/configs/observation_correction/signed_projection.json")
    experiments = {a: spec[a]["experiment_id"] for a in MAIN[1:]}
    experiments["E0"] = read(dr.code_root()/"MSTT/configs/time_decomposition/tod_jointhour.json")["experiment_id"]
    experiments.update(MAE="state_aux_gate_d128_projected_all", MSE="state_aux_gate_d128_projected_all_mse",
                       P0="timee_projection_identity_v1", P1="timee_projection_uniform_v1", P2="timee_projection_global_v1")
    result = dict(reports=[final, previous], anchor=BASE, chain={k: v["sha256"] for k, v in records.items()},
                  history_sha=sha(dr.code_root()/"MSTT/TRAINING_RESULTS.md"), frequencies={})
    for i, f in enumerate(FREQ):
        d = data["data"][f]
        frozen = products["freeze/"+f]
        scores = products["score/"+f]["archive"]
        report = (folder/f/"FULL_REPORT.md").read_text()
        require(scores["path"] in report and scores["receipt"] in report and frozen["archive"]["path"] in report, f)
        require(read(verify(frozen["archive"])/"models.json") == {k:v for k,v in frozen.items() if k != "archive"}, f)
        score = read(verify(scores)/"scores.json")
        require(score["frozen"] == frozen and score["frequency"] == f, f)
        edges = d["edges"]
        require(len(set(edges)) == len(edges) == 1406 and all(type(e) is str and e for e in edges)
                and edges == data["data"]["30min"]["edges"], f)
        info = dict(edges=edges, scales=d["scales"][2:], calendar={}, split={}, models={},
                    graph_sha=read(dr.output_root()/frozen["models"]["E0"]["path"]/"run_metadata.json")["graph"]["graph_sha256"],
                    train_sha=frozen["train_sha"], scaler_sha=d["state_normalization_sha256"],
                    score=scores, freeze=frozen["archive"], schedule_seed=d["schedule_seed"])
        result["frequencies"][f] = info
        for s, dates in DATES.items():
            src = products[s+"/"+f]
            require(src == score[s]["source"] and src["frequency"] == f and src["split"] == s
                    and src["keys"] == products[s+"_sources/"+f]["archive"], (f, s))
            inference = read(verify(src["archive"])/"inference.json")
            require(inference["keys"] == src["keys"] and inference["outputs"] == src["archives"]
                    and inference["inference"] == products[s+"_infer/"+f], s)
            keys = read(dr.output_root()/src["keys"]["path"]/"keys.json")
            require(keys["edges"] == edges and keys["seeds"] == SEEDS and keys["days"] == d["days"][s] == dates
                    and keys["frequency"] == f and keys["split"] == s and keys["frozen"] == frozen["archive"]
                    and keys["order"] == "seed, day, target_slot 11..287, edge_id", (s, f))
            info["calendar"].update({day: d["calendar"][day] for day in dates})
            objects = {}
            for a in MAIN:
                matches = [o for o in src["archives"] if src["dirs"][a].endswith("/"+o["path"])]
                require(len(matches) == 1 and matches[0] == accepted["objects"][matches[0]["path"]], a)
                obj = matches[0]
                qc = read(dr.output_root()/obj["path"]/"qc.json")
                require(qc["keys"] == src["keys"] and qc["lock"] == frozen["models"][a]
                        and qc["request"] == inference["request"] and
                        all(qc["metrics"][f"{a}_{seed}"]["n"] == len(dates)*277*1406 for seed in SEEDS), a)
                objects[a] = obj
            info["split"][s] = dict(keys=src["keys"], inference=src["archive"], outputs=objects)
        for a in MAIN:
            pin = frozen["models"][a]
            origin = products[("reuse/" if a == "E0" else "archive/")+a+"_"+f]
            require(pin["archive"] == origin["archive"] == accepted["objects"][pin["path"]]
                    and pin["sha"] == origin["sha"] and pin["path"] == pin["archive"]["path"], a)
            require(re.search(rf"^\| {a} \| {pin['epoch']+1} \| \d+ \| {pin['sha']} \|", report, re.M), a)
            run = f"20261208T170949_{E_IDS[i]}_e" if a == "E0" else f"{SIGNED}_{a}_{f}"
            info["models"][a] = dict(run=run, epoch=pin["epoch"], sha=pin["sha"], archive=pin["archive"],
                                      direction=None if a == "E0" else spec[a]["direction"])
        if i == 0:
            e = info["models"]["E0"]
            require(controls["D"]["archive"] == e["archive"] and controls["D"]["sha"] == e["sha"]
                    and controls["D"]["epoch"] == e["epoch"]+1, "P3 must be E0")
            for a, letter in zip(PROJECT, "ABC"):
                lock = controls[letter]
                info["models"][a] = dict(run=f"{PAIR}_{letter}", epoch=lock["epoch"]-1, sha=lock["sha"],
                                          archive=lock["archive"])
        for a, prefix in zip(OLD, ("20261117T144759_", "20261126T202516_")):
            run = prefix+D_IDS[a][i]
            lines = [l for l in (dr.code_root()/"MSTT/TRAINING_RESULTS.md").read_text().splitlines() if run in l]
            require(len(lines) == 1, run)
            info["models"][a] = dict(run=run, epoch=int(lines[0].split("|")[2]), table=lines[0],
                                      prior_index=run in idx.blob_at(BASE, idx.INDEX).decode())
        for a, pin in info["models"].items():
            pin["experiment"] = experiments[a]
            run = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), "all_sp_c", "all",
                                              "p5_p15", 42, physical_version=PHYSICAL, dataset_id=f"variable_{f}_p5_p15",
                                              model_name="MSTT", experiment_id=experiments[a], run_id=pin["run"])
            require([p for p in dr.training_candidates(run) if p.is_dir()] == [run], run)
            pin["path"] = str(run.relative_to(dr.output_root()))
            if a not in OLD:
                require(pin["path"] == pin["archive"]["path"], run)
    return result


def members(path, names):
    """All selected NPZs use ZIP_STORED. Validate each local member before mapping its NPY payload."""
    result = {}
    with zipfile.ZipFile(path) as archive, path.open("rb") as stream:
        require(len(archive.namelist()) == len(set(archive.namelist())), path)
        for key in names:
            info = archive.getinfo(key+".npy")
            require(info.compress_type == zipfile.ZIP_STORED and info.file_size == info.compress_size, path)
            stream.seek(info.header_offset)
            signature, n, extra = struct.unpack("<4s22xHH", stream.read(30))
            require(signature == b"PK\x03\x04" and stream.read(n) == info.filename.encode(), path)
            stream.seek(extra, 1)
            end = stream.tell()+info.file_size
            fmt = np.lib.format
            require(fmt.read_magic(stream) == (1, 0), path)
            shape, fortran, dtype = fmt.read_array_header_1_0(stream)
            require(not fortran and dtype.str in ("<i8", "<f4", "<f8") and end <= path.stat().st_size
                    and stream.tell()+int(np.prod(shape))*dtype.itemsize == end, (path, key))
            result[key] = np.memmap(path, dtype=dtype, mode="r", offset=stream.tell(), shape=shape)
    return result


def original(f, a, info):
    """Validate training metadata, primary selection and published prediction identities."""
    pin = info["models"][a]
    path = dr.output_root()/pin["path"]
    identity = training_info(path)
    if a in OLD:
        # No legacy sidecar is presumed. Retain a fresh in-place inventory without changing the old run.
        inventory = ar.snapshot(path)
        require(inventory == ar.snapshot(path), path)
    else:
        require(verify(pin["archive"]) == path and
                read(dr.output_root()/pin["archive"]["receipt"])["identity"] == identity, path)
        inventory = read(dr.output_root()/pin["archive"]["receipt"])["files"]
    digest = inventory["best_checkpoint.pt"]["sha256"]
    require(digest == pin.get("sha", digest), path)
    cfg, meta, history = [read(path/name) for name in ("resolved_config.json", "run_metadata.json", "training_history.json")]
    expected = dict(model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=SEEDS, task="AllSpC2All",
                    target_mode="last-observed-step", input_window=12, num_nodes=1406, input_type="all_sp_c",
                    target_type="all", physical_definition_version=PHYSICAL, projection_raw_loss_weight=.5,
                    projection_supervision="all", projection_consistency_weight=0, conservation_mode="projected",
                    loss="mse_raw" if a == "MSE" else "mae_raw", d_model=128 if a in OLD else 96,
                    normalization_sha256=info["scaler_sha"], dataset_id=f"variable_{f}_p5_p15")
    for k, v in expected.items():
        require(cfg.get(k) == v, (path, k, cfg.get(k), v))
    mode = dict(P0="identity", P1="uniform", P2="global").get(a, "signed" if a in MAIN[1:] else "dynamic")
    require(cfg.get("projection_weights", "dynamic") == mode and meta["penetration"] == "p5_p15"
            and meta["graph"]["graph_sha256"] == info["graph_sha"] and meta["data_file_sha256"] == info["train_sha"]
            and meta["did_not_use_test_for_selection"] and meta["effective_selection_metric"] == "val_inflow_mae"
            and meta["selection_prediction"] == "final" and [h["epoch"] for h in history] == list(range(100))
            and all(h["selection_value"] == h["val_inflow_mae"] for h in history), path)
    if a not in OLD:
        require(cfg["time_layout"] == "tod_jointhour", path)
    if a in MAIN[1:]:
        require(cfg["signed_projection"]["direction"] == pin["direction"], path)
    best = min(history, key=lambda h: h["selection_value"])
    require(meta["best_epoch"] == best["epoch"] == pin["epoch"] and
            abs(best["selection_value"]-read(path/"validation_sampling_metrics.json")["mean"]["inflow_mae"]) < 1e-5, path)
    extra = {}
    if a in OLD:
        loss = a.lower()
        delta = max(abs(h["train_total_loss"]-h["train_supervised_"+loss]-.5*h["train_raw_"+loss]) for h in history)
        require(delta <= 1e-5, (path, delta))
        extra = dict(files=inventory, train_loss_max_delta=delta, selection=best["selection_value"],
                     sidecar=False, version=meta["code_version"])
    files = {}
    for s, dates in DATES.items():
        for seed in SEEDS:
            p = path/"predictions"/f"seed_{seed}"/(s+".npz")
            if a not in OLD:
                side = read(p.with_suffix(".identity.json"))
                require(side["checkpoint_sha256"] == digest and side["run_id"] == pin["run"]
                        and side["split"] == s and side["seed"] == seed and side["checkpoint_role"] == "inflow"
                        and side["sample_count"] == len(dates)*277, p)
            files[f"{s}_{seed}"] = inventory[str(p.relative_to(path))]
        if a in MAIN:
            verify(info["split"][s]["outputs"][a])
    return dict(sha=digest, identity=identity, files_checked=len(inventory), mode=mode,
                bytes=sum(v["bytes"] for v in inventory.values()), published=files, **extra)


def shared(f, info):
    truth = {}
    for s, dates in DATES.items():
        path = verify(info["split"][s]["keys"])
        qc = read(path/"qc.json")
        for seed in SEEDS:
            row = qc[str(seed)]
            require(row["truth"] == qc["42"]["truth"] and row["n"] == 277*1406*len(dates)
                    and all(any(f"/seed_{seed}/" in r["path"] and f"/{s}/{day}/" in r["path"]
                                for r in row["sources"]) for day in dates), (f, s, seed))
        truth[s] = qc["42"]["truth"]
    return truth


def differences(info):
    a, b = [read(dr.output_root()/info["models"][g]["path"]/"resolved_config.json") for g in OLD]
    def diff(left, right):
        return {k: [left.get(k), right.get(k)] for k in sorted(left.keys() | right.keys())
                if left.get(k) != right.get(k)}
    return {k: diff(a[k], b[k]) if k in ("model_config", "architecture") else v for k,v in diff(a,b).items()}


def inputs(info, split, seed, day):
    path = dr.output_root()/info["split"][split]["keys"]["path"]/f"{seed}.npz"
    shared = members(path, ("y", "x", "slots", "weekday", "rest", "index"))
    count = len(DATES[split])*277
    sl = slice(day*277, (day+1)*277)
    date = DATES[split][day]
    cal = info["calendar"][date]
    require(shared["y"].shape == (count, 1406, 4) and shared["x"].shape == (count, 1406)
            and all(shared[k].shape == (count,) for k in ("slots", "index", "weekday", "rest"))
            and np.array_equal(shared["index"][sl], np.arange(sl.start, sl.stop))
            and np.array_equal(shared["slots"][sl], np.arange(11, 288))
            and (shared["weekday"][sl] == int(cal["dow"])).all()
            and (shared["rest"][sl] == int(cal["arranged_rest"])).all(), (path, date))
    y = shared["y"][sl].reshape(-1, 4).astype("f8")
    x = shared["x"][sl].ravel().astype("f8")
    return shared, sl, y, x


def predictions(info, a, split, seed, shared, sl):
    root = dr.output_root()
    path = root/info["models"][a]["path"]/"predictions"/f"seed_{seed}"/(split+".npz")
    names = ["y_raw", "raw_pred_physical", "pred_raw"]
    if a != "P0":
        names.append("correction_weights")
    pack = members(path, [*names, "sample_index", "target_slot", "day_index", "window_start_slot"])
    require(all(pack[k].shape == (len(shared["index"]), 1, 1406, 4) and pack[k].dtype == np.float32
                for k in names), path)
    for k, key in (("sample_index", "index"), ("target_slot", "slots"), ("day_index", "weekday")):
        require(np.array_equal(pack[k].reshape(-1)[sl], shared[key][sl]), (path, k, sl))
    require(np.array_equal(pack["window_start_slot"].reshape(-1)[sl]+11, shared["slots"][sl])
            and np.array_equal(pack["y_raw"][sl, 0], shared["y"][sl]), (path, sl))
    values = {k: pack[v][sl, 0].reshape(-1, 4) for k,v in
              (("z","raw_pred_physical"), ("native","pred_raw"), ("w","correction_weights")) if v in pack}
    if a in MAIN:
        source = root/info["split"][split]["outputs"][a]["path"]/f"{a}_{seed}.npz"
        saved = members(source, ("z", "w", "native", "r"))
        for k, v in values.items():
            require(saved[k].shape == shared["y"].shape and saved[k].dtype == v.dtype
                    and np.array_equal(v, saved[k][sl].reshape(-1, 4)), (source, k, sl))
            values[k] = saved[k][sl].reshape(-1, 4)
        require(saved["r"].shape == shared["x"].shape and saved["r"].dtype == np.float64, source)
        values["r"] = saved["r"][sl].ravel()
    return values
