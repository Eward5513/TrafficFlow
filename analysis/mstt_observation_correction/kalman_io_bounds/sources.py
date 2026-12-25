"""Resolve both signed-off reviews and bind E0, H, the calibration and the official windows."""
import csv
import re
import zipfile
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import read, require, sha
from ..conservation_error import SIGNED
from ..conservation_error import sources as old
from . import ACCEPTED, BASE, DATES, FREQ, NAME, N, PREVIOUS, SEEDS

PHYSICAL = "independent_fcd_v1"
FEATURE = "all_sp_c_raw_mean_v1"
HISTORY = "timee_obs_correction_gpu4_v1"
MODELS = ("E0", "H")


def parents():
    folder, signed = old.review(SIGNED, old.REVIEW)
    acceptance = read(folder/"acceptance.json")
    records = acceptance["records"]
    require(len(records) == 78 and read(folder/"status.json")["done"] ==
            {k: v["sha256"] for k, v in records.items()}, folder)
    products = {}
    for name, row in records.items():
        file = folder/"attempts"/name/row["attempt"]/"result.json"
        require(read(folder/"receipts"/(name+".json")) == row and row["exit_code"] == 0
                and row["batch"] == SIGNED and sha(file) == row["sha256"]
                and all(records[k]["sha256"] == v for k, v in row["parents"].items()), name)
        if name.startswith(("reuse/", "freeze/", "validation", "test", "fit/", "score/", "summary/")):
            products[name] = read(file)
    summary = old.verify(signed["summary"])
    require(products["summary/all"]["archive"] == signed["summary"] and
            read(summary/"summary.json")["pins"] == {f: products["score/"+f]["archive"] for f in FREQ}, summary)

    prior = read(dr.tmp_root()/"trafficflow/tasks"/PREVIOUS/"delivery.json")
    path = old.verify(prior["archive"])
    audit = read(path/"acceptance.json")
    require(path == dr.xuancheng26_training_results_3s_root()/"audits"/NAME/PREVIOUS/"products/report/all"/ACCEPTED
            and prior["commit"] == BASE and prior["scientific"] and prior["archived"] and audit["complete"]
            and audit["code"]["science.py"] == sha(Path(old.__file__).with_name("science.py")), path)
    index = idx.blob_at(BASE, idx.INDEX).decode()
    for item, root in ((prior, path), (signed, folder)):
        line, = [r for r in index.splitlines() if item["archive"]["path"] in r and " / "+root.name+" |" in r]
        require(item["archive"]["receipt"] in line and len(item["reports"]) == 5, root)
        for name, digest in item["reports"].items():
            suffix = name.split("/"+root.name+"/")[1]
            # GPU1's experiment_delivery.report_delivery appends its handoff
            # after the CPU2 payload has already been sealed. Both versions
            # have independent, mandatory SHA-256 pins.
            published = idx.blob_at(BASE, name)
            original = (root/suffix).read_bytes()
            if root == folder:
                body, marker, handoff = published.decode().rpartition("\n\n## 归档交接\n\n")
                require(marker and body.encode() == original and SIGNED in handoff and root.name in handoff
                        and all(item["archive"][key] in handoff for key in ("path", "receipt")), name)
            else:
                require(original == published, name)
            require(name.removeprefix("analysis/") in line and digest == sha(dr.code_root()/name)
                    and published == (dr.code_root()/name).read_bytes(), name)
    historical = Path("analysis")/NAME/"report/gpu4"/HISTORY
    manifest = ar.evidence(historical/"manifest.json")
    require(sha(manifest) == read(dr.code_root()/"MSTT/configs/observation_correction/local_calibration_144.json")
            ["observation_manifest"], manifest)
    plan = dict(signed=signed, previous=prior["archive"], base=BASE, previous_summaries=audit["summaries"],
                acceptance_sha=[sha(f/"acceptance.json") for f in (folder, path)],
                chain={k: v["sha256"] for k, v in records.items()}, frequencies={})
    data = read(folder/"batch.json")["data"]
    prior_inputs = read(old.verify(audit["input"])/"inputs.json")
    for f in FREQ:
        chain = ["freeze", "validation_sources", "validation_infer", "validation", "fit",
                 "test_sources", "test_infer", "test", "score"]
        for parent, child in zip(chain, chain[1:]):
            require(list(records[child+"/"+f]["parents"]) == [parent+"/"+f], (child, f))
        info = frequency(f, data[f], products, records, acceptance["objects"], folder)
        pin = info["models"]["H"]
        panels = ar.evidence(historical/f/"isolation.json")
        require(read(manifest)[f+"/isolation.json"] == [panels.stat().st_size, sha(panels)]
                and pin["manifest"] == sha(manifest), panels)
        rows = read(panels)
        checks = [v for p in rows for v in p["checks"] if v["field"].startswith("A.x")]
        require({(p["date"], p["seed"]) for p in rows} ==
                {(d, s) for d in DATES["validation"] for s in SEEDS} and len(rows) == 20
                and all(c["changed"] > 0 and c["maximum"] <= 1e-6 for c in checks)
                and pin["isolation"] == dict(sha=ar.identifier(rows), panels=20, checks=len(checks),
                                             max_change=max(c["maximum"] for c in checks)), f)
        last = prior_inputs["frequencies"][f]
        require(last["models"]["E0"]["archive"] == info["models"]["E0"]["archive"]
                and last["score"] == info["score"] and last["freeze"] == info["freeze"]
                and last["edges"] == info["edges"] == data["30min"]["edges"], f)
        root = old.verify(audit["summaries"][f])
        require(read(root/"parents.json")[f]["E0"] == audit["point_archives"][f]["E0"], root)
        plan["frequencies"][f] = info
    old.verify(audit["summaries"]["all"])
    return plan


def dataset(f, d):
    ds = dr.resolve_xuancheng_dataset(dataset_id=f"variable_{f}_p5_p15")
    root = ds["dataset_root"]
    manifest = read(ds["manifest_path"])
    ready = read(root/"all_sp_c_ready.json")
    require(ready["definition_version"] == FEATURE and ready["dataset_id"] == ds["dataset_id"]
            and ready["status"] == "ready" and ready["normalization_sha256"] == d["auxiliary"]
            and ready["sampling_seeds"] == SEEDS and ready["observation_key"] == "p5_p15", root)
    shared = root/"shared"
    calendar = dr.code_root()/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"
    with calendar.open(encoding="utf-8") as file:
        dates = {v["date"]: v for v in csv.DictReader(file)}
    with (shared/"node_mapping.csv").open(encoding="utf-8") as file:
        edges = [v["edge_id"] for v in csv.DictReader(file)]
    require(manifest["physical_definition_version"] == PHYSICAL and manifest["mode"] == f and
            manifest["schedule_seed"] == d["schedule_seed"] == manifest["fit_sampling_seed"] == 42
            and manifest["sampling_seeds"] == SEEDS and ds["observation_keys"] == ("p5_p15",)
            and manifest["schedule_sha256"] == ds["schedule_sha256"] and manifest["dataset_status"] == "ready"
            and len(set(edges)) == len(edges) == 1406 and edges == d["edges"] and all(edges)
            and sha(calendar) == d["calendar_sha256"] and dates == d["calendar"], root)
    files = dict(manifest=ds["manifest_path"], schedule=root/"penetration_schedule.json",
                 physical=shared/"physical_definition.json", split_manifest_sha256=shared/"split_manifest.json",
                 state_normalization_sha256=shared/"state_normalization.json", target=shared/"target_normalization.json",
                 auxiliary=root/"all_sp_c_normalization.json")
    for name, p in files.items():
        require(sha(p) == d[name], p)
    split = read(files["split_manifest_sha256"])
    require(all(split[s] == d["days"][s] == days for s, days in DATES.items()), split)
    node = sha(shared/"node_mapping.csv")
    for seed in SEEDS:
        base = dr.sampling_window_root(ds["sampling_root"], seed)
        require(sha(base/"node_mapping.csv") == node and sha(base/"split_manifest.json") == d["split_manifest_sha256"], base)
    return dict(dataset=ds["dataset_id"], sampling=str(ds["sampling_root"].relative_to(dr.data_root())),
                hashes={k: d[k] for k in files}, node=node, edges=edges, calendar=dates, schedule_seed=42,
                schedule=ds["schedule_sha256"], scaler_sha=d["state_normalization_sha256"])


def frequency(f, d, products, records, objects, folder):
    info = dataset(f, d)
    report = (folder/f/"FULL_REPORT.md").read_text()
    frozen = products["freeze/"+f]
    fit = products["fit/"+f]
    score_obj = products["score/"+f]["archive"]
    require(read(old.verify(frozen["archive"])/"models.json") ==
            {k: v for k, v in frozen.items() if k != "archive"}, f)
    fit_dir = old.verify(fit["archive"])
    lock = read(fit_dir/"lock.json")
    # Score NPZs are verified alongside the larger read-only objects before dispatch.
    score = read(ar.safe(dr.output_root(), score_obj["path"])/"scores.json")
    cell = lock["cells"]["E0"]
    require(score["frequency"] == f == frozen["frequency"] == lock["frequency"] and score["lock"] == lock
            and lock["validation"] == products["validation/"+f] and score["frozen"] == frozen
            and sha(fit_dir/"lock.json") == fit["sha"] and lock["fixed"] == "E0" and lock["dtype"] == "float64"
            and lock["models"] == {k: v["sha"] for k, v in frozen["models"].items()}
            and lock["request"]["attempt"] == records["fit/"+f]["attempt"]
            and lock["request"]["started"] <= lock["timestamp"] < records["test_sources/"+f]["started"]
            and 0 <= cell["gap"] <= lock["tolerance"] == 1e-9 and 0 < cell["alpha"] <= 1
            and abs(cell["beta"]-cell["alpha"]*cell["K"]) <= 1e-14
            and cell == {k: v for k, v in read(fit_dir/"E0.json").items() if k != "trace"}, f)
    for obj in (score_obj, frozen["archive"], fit["archive"]):
        require(obj == objects[obj["path"]], obj["path"])
    require(score_obj["path"] in report and score_obj["receipt"] in report and frozen["archive"]["path"] in report, f)
    info.update(models={}, split={}, train_sha=frozen["train_sha"], score=score_obj, freeze=frozen["archive"],
                fit=fit, cell=cell, c=lock["c"], locked=lock["timestamp"], windows={})
    experiments = {"E0": "state_aux_gate_tod8_jointhour8_projected_all", "H": "timee_history_prior_v1"}
    for a, experiment in experiments.items():
        pin = frozen["models"][a]
        parent = products[f"reuse/{a}_{f}"]
        run = f"20261208T170949_{old.E_IDS[FREQ.index(f)]}_e" if a == "E0" else f"{HISTORY}_A_{f}"
        root = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), "all_sp_c", "all",
                    "p5_p15", 42, dataset_id=info["dataset"], physical_version=PHYSICAL, model_name="MSTT",
                    experiment_id=experiment, run_id=run)
        require([p for p in dr.training_candidates(root) if p.is_dir()] == [root] and
                dr.parse_canonical_run(root)["run_id"] == run and pin["path"] == str(root.relative_to(dr.output_root()))
                and pin["archive"] == objects[pin["path"]] and all(pin[k] == parent[k] for k in
                ("epoch", "sha", "isolation", "archive", "manifest")) and
                re.search(rf"^\| {a} \| {pin['epoch']+1} \| \d+ \| {pin['sha']} \|", report, re.M), root)
        cfg = read(root/"resolved_config.json")
        require(cfg["schedule_sha256"] == info["schedule"] and (a != "H" or cfg["observation_mode"] == "prior"), a)
        graph = read(root/"run_metadata.json")["graph"]["graph_sha256"]
        require(info.setdefault("graph_sha", graph) == graph, f)
        info["models"][a] = dict(run=run, experiment=experiment, **{k: pin[k] for k in
                                ("path", "sha", "epoch", "isolation", "archive", "manifest")})

    for s, days in DATES.items():
        src = products[s+"/"+f]
        require(src == score[s]["source"] and src["split"] == s and src["frequency"] == f and
                src["keys"] == products[s+"_sources/"+f]["archive"] == objects[src["keys"]["path"]], (s, f))
        inf = read(old.verify(src["archive"])/"inference.json")
        require(inf["keys"] == src["keys"] and inf["outputs"] == src["archives"]
                and inf["inference"] == products[s+"_infer/"+f] and
                inf["request"]["attempt"] == records[s+"/"+f]["attempt"], (s, f))
        path = ar.safe(dr.output_root(), src["keys"]["path"])
        keys = read(path/"keys.json")
        require(keys["days"] == days and keys["seeds"] == SEEDS and keys["edges"] == info["edges"]
                and keys["frequency"] == f and keys["split"] == s and keys["frozen"] == frozen["archive"]
                and keys["order"] == "seed, day, target_slot 11..287, edge_id"
                and keys["request"]["attempt"] == records[s+"_sources/"+f]["attempt"], path)
        if s == "validation":
            train = read(path/"train42.json")
            y, x = train["Y"], train["X"]
            require(train["seed"] == 42 and train["n"] == 20*N and train["train_sha"] == frozen["train_sha"]
                    and 0 <= x <= y and y > 0 and (y-x)/y == lock["c"] and lock["train_totals_Y_X"] == [y, x]
                    and sha(path/"train42.json") == lock["training"], f)
            info.update(train=train, training=lock["training"])
        info["windows"][s] = {str(seed): read(path/"qc.json")[str(seed)]["sources"] for seed in SEEDS}
        outputs = {}
        for a in MODELS:
            obj, = [o for o in src["archives"] if src["dirs"][a].endswith("/"+o["path"])]
            pin = info["models"][a]
            exp = dr.training_candidates(dr.output_root()/pin["path"])[1].parents[1]
            expected = dr.audit_generation_dir(exp, NAME, SIGNED, f"{s}_{a}_{f}_{records[s+'/'+f]['attempt']}")
            qc = read(expected/"qc.json")
            require(obj == objects[obj["path"]] and dr.output_root()/obj["path"] == expected and
                    qc["keys"] == src["keys"] and qc["lock"] == frozen["models"][a] and qc["request"] == inf["request"]
                    and all(qc["metrics"][f"{a}_{seed}"]["n"] == len(days)*N and
                            qc["metrics"][f"{a}_{seed}"]["source"] == "primary archive" for seed in SEEDS), expected)
            outputs[a] = obj
        info["split"][s] = dict(keys=src["keys"], inference=src["archive"], outputs=outputs)
    return info


def verify_source(f, key, info):
    if key == "keys":
        return old.shared(f, info)
    if key == "score":
        return str(old.verify(info["score"]).relative_to(dr.output_root()))
    if key == "H":
        for s in DATES:
            old.verify(info["split"][s]["outputs"][key])
    return old.original(f, key, info)


def window(info, split, seed, date, shared, sl):
    root = dr.sampling_window_root(dr.data_root()/info["sampling"], seed)/"p5_p15"/split/date
    result = {}
    hashes = {}
    for name, width in (("all", 4), ("all_sp_c", 6)):
        file = root/(name+".npz")
        rel = str(file.relative_to(dr.data_root()))
        source, = [r for r in info["windows"][split][str(seed)] if r["path"].endswith("/"+rel)]
        require(file.stat().st_size == source["size"] and sha(file) == source["sha256"], file)
        hashes[name] = source["sha256"]
        with np.load(file, allow_pickle=False) as data:
            for key, ref in (("day_index", "weekday"), ("target_slot", "slots"), ("window_start_slot", "slots")):
                values = data[key].reshape(-1)
                require(np.array_equal(values + (11 if key == "window_start_slot" else 0), shared[ref][sl]), (file, key))
            require(np.array_equal(data["y_raw"][:, 0], shared["y"][sl]), file)
            if width == 6:
                fields = dict(date=date, dataset_id=info["dataset"], definition_version=FEATURE,
                              sampling_seed=seed, observation_key="p5_p15", node_order_sha256=info["node"],
                              source_all_sha256=hashes["all"], target_source="all.npz")
                for k, v in fields.items():
                    require(data[k].item() == v, (file, k, data[k].item(), v))
                require(data["channels"].tolist()[:4] ==
                        ["inflow", "outflow", "accumulation_start", "accumulation_end"], file)
            with zipfile.ZipFile(file) as archive:
                stored = archive.getinfo("x_raw.npy").compress_type == zipfile.ZIP_STORED
            raw = old.members(file, ["x_raw"])["x_raw"] if stored else data["x_raw"]
            require(raw.shape == (277, 12, 1406, width) and raw.dtype == np.float32, file)
            result[name] = raw[:, -1, :, :4].reshape(N, 4).astype("f8")
    require(np.array_equal(result["all"], result["all_sp_c"]), root)
    return result["all_sp_c"]


def inputs(info, split, seed, day):
    shared, sl, y, x = old.inputs(info, split, seed, day)
    X = window(info, split, seed, DATES[split][day], shared, sl)
    require(np.array_equal(x, X[:, 0]), "X_I alignment")
    result = {"X": X.T.copy(), "y": y.T.copy()}
    for a in MODELS:
        saved = dr.output_root()/info["split"][split]["outputs"][a]["path"]/f"{a}_{seed}.npz"
        native = old.members(saved, ["native"])["native"]
        file = dr.output_root()/info["models"][a]["path"]/"predictions"/f"seed_{seed}"/(split+".npz")
        published = old.members(file, ["pred_raw", "y_raw", "sample_index", "target_slot", "day_index", "window_start_slot"])
        for field, k in (("sample_index", "index"), ("target_slot", "slots"), ("day_index", "weekday")):
            require(np.array_equal(published[field].reshape(-1)[sl], shared[k][sl]), file)
        require(native.shape == shared["y"].shape and native.dtype == np.float32
                and np.array_equal(published["window_start_slot"].reshape(-1)[sl]+11, shared["slots"][sl])
                and np.array_equal(published["y_raw"][sl, 0], shared["y"][sl])
                and np.array_equal(native[sl], published["pred_raw"][sl, 0]), file)
        result["U" if a == "E0" else "H"] = native[sl].reshape(N, 4).T.astype("f8", order="C")
    file = dr.output_root()/info["score"]["path"]/f"{split}_E0_{seed}.npz"
    values = old.members(file, ["F", "V"])
    for a, v in values.items():
        require(v.size == len(DATES[split])*N and v.dtype == np.float64, (file, a))
        result[a] = v.reshape(len(DATES[split]), N)[day].copy()
    return result
