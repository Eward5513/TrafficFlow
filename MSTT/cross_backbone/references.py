"""Match archived identities first. Read scalar values only behind the batch opening."""
import csv
import math

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from .protocol import (SPEC, SEEDS, ROLES, FREQ, KEY, TASK, unit, check_fields, dataset,
                       require_access, product, information)

MEASURES = ("mae", "rmse", "wape", "mape_nonzero")


def checked(root, name, files):
    path = ar.safe(root, name)
    require(files[name] == dict(bytes=path.stat().st_size, sha256=sha(path)), path)
    return path


def receipt(suffix, revision):
    rel = ar.RESULTS / suffix
    root = ar.cpu_root()
    marker = ar.receipt_path(rel)
    index = idx.blob_at(revision, idx.INDEX).decode()
    require(any(str(rel) in line and str(marker) in line for line in index.splitlines()), rel)
    manifest = read(ar.safe(root, marker))
    require(manifest["path"] == str(rel), rel)
    return (ar.safe(root, rel), manifest["files"],
            dict(path=str(rel), receipt=str(marker), sha256=sha(root / marker), revision=revision))


def rows(folder, name, count):
    with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
        values = list(csv.DictReader(stream))
    require(len(values) == count, name)
    return values


def inspect_native(cases):
    folder, files, proof = receipt(SPEC["inventory"], SPEC["inventory_revision"])
    require(ar.snapshot(folder) == files, proof)
    inventories = rows(folder, "inventory_168.csv", 168)
    per_seed = rows(folder, "sampling_840.csv", 840)
    anchors = rows(folder, "anchors_96.csv", 96)
    hashes = read(folder / "source_json_digests.json")
    matches = {}
    for key, case in cases.items():
        model, f = case["model_name"], case["frequency"]
        def match(r):
            return (r["model"], r["frequency"], r.get("observation_key", r.get("observation"))) == (model, f, KEY)
        row, = filter(match, inventories)
        anchor, = filter(match, anchors)
        rel = row["actual_run_or_evidence_path"]
        check_fields(row, dict(experiment_id="variable_p5_p15_train42_eval5", target_dataset=dataset(f),
                    task="in_inflow__out_inflow", physical_recorded=SPEC["physical"], schedule_seed="42",
                    model_seed_recorded="42", train_sampling_seed_recorded="42", eligible="True",
                    selection="mean_validation_mae", accepted_count="5", mae_class="A", rmse_class="A"), key)
        check_fields(anchor, dict(expected=rel, run_id=row["run_id"], best_epoch=row["best_epoch"],
                    config_metadata_archive_match="True", task_completed="True"), key)
        check_fields(dr.parse_canonical_run(rel), dict(physical_definition_version=SPEC["physical"],
                    dataset_id=dataset(f), model_name=model, input_type="inflow", target_type="inflow",
                    run_id=row["run_id"], model_seed="42", observation_key=KEY, experiment_id=row["experiment_id"]), key)
        sample = list(filter(match, per_seed))
        require(sorted(int(r["test_sampling_seed"]) for r in sample) == SEEDS and
                all(r["accepted"] == "True" and r["actual_run_or_evidence_path"] == rel
                    and r["run_id"] == row["run_id"] for r in sample), key)
        items = {name:checked(dr.output_root(), rel + "/" + name, hashes)
                 for name in ("resolved_config.json", "run_metadata.json", "test_sampling_metrics.json",
                              "validation_sampling_metrics.json", "archive_complete.json")}
        cfg, meta = read(items["resolved_config.json"]), read(items["run_metadata.json"])
        common = dict(model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=SEEDS,
                      target_mode="last-observed-step", checkpoint_selection="mean_validation_mae")
        check_fields(cfg, dict(**common, **SPEC["native"][model], physical_definition_version=SPEC["physical"],
                     experiment_id=row["experiment_id"], model_name=model, dataset_id=dataset(f), seed=42,
                     run_id=row["run_id"], rates=[KEY], n_his=12, num_nodes=1406, input_type="inflow",
                     target_type="inflow", clip_negative_predictions=False), key)
        check_fields(meta, dict(**common, status="completed", did_not_use_test_for_selection=True,
                     best_epoch=int(row["best_epoch"])), key)
        require(sha(items["test_sampling_metrics.json"]) == anchor["metric_sha256"], rel)
        matches[key] = dict(path=rel, run=row["run_id"], epoch=meta["best_epoch"],
                     config=SPEC["native"][model], schedule=cfg["schedule_sha256"], scaler=cfg["normalization_sha256"],
                     physical=cfg["definition_sha256"], files={k:sha(v) for k,v in items.items()},
                     evidence="A", campaign=anchor["campaign_revision"])
    return dict(receipt=proof, cases=matches)


def inspect_timee():
    panels = {stage:receipt(SPEC["timee"] + "_" + stage, SPEC["main_index"])
              for stage in ("test", "seal", "validation")}
    def file(stage, name):
        folder, files, _ = panels[stage]
        return checked(folder, name, files)
    opening = read(file("test", "opening.json"))
    require(opening["batch"] == "g1f5d27a" and
            opening["digest"] == identifier({k:v for k,v in opening.items() if k != "digest"}), "TimeE opening")
    for stage in ("seal", "validation"):
        check_fields(opening["receipts"][stage], {k:v for k,v in panels[stage][2].items()
                                                 if k != "revision"}, stage)
    matches = {}
    for f in FREQ:
        key = unit(f)["key"]
        seal = file("seal", key + "/manifest.json")
        inputs = file("seal", key + "/inputs.json")
        info = read(inputs)
        meta = read(seal)
        check_fields(meta, dict(batch="g1f5d27a", main="four", code=SPEC["main_source"], plan=opening["plan"]), f)
        check_fields(meta["case"], {k:v for k,v in unit(f).items() if k != "fit_sampling_seed"}, f)
        check_fields(info, dict(version=SPEC["physical"], target_mode="last-observed-step",
                     history=12, windows=277, fit_seed=42, counts=dict(train=5540, validation=1108, test=1385)), f)
        check_fields(opening["cases"][key], dict(manifest=sha(seal), inference_sha256=meta["inference_sha256"],
                     replay=sha(file("validation", key + "/verified.json")),
                     inputs=sha(file("validation", key + "/data.json"))), f)
        sources = {}
        for role in ROLES:
            source = read(file("seal", key + "/" + role + ".json"))
            file("seal", key + "/" + role + ".pt")
            job = source["job"]
            rel = job["result_rel"]
            check_fields(dr.parse_canonical_run(rel), dict(dataset_id=dataset(f), model_name="MSTT",
                input_type="all_sp_c", target_type="all", model_seed="42", observation_key=KEY,
                physical_definition_version=SPEC["physical"], experiment_id="timee_reconstruction_v1_" + role,
                run_id=f"g1f5d27a_{key}_{role}"), rel)
            check_fields(source["resolved"], dict(dataset_id=dataset(f), num_nodes=1406, task=TASK,
                run_id=job["run_id"], model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=SEEDS,
                target_mode="last-observed-step", selection_metric="mean_validation_mae", time_layout="tod_jointhour"), rel)
            require(source["role"] == job["role"] == role and source["selection"]["roads"] ==
                    (703 if role in "HL" else 1406), rel)
            sources[role] = dict(path=rel, epoch=source["selection"]["winners"]["I"]["index"],
                                 checkpoint=source["checkpoint"])
        matches[f] = dict(key=key, jobs=sources, seal=sha(seal), inference=meta["inference_sha256"],
                          scores=sha(file("test", key + "/scores.json")), inputs=sha(inputs),
                          targets=sha(file("test", key + "/targets.json")))
    return dict(receipts={s:t[2] for s,t in panels.items()}, cases=matches, opening=opening["digest"])


def align(refs, records):
    for f, info in records.items():
        old = refs["timee"]["cases"][f]
        root = dr.output_root() / refs["timee"]["receipts"]["seal"]["path"]
        historic = read(root / old["key"] / "inputs.json")
        for name in ("node_sha", "calendar_sha", "days", "edges", "extra_sha", "target_sha", "graph_sha",
                     "definition_sha", "normalization_sha", "schedule_sha", "inputs", "outputs", "target_scaler"):
            require(historic[name] == info[name], (name, f))
        require(historic["groups"]["class_array_sha256"] == info["groups"]["class_array_sha256"], f)
        for model in SPEC["native"]:
            check_fields(refs["native"]["cases"][model + "_" + f], dict(schedule=info["schedule_sha"],
                         physical=info["definition_sha"], scaler=info["normalization_sha"]), f)


def scalars(plan, access):
    refs = plan["references"]
    for f in FREQ:
        require_access(access, unit(f), information(f))
    require(inspect_native(plan["cases"]) == refs["native"] and inspect_timee() == refs["timee"],
            "changed historical control")
    root = dr.output_root()
    source = rows(root / refs["native"]["receipt"]["path"], "sampling_840.csv", 840)
    result = {}
    for key, item in refs["native"]["cases"].items():
        payload = read(root / item["path"] / "test_sampling_metrics.json")
        require(payload["std_ddof"] == 1 and payload["sampling_seeds"] == SEEDS, key)
        result[key] = {}
        for s in map(str, SEEDS):
            row, = (r for r in source if r["actual_run_or_evidence_path"] == item["path"]
                    and r["test_sampling_seed"] == s)
            values = payload["per_seed"][s]
            require(values["clipped_negative_predictions"] == 0 and
                    values["nonzero_target_count"] + values["zero_target_count"] == 1385*1406 and
                    all(math.isclose(float(row[m]), values[m], abs_tol=1e-10) for m in MEASURES), key)
            result[key][s] = {"I2I":{m:values[m] for m in MEASURES}}
    for f, item in refs["timee"]["cases"].items():
        folder = root / refs["timee"]["receipts"]["test"]["path"] / item["key"]
        scores = read(folder / "scores.json")
        check_fields(scores, dict(split="test", case=item["key"], inference_sha256=item["inference"]), f)
        truth = read(product("test") / "targets" / (f + ".json"))
        labels = read(folder / "targets.json")["blocks"]
        info = information(f)
        require([b["binding"]["key"] for b in labels] == truth["keys"] and
                all(b["Y"] == truth["truth"][b["binding"]["key"]["date"]]
                    and b["binding"]["edges"] == info["groups"]["road_id_order_sha256"]
                    and b["binding"]["source"] == info["files"][b["binding"]["key"]["name"]]["all"]
                    for b in labels), f)
        for s in map(str, SEEDS):
            for stage, name in (("T", "T"), ("P", "four_P"), ("Q", "four")):
                v = scores["per_seed"][s][name]
                require(v["points"] == 1385*1406 and v["I_clipped_negative_predictions"] == 0, f)
                for model in SPEC["native"]:
                    result[model+"_"+f][s]["TimeE_"+stage] = {m:v["I_"+m] for m in MEASURES}
    return result
