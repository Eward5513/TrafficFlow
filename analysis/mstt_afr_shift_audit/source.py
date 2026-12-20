"""Signed inputs. Only the decode stage may open window and prediction arrays."""
import json
from pathlib import Path

import numpy as np

from data_root import code_root, resolve_role_path, xuancheng26_training_3s_root
from task_runtime import metadata_complete
from MSTT.data.road_flow_classes import build_class_table, flow_deciles
from analysis.mstt_auto_functional_routing.oracle_learnability.evidence import locate
from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function import source as legacy
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.inventory import day_dir, file_stamp
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import layout, tag, unseal
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import digest, read, records, sha, write
from .design import (BASE, DATES, EXPERIMENT, FREQ, GEOMETRY, LOO, RUNS, SEEDS, SIZE, W, check, old)


def anchored(path):
    rel = path.relative_to(code_root())
    check(old.git("rev-parse", f"{BASE}:{rel}") == old.git("hash-object", str(path)), path)
    return sha(path)


def index():
    # The mixed-side CSV files are opaque bytes here. No pre-gate metric selection.
    manifest = old.review()/"artifact_manifest.json"
    anchored(manifest)
    doc = read(manifest)
    check(doc["status"] == "complete" and doc["generation"] == old.GEN, manifest)
    for row in doc["files"]:
        path = manifest.parent/row["path"]
        check(path.stat().st_size == row["bytes"] and sha(path) == row["sha256"], path)
    qc = read(manifest.parent/"QC.json")
    plan = read(manifest.parent/"plan.json")
    check(qc["passed"] and qc["generation"] == old.GEN and qc["status"] == "complete"
          and [qc[k] for k in ("trained", "audits", "thresholds")] == [50, 24, 8]
          and plan["model_seed"] == plan["schedule_seed"] == plan["train_seed"] == 42
          and plan["scoring_seeds"] == list(SEEDS) and len(plan["slots"]) == 50, manifest)
    split = read(xuancheng26_training_3s_root()/"shared/split_manifest.json")
    check(all(split[k] == days for k, days in DATES.items()), "split", split)
    classes = build_class_table()
    check(classes["train_dates"] == split["train"], classes["train_dates"])
    anchors = {str(p): anchored(p) for p in (GEOMETRY, LOO/"shards.json", manifest)}
    shards = read(LOO/"shards.json")
    for name in ("manifest.json", "qc.json", "main.csv"):
        anchors[name] = anchored(LOO/name)
        if name in shards:
            check(anchors[name] == shards[name]["sha256"], name)
    views, caches, decisions, selections, upstream = (
        read(old.review()/(k+".json")) for k in
        ("dataset_manifest", "cache_manifest", "decision_manifest", "selection_lock", "source_manifest"))
    return dict(anchors=anchors, views=views, caches=caches, decisions=decisions, selections=selections,
                up=upstream["upstream"], shards=shards, classes=classes)


def identity(path, expected=None, original=None, size=None, optional=False):
    item = dict(path=str(path), original=str(original or path), expected=expected, bytes=size)
    if optional and not path.exists():
        return dict(item, missing=True)
    before = file_stamp(path)
    actual = sha(path)
    after = file_stamp(path)
    check(before == after and (expected is None or actual == expected)
          and (size is None or before[2] == size), item, before, after, actual)
    return dict(item, sha256=actual, bytes=before[2], before=before, after=after)


def stable(items):
    for item in items:
        path = Path(item["path"])
        check(not path.exists() if item.get("missing") else file_stamp(path) == item["after"], item)


def metric(value, where, field, expected=None):
    check(type(value) in (int, float) and np.isfinite(value), where, field, value)
    if expected is not None:
        check(np.isclose(value, expected, rtol=1e-5, atol=1e-8), where, field, value, expected, value-expected)
    return value


def inflows(rows, count, where):
    check(isinstance(rows, dict) and set(rows) == set(map(str, SEEDS)), where, "seeds",
          list(rows) if isinstance(rows, dict) else rows, SEEDS)
    values = {}
    for seed, row in rows.items():
        check(isinstance(row, dict) and row.get("sample_count") == count, where, seed, "expected count", count, row)
        values[seed] = metric(row.get("inflow_mae"), where, seed+".inflow_mae")
    return values


def selection(freq, run, history, meta, health):
    path = run/"training_history.json"
    check(len(history) == 100, freq, path, "epochs", len(history))
    monitor, draws, sources = {}, {}, {}
    if health.exists():
        with health.open(encoding="utf-8") as stream:
            for line, text in enumerate(stream, 1):
                try:
                    row = json.loads(text)
                except ValueError as exc:
                    raise ValueError((freq, health, line, str(exc))) from exc
                check(isinstance(row, dict), freq, health, line, row)
                i = row.get("epoch_index")
                check(type(i) is int and 0 <= i < 100 and row.get("run_id") == run.name,
                      freq, health, line, i, row.get("run_id"), run.name)
                check(i not in monitor, freq, health, i, "duplicate epoch", line, monitor.get(i), row)
                monitor[i] = row
    fields = {str(s): f"validation_seed_{s}_inflow_mae" for s in SEEDS}
    best, epoch = float("inf"), None
    for i, row in enumerate(history):
        where = freq, path, i
        check(isinstance(row, dict) and type(row.get("epoch")) is int and row["epoch"] == i, where, "epoch", row)
        value = metric(row.get("selection_value"), where, "selection_value")
        metric(row.get("val_inflow_mae"), where, "val_inflow_mae", value)
        if value < best:
            best, epoch = value, i
        if row.get("best_by_inflow_epoch") is not None:
            check(row["best_by_inflow_epoch"] == epoch, where, row["best_by_inflow_epoch"], epoch)
        if row.get("best_by_inflow_value") is not None:
            metric(row["best_by_inflow_value"], where, "best_by_inflow_value", best)
        present = {k for k in row if k.startswith("validation_seed_") and k.endswith("_inflow_mae")}
        if present:
            check(present == set(fields.values()), where, "inflow fields", present, fields)
            draws[i] = {s: metric(row[k], where, k) for s, k in fields.items()}
            metric(float(np.mean(list(draws[i].values()))), where, "five-seed mean", value)
            sources[i] = "history"
        if i in monitor:
            record = monitor[i]
            where = freq, health, i
            metric(record.get("selection_value"), where, "selection_value", value)
            samples = record.get("val_inflow_mae_per_seed")
            if samples is None or samples == {}:
                check(not record.get("val_seed_count") and not record.get("val_windows"), where, record)
                continue
            count = W*len(DATES["validation"])
            values = inflows(samples, count, where)
            for k, expected in (("val_seed_count", len(SEEDS)), ("val_windows", len(SEEDS)*count)):
                check(record.get(k, expected) == expected, where, k, record.get(k), expected)
            metric(float(np.mean(list(values.values()))), where, "five-seed mean", value)
            if i in draws:
                for s, number in values.items():
                    metric(number, where, s+" vs "+str(path), draws[i][s])
            sources[i] = "history+health" if i in draws else "health"
            draws[i] = values
    where = freq, run/"run_metadata.json", epoch
    check(meta.get("best_epoch") == epoch, where, "best_epoch", meta.get("best_epoch"))
    for k in ("best_metric", "best_by_inflow_value", "best_val_inflow_mae"):
        if meta.get(k) is not None:
            metric(meta[k], where, k, best)
    return dict(epoch=epoch, value=best, best_draws=draws.get(epoch),
                five_seed_source=[sources.get(i, "unavailable") for i in range(100)],
                unavailable_epochs=[i for i in range(100) if i not in draws])


def inspect(freq, idx, folder):
    files, blocks, proofs = {}, {}, {}

    def add(path, **kw):
        if str(path) not in files:
            files[str(path)] = identity(path, **kw)
        item = files[str(path)]
        check(item["expected"] == kw.get("expected"), item, kw)
        return path

    def loo(name, optional=False):
        entry = idx["shards"][freq+"/"+name]
        return add(LOO/freq/name, expected=entry["sha256"], size=entry["bytes"], optional=optional)

    def signed(item, role="output", optional=False):
        p = resolve_role_path(item["path"], role=role, parameter="AFR")
        return add(p, original=item["path"], size=item["bytes"], expected=item["sha256"], optional=optional)

    classes = idx["classes"]
    with np.load(loo("network.npz"), allow_pickle=False) as net:
        check(net["road_id"].tolist() == classes["road_ids"] and
              np.array_equal(net["decile"], flow_deciles(classes["train_mean_inflow"])), freq)
    dec = classes["flow_decile"]
    check([(dec <= 3).sum(), ((dec > 3) & (dec <= 7)).sum(), (dec >= 8).sum()] == [421, 563, 422], freq)
    ds = "variable_"+freq+"_p5_p15"
    for arm in "CE":
        key = arm+"_"+freq
        view = idx["views"][key]
        check(view["key"] == key and view["nodes"] == classes["road_ids"]
              and view["daytypes"]["2023_04_28"] == 0 and view["schedule_seed"] == 42, key)
        legacy.static(view)
        cfg = read(locate(view["expert"]["job"])/"resolved_config.json")
        check(cfg["model_seed"] == cfg["train_sampling_seed"] == 42 and cfg["evaluation_sampling_seeds"] == list(SEEDS)
              and cfg["input_window"] == 12 and cfg["forecast_horizon"] == 0 and cfg["task"] == "AllSpC2All"
              and cfg["physical_definition_version"] == "independent_fcd_v1" and cfg["conservation_mode"] == "projected", key)
        # Only the source and candidate production requests are required here.
        up = idx["up"]
        selected = up["selections"][key]
        lock = legacy.document(selected)
        expanded = idx["selections"][key]
        check(selected["path"].endswith("/"+digest(lock)+".json") and not lock["missing"]
              and all(lock[k] == expanded[k] for k in ("key", "cache", "dataset", "constants"))
              and legacy.document(lock["dataset"]) == view, key)
        results = up["results"]
        receipts = {}
        for stage in ("source", "cache", "test"):
            rec = results[stage+"/"+key]
            root = resolve_role_path(rec["attempt"], role="output", parameter=stage)
            req = legacy.document(rec["request"])
            fields = ("key", "stage", "protocol", "code", "versions", "inputs", "plan")
            check(unseal(root/"receipt.json", {}) == rec and rec["status"] == "complete"
                  and root.parts[-2:] == (rec["signature"], rec["generation"])
                  and req["signature"] == rec["signature"] == digest({k: req[k] for k in fields})
                  and all(req[k] == rec[k] for k in ("key", "stage", "attempt", "folder", "generation")), root)
            receipts[stage] = digest(rec)
        check(results["source/"+key]["files"]["dataset.json"] == lock["dataset"]
              and results["cache/"+key]["files"]["cache.json"] == lock["cache"], key)
        rows, entries = {}, {}
        for stage in ("cache", "test"):
            cached = idx["caches"][stage+"/"+key]
            check(cached == legacy.document(results[stage+"/"+key]["files"]["cache.json"])
                  and cached["dataset"] == lock["dataset"] and cached["checkpoint_sha"] == view["checkpoint_sha"]
                  and cached["frozen_sha"] == idx["caches"]["cache/"+key]["frozen_sha"], key)
            if stage == "cache":
                check(cached["constants"] == lock["constants"], key)
            for row in cached["blocks"]:
                check(row["block"] not in rows, row["block"])
                rows[row["block"]] = row
        for split in DATES:
            stage = "test" if split == "test" else "cache"
            doc = idx["decisions"][key+"."+split]
            check(doc["selection"] == selected and doc["split"] == split
                  and doc["cache"] == results[stage+"/"+key]["files"]["cache.json"], key, split)
            for item in doc["files"]:
                check(item["block"] not in entries, item["block"])
                entries[item["block"]] = item
        check(len(rows) == len(entries) == 65 and
              sum(b["origin"] == "v3" for b in view["blocks"]) == (9 if key == "C_1h" else 0), key)
        for b, spec in zip(view["blocks"], layout(view["expert"]["job"]), strict=True):
            label = tag(b)
            row, entry = rows[label], entries[label]
            stage = "test" if b["split"] == "test" else "cache"
            owner = results[stage+"/"+key]
            path = signed(row["file"])
            check(all(b[k] == spec[k] for k in ("date", "seed", "split", "rows"))
                  and b["origin"] in ("v2", "v3") and b["daytype"] == view["daytypes"][b["date"]]
                  and row["source"] == digest(b) and not row["qc"]["issues"]
                  and row["sequence_sha"] == entry["sequence_sha"] == b.get("sequence_sha", row["sequence_sha"])
                  and row["signature"] == owner["signature"] and path.parent.parts[-2:] == (label, owner["generation"])
                  and unseal(path.parent/"done.json", {}) == row and entry["target_sha"] == b["target_sha"]
                  and entry["candidate_sha"] == row["file"]["sha256"], key, label)
            decision = signed(entry["file"], optional=True)
            if decision.exists():
                check(unseal(decision.parent/"done.json", {}) == entry, decision)
            for name, item in b["inputs"].items():
                check(signed(item, "input") == (day_dir(view["job"], b)/name).resolve(), item)
            common = dict(inputs={k: v["sha256"] for k, v in b["inputs"].items()},
                          y=b["target_sha"], x=b["observed_sha"], sequence=row["sequence_sha"])
            pair = blocks.setdefault(label, dict(common=common))
            check(pair["common"] == common, freq, label)
            pair[arm] = dict(block=b, row=row, decision=entry["file"], decision_digest=digest(entry))
        proofs[arm] = dict(requests=receipts, selection=selected, checkpoint=view["checkpoint_sha"],
                           legacy_methods=sorted(lock["methods"]), selected_epoch=view["expert"]["selected_epoch"],
                           constants=lock["constants"], scaler=idx["caches"]["cache/"+key]["target_scaler"])
    base = read(loo("baseline.json"))
    manifest = read(LOO/"manifest.json")
    orig = base["path"]
    run = resolve_role_path(orig, role="output", parameter="TimeE")
    check(manifest["protocol"]["metric_atol"] == 2e-5 and manifest["identities"][freq]["baseline"] == base
          and not base["reason"] and not base["conflicts"] and list(base["candidates"]) == [RUNS[freq]]
          and orig in base["candidates"][RUNS[freq]] and run.name == RUNS[freq]
          and run.parts[-8:] == (ds, "physical_independent_fcd_v1", "MSTT", "in_all_sp_c__out_all",
                                "p5_p15", EXPERIMENT, "seed_42", RUNS[freq]), base)
    hashes = base["sha256"][orig]
    check(all(hashes == base["sha256"][p] for p in base["candidates"][run.name]), run)
    for name, checksum in hashes.items():
        add(run/name, expected=checksum, original=orig+"/"+name, optional=True)
    best = hashes["best_checkpoint.pt"]
    static = ["resolved_config.json", "run_metadata.json", "training_history.json", "best_checkpoint.pt"]
    complete = all((run/name).exists() for name in static)
    epoch = selected = None
    if complete:
        metadata_complete(run)
        config, meta, history = (read(run/n) for n in static[:3])
        afr_meta = read(locate(view["expert"]["job"])/"run_metadata.json")
        for field in ("data_file_sha256", "state_normalization_sha256", "split_manifest_sha256", "sample_counts"):
            check(meta[field] == afr_meta[field], run, field, afr_meta[field], meta[field])
        health = add(run/"monitoring/health.jsonl", optional=True)
        selected = selection(freq, run, history, meta, health)
        epoch = selected["epoch"]
        h = view["job"]["hashes"]
        expected = dict(experiment_id=EXPERIMENT, run_id=run.name, dataset_id=ds, task="AllSpC2All",
                        train_sampling_seed=42, model_seed=42, evaluation_sampling_seeds=list(SEEDS))
        check(meta["selection_prediction"] == "final"
              and meta["effective_selection_metric"] == "val_inflow_mae"
              and meta["graph"]["graph_sha256"] == h["r_graph.npz"]
              and meta["split_manifest_sha256"] == h["split_manifest.json"]
              and all(meta[k] == config[k] == v for k, v in expected.items()), run)
        expected.update(physical_definition_version="independent_fcd_v1", penetration="p5_p15",
                        time_layout="tod_jointhour", input_window=12, forecast_horizon=0, num_nodes=1406,
                        projection_supervision="all", conservation_mode="projected", projection_raw_loss_weight=.5,
                        target_mode="last-observed-step", input_normalization_mode="zscore",
                        schedule_sha256=view["job"]["config"]["schedule_sha256"], calendar_sha256=h["calendar.csv"],
                        normalization_sha256=h["state_normalization.json"], checkpoint_selection="mean_validation_mae",
                        definition_sha256=view["job"]["config"]["definition_sha256"])
        for k in ("input_normalization_sha256", "day_type_sha256"):
            expected[k] = cfg[k]
        for k, v in expected.items():
            check(config[k] == v, run, k, v, config[k])
    train = False
    for side, days in DATES.items():
        if side != "train":
            loo(side+"_windows.csv")
        for seed in ([42] if side == "train" else SEEDS):
            pred = run/f"predictions/seed_{seed}/{side}.npz"
            sidecar = add(pred.with_suffix(".identity.json"), optional=True)
            if side == "train":
                add(pred, optional=True)
            else:
                check(str(pred) in files, pred)
                part = f"main/{side}/{seed}/"
                loo(part+"replay.json")
                for day in days:
                    for name in ("day.json", "metrics.csv", "points_000.npz", "points_128.npz", "points_256.npz"):
                        loo(part+day+"/"+name, optional=name.startswith("points"))
            if sidecar.exists() and pred.exists():
                proof = read(sidecar)
                for k, want in dict(run_id=run.name, checkpoint_role="inflow", checkpoint_sha256=best,
                                    split=side, seed=seed, sample_count=W*len(days)).items():
                    check(proof.get(k) == want, freq, sidecar, k, proof.get(k), want)
                if side == "train":
                    train = complete
    stable(files.values())
    small = {k: view[k] for k in ("job", "nodes", "daytypes", "scaler_sha")}
    result = dict(freq=freq, files=files, proofs=proofs, blocks=blocks, view=small, anchors=idx["anchors"],
                  run=str(run), baseline=base, train=train, best=best, epoch=epoch, selection=selected, complete=complete,
                  means=classes["train_mean_inflow"].tolist(), decile=dec.tolist(), stats=classes["source_sha256"])
    write(folder/(freq+".json"), result)
    return result
