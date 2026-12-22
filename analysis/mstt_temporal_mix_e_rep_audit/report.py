"""Join verified sources on frequency, selector, split, physical output and probe identity."""
from collections import Counter, defaultdict
import csv
import shutil
import sys
import time

import numpy as np

from MSTT.class_time_data import FILES, require
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    MAIN, LOSS, SEEDS, SPLITS, STATES, check, csv_table, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import METRICS, output_rows, aggregate, numbers
from analysis.mstt_temporal_mix_e_stage2_audit.report import collect_shards, group_tables
from analysis.mstt_temporal_mix_e_stage2_w112_audit.compare import compare
from . import BATCH, INPUT_FAILURE, Study
from .delivery import deliver
from .functional import conditions
from .summary import describe


def variants(study, key, role, split, base, refs, out, tables):
    job = study.sources[key]
    class_flow = {}
    if study.d80 and job["gpu_audit"]:
        ids = np.load(study.packages/job["package_key"]/"road_class_ids.npy")
        with np.load(study.cache/"traffic.npz") as traffic:
            flow = traffic["mean"]
        class_flow = {i: float(flow[ids == i].mean()) for i in range(job["k"])}
    for prefix in ("", "raw_"):
        column = prefix+"all"
        tag = dict(key=key, role=role, split=split, output="raw" if prefix else "final")
        if column not in base.files:
            tables["unavailable"].append(dict(**tag, reason="raw archive incomplete"))
            continue
        values = base[column]
        other = {k: v[column] for k, v in refs.items() if column in v.files}
        for ref, sums in other.items():
            check(np.array_equal(sums[..., 3:], values[..., 3:]), (key, ref, column))
        if study.d80 and job["gpu_audit"]:
            for group in ("inflow", "class", "target", "count"):
                name = prefix + (job["package_key"] + ":" if group == "class" else "") + group
                paired = {k: v[name] for k, v in refs.items() if name in v.files}
                for row in output_rows(base[name], range(base[name].shape[1]), paired):
                    if row["state"] == "inflow" and row["sampling_seed"] in ("pooled", "mean"):
                        if group == "class":
                            row.update(train_inflow=class_flow[row["group"]],
                                       lowest_class=class_flow[row["group"]] == min(class_flow.values()))
                        tables["flow_bias"].append(dict(**tag, grouping=group, **row))
        if prefix:
            for row in output_rows(values, ["all"], other):
                for ref in other:
                    for m in METRICS:
                        denominator = row[ref+"_"+m]
                        delta = row["delta_"+ref+"_"+m]
                        row["relative_"+ref+"_"+m] = delta/abs(denominator) if denominator and delta is not None else None
                tables["raw_performance"].append(dict(**tag, **row))
            if job["package_key"]:
                extreme = group_tables(study, key, split, base, refs,
                                       out/"tables/raw_groups"/key/role/split, package=job["package_key"],
                                       role=role, prefix=prefix)
                tables["raw_extremes"].extend(dict(r, role=role) for r in extreme)
        for ref, sums in {"candidate": values, **other}.items():
            for seed, raw, stats in aggregate(sums.sum(axis=2, keepdims=True)):
                tables["four_state_totals"].append(dict(**tag, source=ref, sampling_seed=seed,
                    count=None if raw is None else raw[0, 0, 4], **numbers(stats[0, 0])))


def audit_coverage(study, done, out, tables):
    ops = study.control
    jobs = read(ops/"state.json")["jobs"]
    proofs = out if study.d80 else ops
    archive = read(proofs/"archive.json") if (proofs/"archive.json").exists() else {}
    coverage = dict(batch=study.name, archive=archive, classification={}, jobs={}, failures=[], checks=[])
    checks = coverage["checks"]

    def add(key, stage, ok, reason="", **tags):
        status = "completed" if ok else "blocked"
        if ok:
            reason = ""
        if not ok:
            path = study.status(stage.split("_")[0], key)
            if path.exists():
                record = read(path)
                reason = record.get("reason", reason)
                if record["status"] == "failed":
                    status = "failed"
        checks.append(dict(key=key, stage=stage, status=status, reason=reason, **tags))

    for freq in study.config["datasets"]:
        state = done.get("prepare/"+freq)
        add(freq, "prepare", bool(state))
        if not state:
            continue
        dest = out / "probes" / freq
        dest.mkdir(parents=True)
        for name in (*state["summary"]["files"], "data.json"):
            shutil.copyfile(study.prep(freq)/name, dest/name)
        for leaf, record in state["summary"]["packages"].items():
            add(leaf, "package", record["status"] == "verified_input", record.get("reason"))
            if record["status"] == "verified_input":
                folder = out/"classification"/leaf
                folder.mkdir(parents=True)
                for name in (*FILES, "manifest.json"):
                    shutil.copyfile(study.packages/leaf/name, folder/name)

    require(len(jobs), 4 if study.d80 else 8, "queue size")
    for job in jobs:
        key = job["key"]
        entry = study.sources[key]
        add(key, "training", entry["trained"], job.get("reason"))
        if study.d80:
            add(key, "evaluation", entry["bound"], entry.get("reason"))
        add(key, "publication", entry["bound"] and job["status"] == "completed", entry.get("reason"))
        receipt = proofs/"receipts"/(key+".json")
        rec = archive.get(key, {})
        ok = (rec.get("status") == "archived_on_cpu2" and rec.get("run_id") == job["run_id"]
              and receipt.exists() and sha(receipt) == rec["receipt_sha256"] == entry.get("inventory_sha256"))
        add(key, "archive", ok, rec.get("reason"))
        if job.get("policy"):
            for name in ("nid", "tod", "jointhour"):
                add(key, "freeze", entry["bound"] and "static/"+key in done, table=name)
        else:
            checks.append(dict(key=key, stage="freeze", status="skipped_not_applicable"))

    configs = {}
    for key, job in study.sources.items():
        new = job["gpu_audit"]
        add(key, "new_source" if new else "historical_source", job["bound"], job.get("reason"))
        info = coverage["jobs"][key] = {}
        for stage in ("static", "prediction", "gpu"):
            if stage == "gpu" and study.d80 and not new:
                info[stage] = {"skipped": "historical reference"}
                continue
            state = done.get(stage+"/"+key)
            info[stage] = state["summary"] if state else {"missing": True}
            add(key, stage, bool(state), job.get("reason"))
            if not state and study.status(stage, key).exists():
                write(out/"failures"/stage/key/"status.json", read(study.status(stage, key)))
                if stage == "gpu":
                    folder = study.shard(stage, key)
                    for failed in folder.glob("*/*/gpu_baseline_reconciliation.csv"):
                        dest = out/"failures"/stage/key/failed.relative_to(folder)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(failed, dest)
        static, pred, gpu = (info[s] for s in ("static", "prediction", "gpu"))
        if job["bound"]:
            detail = out/"tables/details"/key
            if not study.d80:
                path = study.run(key)
                detail.mkdir(parents=True, exist_ok=True)
                for name in ("resolved_config.json", "training_history.json", "run_metadata.json",
                             "checkpoint_comparison.json", "class_time_errors.json", "time_tables_init.npz"):
                    if (path/name).is_file():
                        shutil.copyfile(path/name, detail/name)
                if job["package_key"]:
                    for file in (path/"monitoring/class_time").glob("*"):
                        if file.suffix in (".npz", ".json"):
                            (detail/"class_time").mkdir(exist_ok=True)
                            shutil.copyfile(file, detail/"class_time"/file.name)
            configs[key] = read(detail/"resolved_config.json")
            meta = read(detail/"run_metadata.json")
            tables["cost"].append(dict(key=key, seconds=meta.get("total_experiment_wall_time_sec"),
                peak_mb=meta.get("peak_gpu_memory_allocated_mb"), gpu=meta.get("gpu_name"),
                train_threads=meta.get("operator_threads"), evaluation_seconds=meta.get("evaluation_seconds"),
                inference_seconds=meta.get("evaluation_seconds", {}).get("inflow/test", meta.get("test_inference_sec")),
                train_wall_seconds=meta.get("train_wall_time_sec"),
                peak_reserved_mb=meta.get("peak_gpu_memory_reserved_mb")))
        if study.d80 and "prediction/"+key in done:
            physical = list(rows(study.shard("prediction", key)/"physical_diagnostics.csv"))
            tables["physical_diagnostics"].extend(dict(key=key, **r) for r in physical)
            add(key, "physical", len(physical) == 2*2*(len(SEEDS)+2) and
                all(r.get("conservation_mae") and (not new or r.get("raw_conservation_mae")) for r in physical),
                "incomplete physical diagnostics")
        if job["package_key"] and not static.get("missing"):
            coverage["classification"][key] = {k: job[k] for k in (
                "source_id", "frequency", "run_id", "package_key", "package_sha256", "checkpoints")}
            add(key, "static_monitoring", not static["missing_snapshots"] and not static["missing_logs"]
                and static["recorded_epochs"] == 100)
            for role in job["roles"]:
                for mode in ("uniform", "train_product"):
                    file = study.shard("static", key)/f"{role}_{mode}.npz"
                    shutil.copyfile(file, out/"tables/details"/key/file.name)
        for role in (MAIN, LOSS):
            add(key, "static_role", role in [r["role"] for r in static.get("parameters", [])], role=role)
            for split in SPLITS:
                tags = dict(role=role, split=split)
                records = [r for r in pred.get("archives", []) if r["role"] == role and r["split"] == split]
                for seed in SEEDS:
                    add(key, "prediction_archive", sum(r["seed"] == seed for r in records) == 1, **tags, seed=seed)
                tables["archive_coverage"].extend(dict(key=key, **r) for r in records)
                if study.d80 and not new:
                    continue
                summary = gpu.get("roles", {}).get(role+"/"+split, {})
                for name in conditions(job):
                    add(key, "gpu_condition", name in summary.get("conditions", []), **tags, condition=name)
                if study.d80:
                    add(key, "gpu_probes", summary.get("windows") == 128 and
                        summary.get("probes_sha256") == done["prepare/"+job["frequency"]]["summary"]["files"][
                            "windows.csv" if split == "validation" else "test_windows.csv"], **tags)
                    if summary:
                        tables["replay_cost"].append(dict(key=key, **tags, seconds=summary["replay_seconds"],
                            reused_role=summary.get("same_predictions_as"), batch_size=1))
                else:
                    add(key, "gpu_gradient", summary.get("gradient_windows") == 20, **tags)
                add(key, "gpu_replay", set(summary.get("replay", {})) == set(map(str, SEEDS)), **tags)
                if not summary:
                    continue
                actual = summary.get("same_predictions_as", role)
                src = study.shard("gpu", key)/actual/split
                dest = out/"tables/functional"/key/role/split
                dest.mkdir(parents=True)
                for file in src.glob("*.csv"):
                    shutil.copyfile(file, dest/file.name)
                files = ["gpu_intervention_summary", "gpu_baseline_reconciliation"]
                if not study.d80:
                    files.append("embedding_gradient_summary")
                for file in files:
                    for r in rows(src/(file+".csv")):
                        if file == "gpu_intervention_summary" and r["sampling_seed"] != "mean":
                            continue
                        tables[file].append(dict(key=key, **tags, **r))
                observed = [r for r in rows(src/"gpu_baseline_reconciliation.csv") if r["passed"] == "True"]
                expected = {(str(seed), channel) for seed in SEEDS for channel in STATES}
                for variant in ("raw", "final"):
                    samples = {(r["sampling_seed"], r["state"]) for r in observed if r["variant"] == variant}
                    if variant == "raw" and not samples and not new:
                        checks.append(dict(key=key, stage="gpu_raw", status="skipped_not_applicable", **tags))
                    else:
                        add(key, "gpu_"+variant, samples == expected, **tags)
    for key, cfg in configs.items():
        if not study.sources[key]["gpu_audit"]:
            continue
        freq = key.split("/")[0]
        for ref in ("e", "stage2_96"):
            base = configs.get(freq+"/"+ref)
            if base:
                for name in sorted(cfg.keys() | base.keys()):
                    if cfg.get(name) != base.get(name):
                        tables["config_diffs"].append(dict(key=key, reference=ref, field=name,
                            candidate=cfg.get(name), original=base.get(name)))
    for row in checks:
        if row["status"] in ("failed", "blocked"):
            coverage["failures"].append(row)
    counts = defaultdict(lambda: Counter(dict.fromkeys(
        ("planned", "completed", "failed", "blocked", "skipped_not_applicable"), 0)))
    for row in checks:
        counts[row["stage"]][row["status"]] += 1
        counts[row["stage"]]["planned"] += 1
    coverage["completion"] = counts
    coverage["overall_complete"] = not coverage["failures"]
    return coverage


def paired_gradients(study, done, out):
    root = out/"tables/functional"
    for key, job in study.sources.items():
        if not job["gpu_audit"] or "gpu/"+key not in done:
            continue
        refs = dict(job["control_source_ids"])
        if job.get("policy"):
            refs["width112"] = job["frequency"]+"/width112"
        for role in job["roles"]:
            for split in SPLITS:
                dest = root/key/role/split
                result = []
                def indexed(source):
                    return {(r["sampling_seed"], r["sample_index"], r["table"]): r
                            for r in rows(root/source/role/split/"embedding_gradient_windows.csv")}
                candidate = indexed(key)
                for ref, source in refs.items():
                    if "gpu/"+source not in done:
                        continue
                    reference = indexed(source)
                    for tag in sorted(candidate.keys() & reference.keys()):
                        a, b = candidate[tag], reference[tag]
                        require((a["date"], a["raw_weight"]), (b["date"], b["raw_weight"]), "gradient pair")
                        record = dict(reference=ref, **{k: a[k] for k in ("sampling_seed", "sample_index", "table", "date")})
                        for k in a:
                            if k.endswith(("_norm", "_rms", "_zero", "_disconnected")) or k.startswith("cos_"):
                                record[k], record["reference_"+k] = a[k], b[k]
                        result.append(record)
                csv_table(dest/"paired_gradients.csv", result)


def main():
    from MSTT.utils.threads import apply_thread_cap
    apply_thread_cap()
    csv.field_size_limit(90_000_000)
    study = Study(sys.argv[1] if len(sys.argv) > 1 else BATCH).load()
    done = read(study.control/"verified.json")
    out = study.root/"reports"/str(time.time_ns())
    out.mkdir(parents=True)
    write(out/"manifest.json", dict(study.config, verified=done))
    write(out/"sources.json", study.sources)
    if study.d80:
        from .report_inputs import stage_report_inputs
        try:
            stage_report_inputs(study, out)
        except Exception as exc:
            failure = dict(batch=study.name, staging=str(out), overall_complete=False, reason=str(exc))
            write(out/"report_failure.json", failure)
            write(study.control/"report_failure.json", failure)
            from experiment_delivery import audit_failure
            audit_failure(study.report.parents[1].name, exc, batch=study.name, key="report_inputs")
            print(f"D80 report input verification failed: {exc}", file=sys.stderr)
            return INPUT_FAILURE
    for name in ("matrix.json", "settings.json", "transfer_manifest.json", "capacity.json", "resource_plan.json",
                 "status.json", "resources.jsonl", "archive.json", "receipts", "history", "bindings"):
        if study.d80 and name in ("transfer_manifest.json", "archive.json", "receipts", "history"):
            continue
        source = study.control / name
        if source.is_dir():
            shutil.copytree(source, out/name)
        elif source.is_file():
            shutil.copyfile(source, out/name)
    tables = defaultdict(list)
    coverage = audit_coverage(study, done, out, tables)
    collect_shards(study, done, out, coverage, tables)
    compare(study, done, out, tables)
    if study.d80:
        from .d80 import describe_d80
        describe_d80(study, coverage, tables, out)
    else:
        paired_gradients(study, done, out)
        describe(study, coverage, tables, out)
    for name, records in tables.items():
        csv_table(out/"tables"/(name+".csv"), records)
    write(out/"coverage.json", coverage)
    write(out/"QC.json", dict(passed=coverage["overall_complete"], issues=coverage["failures"]))
    deliver(study, out)
    return 0 if coverage["overall_complete"] else (3 if done else 4)


if __name__ == "__main__":
    sys.exit(main())
