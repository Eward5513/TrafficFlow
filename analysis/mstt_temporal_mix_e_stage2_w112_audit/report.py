"""Assemble validated shards, with distinct new and historical denominators."""
from collections import defaultdict
import csv
import gzip
import shutil
import sys
import time

from MSTT.class_time_data import FILES, INPUT_REL, require
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CONDITIONS, SEEDS, STATES, TABLES, check, csv_table, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.report import collect_shards, component_table
from . import Study
from .compare import compare, reuse
from .summary import describe

EXPECTED = dict(trained=4, published=4, sources=16, historical=12, roles=24, archives=240,
                gpu_models=4, validation_passes=20, reconciliation=160, conditions=124,
                gradient_windows=80, reused_historical_conditions=124, classification=8)


def collect(study, done, out):
    tables = defaultdict(list)
    counts = dict.fromkeys(EXPECTED, 0)
    coverage = dict(expected=EXPECTED, counts=counts, classification={}, jobs={}, failures=[], historical_gaps=[])
    failures, gaps = coverage["failures"], coverage["historical_gaps"]
    for freq in study.config["datasets"]:
        state = done.get("prepare/"+freq)
        if not state:
            failures.append(f"{freq} missing window index")
            continue
        dest = out / "probes" / freq
        dest.mkdir(parents=True)
        for name in (*state["summary"]["files"], "data.json"):
            shutil.copyfile(study.prep(freq) / name, dest / name)
        for leaf, record in state["summary"]["packages"].items():
            if record["status"] != "verified_input":
                failures.append(f"{leaf} {record}")
                continue
            folder = out / "classification" / leaf
            folder.mkdir(parents=True)
            for name in (*FILES, "manifest.json"):
                shutil.copyfile(study.input / INPUT_REL / leaf / name, folder / name)
            require(sha(folder / "manifest.json"), record["sha256"], leaf)
    write(out / "classification/subset.json", study.package_index())
    for key, job in study.sources.items():
        new = job["gpu_audit"]
        issues = failures if new else gaps
        row = coverage["jobs"][key] = dict(bound=job["bound"], reason=job.get("reason"))
        if new:
            counts["trained"] += int(job["trained"])
            counts["published"] += int(job["bound"])
        if job["bound"]:
            counts["sources"] += 1
            counts["historical"] += int(not new)
        else:
            issues.append(f"{key} {job.get('reason')}")
        for stage in (("static", "prediction", "gpu") if new else ("static", "prediction")):
            state = done.get(stage+"/"+key)
            if not state:
                path = study.status(stage, key)
                info = read(path) if path.is_file() else {}
                row[stage] = dict(status="unverified", progress=info.get("progress"), log=info.get("log"))
                issues.append(f"{key} {stage} {info.get('reason', 'missing verified shard')}")
                continue
            record = state["summary"]
            row[stage] = dict(status="done", **record)
            if stage == "static":
                require([r["role"] for r in record["parameters"]], job["roles"], "role coverage")
                counts["roles"] += len(record["parameters"])
                if job["package_key"]:
                    if record["missing_snapshots"] or record["missing_logs"] or record["recorded_epochs"] != 100:
                        issues.append(key+" monitoring")
                    coverage["classification"][key] = {k: job[k] for k in (
                        "source_id", "frequency", "run_id", "package_key", "package_sha256", "checkpoints")}
                    counts["classification"] += 1
                    tables["resources"].append(dict(key=key, **{k: record.get(k) for k in (
                        "elapsed_seconds", "peak_allocated_mb", "gpu", "train_threads")}))
            elif stage == "prediction":
                archives = record["archives"]
                counts["archives"] += len(archives)
                tables["archive_coverage"].extend(dict(key=key, **r) for r in archives)
            else:
                row[stage].update({k: state[k] for k in ("gpu", "peak_allocated_bytes", "peak_reserved_bytes")})
                counts["gpu_models"] += 1
                counts["conditions"] += len(record["conditions"])
                counts["validation_passes"] += len(record["full_validation"])
                counts["gradient_windows"] += record["gradient_windows"]
                require(record["conditions"], CONDITIONS, key)
                reconcile = list(rows(study.shard(stage, key) / "gpu_baseline_reconciliation.csv"))
                require({(int(r["sampling_seed"]), r["variant"], r["state"]) for r in reconcile if r["passed"] == "True"},
                        {(s, v, c) for s in SEEDS for v in ("raw", "final") for c in STATES}, "replay coverage")
                counts["reconciliation"] += len(reconcile)
                gradients = list(rows(study.shard(stage, key) / "embedding_gradient_windows.csv"))
                wanted = list(rows(study.prep(job["frequency"]) / "gradient_windows.csv"))
                require([(r["sampling_seed"], r["sample_index"], r["table"]) for r in gradients],
                        [(r["sampling_seed"], r["sample_index"], table) for r in wanted for table in TABLES],
                        "gradient coverage")
    collect_shards(study, done, out, coverage, tables)
    component_table(tables)
    compare(study, done, out, tables)
    prior = read(study.prior.report / "manifest.json")
    for key, job in study.sources.items():
        if job["gpu_audit"]:
            try:
                counts["reused_historical_conditions"] += reuse(study, key, prior, done, tables)
            except Exception as exc:
                gaps.append(f"{key} 旧干预不可配对，{exc}")
    for name, data in tables.items():
        for r in data:
            r["source_id"] = r["key"]
        csv_table(out / "tables" / (name+".csv"), data)
    return coverage, tables


def table_index(out):
    csv.field_size_limit(90*1024**2)
    index = {}
    for file in sorted(out.rglob("*")):
        if not file.is_file():
            continue
        check(file.stat().st_size < 90*1024**2, file)
        if file.name.endswith((".csv", ".csv.gz")):
            opener = gzip.open if file.suffix == ".gz" else open
            with opener(file, "rt", encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                fields = next(reader)
                count = sum(1 for _ in reader)
            index[str(file.relative_to(out))] = dict(columns=fields, rows=count, sha256=sha(file))
    write(out / "tables/index.json", dict(encoding="UTF-8", missing="empty", shards=index))


def main():
    from MSTT.utils.threads import apply_thread_cap
    apply_thread_cap()
    study = Study(sys.argv[1]).load()
    done = read(study.control / "verified.json")
    report = study.report
    out = report.with_name(f".{study.name}.{time.time_ns()}")
    out.mkdir(parents=True)
    write(out / "sources.json", study.sources)
    write(out / "resource_plan.json", study.config["resources"])
    write(out / "manifest.json", dict(study.config, verified=done))
    shutil.copyfile(study.control / "transfer_manifest.json", out / "transfer_manifest.json")
    coverage, tables = collect(study, done, out)
    counts = coverage["counts"]
    archive = study.control / "archive.json"
    coverage["archive"] = read(archive) if archive.exists() else {}
    if study.config["args"]["archive_target_root"]:
        for key, job in study.sources.items():
            if job["gpu_audit"] and coverage["archive"].get(key, {}).get("status") != "archived":
                coverage["failures"].append(key+" archive")
    flags = coverage["completion"] = dict(
        new_training_complete=counts["trained"] == 4,
        new_final_evaluation_and_publish_complete=counts["published"] == 4,
        new_audit_complete=not coverage["failures"] and all(counts[k] == EXPECTED[k] for k in
            ("gpu_models", "conditions", "validation_passes", "reconciliation", "gradient_windows")),
        historical_comparison_complete=not coverage["historical_gaps"] and counts["historical"] == 12
                                       and counts["reused_historical_conditions"] == 124,
        report_complete=True)
    flags["overall_complete"] = all(flags.values()) and counts == EXPECTED
    coverage.update(flags)
    write(out / "coverage.json", coverage)
    write(out / "QC.json", dict(**flags, failures=coverage["failures"], historical_gaps=coverage["historical_gaps"],
                                staging_errors=read(out / "transfer_manifest.json")["errors"]))
    describe(study, out, tables, coverage)
    table_index(out)
    if report.exists():
        require(read(report / "manifest.json")["args"]["batch_id"], study.name, "unrelated report")
        backup = study.root / "previous_reports" / str(time.time_ns())
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(report, backup)
    out.rename(report)
    print(flags, report / "REPORT.md", flush=True)
    return 0 if flags["overall_complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
