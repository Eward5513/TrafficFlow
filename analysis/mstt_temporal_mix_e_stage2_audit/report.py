"""Assemble only verified shards; preserve missing rows and the original road mappings."""
from collections import defaultdict
import csv
import gzip
import shutil
import sys
import time

import numpy as np

from MSTT.class_time_data import FILES, INPUT_REL
from .common import Audit, CONDITIONS, MAIN, LOSS, SPLITS, STATES, check, csv_table, read, rows, write
from .metrics import METRICS, output_rows
from .prepare import PERIODS


def group_tables(audit, key, split, base, controls, out, *, package=None, role=MAIN, prefix=""):
    label_root = audit.packages / package if getattr(audit, "dual", False) else audit.run(key) / "class_time_package"
    labels = list(rows(label_root / "road_class_mapping.csv"))
    size = audit.sources[key]["k"]
    worst = {}
    fields = ("road", "class", "hour_class", "day_class", "hour", "day_type", "period", "inflow", "count", "schedule")
    if getattr(audit, "dual", False):
        fields += ("slot", "target")
    for field in fields + (("joint_class",) if package else ()):
        name = (package or key) + ":" + field if "class" in field else field
        name = prefix + name
        values = base[name]
        refs = {ref: other[name] for ref, other in controls.items() if name in other.files}
        for ref, v in refs.items():
            check(np.array_equal(values[..., 3:], v[..., 3:]), (key, ref, field, "support or target differs"))
        dest = out / f"{field}_error.csv.gz"
        out.mkdir(parents=True, exist_ok=True)
        with gzip.open(dest, "wt", encoding="utf-8", newline="") as stream:
            writer = None
            for record in output_rows(values, range(values.shape[1]), refs):
                i = record["group"]
                record.update(key=key, split=split)
                if package:
                    record.update(source_id=key, role=role, package_key=package)
                    for ref in refs:
                        denominator = record[ref+"_mae"]
                        change = record["delta_"+ref+"_mae"]
                        record["relative_"+ref+"_mae"] = change/denominator if denominator and change is not None else None
                if field == "road":
                    record.update(labels[i])
                if field == "joint_class":
                    record.update(class_id=i//48, target_q=i%48, hour=i%24, day_type=(i%48)//24)
                elif "class" in field:
                    record.update(class_id=i % size)
                    if field != "class":
                        record["hour" if field == "hour_class" else "day_type"] = i // size
                if field == "period":
                    record["period"] = PERIODS[i]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                if record["state"] == "inflow" and record["sampling_seed"] == "mean":
                    for ref in refs:
                        delta = record["delta_" + ref + "_mae"]
                        pair = (field, ref, delta < 0) if getattr(audit, "dual", False) and delta is not None else (field, ref)
                        if delta is not None and (pair not in worst or abs(delta) > abs(worst[pair]["delta"])):
                            worst[pair] = dict(key=key, split=split, grouping=field, reference=ref,
                                               group=i, delta=delta, support=record["seeds_supported"],
                                               road_id=record.get("road_id"), class_id=record.get("class_id"),
                                               hour=record.get("hour"))
        if not getattr(audit, "dual", False):
            check(dest.stat().st_size < 90*1024**2, dest)
    return list(worst.values())


def comparisons(audit, done, out, tables):
    from contextlib import ExitStack

    for freq in audit.config["datasets"]:
        for split in SPLITS:
            with ExitStack() as stack:
                def load(k, role):
                    path = audit.shard("prediction", k) / f"{role}_{split}.npz"
                    return stack.enter_context(np.load(path))

                controls = {ref: load(freq + "/" + ref, MAIN) for ref in ("e", "adaptive0")
                            if "prediction/" + freq + "/" + ref in done}
                for key, job in audit.sources.items():
                    if job["frequency"] != freq or "prediction/" + key not in done:
                        continue
                    stage = job["kind"] == "stage2"
                    refs = {k: v["all"] for k, v in controls.items()} if stage else {}
                    if stage:
                        base = load(key, MAIN)
                        tables["group_extremes"].extend(group_tables(
                            audit, key, split, base, controls, out / "tables/groups" / key / split))
                    else:
                        base = controls[job["kind"]]
                    for role in ((MAIN, LOSS) if stage else (MAIN,)):
                        values = base["all"] if role == MAIN else load(key, role)["all"]
                        if role == LOSS:
                            for row in output_rows(values, ["all"], {"main": base["all"]}):
                                tables["checkpoint_sensitivity"].append(dict(key=key, split=split, **row))
                        for row in output_rows(values, ["all"], refs):
                            row.update(key=key, frequency=freq, role=role, split=split)
                            tables["performance"].append(row)
                            if not stage:
                                continue
                            delta = row.copy()
                            for ref in refs:
                                for metric in METRICS:
                                    v = row[ref+"_"+metric]
                                    change = row["delta_"+ref+"_"+metric]
                                    delta[f"relative_{ref}_{metric}"] = change / abs(v) if v else None
                            if row["state"] == "inflow" and row["sampling_seed"] != "std" and len(refs) == 2:
                                gap = row["adaptive0_mae"] - row["e_mae"]
                                delta["recovery"] = -row["delta_adaptive0_mae"]/gap if gap > 1e-8 else None
                            tables["performance_deltas"].append(delta)


def collect(audit, done, out, coverage):
    tables = defaultdict(list)
    mappings = out / "classification"
    for freq in audit.config["datasets"]:
        if "prepare/" + freq in done:
            dest = out / "probes" / freq
            dest.mkdir(parents=True)
            for file in ("index.csv", "windows.csv", "gradient_windows.csv", "permutations.json", "data.json"):
                shutil.copyfile(audit.prep(freq) / file, dest / file)
            for key, package in done["prepare/"+freq]["summary"]["packages"].items():
                if package["status"] != "verified_input":
                    continue
                folder = mappings / key
                folder.mkdir(parents=True)
                trained = "static/"+key in done
                original = audit.run(key) / "class_time_package" if trained else audit.input / INPUT_REL / key
                for name in (*FILES, "manifest.json"):
                    shutil.copyfile(original / name, folder / name)
                coverage["classification"][key] = "checkpoint_bound" if trained else "verified_input_only"
    collect_shards(audit, done, out, coverage, tables)
    if coverage["classification"]:
        shutil.copyfile(audit.input / INPUT_REL / "manifest.json", mappings / "manifest.json")
    comparisons(audit, done, out, tables)
    component_table(tables)
    for name, data in tables.items():
        csv_table(out / "tables" / f"{name}.csv", data)
    return tables


def collect_shards(audit, done, out, coverage, tables):
    for key, job in audit.sources.items():
        for phase in ("static", "gpu"):
            state = done.get(phase + "/" + key)
            directory = audit.shard(phase, key)
            if not state:
                if phase == "gpu" and job.get("gpu_audit", True) and (directory / "gpu_baseline_reconciliation.csv").exists():
                    failed = coverage["jobs"][key]["gpu"]
                    if (failed.get("progress") or {}).get("step") == "full_validation":
                        tables["gpu_baseline_reconciliation"].extend(
                            dict(key=key, **r) for r in rows(directory / "gpu_baseline_reconciliation.csv"))
                continue
            for file in sorted(directory.glob("*.csv")):
                if file.stem in ("gpu_intervention_groups", "training_observations", "training_updates",
                                 "class_curves", "nid_roads"):
                    dest = out / "tables/details" / key / file.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(file, dest)
                else:
                    tables[file.stem].extend(dict(key=key, **r) for r in rows(file))
            for file in ("weights.json", "first_batch.json"):
                if (directory / file).is_file():
                    dest = out / "tables/details" / key / file
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(directory / file, dest)


def component_table(tables):
    energy = {(r["key"], r["weight"]): r for r in tables["st_decomposition"] if r["snapshot"] == MAIN}
    for row in tables["gpu_intervention_summary"]:
        if "_drop_" in row["condition"]:
            mode, part = row["condition"][3:].split("_drop_")
            shares = energy[row["key"], mode]
            tables["gpu_st_component_summary"].append(dict(**row, weighting=mode, component=part,
                                                           energy_share=shares[part+"_share"]))


def coverage_for(audit, done):
    result = dict(expected=dict(stage2=20, controls=8, cpu_roles=48, gpu_models=20, conditions=620,
                                windows_per_condition=128, gradient_windows_per_model=20),
                  jobs={}, classification={}, completed_conditions=0, completed_roles=0, failures=[],
                  completed_stage2=0, completed_controls=0, completed_gpu_models=0, training_failed=[])
    for key, job in audit.sources.items():
        stage = job["kind"] == "stage2"
        state = result["jobs"][key] = dict(expected_roles=[MAIN, LOSS] if stage else [MAIN])
        # An absent run for these two keys is a known training failure. Never hide rejected candidates.
        unavailable = key in ("day/raw/k_4", "day/raw/k_7") and not job["bound"] and not job.get("candidates")
        if unavailable:
            result["training_failed"].append(key)
            state.update(status="unavailable", reason="training_failed")
        elif not job["bound"] or job["contract"]["phase"] != "complete":
            result["failures"].append(key + " source")
        for phase in (("static", "prediction", "gpu") if stage else ("static", "prediction")):
            if unavailable:
                state[phase] = dict(status="unavailable", reason="training_failed")
                continue
            item = done.get(phase + "/" + key)
            if item:
                state[phase] = dict(status="done", **item["summary"])
                if phase == "gpu":
                    state[phase].update({field: item.get(field) for field in (
                        "gpu", "peak_allocated_bytes", "peak_reserved_bytes")})
                    result["completed_gpu_models"] += 1
                    result["completed_conditions"] += len(item["summary"]["conditions"])
                if phase == "prediction":
                    result["completed_stage2" if stage else "completed_controls"] += 1
                    result["completed_roles"] += len(state["expected_roles"])
                if phase == "static" and stage:
                    summary = item["summary"]
                    if summary["missing_snapshots"] or summary["missing_logs"] or summary["recorded_epochs"] != 100:
                        result["failures"].append(key + " monitoring")
            else:
                path = audit.status(phase, key)
                failure = read(path) if path.exists() else {}
                state[phase] = dict(status="unverified", reason=failure.get("reason", "missing verified shard"),
                                    progress=failure.get("progress"), log=failure.get("log"),
                                    peak_allocated_bytes=failure.get("peak_allocated_bytes"),
                                    peak_reserved_bytes=failure.get("peak_reserved_bytes"))
                result["failures"].append(f"{key} {phase}")
        if stage:
            state["condition_windows"] = {c: 128 if c in state["gpu"].get("conditions", []) else None
                                          for c in CONDITIONS}
    result["complete"] = (not (result["training_failed"] or result["failures"] or audit.config["errors"])
                          and result["completed_conditions"] == 620)
    return result


def main():
    import torch
    torch.set_num_interop_threads(1)
    from .summary import describe
    audit = Audit(sys.argv[1]).load()
    done = read(audit.control / "verified.json")
    coverage = coverage_for(audit, done)
    report = audit.report
    out = report.with_name(f".{audit.name}.{time.time_ns()}")
    out.mkdir(parents=True)
    write(out / "sources.json", audit.sources)
    write(out / "resource_plan.json", audit.config["resources"])
    write(out / "manifest.json", dict(audit.config, verified=done))
    shutil.copyfile(audit.control / "transfer_manifest.json", out / "transfer_manifest.json")
    tables = collect(audit, done, out, coverage)
    write(out / "coverage.json", coverage)
    write(out / "QC.json", dict(complete=coverage["complete"], failures=coverage["failures"],
                                training_failed=coverage["training_failed"],
                                staging_errors=audit.config["errors"],
                                preparation={f: read(audit.status("prepare", f)) for f in audit.config["datasets"]
                                             if audit.status("prepare", f).exists()}))
    describe(audit, out, tables, coverage)
    if report.exists():
        check((report / "manifest.json").is_file() and read(report / "manifest.json")["args"]["audit_id"] == audit.name,
              "will not replace an unrelated directory")
        backup = audit.root / "previous_reports" / str(time.time_ns())
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(report, backup)
    out.rename(report)
    print(report / "REPORT.md")
    return int(not coverage["complete"])


if __name__ == "__main__":
    sys.exit(main())
