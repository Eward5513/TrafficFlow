"""Summarize actual training observations; never infer missing snapshots."""
from collections import defaultdict
import json
import math

import numpy as np

from MSTT.class_time_data import require
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import array_sha256

from .common import MAIN, LOSS, check, csv_table, digest, read, rows, sha, write
from .sources import MONITORS


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def records(path):
    if not path.exists():
        return ()
    return rows(path) if path.suffix == ".csv" else json_lines(path)


def logs(path, out, history):
    counts = {}
    steps = defaultdict(list)
    details = []
    summaries = defaultdict(lambda: defaultdict(list))
    for name in MONITORS:
        file = path / name
        count = 0
        for row in records(file):
            if name == "update_samples.jsonl" and row.get("kind") != "update_sample":
                continue
            count += 1
            epoch = row.get("epoch_index")
            if name == "steps.jsonl":
                steps[epoch].append(row)
            elif name == "mechanisms.jsonl":
                grad = row["task_gradient"]
                details.append(dict(epoch=epoch, phase=row["phase"], source="task_gradient",
                                    parameter=grad.get("parameter"), gradients=grad))
            elif name in ("health.jsonl", "module_stats.jsonl"):
                details.append(dict(epoch=epoch, source=name, observation=row))
            elif name == "update_segments.csv":
                details.append(dict(epoch=epoch, source=name, segment=row["segment"],
                                    metric=row["metric"], median=row["median"], p90=row["p90"]))
            elif name.endswith(".csv"):
                group = (name, int(epoch), row.get("module", "global"), row.get("lag", ""))
                for field in ("grad_norm_raw", "grad_norm_used", "update_norm", "relative_update",
                              "relative_diff", "cosine", "adaptive_diff_norm"):
                    if row.get(field) not in (None, "", "null", "NA"):
                        value = float(row[field])
                        if math.isfinite(value):
                            summaries[group][field].append(value)
                            if field.endswith("norm") or field.startswith("grad_norm"):
                                size = int(row["param_numel"])
                                if size:
                                    summaries[group][field + "_rms"].append(value / math.sqrt(size))
        counts[name] = count if file.exists() else None
    for row in history:
        batch = steps[row["epoch"]]
        row["logged_steps"] = len(batch)
        for field in ("grad_norm_pre", "grad_norm_post", "clip_triggered", "optimizer_step_skipped"):
            values = [r[field] for r in batch if r[field] is not None]
            row[field + "_mean"] = np.mean(values) if values else None
    csv_table(out / "training_observations.csv", details)
    csv_table(out / "training_updates.csv", [
        dict(source=file, epoch=epoch, module=module, lag=lag, metric=field,
             count=len(values), mean=np.mean(values), median=np.median(values), p90=np.quantile(values, .9))
        for (file, epoch, module, lag), fields in summaries.items() for field, values in fields.items()])
    return counts


def evidence(root, out, labels, data, job, tables):
    monitor = root / "monitoring"
    directory = monitor / "class_time"
    history = read(root / "training_history.json")
    counts = logs(monitor, out, history)
    if job.get("gpu_audit"):
        required = {"embedding.node_embedding", "class_time.st_table", "class_time.pe_table"}
        if job.get("d_model") == 80:
            required.add("embedding.time_tables")
        if job.get("policy"):
            required.remove("embedding.node_embedding")
        seen = defaultdict(set)
        for row in rows(out / "training_updates.csv"):
            if row["source"] == "update_modules.csv" and float(row["mean"]) > 0:
                seen[row["metric"], int(row["epoch"])].add(row["module"])
        for i, epoch in enumerate(history):
            require(epoch["logged_steps"], epoch["train_batches"], f"epoch {i} steps")
            require(epoch["optimizer_step_skipped_mean"], 0, f"epoch {i} skipped updates")
            for metric in ("grad_norm_raw", "update_norm"):
                check(required <= seen[metric, i], f"epoch {i} {metric} evidence")
    sizes = np.bincount(labels)
    hits = np.array(data["hour_hits"])
    windows = data["identity"]["sample_counts"]["train"]
    check(hits.sum() == 12 * windows, "training history support")
    total = np.zeros(48, dtype=np.int64)
    snapshots = {}
    missing = []
    for name in ("init", *(f"epoch_{i:03d}" for i in range(9, 100, 10)), MAIN, LOSS):
        meta, file = directory / f"{name}.json", directory / f"{name}.npz"
        if not file.exists() or not meta.exists():
            missing.append(name)
            continue
        record = read(meta)
        require(record["label_manifest_sha256"], job["package_sha256"], name)
        require(sha(file), record.get("npz_sha256", record.get("tables_file_sha256")), file)
        with np.load(file) as src:
            if name in tables:
                for table in ("st", "pe"):
                    check(np.array_equal(src[table + "_table"], tables[name][table]), name)
            else:
                snapshots[name] = {k.removesuffix("_table"): src[k].astype(float) for k in src.files}
                if name == "init":
                    for k in src.files:
                        require(array_sha256(src[k]), record["initial_array_hashes"][k], k)
    first = directory / "first_batch.json"
    if first.exists():
        entry = read(first)
        for name, grad in entry["preclip_gradients"].items():
            grad["norm_per_sqrt_p"] = grad["l2"] / np.sqrt(tables[MAIN][name.removesuffix("_table")].size)
        write(out / "first_batch.json", entry)
    else:
        missing.append("first_batch")
    epochs = []
    pe = np.zeros(12, dtype=np.int64)
    for i, row in enumerate(history):
        file = directory / f"epoch_{i:03d}.json"
        if not file.exists():
            continue
        obs = read(file)
        require((obs["epoch"], obs["windows"], obs["class_sizes"]), (i, windows, sizes.tolist()), file)
        require(obs["label_manifest_sha256"], job["package_sha256"], file)
        st = np.asarray(obs["ST_hits"])
        check(np.array_equal(st, sizes[:, None] * hits), f"non-product or incomplete hits {i}")
        require(obs["PE_hits"], [windows * 1406] * 12, file)
        pe += obs["PE_hits"]
        epochs.append(i)
        total += st.sum(0) // 1406
        row.update(st_hits=obs["ST_hits"], pe_hits=obs["PE_hits"])
        for field, stats in obs["tables"].items():
            name = field.removesuffix("_table")
            init = snapshots.get("init", {}).get(name)
            denom = np.linalg.norm(init) if init is not None else 0
            row.update({f"{name}_{k}": v for k, v in stats.items()})
            row[name + "_relative_displacement"] = stats["delta_l2_from_init"] / denom if denom else None
    csv_table(out / "training_dynamics.csv", history)
    actual = len(epochs) == 100
    support = total if actual else hits
    train = dict(pc=sizes / 1406, pq=support / support.sum(), q_hits=support, class_sizes=sizes,
                 zero_q=np.flatnonzero(support == 0), pe_recorded_hits=pe, epochs=epochs, windows=windows,
                 source="100_verified_epochs" if actual else "train_seed42_all_windows_no_drop_last_assumption")
    write(out / "weights.json", dict(train, sha256=digest(train)))
    meta = read(root / "run_metadata.json")
    warnings = [n for n, v in counts.items() if not v and n != "update_segments.csv"]
    if any(r["logged_steps"] != r["train_batches"] for r in history):
        warnings.append("step coverage")
    if counts["update_samples.jsonl"] != counts["update_samples.csv"]:
        warnings.append("sample log coverage")
    summary = dict(files=counts, missing_snapshots=missing, missing_logs=warnings, recorded_epochs=len(epochs),
                   elapsed_seconds=meta.get("total_experiment_wall_time_sec"),
                   train_threads=meta.get("operator_threads"),
                   weights_sha256=digest(train), gpu=meta.get("gpu_name"),
                   peak_allocated_mb=meta.get("peak_gpu_memory_allocated_mb"),
                   monitor_summary=read(monitor / "summary.json") if (monitor / "summary.json").exists() else None)
    return snapshots, train, summary
