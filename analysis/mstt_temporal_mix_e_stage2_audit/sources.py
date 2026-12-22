"""Discover canonical sources on mounted filesystems and build a finite, verified mirror."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil

from MSTT.class_time_data import (
    AUDIT_ID, CODE, DATASETS, FILES, INPUT_REL, PHYSICAL, RATE, TASK, canonical_parent,
    jobs, require, verify_binding,
)
from MSTT.run_contract import assess_run, uses_chunked_protocol
from MSTT.time_calendar import CALENDAR
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import E_EXPERIMENT, PRIMARY_EXPERIMENT
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.single_frequency_stage2 import audit_anchor
from data_root import data_root

from .common import CHECKPOINTS, DATA, LOSS, MAIN, SEEDS, SPLITS, check, digest, package_key, read, roles, sha, write

HISTORY = CODE / "analysis/mstt_temporal_mix_e_adaptive0_nid_audit/report" / AUDIT_ID
MONITORS = """steps.jsonl update_samples.jsonl update_samples.csv update_modules.csv
update_segments.csv moment_lags.csv health.jsonl module_stats.jsonl mechanisms.jsonl""".split()


def matrix():
    controls = [
        dict(key=f"{f}/{name}", frequency=f, dataset_id=dataset, experiment_id=experiment,
             model_seed=42, train_sampling_seed=42, kind=name)
        for f, dataset in DATASETS.items()
        for name, experiment in (("adaptive0", PRIMARY_EXPERIMENT), ("e", E_EXPERIMENT))
    ]
    result = {j["key"]: j for j in controls + [dict(j, kind="stage2") for j in jobs()]}
    check(len(result) == 28, "source matrix changed")
    return result


def inspect_run(path, job, anchor):
    cfg, meta = (read(path / name) for name in ("resolved_config.json", "run_metadata.json"))
    common = dict(task=TASK, penetration=RATE, model_seed=42, train_sampling_seed=42,
                  dataset_id=job["dataset_id"], experiment_id=job["experiment_id"],
                  evaluation_sampling_seeds=list(SEEDS), run_id=path.name)
    for field, value in common.items():
        for obj in (cfg, meta):
            require(obj.get(field), value, f"{path} {field}")
    for field, value in dict(physical_definition_version=PHYSICAL, input_window=12, num_nodes=1406,
                             epochs=100, input_normalization_mode="zscore", target_mode="last-observed-step",
                             input_type="all_sp_c", target_type="all",
                             time_layout="tod_only" if job.get("d_model") == 80 else "tod_jointhour",
                             amp="none", allow_tf32=False, loss="mae_raw", channel_balance="none",
                             conservation_mode="projected", projection_supervision="all").items():
        require(cfg.get(field), value, f"{path} {field}")
    require(meta["effective_selection_metric"], "val_inflow_mae", "selection")
    stage = package_key(job) is not None
    if stage:
        verify_binding(cfg, TASK, RATE, package_dir=path / "class_time_package")
        for field in ("frequency", "preprocess", "class_count"):
            require(cfg["class_time_" + field], job["k" if field == "class_count" else field], field)
    else:
        require(anchor["run_id"], path.name, "historical ID")
        require((anchor["status"], anchor["metrics_comparable"], anchor["selection_rule"]),
                ("ready", True, MAIN), "historical coverage")
    verdict = assess_run(path, run_id=path.name, epochs=100)
    # A missing monitor can be analysed from the saved weights and train windows.
    # It never upgrades the source's actual acceptance status.
    if verdict["phase"] != "complete":
        missing = verdict["missing"]
        check(missing and set(missing) <= {"monitoring", "class_time_evidence"}, verdict)
        if "class_time_evidence" in missing:
            check("epoch coverage" in missing["class_time_evidence"] or
                  "No such file" in missing["class_time_evidence"], missing)
    hashes = {role: sha(path / CHECKPOINTS[role]) for role in roles(job)}
    if anchor:
        require(hashes[MAIN], anchor["checkpoint_sha256"], "audited checkpoint")
    return dict(**common, physical_definition_version=PHYSICAL, checkpoints=hashes,
                chunked=uses_chunked_protocol(cfg), contract=verdict, anchor=anchor,
                package_sha256=cfg.get("class_time_manifest_sha256"), config_sha256=sha(path / "resolved_config.json"))


def discover(root, args):
    idx = matrix()
    overrides = read(args.run_map) if args.run_map else {}
    check(set(overrides) <= set(idx), "unknown --run-map keys")
    audit, anchor_sha, coverage = audit_anchor(HISTORY)
    history = {f"{r['frequency']}/{r['source']}": r for r in coverage["sources"]}
    for freq, primary in audit["primary_sources"].items():
        for field in ("run_id", "checkpoint_sha256", "nid_sha256"):
            require(history[freq + "/adaptive0"][field], primary[field], field)
    snapshot = {}
    if args.training_status:
        snapshot = {j["key"]: j for j in read(args.training_status)["jobs"]}
    receipts = {}
    files = list(root.glob("stage2_transfer/*/receipts/*.json"))
    if args.receipts:
        files.extend(Path(args.receipts).glob("*.json"))
    for path in sorted(files):
        doc = read(path)
        receipts.setdefault(doc["relative_path"], []).append((path, doc))
    for key, job in idx.items():
        parent = canonical_parent(root, job)
        job.update(parent=str(parent), candidates={}, bound=False, audit_anchor_sha256=anchor_sha)
        hint = snapshot.get(key, {})
        job["training_hint"] = {k: hint[k] for k in ("status", "run_id", "binding") if k in hint}
        good = {}
        from data_root import training_candidates
        seen = set()
        paths = [p for leaf in training_candidates(parent/"probe") for p in leaf.parent.glob("*")]
        for path in sorted(paths):
            if hint.get("result_rel") and hint.get("run_id") == path.name and str(path.relative_to(root)) != hint["result_rel"]:
                continue
            check(path.name not in seen, f"ambiguous result layouts for {key} {path.name}")
            seen.add(path.name)
            if not path.is_dir() or path.name.startswith("."):
                continue
            try:
                rel = path.relative_to(root).as_posix()
                entry = inspect_run(path, job, history[key] if job["kind"] != "stage2" else None)
                if hint.get("status") == "completed" and hint.get("run_id") == path.name and hint.get("binding"):
                    from MSTT.run_temporal_mix_e_stage2 import require_run
                    require_run(hint, path)
                proof = {}
                for receipt, doc in receipts.get(rel, []):
                    require(doc["key"], key, receipt)
                    for field, value in doc["identity"].items():
                        require(read(path / "resolved_config.json")[field], value, field)
                    for role, value in entry["checkpoints"].items():
                        require(doc["files_sha256"][CHECKPOINTS[role]], value, receipt)
                    proof[str(receipt)] = sha(receipt)
                good[path.name] = dict(entry, relative=rel, receipts=proof)
                job["candidates"][path.name] = entry["contract"]["phase"]
            except Exception as exc:
                job["candidates"][path.name] = str(exc)
        chosen = overrides.get(key) if key in overrides else next(iter(good)) if len(good) == 1 else None
        if chosen not in good:
            job["reason"] = f"need one qualified source or explicit --run-map, eligible={list(good)}, requested={chosen}"
            continue
        job.update(good[chosen], bound=True)
        job["hint_matches"] = hint.get("run_id") == chosen if hint else None
    return idx


def run_files(job, path):
    stage = job["kind"] == "stage2"
    for name in ("resolved_config.json", "run_metadata.json", "training_history.json", "best_checkpoint.pt",
                 "training_finished.json", "archive_acceptance.json", "checkpoint_comparison.json",
                 "input_normalization.json", "monitoring/summary.json", "monitoring/manifest.json"):
        if (path / name).is_file():
            yield Path(name)
    if stage:
        yield Path(CHECKPOINTS[LOSS])
        yield Path("class_time_errors.json")
        for name in (*FILES, "manifest.json"):
            yield Path("class_time_package") / name
        for name in MONITORS:
            file = Path("monitoring") / name
            if (path / file).is_file():
                yield file
        for file in sorted((path / "monitoring/class_time").glob("*")):
            if file.suffix in (".json", ".npz"):
                yield file.relative_to(path)
    for base in ([Path("."), Path("by_loss")] if stage else [Path(".")]):
        for split in SPLITS:
            for suffix in ("metrics", "sampling_metrics"):
                yield base / f"{split}_{suffix}.json"
            if base == Path("by_loss") and read(path / "checkpoint_comparison.json")["same_epoch"]:
                continue
            for seed in SEEDS:
                archive = base / "predictions" / f"seed_{seed}" / f"{split}.npz"
                yield archive
                sidecar = archive.with_suffix(".identity.json")
                if job["chunked"] or (path / sidecar).exists():
                    yield sidecar


def input_files(root, freq):
    shared = DATA / "shared"
    dates = read(root / shared / "split_manifest.json")
    for name in ("r_graph.npz", "r_nodes.csv"):
        yield DATA / "graph" / name
    for name in ("split_manifest.json", "node_mapping.csv", "target_normalization.json",
                 "physical_definition.json", "sequence_targets_12step/sequence_manifest.json"):
        yield shared / name
    for date in dates["train"]:
        yield shared / "sequence_targets_12step/train" / f"{date}.npz"
    dataset = DATA / "datasets" / DATASETS[freq]
    for name in ("dataset_manifest.json", "penetration_schedule.json", "all_sp_c_normalization.json",
                 "all_sp_c_ready.json"):
        yield dataset / name
    for seed in SEEDS:
        window = dataset / f"sampling_seeds/seed_{seed}/flow/window_data"
        for name in ("node_mapping.csv", "split_manifest.json", "state_normalization.json",
                     "state_window_manifest.json", "validation_summary.json"):
            yield window / name
        for split in (("train", *SPLITS) if seed == 42 else SPLITS):
            for date in dates[split]:
                for name in ("all_sp_c.npz", "all.npz", "day_identity.json"):
                    yield window / RATE / split / date / name


def transfer(audit, args, execute):
    root = Path(args.source_archive_root).resolve(strict=True)
    inputs = Path(args.input_root or root).resolve(strict=True)
    classes = Path(args.class_root) if args.class_root else next(
        (p / INPUT_REL for p in (inputs, data_root()) if (p / INPUT_REL / "manifest.json").is_file()),
        inputs / INPUT_REL)
    sources = discover(root, args)
    inventory = {}
    errors = defaultdict(list)

    def add(owner, src, dst, expected=None):
        file = src.resolve(strict=True)
        stat = file.stat()
        check(file.is_file(), file)
        item = inventory.setdefault(str(file), dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                                                    destinations=[], owners=[], expected=None))
        if expected:
            check(item["expected"] in (None, expected), file)
            item["expected"] = expected
        for field, value in (("destinations", str(dst.relative_to(audit.root))), ("owners", owner)):
            if value not in item[field]:
                item[field].append(value)

    add("calendar", CALENDAR, audit.root / "input/calendar.csv")
    for freq in DATASETS:
        try:
            for rel in input_files(inputs, freq):
                add(freq, inputs / rel, audit.input / rel)
        except Exception as exc:
            errors[freq].append(str(exc))
    for key, job in sources.items():
        try:
            if job["kind"] == "stage2":
                for rel in [Path("manifest.json"), *(Path(key) / n for n in (*FILES, "manifest.json"))]:
                    add(key, classes / rel, audit.input / INPUT_REL / rel)
            if not job["bound"]:
                continue
            path = root / job["relative"]
            expected = {CHECKPOINTS[k]: v for k, v in job["checkpoints"].items()}
            expected["resolved_config.json"] = job["config_sha256"]
            receipts = [read(file)["files_sha256"] for file in job["receipts"]]
            for rel in run_files(job, path):
                value = expected.get(str(rel))
                for hashes in receipts:
                    check(value in (None, hashes[str(rel)]), rel)
                    value = hashes[str(rel)]
                add(key, path / rel, audit.source / job["relative"] / rel, value)
        except Exception as exc:
            errors[key].append(str(exc))

    audit.root.mkdir(parents=True, exist_ok=True)
    size = sum(r["size"] for r in inventory.values())
    # Four float32 arrays, 277 reconstruction windows per normal day.
    mapped = sum(277 * 1406 * (12 * 6 + 4) * 8 for p in inventory if p.endswith("/all_sp_c.npz"))
    manifest = dict(files=inventory, transfer_bytes=size, mapped_bytes_estimate=mapped,
                    free_bytes=shutil.disk_usage(audit.root).free, errors=errors)
    control = audit.control if execute else audit.control / "preview"
    destination = control / "transfer_manifest.json"
    write(destination, manifest)
    write(control / "sources.json", sources)
    print(f"Transfer {size:,} bytes, mapped estimate {mapped:,}, free {manifest['free_bytes']:,}", flush=True)
    if not execute:
        return sources, errors, None

    def copy(pair):
        file, item = pair
        try:
            check(not audit.stop.exists(), "STOP")
            src = Path(file)
            value = sha(src)
            check(item["expected"] in (None, value), f"receipt/hash mismatch {file}")
            first = None
            for rel in item["destinations"]:
                dst = audit.root / rel
                check(dst.resolve().is_relative_to(audit.root) and not dst.is_symlink(), dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or dst.stat().st_size != item["size"] or sha(dst) != value:
                    temp = dst.with_name(f".{dst.name}.{os.getpid()}.partial")
                    temp.unlink(missing_ok=True)
                    if first:
                        os.link(first, temp)
                    else:
                        shutil.copyfile(src, temp)
                    check(temp.stat().st_size == item["size"] and sha(temp) == value, f"copy changed {file}")
                    temp.chmod(0o444)
                    os.replace(temp, dst)
                first = dst
            stat = src.stat()
            check((stat.st_size, stat.st_mtime_ns) == (item["size"], item["mtime_ns"]), f"source changed {file}")
            item["sha256"] = value
        except Exception as exc:
            item["error"] = str(exc)
        return item

    with ThreadPoolExecutor(max_workers=2) as pool:
        for item in pool.map(copy, inventory.items()):
            if "error" in item:
                for owner in item["owners"]:
                    errors[owner].append(item["error"])
    write(destination, manifest)
    fingerprint = digest({p: (r.get("sha256"), r["destinations"]) for p, r in inventory.items()})
    return sources, errors, fingerprint
