"""Stage only the D80 report inputs covered by the frozen source pairing."""
from pathlib import Path
import shutil

from MSTT.class_time_data import DATASETS, D80_ARM, canonical_parent, is_sha, require
from analysis.mstt_temporal_mix_e_stage2_audit.common import SPLITS, check, digest, read, sha


def checked_path(root, relative):
    path = root / relative
    check(not Path(relative).is_absolute() and ".." not in path.parts and path.resolve(strict=True) == path,
          f"unexpected path or symlink: {path}")
    check(path.stat().st_dev == root.stat().st_dev, f"unexpected mount: {path}")
    return path


def stage_file(root, relative, dest):
    try:
        source = checked_path(root, relative)
        check(source.is_file(), f"expected regular file: {source}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    except OSError as exc:
        raise ValueError(f"{relative}: {exc}") from exc


def frozen_inventory(study, key, job, *, out=None, archive=None):
    new = job["gpu_audit"]
    folder = "receipts" if new else "history"
    name = Path(folder) / (key + ".json")
    if out is None:
        # Resume must not recreate a lost baseline from the current run.
        proof = checked_path(study.control, name)
    else:
        proof = out / name
        stage_file(study.control, name, proof)
    expected = job.get("inventory_sha256")
    check(is_sha(expected), f"{name}: missing frozen inventory SHA-256")
    if not new:
        files = read(proof)
        require(digest(files), expected, name)
        return files

    require(sha(proof), expected, name)
    receipt = read(proof)
    require(receipt.get("key"), key, name)
    require(receipt.get("run_id"), job["run_id"], name)
    require(receipt.get("relative_path"), job["relative"], name)
    if out is not None:
        record = archive.get(key, {})
        require(record.get("status"), "archived_on_cpu2", f"archive.json {record.get('reason', '')}")
        require(record.get("receipt_sha256"), expected, "archive.json receipt SHA-256")
        require(record.get("run_id"), job["run_id"], "archive.json")
        require(record.get("relative_path"), job["relative"], "archive.json")
    return receipt["files_sha256"]


def report_files(run, job, files):
    required = {"resolved_config.json", "training_history.json", "run_metadata.json",
                "checkpoint_comparison.json"}
    required.update(f"{prefix}{split}_sampling_metrics.json" for prefix in ("", "by_loss/") for split in SPLITS)
    if job["gpu_audit"]:
        required.add("time_tables_init.npz")
    if job["package_key"]:
        required.add("class_time_errors.json")
        monitor = Path("monitoring/class_time")
        directory = checked_path(run, monitor)
        suffixes = (".json", ".npz")
        required.update(name for name in files if Path(name).parent == monitor and Path(name).suffix in suffixes)
        for path in directory.iterdir():
            if path.suffix in suffixes:
                check(path.relative_to(run).as_posix() in files, f"unregistered monitor: {path}")
    for name in ("time_tables_init.npz", "class_time_errors.json"):
        if name in files or (run/name).exists() or (run/name).is_symlink():
            required.add(name)
    return sorted(required)


def stage_run(study, key, job, archive, out):
    require(job["source_id"], key, "source_id")
    require(job["key"], key, "source key")
    require(job["dataset_id"], DATASETS[job["frequency"]], "dataset_id")
    require(key, job["frequency"] + "/" + job["kind"], "source kind")
    require(job["gpu_audit"], job["kind"] == D80_ARM, "source arm")
    for field in ("experiment_id", "run_id"):
        value = job[field]
        check(value and Path(value).name == value and value != "..", f"invalid {field}: {value}")
    from data_root import resolve_training
    canonical = resolve_training(canonical_parent(study.source, job) / job["run_id"], study.source/job["relative"])
    require(job["relative"], canonical.relative_to(study.source).as_posix(), "canonical run")
    run = checked_path(study.source, job["relative"])
    files = frozen_inventory(study, key, job, archive=archive, out=out)
    check(isinstance(files, dict), "missing file inventory")
    for name, value in files.items():
        path = Path(name)
        check(path.parts and not path.is_absolute() and ".." not in path.parts and path.as_posix() == name
              and is_sha(value), f"invalid inventory entry: {name}")
    require(files.get("resolved_config.json"), job["config_sha256"], "resolved_config.json")
    if job.get("time_init_sha256"):
        require(files.get("time_tables_init.npz"), job["time_init_sha256"], "time_tables_init.npz")
    detail = out / "tables/details" / key
    for name in report_files(run, job, files):
        check(name in files, f"missing from frozen inventory: {name}")
        relative = Path(name)
        dest = detail / (relative.relative_to("monitoring") if relative.parts[0] == "monitoring" else relative)
        stage_file(run, relative, dest)
        require(sha(dest), files[name], name)
    for name in ("resolved_config.json", "run_metadata.json"):
        data = read(detail/name)
        for field in ("run_id", "dataset_id", "experiment_id"):
            require(data.get(field), job[field], f"{name} {field}")


def stage_report_inputs(study, out):
    stage_file(study.control, "transfer_manifest.json", out/"transfer_manifest.json")
    require(sha(out/"transfer_manifest.json"), study.config["transfer_sha256"], "transfer_manifest.json")
    archive = {}
    if (study.control/"archive.json").exists():
        stage_file(study.control, "archive.json", out/"archive.json")
        archive = read(out/"archive.json")
    for key, job in study.sources.items():
        if job["bound"]:
            try:
                stage_run(study, key, job, archive, out)
            except Exception as exc:
                raise ValueError(f"{key} run_id={job.get('run_id')} path={job.get('relative')}: {exc}") from exc
