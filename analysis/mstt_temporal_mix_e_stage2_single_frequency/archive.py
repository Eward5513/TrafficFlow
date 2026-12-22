"""Inventory, verify and atomically install one accepted canonical Stage 2 run."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import sys

from MSTT.class_time_data import CODE, canonical_parent, install_package, jobs, require, wide_jobs
from MSTT.run_contract import assess_run, read_object
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import atomic_json, file_sha256, safe_id


def inventory(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"run inventory must contain regular files, got symlink {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = file_sha256(path)
    return files


def identity(path, job, run_id):
    require(path.name, run_id, "canonical run ID")
    verdict = assess_run(path, run_id=run_id, epochs=100)
    if verdict["phase"] != "complete":
        raise ValueError(f"{path} cannot be archived: {verdict['phase']} {verdict['reason']}")
    config = read_object(path / "resolved_config.json")
    for field, value in {
        "run_id": run_id, "experiment_id": job["experiment_id"], "dataset_id": job["dataset_id"],
        "class_time_frequency": job["frequency"], "class_time_preprocess": job["preprocess"],
        "class_time_class_count": job["k"], "use_class_time_embedding": True,
    }.items():
        require(config.get(field), value, f"{path} {field}")
    return {field: config[field] for field in (
        "run_id", "dataset_id", "experiment_id", "class_time_config_sha256", "class_time_manifest_sha256",
        "class_time_ids_sha256", "class_time_source_run_id", "class_time_source_checkpoint_sha256",
    )}


def update_status(file, key, payload):
    if not file:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        status = read_object(file)
        status[key] = payload
        atomic_json(file, status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "install", "verify"))
    parser.add_argument("--job", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--target-root", type=Path)
    parser.add_argument("--status-file", type=Path)
    args = parser.parse_args(argv)
    matrix = {entry["key"]: entry for entry in (wide_jobs() if args.job.endswith("/width112") else jobs())}
    if args.job not in matrix:
        parser.error(f"unknown job {args.job}")
    job, run_id = matrix[args.job], safe_id(args.run_id)
    from data_root import resolve_training
    from experiment_archive import cpu_root, safe
    proposed = canonical_parent(args.source_root, job) / run_id
    locked = None if args.mode == "inventory" else safe(args.source_root, read_object(args.receipt)["relative_path"])
    source = resolve_training(proposed, locked)
    if any(p and p.resolve().is_relative_to(CODE) for p in (args.receipt, args.status_file)):
        parser.error("keep inventory and status outside the checkout")
    relative = source.relative_to(args.source_root)
    if args.mode == "inventory":
        atomic_json(args.receipt, {"key": args.job, "relative_path": relative.as_posix(),
                                  "identity": identity(source, job, run_id), "files_sha256": inventory(source)})
        print(file_sha256(args.receipt))
        return 0
    receipt = read_object(args.receipt)
    require(receipt["key"], args.job, "inventory job")
    require(receipt["relative_path"], relative.as_posix(), "inventory canonical path")

    def verify(directory):
        # The staged copy has a temporary leaf name; the persisted run ID must still match.
        runtime_id = read_object(directory / "resolved_config.json").get("run_id")
        require(runtime_id, run_id, "inventory run ID")
        require(inventory(directory), receipt["files_sha256"], f"{directory} file inventory")
        return receipt["identity"]

    target = source
    try:
        if args.mode == "install":
            if args.target_root is None:
                parser.error("install requires --target-root")
            require(args.target_root.resolve(), cpu_root(), "CPU2 target")
            target = safe(cpu_root(), relative)
            if target.resolve().is_relative_to(CODE):
                parser.error("run archives must be outside the checkout")
            require(identity(source, job, run_id), receipt["identity"], "source canonical identity")
            install_package(source, target, verify, tuple(receipt["files_sha256"]))
        require(identity(target, job, run_id), receipt["identity"], "archived canonical identity")
        verify(target)
        if args.mode == "install":
            from experiment_delivery import register_training
            from data_root import output_root
            if source.is_relative_to(output_root()):
                register_training(source)
            elif target.is_relative_to(output_root()):
                register_training(target)
            else:
                raise ValueError("register the canonical source from its executing worktree")
        outcome = {"status": "archived" if args.mode == "install" else "verified",
                   "path": str(target), "run_id": run_id, "identity": receipt["identity"],
                   "inventory_sha256": file_sha256(args.receipt), "files": len(receipt["files_sha256"])}
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError) as exc:
        update_status(args.status_file, args.job, {"status": "archive_failed", "run_id": run_id, "reason": str(exc)})
        print(exc, file=sys.stderr)
        return 1
    if args.mode == "install":
        update_status(args.status_file, args.job, outcome)
    print(outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
