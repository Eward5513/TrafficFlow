"""Shared persistence and stage identities for one immutable AFR batch."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

from MSTT.afr_runtime import check_mount
from MSTT.run_contract import sha256_file as sha
from data_root import xuancheng26_training_results_3s_root

NAME = "mstt_auto_functional_routing"
SPLITS = ("validation", "test")
SEEDS = tuple(range(42, 47))
BASE = "Base_TimeE"
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def paths(batch):
    root = xuancheng26_training_results_3s_root()
    return root / "operations" / NAME / batch, root / "audits" / NAME / batch


def read(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is not None:
            return default
        raise


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(path, value):
    check_mount(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    with tmp.open("w", encoding="utf-8") as stream:
        stream.write(value + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def csv_text(rows, fields=None, header=True):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=fields or list(dict.fromkeys(k for row in rows for k in row)) or ["status"],
                            lineterminator="\n")
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().rstrip("\n")


def identity(job):
    root = Path(job["run"])
    files = ["resolved_config.json", "best_checkpoint.pt", "training_history.json", "run_metadata.json",
             "validation_sampling_metrics.json", "test_sampling_metrics.json"]
    if job["group"] != BASE:
        files += ["best_by_loss_checkpoint.pt", "routing_init.json", "archive_acceptance.json"]
    return dict(protocol="afr_v1", task=fingerprint(job), data=job["data_sha"], samples=job["samples_sha"],
                files={key: sha(root / key) for key in files})


def artifact(path, root, **extra):
    return dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=sha(path), **extra)


def valid_marker(folder, stage, job):
    marker = read(folder / f"{stage}.json", {})
    if not marker or marker.get("identity") != identity(job):
        return False
    if stage == "cpu" and marker.get("audit_sha") != fingerprint(read(folder / "audit.json")):
        return False
    for item in marker["artifacts"]:
        p = folder / item["path"]
        if not p.is_file() or p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]:
            return False
    return True
