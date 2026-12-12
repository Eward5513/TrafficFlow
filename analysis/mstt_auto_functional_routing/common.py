"""Shared persistence and stage identities for one immutable AFR batch."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from uuid import uuid4

from MSTT.afr_runtime import check_mount
from MSTT.run_contract import sha256_file as sha
from data_root import code_root, xuancheng26_training_results_3s_root

NAME = "mstt_auto_functional_routing"
SPLITS = ("validation", "test")
SEEDS = tuple(range(42, 47))
BASE = "Base_TimeE"
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")

# Only stage receipts depend on code. The training manifest and identity stay immutable.
_AFR = f"analysis/{NAME}"
_SHARED = (f"{_AFR}/common.py", "data_root.py", "MSTT/afr_runtime.py", "MSTT/run_contract.py")
_SOURCES = {
    "audit": (
        f"{_AFR}/run_task.py", f"{_AFR}/plan.py",
        "MSTT/__init__.py", "MSTT/config.py", "MSTT/configs/time_decomposition/tod_jointhour.json",
        "MSTT/functional_routing.py", "MSTT/trainer.py", "MSTT/time_calendar.py", "MSTT/time_tables.py",
        "MSTT/data/dataset.py", "MSTT/data/forecast.py", "MSTT/data/graph.py", "MSTT/data/input_normalization.py",
        "MSTT/model/__init__.py", "MSTT/model/mstt.py", "MSTT/model/functional_routing.py",
        "MSTT/model/embedding.py", "MSTT/model/adaptive_embedding.py", "MSTT/model/auxiliary_gate.py",
        "MSTT/model/attention.py", "MSTT/model/rope.py", "MSTT/model/graph.py", "MSTT/model/transformer_block.py",
        "MSTT/model/ffn.py", "MSTT/model/head.py", "MSTT/model/conservation.py",
        "MSTT/utils/device.py", "MSTT/utils/losses.py", "reimplementation/stgcn/validation.py",
        "reimplementation/common/data/r_only_npz_dataset.py", "reimplementation/common/data/state_windows.py",
        "reimplementation/common/data/sampling_seeds.py", "reimplementation/common/utils/checkpoint.py",
        "reimplementation/common/utils/hashing.py",
    ),
    "cpu": (f"{_AFR}/aggregate.py", "reimplementation/common/utils/atomic_io.py"),
    "report": (f"{_AFR}/report.py", "MSTT/functional_routing.py"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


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


def implementation(stage):
    root = code_root()
    files = {name: sha(root / name) for name in sorted(_SHARED + _SOURCES[stage])}
    return dict(sha256=fingerprint(files), files=files)


def write_marker(path, stage, started, **payload):
    require(implementation(stage) == started, f"{stage} implementation changed during execution")
    # A new generation invalidates consumers even when every output byte is identical.
    write(path, dict(implementation=started, generation=uuid4().hex, **payload))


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
    if (not marker.get("generation") or marker.get("implementation") != implementation(stage)
            or marker.get("identity") != identity(job)):
        return False
    if stage == "cpu":
        # The queue checks all shard hashes in its audit pass before reaching CPU.
        audit = read(folder / "audit.json", {})
        if (not audit.get("generation") or audit.get("implementation") != implementation("audit")
                or audit.get("identity") != marker["identity"] or marker.get("audit_sha") != fingerprint(audit)):
            return False
    for item in marker["artifacts"]:
        p = folder / item["path"]
        if not p.is_file() or p.stat().st_size != item["bytes"] or sha(p) != item["sha256"]:
            return False
    return True
