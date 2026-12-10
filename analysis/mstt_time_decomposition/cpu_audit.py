"""Shared CPU resolution, weight load, and the offline time audit.

``startup_check`` stops after one real validation sample. ``execute`` runs
inventory and identity on the coordinator, then three subprocess batches:
24 light processes, 24 decomposition processes, and 8 deep processes. Each
batch is started together and waited out before the next batch starts.
"""

from __future__ import annotations

import ast
import csv
import fcntl
import json
import math
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _thread_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thread_key, "1")

import torch

from analysis.mstt_time_decomposition.common import sha256_file, write_json
from analysis.mstt_time_decomposition.plan import CONTROL_EXPERIMENT, CONTROLS
from data_root import (
    bind_runtime_config,
    code_root,
    data_root,
    output_root,
    sampling_root_from_window,
    sampling_window_root,
    tmp_root,
)
from MSTT.run_time_decomposition import FREQS, GROUPS
from MSTT.time_calendar import CALENDAR, load_calendar
from reimplementation.common.data.state_windows import ALL_SP_C_CHANNELS

SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("validation", "test")
PHYSICAL = "independent_fcd_v1"
OBSERVATION = "p5_p15"
NODES = 1406
ARCHIVE_ATOL = 1e-3
FORMULA = "time-decomp-v2"
RUNS_CSV = Path(__file__).resolve().parents[1] / "mstt_tod_hourly_cpu_audit" / "tables" / "runs.csv"
LAYOUTS = {group: layout for group, layout, _experiment in GROUPS}
LAYOUTS["Control"] = "tod_dow"
EXPERIMENTS = {group: experiment for group, _layout, experiment in GROUPS}
EXPERIMENTS["Control"] = CONTROL_EXPERIMENT
_TORCH_READY = False


class AuditStop(RuntimeError):
    def __init__(
        self,
        stage: str,
        key: str = "",
        path: str = "",
        detail: str = "",
        *,
        outcomes: list | None = None,
    ) -> None:
        self.stage = stage
        self.key = key
        self.path = path
        self.detail = detail
        self.outcomes = list(outcomes or [])
        super().__init__(stage, key, path, detail)

    def __str__(self) -> str:
        return f"{self.stage} [{self.key}] {self.path}: {self.detail}"


class _CoordinatorStop(BaseException):
    """Raised when the coordinator is signalled while workers may be alive."""

    def __init__(self, signum: int) -> None:
        self.signum = int(signum)
        super().__init__(self.signum)


COORDINATOR_INTRA_THREADS = 1
STAGE_POOLS = {
    "light": {"tasks": 24, "workers": 24, "intra_threads": 5},
    "decompose": {"tasks": 24, "workers": 24, "intra_threads": 5},
    "deep": {"tasks": 8, "workers": 8, "intra_threads": 15},
}
TORCH_THREAD_RELATION = (
    "The coordinator keeps one Torch intra-op thread. Each batch starts one Python "
    "process per task and waits until every process in that batch has exited before "
    "the next batch starts. Light and decomposition launch 24 processes at 5 intra-op "
    "threads. Deep intervention launches 8 processes at 15. OMP_NUM_THREADS, "
    "MKL_NUM_THREADS, and torch.set_num_threads share that width. OpenBLAS, BLIS, "
    "NumExpr, and VECLIB stay at 1. Torch inter-op is 1. DataLoader workers stay 0."
)
_AUDIT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_AUXILIARY_THREADS = (
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_torch(threads: int) -> None:
    global _TORCH_READY
    torch.set_num_threads(max(1, int(threads)))
    if not _TORCH_READY:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        _TORCH_READY = True


def cpu_forward_batch_size(config: dict) -> int:
    """CPU deep forwards use the smaller of the saved eval batch and 8."""
    return max(1, min(int(config["eval_batch_size"]), 8))


def startup_directory() -> Path:
    return tmp_root() / "trafficflow" / "audits" / "mstt_time_decomposition_cpu_startup"


def validate_audit_id(audit_id: str) -> str:
    """Accept one ordinary directory name and reject paths."""
    text = str(audit_id or "")
    if text != text.strip() or Path(text).name != text or not _AUDIT_ID.fullmatch(text):
        raise AuditStop("environment", "", text, "audit id must be one ordinary directory name")
    return text


def audit_directory(audit_id: str, *, root: Path | None = None) -> Path:
    """Round directory under ``report/cpu2``. ``root`` defaults to the code checkout."""
    name = validate_audit_id(audit_id)
    base = code_root() if root is None else Path(root)
    return base / "analysis" / "mstt_time_decomposition" / "report" / "cpu2" / name


def fresh_audit_id(root: Path | None = None, *, today: str | None = None) -> str:
    """Next unused ``cpu2-time-decomposition-YYYYMMDD-NN`` under ``report/cpu2``."""
    base = code_root() if root is None else Path(root)
    day = today or datetime.now().strftime("%Y%m%d")
    parent = base / "analysis" / "mstt_time_decomposition" / "report" / "cpu2"
    for number in range(1, 100):
        candidate = f"cpu2-time-decomposition-{day}-{number:02d}"
        if not (parent / candidate).exists():
            return candidate
    raise AuditStop("environment", "", str(parent), f"no free audit id on {day}")


def resolve_audit_id(audit_id: str | None, *, root: Path | None = None) -> str:
    if audit_id:
        return validate_audit_id(audit_id)
    return fresh_audit_id(root)


def formal_directory(audit_id: str) -> Path:
    """Code-tree output for one formal CPU audit. Training archives stay on ``official_parent``."""
    return audit_directory(audit_id)


def git_head(root: Path) -> str:
    pointer = root / ".git"
    git_dir = pointer
    if pointer.is_file():
        line = pointer.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir:"):
            raise AuditStop("environment", "", str(pointer), f"unrecognized git pointer {line}")
        git_dir = Path(line.split(":", 1)[1].strip())
        if not git_dir.is_absolute():
            git_dir = (root / git_dir).resolve()
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref:"):
        return head
    ref = head.split(" ", 1)[1]
    search = [git_dir]
    common_file = git_dir / "commondir"
    if common_file.is_file():
        common = Path(common_file.read_text(encoding="utf-8").strip())
        if not common.is_absolute():
            common = (git_dir / common).resolve()
        search.append(common)
    for base in search:
        loose = base / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip()
        packed = base / "packed-refs"
        if not packed.is_file():
            continue
        for line in packed.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#") or line.startswith("^"):
                continue
            sha, name = line.split(" ", 1)
            if name == ref:
                return sha
    raise AuditStop("environment", "", str(git_dir / "HEAD"), f"cannot resolve {ref}")


def _npy_header(handle) -> dict:
    magic = handle.read(6)
    if magic != b"\x93NUMPY":
        raise RuntimeError("member is not an npy array")
    major, _minor = struct.unpack("BB", handle.read(2))
    if major == 1:
        length = struct.unpack("<H", handle.read(2))[0]
    else:
        length = struct.unpack("<I", handle.read(4))[0]
    return ast.literal_eval(handle.read(length).decode("latin1").strip())


def read_npy_leading(path: Path, member: str, rows: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Read the first ``rows`` of one uncompressed NPZ member. The rest stays on disk."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        if info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError(f"{path} {member} is compressed")
        with archive.open(member, "r") as handle:
            header = _npy_header(handle)
            if header.get("fortran_order"):
                raise RuntimeError(f"{path} {member} is fortran-ordered")
            shape = tuple(int(value) for value in header["shape"])
            dtype = np.dtype(header["descr"])
            if not shape:
                take = 1
                out_shape: tuple[int, ...] = ()
            else:
                if rows < 1 or rows > int(shape[0]):
                    raise RuntimeError(f"{path} {member} cannot take {rows} rows from {shape}")
                rest = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
                take = int(rows) * rest
                if len(shape) == 1 and rows == 1:
                    out_shape = ()
                elif len(shape) == 1:
                    out_shape = (rows,)
                elif rows == 1:
                    out_shape = shape[1:]
                else:
                    out_shape = (rows, *shape[1:])
            blob = handle.read(take * dtype.itemsize)
    if len(blob) != take * dtype.itemsize:
        raise RuntimeError(f"{path} {member} ended before {rows} rows")
    array = np.frombuffer(blob, dtype=dtype).copy().reshape(out_shape)
    return array, shape


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _try_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)


def official_parent(frequency: str, experiment: str) -> Path:
    dataset = f"variable_{frequency}_p5_p15"
    return (
        output_root()
        / "xuancheng26/training_results_3s/datasets"
        / dataset
        / f"physical_{PHYSICAL}/MSTT/in_all_sp_c__out_all/{OBSERVATION}"
        / experiment
        / "seed_42"
    )


def _children(parent: Path) -> list[Path]:
    if not parent.is_dir():
        return []
    return sorted(path for path in parent.iterdir() if path.is_dir())


def _source_jobs(path: Path | None) -> tuple[dict | None, list[dict]]:
    if path is None:
        return None, []
    body, error = _try_json(path)
    if error or not isinstance(body, dict):
        return None, [{
            "key": "*",
            "path": str(path),
            "finding": "source state is unreadable",
            "reason": error or "state.json is not an object",
        }]
    jobs = {}
    gaps = []
    for job in body.get("jobs") or []:
        if not isinstance(job, dict):
            continue
        group, frequency = job.get("group"), job.get("frequency")
        if group not in LAYOUTS or frequency not in FREQS or group == "Control":
            continue
        key = f"{group}|{frequency}"
        if key in jobs:
            gaps.append({
                "key": key,
                "path": str(path),
                "finding": "source state lists more than one job",
                "reason": f"run ids {jobs[key].get('run_id')} and {job.get('run_id')}",
            })
            continue
        jobs[key] = job
    return jobs, gaps


def _recorded_control_sha() -> dict[str, str]:
    found = {}
    if not RUNS_CSV.is_file():
        return found
    with RUNS_CSV.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            run_id = str(row.get("run_id") or "")
            if run_id in CONTROLS.values():
                found[run_id] = str(row.get("checkpoint_sha256") or "")
    return found


def _history_ok(path: Path) -> tuple[bool, str]:
    body, error = _try_json(path)
    if error or not isinstance(body, list):
        return False, error or "training_history.json is not a list"
    epochs = [int(row["epoch"]) for row in body if isinstance(row, dict) and "epoch" in row]
    if epochs != list(range(100)):
        return False, f"history epochs are {epochs[:3]}...{epochs[-3:]} ({len(epochs)} rows), expected 0..99"
    return True, "epochs 0..99"


def _prediction_files(prediction_root: Path) -> tuple[list[str], list[str]]:
    present, missing = [], []
    for seed in SEEDS:
        for split in SPLITS:
            path = prediction_root / f"seed_{seed}" / f"{split}.npz"
            (present if path.is_file() else missing).append(str(path))
    return present, missing


def _identity_sidecars(run_dir: Path) -> tuple[str | None, list[str]]:
    shas = []
    missing = []
    for seed in SEEDS:
        for split in SPLITS:
            path = run_dir / "predictions" / f"seed_{seed}" / f"{split}.identity.json"
            if not path.is_file():
                missing.append(str(path))
                continue
            body, error = _try_json(path)
            if error or not isinstance(body, dict) or not body.get("checkpoint_sha256"):
                missing.append(f"{path}: {error or 'no checkpoint_sha256'}")
                continue
            shas.append(str(body["checkpoint_sha256"]))
    if missing:
        return None, missing
    unique = set(shas)
    if len(unique) != 1:
        return None, [f"identity sidecars disagree: {sorted(unique)}"]
    return shas[0], []


def _inspect(group: str, frequency: str, run_dir: Path, *, explicit: bool, recorded_sha: str) -> tuple[dict, list[dict]]:
    key = f"{group}|{frequency}"
    reasons = []
    config, error = _try_json(run_dir / "resolved_config.json")
    meta, meta_error = _try_json(run_dir / "run_metadata.json")
    if error or not isinstance(config, dict):
        reasons.append(f"resolved_config.json: {error or 'not an object'}")
        config = {}
    if meta_error or not isinstance(meta, dict):
        reasons.append(f"run_metadata.json: {meta_error or 'not an object'}")
        meta = {}
    layout = str(config.get("time_layout") or "tod_dow")
    if layout != LAYOUTS[group]:
        reasons.append(f"time_layout {layout} != {LAYOUTS[group]}")
    if str(config.get("experiment_id") or "") != EXPERIMENTS[group]:
        reasons.append(f"experiment_id {config.get('experiment_id')} != {EXPERIMENTS[group]}")
    if str(config.get("dataset_id") or "") != f"variable_{frequency}_p5_p15":
        reasons.append(f"dataset_id {config.get('dataset_id')}")
    if str(config.get("task") or "") != "AllSpC2All" or str(config.get("penetration") or "") != OBSERVATION:
        reasons.append(f"task/penetration {config.get('task')}/{config.get('penetration')}")
    if str(config.get("physical_definition_version") or "") != PHYSICAL:
        reasons.append(f"physical_definition_version {config.get('physical_definition_version')}")
    if int(config.get("model_seed") or config.get("seed") or -1) != 42 or int(config.get("train_sampling_seed") or -1) != 42:
        reasons.append("model or train sampling seed is not 42")
    if [int(item) for item in config.get("evaluation_sampling_seeds") or []] != list(SEEDS):
        reasons.append(f"evaluation seeds {config.get('evaluation_sampling_seeds')}")
    if int(config.get("epochs") or 0) != 100 or config.get("early_stop_patience") is not None:
        reasons.append(f"epochs {config.get('epochs')} early_stop_patience {config.get('early_stop_patience')}")
    if str(config.get("run_id") or run_dir.name) != run_dir.name:
        reasons.append(f"config run_id {config.get('run_id')} != directory {run_dir.name}")
    if meta.get("status") != "completed" or int(meta.get("epochs_in_history") or 0) != 100 or meta.get("early_stopped") is not False:
        reasons.append(
            f"metadata status={meta.get('status')} epochs={meta.get('epochs_in_history')} early_stopped={meta.get('early_stopped')}"
        )
    if str(meta.get("run_id") or run_dir.name) != run_dir.name:
        reasons.append(f"metadata run_id {meta.get('run_id')}")
    history_ok, history_reason = _history_ok(run_dir / "training_history.json")
    if not history_ok:
        reasons.append(history_reason)
    comparison, comparison_error = _try_json(run_dir / "checkpoint_comparison.json")
    if comparison_error or not isinstance(comparison, dict) or comparison.get("status") != "complete":
        reasons.append(f"checkpoint_comparison: {comparison_error or comparison}")
        comparison = comparison if isinstance(comparison, dict) else {}
    summary, summary_error = _try_json(run_dir / "monitoring" / "summary.json")
    if summary_error or not isinstance(summary, dict) or summary.get("status") != "completed" or summary.get("associations_written") is not True:
        reasons.append(f"monitoring/summary.json: {summary_error or summary}")
    missing_files = [name for name in (
        "best_checkpoint.pt", "best_by_loss_checkpoint.pt", "training_finished.json", "archive_acceptance.json",
    ) if not (run_dir / name).is_file()]
    _present, missing_predictions = _prediction_files(run_dir / "predictions")
    if missing_predictions:
        reasons.append("missing prediction archives: " + ", ".join(missing_predictions))
    contract = "chunked_monitor_v1"
    legacy = []
    archived_sha = None
    if group == "Control":
        contract = "legacy"
        for name in ("training_finished.json", "archive_acceptance.json"):
            if name in missing_files:
                legacy.append(f"{name} is absent; formal check reads prediction fields, row counts, and window indexes, and compares best_checkpoint.pt to {RUNS_CSV.name}")
                missing_files.remove(name)
        sidecar_sha, sidecar_gaps = _identity_sidecars(run_dir)
        if sidecar_sha is None:
            legacy.append("prediction identity sidecars are absent; the new chunked_monitor_v1 contract is not claimed")
        else:
            archived_sha = sidecar_sha
        if not recorded_sha:
            legacy.append(f"{RUNS_CSV.name} has no sha256 for {run_dir.name}")
    else:
        if missing_files:
            reasons.append("missing files: " + ", ".join(missing_files))
        acceptance, acceptance_error = _try_json(run_dir / "archive_acceptance.json")
        if acceptance_error or not isinstance(acceptance, dict) or acceptance.get("status") != "ok" or acceptance.get("protocol") != "chunked_monitor_v1":
            reasons.append(f"archive_acceptance: {acceptance_error or acceptance}")
        elif [int(item) for item in acceptance.get("seeds") or []] != list(SEEDS):
            reasons.append(f"archive seeds {acceptance.get('seeds')}")
        else:
            archived_sha = str(acceptance.get("checkpoint_sha256") or "")
        sidecar_sha, sidecar_gaps = _identity_sidecars(run_dir)
        if sidecar_gaps:
            reasons.append("identity sidecars: " + "; ".join(sidecar_gaps))
        elif archived_sha and sidecar_sha != archived_sha:
            reasons.append(f"identity sidecar sha {sidecar_sha} != archive_acceptance {archived_sha}")
    if missing_files and group == "Control":
        reasons.append("missing files: " + ", ".join(missing_files))
    same_epoch = bool(comparison.get("same_epoch")) if isinstance(comparison, dict) else False
    by_loss_root = run_dir / "by_loss" / "predictions"
    _by_loss_present, by_loss_missing = _prediction_files(by_loss_root)
    if not same_epoch and by_loss_missing:
        reasons.append("checkpoints differ by epoch and by_loss predictions are missing: " + ", ".join(by_loss_missing))
    record = {
        "key": key,
        "group": group,
        "frequency": frequency,
        "layout": LAYOUTS[group],
        "experiment_id": EXPERIMENTS[group],
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "status": "located" if not reasons else "rejected",
        "contract": contract,
        "new_contract_passed": contract == "chunked_monitor_v1" and not reasons,
        "legacy_notes": legacy,
        "explicit_source": explicit,
        "archived_checkpoint_sha256": archived_sha,
        "recorded_checkpoint_sha256": recorded_sha or None,
        "recorded_sha_source": str(RUNS_CSV) if recorded_sha else None,
        "same_epoch": same_epoch,
        "by_loss_prediction_reuse": "root archives" if same_epoch else str(by_loss_root),
        "reasons": reasons,
    }
    gaps = [{
        "key": key,
        "path": str(run_dir),
        "finding": reason,
        "reason": reason,
    } for reason in reasons]
    return record, gaps


def locate_runs(source_state: str | None) -> tuple[list[dict], list[dict], str | None]:
    explicit = Path(source_state) if source_state else None
    if explicit is None:
        candidate = tmp_root() / "trafficflow" / "control" / "mstt_time_decomposition" / "state.json"
        if candidate.is_file():
            explicit = candidate
    jobs, gaps = _source_jobs(explicit)
    recorded = _recorded_control_sha()
    records = []
    keys = [(group, frequency) for group, _layout, _experiment in GROUPS for frequency in FREQS]
    keys.extend(("Control", frequency) for frequency in FREQS)
    for group, frequency in keys:
        key = f"{group}|{frequency}"
        parent = official_parent(frequency, EXPERIMENTS[group])
        children = _children(parent)
        names = [path.name for path in children]
        if group == "Control":
            run_id = CONTROLS[frequency]
            chosen = parent / run_id
            explicit_source = True
            if not chosen.is_dir():
                gaps.append({
                    "key": key, "path": str(parent), "finding": "named control run is absent",
                    "reason": f"expected direct child {run_id}; found {names}",
                })
                records.append({
                    "key": key, "group": group, "frequency": frequency, "status": "missing",
                    "run_dir": str(chosen), "run_id": run_id, "reasons": ["absent"],
                })
                continue
            record, found = _inspect(group, frequency, chosen, explicit=True, recorded_sha=recorded.get(run_id, ""))
            record["other_directories"] = [name for name in names if name != run_id]
            records.append(record)
            gaps.extend(found)
            continue
        source_job = None if jobs is None else jobs.get(key)
        if jobs is not None and source_job is None:
            gaps.append({
                "key": key, "path": str(explicit), "finding": "source state has no job",
                "reason": "A–E jobs must name the run id; the directory listing was not used",
            })
            records.append({"key": key, "group": group, "frequency": frequency, "status": "missing", "reasons": ["no source job"]})
            continue
        if source_job is not None:
            run_id = str(source_job.get("run_id") or "")
            chosen = parent / run_id
            if not run_id or not chosen.is_dir():
                gaps.append({
                    "key": key, "path": str(parent), "finding": "source run_id is not a direct child",
                    "reason": f"run_id {run_id}; found {names}",
                })
                records.append({
                    "key": key, "group": group, "frequency": frequency, "status": "missing",
                    "run_id": run_id, "reasons": ["source run_id is absent"],
                })
                continue
            record, found = _inspect(group, frequency, chosen, explicit=True, recorded_sha="")
            record["source_run_dir"] = source_job.get("run_dir")
            record["other_directories"] = [name for name in names if name != run_id]
            records.append(record)
            gaps.extend(found)
            continue
        if len(children) != 1:
            gaps.append({
                "key": key, "path": str(parent),
                "finding": "parent does not have exactly one direct run directory",
                "reason": f"found {names or 'no directory'}",
            })
            records.append({
                "key": key, "group": group, "frequency": frequency,
                "status": "conflict" if len(children) > 1 else "missing",
                "candidates": names, "reasons": ["ambiguous or absent"],
            })
            continue
        record, found = _inspect(group, frequency, children[0], explicit=False, recorded_sha="")
        records.append(record)
        gaps.extend(found)
    return records, gaps, None if explicit is None else str(explicit)


def _window_root(frequency: str) -> Path:
    dataset = data_root() / "xuancheng26/training_data_3s/datasets" / f"variable_{frequency}_p5_p15"
    return dataset / "sampling_seeds" / "seed_42" / "flow" / "window_data"


def inspect_data() -> tuple[dict, list[dict]]:
    gaps = []
    calendar_ok = CALENDAR.is_file()
    if not calendar_ok:
        gaps.append({"key": "calendar", "path": str(CALENDAR), "finding": "calendar is absent", "reason": "arranged_rest cannot be resolved"})
    graph = data_root() / "xuancheng26/training_data_3s/graph/r_graph.npz"
    nodes = data_root() / "xuancheng26/training_data_3s/graph/r_nodes.csv"
    shared_nodes = data_root() / "xuancheng26/training_data_3s/shared/node_mapping.csv"
    for path, label in ((graph, "graph"), (nodes, "r_nodes"), (shared_nodes, "shared node mapping")):
        if not path.is_file():
            gaps.append({"key": label, "path": str(path), "finding": "required data file is absent", "reason": label})
    frequencies = {}
    support = {}
    calendar = load_calendar() if calendar_ok else {}
    for frequency in FREQS:
        dataset = data_root() / "xuancheng26/training_data_3s/datasets" / f"variable_{frequency}_p5_p15"
        window = _window_root(frequency)
        files = {
            "dataset": dataset,
            "window": window,
            "split_manifest": window / "split_manifest.json",
            "state_normalization": window / "state_normalization.json",
            "all_sp_c_normalization": dataset / "all_sp_c_normalization.json",
            "node_mapping": window / "node_mapping.csv",
        }
        missing = [name for name, path in files.items() if name != "dataset" and name != "window" and not path.is_file()]
        if not dataset.is_dir():
            missing.append("dataset")
        if not window.is_dir():
            missing.append("window")
        if missing:
            gaps.append({
                "key": frequency, "path": str(window), "finding": "frequency data is incomplete",
                "reason": ", ".join(missing),
            })
        train_days = None
        if files["split_manifest"].is_file() and calendar:
            manifest = _load_json(files["split_manifest"])
            dates = [str(item) for item in manifest.get("train") or []]
            rest = 0
            for date in dates:
                row = calendar.get(date)
                if row is None:
                    gaps.append({"key": frequency, "path": str(files["split_manifest"]), "finding": f"train date {date} is not in the calendar", "reason": "calendar"})
                    continue
                rest += int(row["arranged_rest"])
            train_days = len(dates)
            support[frequency] = {"train_days": train_days, "arranged_rest": rest, "arranged_work": train_days - rest}
        frequencies[frequency] = {
            "paths": {name: str(path) for name, path in files.items()},
            "missing": missing,
            "train_days": train_days,
        }
    return {
        "graph": str(graph),
        "r_nodes": str(nodes),
        "shared_node_mapping": str(shared_nodes),
        "calendar": str(CALENDAR),
        "frequencies": frequencies,
        "training_support": support,
    }, gaps


def _plan() -> dict:
    return {
        "identity": 1,
        "light": 24,
        "decompose": 24,
        "select": 1,
        "deep": 8,
        "report": 1,
        "executed": False,
    }


def _select_forward(records: list[dict]) -> tuple[dict | None, bool]:
    by_key = {row["key"]: row for row in records}
    primary = by_key.get("A|30min")
    if primary and primary.get("status") == "located":
        return primary, False
    for group, _layout, _experiment in GROUPS:
        for frequency in FREQS:
            row = by_key.get(f"{group}|{frequency}")
            if row and row.get("status") == "located":
                return row, True
    return None, False


def cpu_config(raw: dict) -> dict:
    config = dict(raw)
    bind_runtime_config(config)
    config["device"] = "cpu"
    config["amp"] = "none"
    config["allow_tf32"] = False
    config["num_workers"] = 0
    return config


def load_cpu_model(run_dir: Path):
    """Build the saved run on CPU with no split opened and load the main checkpoint."""
    from MSTT.trainer import TaskRun, load_checkpoint

    config = cpu_config(_load_json(run_dir / "resolved_config.json"))
    run = TaskRun(
        config,
        task=str(config["task"]),
        rate=str(config["penetration"]),
        output_root=Path(config["output_root"]),
        splits=(),
    )
    model = run.build_model()
    payload = load_checkpoint(run_dir / "best_checkpoint.pt", map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return run, model, payload


def _first_window(frequency: str) -> dict:
    window = _window_root(frequency)
    manifest = _load_json(window / "split_manifest.json")
    dates = [str(item) for item in manifest["validation"]]
    calendar = load_calendar()
    prior = 0
    chosen = None
    for date in dates:
        x_path = window / OBSERVATION / "validation" / date / "all_sp_c.npz"
        y_path = window / OBSERVATION / "validation" / date / "all.npz"
        if x_path.is_file() and y_path.is_file():
            chosen = (date, x_path, y_path, prior)
            break
        if x_path.is_file():
            _row, shape = read_npy_leading(x_path, "x.npy", 1)
            prior += int(shape[0])
            del _row
    if chosen is None:
        raise AuditStop("sample", f"validation/{frequency}", str(window), "no validation day has both all_sp_c.npz and all.npz")
    date, x_path, y_path, sample_index = chosen
    x, x_shape = read_npy_leading(x_path, "x.npy", 1)
    x_raw, _raw_shape = read_npy_leading(x_path, "x_raw.npy", 1)
    _channel_row, channel_shape = read_npy_leading(x_path, "channels.npy", 1)
    channels, _unused_shape = read_npy_leading(x_path, "channels.npy", int(channel_shape[0]))
    del _channel_row, _unused_shape
    y, y_shape = read_npy_leading(y_path, "y.npy", 1)
    y_raw, _y_raw_shape = read_npy_leading(y_path, "y_raw.npy", 1)
    start, _start_shape = read_npy_leading(y_path, "window_start_slot.npy", 1)
    target, _target_shape = read_npy_leading(y_path, "target_slot.npy", 1)
    day_index, _day_shape = read_npy_leading(y_path, "day_index.npy", 1)
    x_start, _ = read_npy_leading(x_path, "window_start_slot.npy", 1)
    x_target, _ = read_npy_leading(x_path, "target_slot.npy", 1)
    names = tuple(str(item) for item in np.asarray(channels).tolist())
    if names != tuple(ALL_SP_C_CHANNELS):
        raise AuditStop("sample", date, str(x_path), f"channels {names} != {tuple(ALL_SP_C_CHANNELS)}")
    if tuple(x.shape) != (12, NODES, 6) or tuple(x_raw.shape) != (12, NODES, 6) or int(x_shape[0]) < 1:
        raise AuditStop("sample", date, str(x_path), f"x shape {tuple(x.shape)} full {x_shape}")
    if tuple(y.shape) != (1, NODES, 4) or tuple(y_raw.shape) != (1, NODES, 4):
        raise AuditStop("sample", date, str(y_path), f"y shape {tuple(y.shape)} full {y_shape}")
    if int(start) != int(x_start) or int(target) != int(x_target):
        raise AuditStop("sample", date, str(y_path), "input and target slots differ")
    if int(target) != int(start) + 11:
        raise AuditStop("sample", date, str(y_path), f"target_slot {int(target)} != window_start_slot {int(start)} + 11")
    row = calendar.get(date)
    if row is None:
        raise AuditStop("sample", date, str(CALENDAR), "date is not in the calendar")
    weekday = datetime.strptime(date, "%Y_%m_%d").weekday()
    if int(row["dow"]) != weekday or int(day_index) % 7 != int(row["dow"]):
        raise AuditStop("sample", date, str(y_path), f"day_index {int(day_index)} does not match calendar dow {row['dow']}")
    from reimplementation.common.data.r_only_npz_dataset import invert_target
    from reimplementation.common.data.state_windows import read_all_sp_c_input_scaler, read_state_target_scaler

    in_mean, in_std = read_all_sp_c_input_scaler(window, OBSERVATION)
    recovered_x = np.asarray(x, dtype=np.float64) * in_std + in_mean
    if float(np.max(np.abs(recovered_x - np.asarray(x_raw, dtype=np.float64)))) > ARCHIVE_ATOL:
        raise AuditStop("sample", date, str(x_path), "x is not the all_sp_c z-score of x_raw")
    mean_y, std_y = read_state_target_scaler(window, "all")
    recovered_y = np.asarray(invert_target(y, mean_y, std_y), dtype=np.float64)
    if float(np.max(np.abs(recovered_y - np.asarray(y_raw, dtype=np.float64)))) > ARCHIVE_ATOL:
        raise AuditStop("sample", date, str(y_path), "y does not invert to y_raw with the train scaler")
    day_type = int(row["arranged_rest"])
    batch = {
        "x": torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0),
        "x_raw": torch.from_numpy(np.asarray(x_raw, dtype=np.float32)).unsqueeze(0),
        "y": torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(0),
        "y_raw": torch.from_numpy(np.asarray(y_raw, dtype=np.float32)).unsqueeze(0),
        "day_index": torch.tensor([int(day_index)], dtype=torch.int64),
        "window_start_slot": torch.tensor([int(start)], dtype=torch.int64),
        "target_slot": torch.tensor([int(target)], dtype=torch.int64),
        "sample_index": torch.tensor([int(sample_index)], dtype=torch.int64),
        "day_type": torch.tensor([day_type], dtype=torch.int64),
    }
    return {
        "date": date,
        "day_type": day_type,
        "day_type_source": "arranged_rest",
        "window_start_slot": int(start),
        "target_slot": int(target),
        "sample_index": int(sample_index),
        "day_index": int(day_index),
        "x_path": str(x_path),
        "y_path": str(y_path),
        "batch": batch,
    }


def _forward_once(run, model, batch) -> dict:
    from MSTT.model.conservation import conservation_residual
    from MSTT.trainer import move_batch, predict_with_aux

    moved = move_batch(batch, run.device)
    with torch.inference_mode():
        outputs = predict_with_aux(model, moved, amp="none", device=run.device)
    final = outputs.get("final_pred")
    raw = outputs.get("raw_pred")
    if final is None or raw is None:
        raise AuditStop("forward", "", "", f"predict_with_aux keys {sorted(outputs)}")
    if tuple(final.shape) != (1, 1, NODES, 4) or tuple(raw.shape) != (1, 1, NODES, 4):
        raise AuditStop("forward", "", "", f"final {tuple(final.shape)} raw {tuple(raw.shape)}")
    devices = {}
    finite = True
    for name, value in outputs.items():
        if not torch.is_tensor(value):
            continue
        devices[name] = str(value.device)
        if value.device.type != "cpu" or not torch.isfinite(value).all():
            finite = False
    if not finite:
        raise AuditStop("forward", "", "", f"non-finite or non-cpu outputs {devices}")
    physical = run.criterion.denormalize(final)
    raw_physical = run.criterion.denormalize(raw)
    final_residual = conservation_residual(physical)
    raw_residual = conservation_residual(raw_physical)
    return {
        "fields": sorted(outputs),
        "shapes": {name: list(value.shape) for name, value in outputs.items() if torch.is_tensor(value)},
        "input_shape": list(moved["x"].shape),
        "target_shape": list(moved["y"].shape),
        "devices": devices,
        "finite": True,
        "conservation_residual_max_abs": {
            "final": float(final_residual.abs().max()),
            "raw": float(raw_residual.abs().max()),
        },
    }


def _environment(threads: int) -> dict:
    cwd = Path.cwd().resolve()
    root = code_root()
    if cwd != root:
        raise AuditStop("environment", "", str(cwd), f"cwd is not the code root {root}")
    configure_torch(threads)
    info = {
        "hostname": socket.gethostname(),
        "cwd": str(cwd),
        "worktree": str(root),
        "head": git_head(root),
        "python": __import__("sys").executable,
        "roots": {
            "TRAFFICFLOW_CODE_ROOT": str(root),
            "TRAFFICFLOW_DATA_ROOT": str(data_root()),
            "TRAFFICFLOW_OUTPUT_ROOT": str(output_root()),
            "TRAFFICFLOW_TMP_ROOT": str(tmp_root()),
        },
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": int(torch.get_num_threads()),
    }
    if info["cuda_available"]:
        raise AuditStop("environment", "", "", "CUDA is visible after CUDA_VISIBLE_DEVICES was cleared")
    probe = startup_directory()
    probe.mkdir(parents=True, exist_ok=True)
    token = probe / f".write_probe.{os.getpid()}"
    token.write_text("ok", encoding="utf-8")
    token.unlink()
    import numpy  # noqa: F401
    if int(threads) == COORDINATOR_INTRA_THREADS:
        _assert_coordinator_threads()
    return info


def startup_check(args) -> int:
    receipt = {
        "status": "failed",
        "mode": "startup-check",
        "plan": _plan(),
        "forward_calls": 0,
        "samples": 0,
    }
    code = 1
    stage = "environment"
    try:
        receipt.update(_environment(1))
        stage = "inventory"
        records, gaps, source = locate_runs(getattr(args, "source_state", None))
        data, data_gaps = inspect_data()
        gaps.extend(data_gaps)
        located = [row for row in records if row.get("status") == "located"]
        coverage_ok = len(located) == 24 and not gaps
        receipt.update({
            "source_state": source,
            "runs": records,
            "gaps": gaps,
            "located": len(located),
            "coverage_ok": coverage_ok,
            "data": data,
        })
        chosen, substituted = _select_forward(records)
        if chosen is None:
            raise AuditStop("forward", "A|30min", "", "no uniquely located A–E run is available for the diagnostic forward")
        stage = "checkpoint"
        run_dir = Path(chosen["run_dir"])
        checkpoint = run_dir / "best_checkpoint.pt"
        digest = sha256_file(checkpoint)
        archived = chosen.get("archived_checkpoint_sha256")
        if archived and digest != archived:
            raise AuditStop("checkpoint", chosen["key"], str(checkpoint), f"sha256 {digest} != archived {archived}")
        stage = "sample"
        sample = _first_window(str(chosen["frequency"]))
        if chosen["group"] != "Control" and "day_type" not in sample["batch"]:
            raise AuditStop("sample", chosen["key"], sample["x_path"], "day_type was not attached")
        stage = "forward"
        run, model, _payload = load_cpu_model(run_dir)
        if str(run.device) != "cpu":
            raise AuditStop("forward", chosen["key"], str(run_dir), f"device is {run.device}")
        detail = _forward_once(run, model, sample["batch"])
        receipt["forward_calls"] = 1
        receipt["samples"] = 1
        receipt["forward"] = {
            "group": chosen["group"],
            "frequency": chosen["frequency"],
            "run_id": chosen["run_id"],
            "run_dir": str(run_dir),
            "split": "validation",
            "sampling_seed": 42,
            "batch": 1,
            "substituted": substituted,
            "substitution_reason": None if not substituted else "A|30min was not a uniquely located run",
            "checkpoint_sha256": digest,
            "archived_checkpoint_sha256": archived,
            "sha_match": True if archived else None,
            **{key: value for key, value in sample.items() if key != "batch"},
            **detail,
        }
        if coverage_ok and not substituted:
            receipt["status"] = "passed"
            code = 0
        else:
            receipt["status"] = "failed"
            receipt["failure"] = {
                "stage": "coverage",
                "detail": "inventory is not complete, so the forward is diagnostic only",
            }
    except AuditStop as exc:
        receipt["status"] = "failed"
        receipt["failure"] = {"stage": exc.stage, "key": exc.key, "path": exc.path, "detail": exc.detail}
    except Exception as exc:  # noqa: BLE001
        receipt["status"] = "failed"
        receipt["failure"] = {"stage": stage, "key": "", "path": "", "detail": f"{type(exc).__name__}: {exc}"}
    path = startup_directory() / "startup_check.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, receipt)
    except OSError as exc:
        print(f"startup receipt failed: {exc}", flush=True)
        return 1
    if code == 0 and receipt.get("forward_calls") == 1 and receipt.get("samples") == 1:
        print("STARTUP_CHECK_OK", flush=True)
        print(str(path), flush=True)
        return 0
    failure = receipt.get("failure") or {}
    print(
        f"STARTUP_CHECK_FAILED stage={failure.get('stage', stage)} key={failure.get('key', '')} "
        f"path={failure.get('path', '')} detail={failure.get('detail', '')}",
        flush=True,
    )
    print(str(path), flush=True)
    return code


def _projection(records: list[dict]) -> dict:
    return {
        "kind": "mstt_time_decomposition_cpu_projection",
        "note": "Local run directories for this audit. This file is not the training queue state.",
        "jobs": [
            {
                "key": row["key"],
                "group": row["group"],
                "frequency": row["frequency"],
                "run_id": row.get("run_id"),
                "run_dir": row.get("run_dir"),
                "status": "completed" if row.get("status") == "located" else row.get("status"),
                "accepted": row.get("status") == "located",
            }
            for row in records
        ],
    }


def _running_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    from MSTT.utils.conservation_evaluation import _RunningMoments

    pred = np.asarray(pred)
    true = np.asarray(true)
    if pred.shape != true.shape:
        raise AuditStop("light", "", "", f"prediction {pred.shape} != target {true.shape}")
    overall = _RunningMoments()
    overall.add(pred, true)
    metrics = overall.as_metrics()
    names = ("inflow", "outflow", "accumulation_start", "accumulation_end")
    if int(pred.shape[-1]) == 4:
        for index, name in enumerate(names):
            box = _RunningMoments()
            box.add(pred[..., index], true[..., index])
            for key, value in box.as_metrics().items():
                metrics[f"{name}_{key}"] = value
    return {key: float(value) for key, value in metrics.items()}


def _as_nodes(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 4 and int(array.shape[1]) == 1:
        array = array[:, 0]
    if array.ndim != 3 or int(array.shape[-1]) != 4 or int(array.shape[1]) != NODES:
        raise AuditStop("light", "", "", f"expected [samples, {NODES}, 4], got {array.shape}")
    return array


def _stratum(error: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict:
    error = np.asarray(error)
    true = np.asarray(true)
    mask = np.asarray(mask)
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if mask.shape != error.shape and not (mask.ndim == 1 and error.ndim == 2 and mask.shape[0] == error.shape[0]):
        raise AuditStop("light", "", "", f"stratum mask {mask.shape} does not match error {error.shape}")
    chosen_error = error[mask]
    chosen_true = true[mask]
    count = int(chosen_error.size)
    return {
        "count": count,
        "abs": float(np.abs(chosen_error).sum()) if count else 0.0,
        "true_abs": float(np.abs(chosen_true).sum()) if count else 0.0,
        "mae": float(np.mean(np.abs(chosen_error))) if count else None,
    }


def _score_arrays(pred, true, raw, slots, starts, dates, calendar, classes, zero) -> dict:
    from MSTT.model.conservation import conservation_residual

    pred = _as_nodes(pred)
    true = _as_nodes(true)
    metrics = _running_metrics(pred, true)
    raw_metrics = None
    if raw is not None:
        raw = _as_nodes(raw)
        raw_metrics = _running_metrics(raw, true)
        metrics["raw_inflow_mae"] = raw_metrics["inflow_mae"]
        metrics["projected_minus_raw_inflow_mae"] = float(metrics["inflow_mae"] - raw_metrics["inflow_mae"])
    slots = np.asarray(slots).reshape(-1)
    starts = np.asarray(starts).reshape(-1)
    if slots.shape[0] != pred.shape[0] or starts.shape[0] != pred.shape[0]:
        raise AuditStop("light", "", "", "slot vector does not match the prediction rows")
    day_ids = np.concatenate([[0], np.cumsum(starts[1:] <= starts[:-1])]).astype(np.int64)
    if int(day_ids.max()) + 1 != len(dates):
        raise AuditStop("light", "", "", f"{int(day_ids.max()) + 1} window days != {len(dates)} manifest dates")
    inflow_error = np.abs(pred[..., 0] - true[..., 0])
    inflow_true = true[..., 0]
    hour = slots // 12
    pieces = {
        "morning": _stratum(inflow_error, inflow_true, (hour >= 7) & (hour < 9)),
        "evening": _stratum(inflow_error, inflow_true, (hour >= 17) & (hour < 19)),
        "hour_boundary": _stratum(inflow_error, inflow_true, (slots % 12) <= 1),
    }
    by_date = {}
    by_day_type = {0: [], 1: []}
    for index, date in enumerate(dates):
        mask = day_ids == index
        by_date[date] = _stratum(inflow_error, inflow_true, mask)
        kind = int(calendar[date]["arranged_rest"])
        by_day_type[kind].append(mask)
    pieces["by_date"] = by_date
    pieces["day_type"] = {
        str(kind): _stratum(inflow_error, inflow_true, np.logical_or.reduce(masks) if masks else np.zeros(pred.shape[0], dtype=bool))
        for kind, masks in by_day_type.items()
    }
    if classes is not None:
        pieces["road_group"] = {
            str(class_id): _stratum(inflow_error, inflow_true, np.broadcast_to(classes == class_id, inflow_error.shape))
            for class_id in sorted(set(int(item) for item in np.asarray(classes).tolist()))
        }
    if zero is not None:
        pieces["observation_zero"] = _stratum(inflow_error, inflow_true, zero)
        pieces["observation_nonzero"] = _stratum(inflow_error, inflow_true, ~zero)
    final_residual = conservation_residual(torch.from_numpy(np.ascontiguousarray(pred)))
    metrics["conservation_residual_mean_abs"] = float(final_residual.abs().mean())
    if raw is not None:
        raw_residual = conservation_residual(torch.from_numpy(np.ascontiguousarray(raw)))
        metrics["raw_conservation_residual_mean_abs"] = float(raw_residual.abs().mean())
    return {"metrics": metrics, "strata": pieces, "count": int(pred.shape[0])}


def _observation_zero(window: Path, split: str, seed: int, dates: list[str], day_ids: np.ndarray) -> np.ndarray:
    channel = ALL_SP_C_CHANNELS.index("speed_observation_count")
    zero = np.zeros((int(day_ids.shape[0]), NODES), dtype=bool)
    root = sampling_window_root(sampling_root_from_window(window), seed)
    for index, date in enumerate(dates):
        path = root / OBSERVATION / split / date / "all_sp_c.npz"
        rows = np.flatnonzero(day_ids == index)
        with np.load(path) as handle:
            observed = np.asarray(handle["x_raw"][:, -1, :, channel])
        if observed.shape != (rows.shape[0], NODES):
            raise AuditStop("light", f"{split}/seed_{seed}", str(path), f"observation rows {observed.shape} != {rows.shape[0]}")
        zero[rows] = observed == 0
    return zero


def _score_archive(run_dir: Path, frequency: str, split: str, seed: int, calendar, classes) -> dict:
    path = run_dir / "predictions" / f"seed_{seed}" / f"{split}.npz"
    if not path.is_file():
        raise AuditStop("light", f"{split}/seed_{seed}", str(path), "archived prediction is absent")
    with np.load(path) as handle:
        names = set(handle.files)
        required = {"pred_raw", "y_raw", "window_start_slot", "target_slot", "sample_index"}
        missing = sorted(required - names)
        if missing:
            raise AuditStop("light", f"{split}/seed_{seed}", str(path), f"missing fields {missing}")
        # pred_raw is the physical projected output. raw_pred_physical is the pre-projection output.
        pred = np.array(handle["pred_raw"], copy=True)
        true = np.array(handle["y_raw"], copy=True)
        raw = np.array(handle["raw_pred_physical"], copy=True) if "raw_pred_physical" in names else None
        starts = np.array(handle["window_start_slot"], copy=True).reshape(-1)
        slots = np.array(handle["target_slot"], copy=True).reshape(-1)
        sample_index = np.array(handle["sample_index"], copy=True).reshape(-1)
    if not np.array_equal(sample_index, np.arange(sample_index.shape[0])):
        raise AuditStop("light", f"{split}/seed_{seed}", str(path), "sample_index is not the manifest window order")
    manifest = _load_json(_window_root(frequency) / "split_manifest.json")
    dates = [str(item) for item in manifest[split]]
    day_ids = np.concatenate([[0], np.cumsum(starts[1:] <= starts[:-1])]).astype(np.int64)
    zero = _observation_zero(_window_root(frequency), split, seed, dates, day_ids)
    scored = _score_arrays(pred, true, raw, slots, starts, dates, calendar, classes, zero)
    identity = path.with_suffix(".identity.json")
    if identity.is_file():
        body = _load_json(identity)
        if int(body.get("sample_count") or -1) not in (-1, scored["count"]):
            if int(body.get("sample_count") or -1) != scored["count"]:
                raise AuditStop("light", f"{split}/seed_{seed}", str(identity), f"sample_count {body.get('sample_count')} != {scored['count']}")
    return scored


def _finite_mae(value: float, *, stage: str, key: str, path: str, split: str, seed: int | None, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        seed_text = "" if seed is None else f" seed {seed}"
        raise AuditStop(stage, key, path, f"{split}{seed_text} {label} is {number}")
    return number


def _equal_weight(rows: list[dict]) -> dict:
    keys = rows[0]["metrics"].keys()
    combined = {}
    for key in keys:
        values = [float(row["metrics"][key]) for row in rows]
        combined[key] = float(sum(values) / len(values))
    combined["seeds"] = {str(int(row["seed"])): float(row["metrics"]["inflow_mae"]) for row in rows}
    combined["sample_count"] = int(sum(row["count"] for row in rows))
    return combined


def score_run_archives(record: dict) -> dict:
    calendar = load_calendar()
    classes = None
    class_error = None
    try:
        from MSTT.data.road_flow_classes import default_class_path, load_road_classes

        path = default_class_path()
        if path.is_file():
            classes = np.asarray(load_road_classes(path)["road_class_id"])
    except (OSError, ValueError, KeyError) as exc:
        class_error = str(exc)
    run_dir = Path(record["run_dir"])
    digest = sha256_file(run_dir / "best_checkpoint.pt")
    archived = record.get("archived_checkpoint_sha256") or None
    recorded = record.get("recorded_checkpoint_sha256") or None
    references = []
    if archived:
        references.append(("archived_checkpoint_sha256", archived))
    if recorded:
        references.append(("recorded_checkpoint_sha256", recorded))
    for name, value in references:
        if digest != value:
            raise AuditStop("light", record["key"], str(run_dir / "best_checkpoint.pt"), f"sha256 {digest} != {name} {value}")
    legacy_identity = None
    if record.get("contract") == "legacy" and not references:
        legacy_identity = "measured_sha_only"
    metrics = {}
    strata = {}
    for split in SPLITS:
        rows = []
        for seed in SEEDS:
            scored = _score_archive(run_dir, record["frequency"], split, seed, calendar, classes)
            _finite_mae(
                scored["metrics"]["inflow_mae"], stage="light", key=record["key"], path=str(run_dir),
                split=split, seed=seed, label="projected inflow MAE",
            )
            scored["seed"] = seed
            rows.append(scored)
        metrics[split] = _equal_weight(rows)
        archived_path = run_dir / f"{split}_sampling_metrics.json"
        archived_metrics = _load_json(archived_path)
        previous = _finite_mae(
            archived_metrics["mean"]["inflow_mae"], stage="light", key=record["key"], path=str(archived_path),
            split=split, seed=None, label="archived mean inflow MAE",
        )
        gap = abs(float(metrics[split]["inflow_mae"]) - previous)
        metrics[split]["archived_inflow_mae"] = previous
        metrics[split]["archive_gap"] = gap
        if gap > ARCHIVE_ATOL:
            raise AuditStop("light", record["key"], str(archived_path), f"inflow MAE gap {gap} exceeds {ARCHIVE_ATOL}")
        for row in rows:
            seed = int(row["seed"])
            per_seed = _finite_mae(
                archived_metrics["per_seed"][str(seed)]["inflow_mae"], stage="light", key=record["key"],
                path=str(archived_path), split=split, seed=seed, label="archived reference inflow MAE",
            )
            seed_gap = abs(float(row["metrics"]["inflow_mae"]) - per_seed)
            if seed_gap > ARCHIVE_ATOL:
                raise AuditStop("light", record["key"], str(archived_path), f"{split} seed {seed} inflow gap {seed_gap}")
        strata[split] = {"per_seed": [row["strata"] for row in rows]}
    if class_error:
        strata["road_group_error"] = class_error
    return {
        "group": record["group"],
        "frequency": record["frequency"],
        "run_id": record["run_id"],
        "checkpoint_sha256": digest,
        "source": "archived_predictions",
        "formula_version": FORMULA,
        "archive_tolerance": ARCHIVE_ATOL,
        "metrics": metrics,
        "strata": strata,
        "contract": record.get("contract"),
        "archived_checkpoint_sha256": archived,
        "recorded_checkpoint_sha256": recorded,
        "legacy_identity_evidence": legacy_identity,
    }


def _day_batches(window: Path, split: str, seed: int, batch_size: int, reference: dict[str, np.ndarray]):
    """Yield one day's batches. Seed 42 fills ``reference``; every other seed must match those labels."""
    root = sampling_window_root(sampling_root_from_window(window), seed)
    manifest = _load_json(root / "split_manifest.json")
    dates = [str(item) for item in manifest[split]]
    calendar = load_calendar()
    offset = 0
    for date in dates:
        x_path = root / OBSERVATION / split / date / "all_sp_c.npz"
        y_path = root / OBSERVATION / split / date / "all.npz"
        with np.load(x_path) as incoming, np.load(y_path) as outgoing:
            arrays = {
                "x": np.array(incoming["x"], copy=True),
                "x_raw": np.array(incoming["x_raw"], copy=True),
                "y": np.array(outgoing["y"], copy=True),
                "y_raw": np.array(outgoing["y_raw"], copy=True),
                "day_index": np.array(outgoing["day_index"], copy=True).reshape(-1),
                "window_start_slot": np.array(outgoing["window_start_slot"], copy=True).reshape(-1),
                "target_slot": np.array(outgoing["target_slot"], copy=True).reshape(-1),
            }
        count = int(arrays["x"].shape[0])
        if seed == 42:
            reference[date] = arrays["y_raw"]
        elif date not in reference or not np.array_equal(arrays["y_raw"], reference[date]):
            raise AuditStop("replay", f"{split}/seed_{seed}", str(y_path), "labels differ from sampling seed 42")
        rest = int(calendar[date]["arranged_rest"])
        for begin in range(0, count, batch_size):
            end = min(count, begin + batch_size)
            index = np.arange(offset + begin, offset + end, dtype=np.int64)
            batch = {
                "x": torch.from_numpy(arrays["x"][begin:end]),
                "x_raw": torch.from_numpy(arrays["x_raw"][begin:end]),
                "y": torch.from_numpy(arrays["y"][begin:end]),
                "y_raw": torch.from_numpy(arrays["y_raw"][begin:end]),
                "day_index": torch.from_numpy(arrays["day_index"][begin:end].astype(np.int64, copy=False)),
                "window_start_slot": torch.from_numpy(arrays["window_start_slot"][begin:end].astype(np.int64, copy=False)),
                "target_slot": torch.from_numpy(arrays["target_slot"][begin:end].astype(np.int64, copy=False)),
                "sample_index": torch.from_numpy(index),
                "day_type": torch.full((end - begin,), rest, dtype=torch.int64),
            }
            yield batch
        offset += count


def replay_run(record: dict, ops: Path) -> dict:
    """CPU replay. ``ops`` must already be a directory under the temp root.

    The formal light batch does not call this. A caller that still wants a replay
    passes its own temp output root so the NPZ files stay off the code tree.
    """
    ops = Path(ops)
    try:
        ops.resolve().relative_to(tmp_root().resolve())
    except ValueError as exc:
        raise AuditStop(
            "light",
            str(record.get("key") or ""),
            str(ops),
            "replay output must be a directory under TRAFFICFLOW_TMP_ROOT",
        ) from exc
    run_dir = Path(record["run_dir"])
    run, model, _payload = load_cpu_model(run_dir)
    from MSTT.trainer import move_batch, predict_with_aux

    window = Path(run.data_root)
    batch_size = cpu_forward_batch_size(run.config)
    digest = sha256_file(run_dir / "best_checkpoint.pt")
    metrics = {}
    calls = 0
    with torch.inference_mode():
        for split in SPLITS:
            reference: dict[str, np.ndarray] = {}
            collected = []
            for seed in SEEDS:
                preds, raws, trues = [], [], []
                for batch in _day_batches(window, split, seed, batch_size, reference):
                    moved = move_batch(batch, run.device)
                    outputs = predict_with_aux(model, moved, amp="none", device=run.device)
                    calls += 1
                    preds.append(run.criterion.denormalize(outputs["final_pred"]).cpu().numpy())
                    raws.append(run.criterion.denormalize(outputs["raw_pred"]).cpu().numpy())
                    trues.append(moved["y_raw"].cpu().numpy())
                pred = np.concatenate(preds, axis=0)
                true = np.concatenate(trues, axis=0)
                raw = np.concatenate(raws, axis=0)
                collected.append(_running_metrics(_as_nodes(pred), _as_nodes(true)) | {
                    "raw_inflow_mae": _running_metrics(_as_nodes(raw), _as_nodes(true))["inflow_mae"],
                })
                destination = ops / "audit" / "replay" / f"{record['group']}_{record['frequency']}" / split / f"seed_{seed}"
                destination.mkdir(parents=True, exist_ok=True)
                np.savez(destination / f"{split}.npz", pred_raw=pred, y_raw=true, raw_pred_physical=raw)
            metrics[split] = {
                "inflow_mae": float(np.mean([row["inflow_mae"] for row in collected])),
                "seeds": {str(seed): float(row["inflow_mae"]) for seed, row in zip(SEEDS, collected)},
            }
    summary = {
        "group": record["group"], "frequency": record["frequency"], "run_id": record["run_id"],
        "checkpoint_sha256": digest, "source": "cpu_replay", "formula_version": FORMULA,
        "forward_calls": calls, "metrics": metrics, "strata": {"note": "replay stored predictions under audit/replay; strata are read back from those files by a later light pass"},
    }
    del model, run
    return summary


def _light_current(ops: Path, record: dict, digest: str) -> bool:
    path = ops / "audit" / "light" / f"{record['group']}_{record['frequency']}.json"
    marker = ops / "audit" / "markers" / f"light_{record['group']}_{record['frequency']}.json"
    if not path.is_file() or not marker.is_file():
        return False
    body, error = _try_json(path)
    mark, mark_error = _try_json(marker)
    if error or mark_error or not isinstance(body, dict) or not isinstance(mark, dict):
        return False
    return (
        mark.get("status") == "completed"
        and body.get("source") == "archived_predictions"
        and body.get("checkpoint_sha256") == digest
        and body.get("formula_version") == FORMULA
        and "inflow_mae" in (body.get("metrics") or {}).get("validation", {})
        and "inflow_mae" in (body.get("metrics") or {}).get("test", {})
    )


def run_light_one(ops: Path, record: dict) -> None:
    """Score one run from its prediction archive and write only that run's files."""
    ops = Path(ops)
    digest = sha256_file(Path(record["run_dir"]) / "best_checkpoint.pt")
    if _light_current(ops, record, digest):
        return
    missing = _prediction_files(Path(record["run_dir"]) / "predictions")[1]
    if missing:
        raise AuditStop(
            "light",
            str(record.get("key") or ""),
            missing[0],
            "archived predictions are missing; the light batch does not start a CPU replay",
        )
    summary = score_run_archives(record)
    write_json(ops / "audit" / "light" / f"{record['group']}_{record['frequency']}.json", summary)
    write_json(ops / "audit" / "markers" / f"light_{record['group']}_{record['frequency']}.json", {
        "status": "completed",
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "source": summary["source"],
        "formula_version": FORMULA,
    })


def run_decompose_one(ops: Path, record: dict) -> None:
    """Decompose one checkpoint and write only that run's result and marker."""
    from analysis.mstt_time_decomposition.components import grid_from_state
    from analysis.mstt_time_decomposition.decompose import commit_decompose, decompose_payload

    ops = Path(ops)
    run_dir = Path(record["run_dir"])
    digest = sha256_file(run_dir / "best_checkpoint.pt")
    existing = ops / "audit" / "decompose" / f"{record['group']}_{record['frequency']}.json"
    marker = ops / "audit" / "markers" / f"decompose_{record['group']}_{record['frequency']}.json"
    if existing.is_file() and marker.is_file():
        body, error = _try_json(existing)
        mark, mark_error = _try_json(marker)
        if (
            not error and not mark_error and isinstance(body, dict) and isinstance(mark, dict)
            and mark.get("status") == "completed"
            and body.get("checkpoint_sha256") == digest and body.get("formula_version") == FORMULA
        ):
            return
    payload_state = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    layout = str(record["layout"])
    vector = grid_from_state(payload_state["model_state_dict"], layout)
    payload = decompose_payload(record["group"], record["frequency"], layout, payload_state["model_state_dict"], vector)
    payload["checkpoint_sha256"] = digest
    commit_decompose(ops, record["group"], record["frequency"], payload)


def run_decompose(ops: Path, records: list[dict]) -> None:
    for record in records:
        run_decompose_one(ops, record)


def run_deep(ops: Path, record: dict) -> None:
    from analysis.mstt_time_decomposition.components import grid_from_state

    ops = Path(ops)
    from analysis.mstt_time_decomposition.intervene import (
        _Editor,
        _add,
        _export,
        _forward,
        _grids,
        _mean_channels,
        _mean_inflow,
        _seed_inflow,
        check_decomposition,
        commit_deep,
        select_compression,
    )
    from analysis.mstt_time_decomposition.components import decompose
    from MSTT.trainer import move_batch, predict_with_aux

    run_dir = Path(record["run_dir"])
    digest = sha256_file(run_dir / "best_checkpoint.pt")
    marker = ops / "audit" / "markers" / f"deep_{record['group']}_{record['frequency']}.json"
    if marker.is_file():
        previous, error = _try_json(marker)
        body, body_error = _try_json(ops / "audit" / "deep" / f"{record['group']}_{record['frequency']}.json")
        if (
            not error and not body_error and isinstance(previous, dict) and isinstance(body, dict)
            and previous.get("status") == "completed" and previous.get("formula_version") == FORMULA
            and body.get("checkpoint_sha256") == digest
        ):
            return
    run, model, payload = load_cpu_model(run_dir)
    layout = str(record["layout"])
    vector = grid_from_state(payload["model_state_dict"], layout)
    parts = decompose(vector)
    check_decomposition(vector, parts)
    grids = _grids(vector, parts, hour_native=layout in {"hour_daytype", "joint_hour"})
    editor = _Editor(model)
    scores: dict = {}
    restore_gap = 0.0
    reference: dict[str, dict[str, np.ndarray]] = {"validation": {}, "test": {}}
    window = Path(run.data_root)
    batch_size = cpu_forward_batch_size(run.config)
    try:
        with torch.inference_mode():
            for split in SPLITS:
                for seed in SEEDS:
                    for batch in _day_batches(window, split, seed, batch_size, reference[split]):
                        batch = move_batch(batch, run.device)
                        native = _forward(model, batch, predict_with_aux, run)
                        _add(scores, "model", split, seed, native, batch["y_raw"])
                        editor.grid = grids["native"]
                        replaced = _forward(model, batch, predict_with_aux, run)
                        editor.grid = None
                        restored = _forward(model, batch, predict_with_aux, run)
                        restore_gap = max(
                            restore_gap,
                            float((replaced - native).abs().max()),
                            float((restored - native).abs().max()),
                        )
                        if restore_gap > 1e-6:
                            raise AuditStop("deep", record["key"], str(run_dir), f"native reconcile gap {restore_gap}")
                        for name, grid in grids.items():
                            if name == "native":
                                _add(scores, name, split, seed, replaced, batch["y_raw"])
                                continue
                            editor.grid = grid
                            pred = _forward(model, batch, predict_with_aux, run)
                            _add(scores, name, split, seed, pred, batch["y_raw"])
                        editor.grid = None
    finally:
        editor.close()
    chosen = select_compression(
        {name: _seed_inflow(table["validation"]) for name, table in scores.items()},
        {name: _cost(name) for name in scores},
    )
    body = {
        "group": record["group"], "frequency": record["frequency"], "layout": layout,
        "formula_version": FORMULA, "checkpoint_sha256": digest,
        "cpu_batch_size": batch_size,
        "restore_max_abs": restore_gap, "scores": _export(scores),
        "chosen_on_validation": chosen,
        "test_of_chosen": _mean_inflow(scores[chosen]["test"]) if chosen in scores else None,
        "test_channels": _mean_channels(scores[chosen]["test"]) if chosen in scores else None,
    }
    commit_deep(ops, record["group"], record["frequency"], body)


def _cost(name: str) -> int:
    from analysis.mstt_time_decomposition.intervene import _cost as intervene_cost
    return intervene_cost(name)


def run_deep_probe(ops: Path, record: dict) -> None:
    """One validation batch: native replace, restore, and one interaction removal."""
    from analysis.mstt_time_decomposition.components import decompose, grid_from_state
    from analysis.mstt_time_decomposition.intervene import _Editor, _forward
    from MSTT.trainer import move_batch, predict_with_aux

    ops = Path(ops)
    run_dir = Path(record["run_dir"])
    run, model, payload = load_cpu_model(run_dir)
    if int(run.config.get("num_workers") or 0) != 0:
        raise AuditStop("probe", record["key"], str(run_dir), "DataLoader workers are not 0")
    layout = str(record["layout"])
    vector = grid_from_state(payload["model_state_dict"], layout)
    parts = decompose(vector)
    native_grid = torch.tensor(np.asarray(vector), dtype=torch.float32)
    removed = torch.tensor(np.asarray(vector - parts["interaction"]), dtype=torch.float32)
    batch_size = cpu_forward_batch_size(run.config)
    window = Path(run.data_root)
    reference: dict[str, np.ndarray] = {}
    batches = _day_batches(window, "validation", 42, batch_size, reference)
    try:
        batch = next(batches)
    except StopIteration as exc:
        raise AuditStop("probe", record["key"], str(window), "validation seed 42 has no batch") from exc
    editor = _Editor(model)
    try:
        with torch.inference_mode():
            moved = move_batch(batch, run.device)
            native = _forward(model, moved, predict_with_aux, run)
            editor.grid = native_grid
            replaced = _forward(model, moved, predict_with_aux, run)
            editor.grid = None
            restored = _forward(model, moved, predict_with_aux, run)
            restore_gap = max(
                float((replaced - native).abs().max()),
                float((restored - native).abs().max()),
            )
            if restore_gap > 1e-6:
                raise AuditStop("probe", record["key"], str(run_dir), f"native reconcile gap {restore_gap}")
            editor.grid = removed
            intervened = _forward(model, moved, predict_with_aux, run)
            editor.grid = None
            intervention_gap = float((intervened - native).abs().max())
            rows = int(moved["y_raw"].shape[0])
    finally:
        editor.close()
    write_json(ops / "audit" / "probe_deep" / f"{record['group']}_{record['frequency']}.json", {
        "probe": True,
        "group": record["group"],
        "frequency": record["frequency"],
        "key": record["key"],
        "layout": layout,
        "cpu_batch_size": batch_size,
        "batch_rows": rows,
        "restore_max_abs": restore_gap,
        "intervention": "remove_interaction",
        "intervention_max_abs": intervention_gap,
        "torch_intra_threads": int(torch.get_num_threads()),
        "pid": os.getpid(),
        "dataloader_workers": 0,
    })


class _CoordinatorLock:
    def __init__(self, ops: Path) -> None:
        ops.mkdir(parents=True, exist_ok=True)
        self.path = ops / ".coordinator.lock"
        self.handle = self.path.open("a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise AuditStop(
                "environment", "", str(self.path),
                "another formal audit coordinator already holds this output directory",
            ) from exc
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(f"{os.getpid()}\n")
        self.handle.flush()

    def close(self) -> None:
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()


def _sha_matches(record: dict, digest: str) -> bool:
    """Product hash agrees with this round's archived and recorded checkpoint identity."""
    if not digest:
        return False
    archived = record.get("archived_checkpoint_sha256") or None
    recorded = record.get("recorded_checkpoint_sha256") or None
    if archived and digest != archived:
        return False
    if recorded and digest != recorded:
        return False
    return True


def _product_ok(ops: Path, kind: str, record: dict) -> bool:
    marker = ops / "audit" / "markers" / f"{kind}_{record['group']}_{record['frequency']}.json"
    body_path = ops / "audit" / kind / f"{record['group']}_{record['frequency']}.json"
    mark, mark_error = _try_json(marker)
    body, body_error = _try_json(body_path)
    if mark_error or body_error or not isinstance(mark, dict) or not isinstance(body, dict):
        return False
    digest = str(body.get("checkpoint_sha256") or "")
    if mark.get("status") != "completed" or not _sha_matches(record, digest):
        return False
    if body.get("formula_version") != FORMULA:
        return False
    if kind == "light":
        if body.get("source") != "archived_predictions":
            return False
        for split in SPLITS:
            value = ((body.get("metrics") or {}).get(split) or {}).get("inflow_mae")
            try:
                ok = value is not None and math.isfinite(float(value))
            except (TypeError, ValueError):
                ok = False
            if not ok:
                return False
    return True


def _product_digest(ops: Path, kind: str, record: dict) -> str:
    body, error = _try_json(ops / "audit" / kind / f"{record['group']}_{record['frequency']}.json")
    if error or not isinstance(body, dict):
        return ""
    return str(body.get("checkpoint_sha256") or "")


def _require_products(ops: Path, records: list[dict], selection: dict) -> None:
    missing = []
    light_digest = {}
    for record in records:
        for kind in ("light", "decompose"):
            if not _product_ok(ops, kind, record):
                missing.append(f"{kind}|{record['key']}")
        light = _product_digest(ops, "light", record)
        decomposed = _product_digest(ops, "decompose", record)
        if light and decomposed and light != decomposed:
            missing.append(f"checkpoint|{record['key']}")
        light_digest[record["key"]] = light
    by_key = {row["key"]: row for row in records}
    for group in selection["groups"]:
        for frequency in FREQS:
            key = f"{group}|{frequency}"
            record = by_key[key]
            if not _product_ok(ops, "deep", record):
                missing.append(f"deep|{record['key']}")
                continue
            deep = _product_digest(ops, "deep", record)
            if light_digest.get(key) and deep and deep != light_digest[key]:
                missing.append(f"checkpoint|deep|{key}")
    if len(selection["groups"]) != 2:
        missing.append("select")
    if missing:
        raise AuditStop("report", "", str(ops), "refusing the report; missing " + ", ".join(missing))


def _runtime_document(assignments: list[dict] | None = None) -> dict:
    stages = []
    for name in ("light", "decompose", "deep"):
        spec = STAGE_POOLS[name]
        stages.append({
            "stage": name,
            "tasks": spec["tasks"],
            "processes": spec["workers"],
            "intra_threads": spec["intra_threads"],
            "coordinator_intra_threads": COORDINATOR_INTRA_THREADS,
        })
    return {
        "coordinator_intra_threads": COORDINATOR_INTRA_THREADS,
        "torch_intra_threads": int(torch.get_num_threads()),
        "torch_interop_threads": int(torch.get_num_interop_threads()),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "blis_num_threads": os.environ.get("BLIS_NUM_THREADS"),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
        "veclib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        "dataloader_workers": 0,
        "execution": (
            "three subprocess batches, one process per task; "
            "light 24x5, decompose 24x5, deep 8x15; coordinator intra-op 1"
        ),
        "stages": stages,
        "assignments": list(assignments or []),
        "torch_thread_relation": TORCH_THREAD_RELATION,
    }


def _assert_coordinator_threads() -> None:
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("MKL_NUM_THREADS") != "1":
        raise AuditStop(
            "environment", "", "",
            f"coordinator OMP={os.environ.get('OMP_NUM_THREADS')} MKL={os.environ.get('MKL_NUM_THREADS')}",
        )
    for key in ("OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.environ.get(key) != "1":
            raise AuditStop("environment", "", "", f"coordinator {key}={os.environ.get(key)}")
    if int(torch.get_num_threads()) != COORDINATOR_INTRA_THREADS or int(torch.get_num_interop_threads()) != 1:
        raise AuditStop(
            "environment", "", "",
            f"coordinator Torch intra={torch.get_num_threads()} interop={torch.get_num_interop_threads()}",
        )


def _task_key(record: dict) -> str:
    return str(record.get("key") or f"{record['group']}|{record['frequency']}")


def expected_task_keys() -> set[str]:
    groups = [group for group, _layout, _experiment in GROUPS]
    groups.append("Control")
    return {f"{group}|{frequency}" for group in groups for frequency in FREQS}


def _require_formal_coverage(stage: str, records: list[dict]) -> None:
    """Reject a formal batch that repeats a key or drops one of the planned runs."""
    if stage not in STAGE_POOLS:
        raise AuditStop(stage, "", "", f"unknown stage {stage}")
    spec = STAGE_POOLS[stage]
    if int(spec["workers"]) != int(spec["tasks"]):
        raise AuditStop(stage, "", "", f"{stage} must launch one process per task")
    keys = [_task_key(record) for record in records]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise AuditStop(stage, duplicates[0], "", f"duplicate task keys {duplicates}")
    if len(records) != int(spec["tasks"]):
        raise AuditStop(stage, "", "", f"{stage} expected {spec['tasks']} tasks, got {len(records)}")
    if stage in {"light", "decompose"}:
        if set(keys) != expected_task_keys():
            raise AuditStop(stage, "", "", f"{stage} does not cover the 24 runs")
        return
    if stage == "deep":
        groups: list[str] = []
        known = {group for group, _layout, _experiment in GROUPS}
        for record in records:
            group = str(record["group"])
            if group not in groups:
                groups.append(group)
        if len(groups) != 2 or any(group not in known for group in groups):
            raise AuditStop(stage, "", "", f"deep groups {groups} are not two A–E groups")
        expected = {f"{group}|{frequency}" for group in groups for frequency in FREQS}
        if set(keys) != expected:
            raise AuditStop(stage, "", "", "deep tasks do not cover both selected groups at every frequency")
        return
    raise AuditStop(stage, "", "", f"unknown stage {stage}")


def _worker_env(intra_threads: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = str(int(intra_threads))
    env["MKL_NUM_THREADS"] = str(int(intra_threads))
    for key in _AUXILIARY_THREADS:
        env[key] = "1"
    return env


def default_worker_argv(
    stage: str,
    record: dict,
    ops: Path,
    intra_threads: int,
    task_path: Path,
    receipt_path: Path,
) -> list[str]:
    """Argument list for one audit process. ``record`` is carried by ``task_path``."""
    del record
    return [
        sys.executable,
        "-u",
        "-m",
        "analysis.mstt_time_decomposition.cpu_audit_worker",
        "--stage",
        str(stage),
        "--task",
        str(task_path),
        "--ops",
        str(Path(ops)),
        "--intra-threads",
        str(int(intra_threads)),
        "--receipt",
        str(receipt_path),
    ]


def _reap(processes: list[subprocess.Popen]) -> None:
    """Stop every process that is still running, then wait until it is gone."""
    pending = [proc for proc in processes if proc.poll() is None]
    for proc in pending:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
    deadline = time.monotonic() + 5
    for proc in pending:
        if proc.poll() is not None:
            continue
        remaining = deadline - time.monotonic()
        try:
            proc.wait(timeout=max(0.1, remaining))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except OSError:
                    pass
            proc.wait()


def _batch_work_root(audit_id: str) -> Path:
    return tmp_root() / "trafficflow" / "audits" / "mstt_time_decomposition_cpu" / validate_audit_id(audit_id)


def run_batch(
    stage: str,
    records: list[dict],
    ops: Path,
    *,
    intra_threads: int,
    work_root: Path,
    argv_builder=None,
) -> list[dict]:
    """Start every task in this batch, then wait until all of them exit."""
    ops = Path(ops)
    work_root = Path(work_root)
    intra_threads = int(intra_threads)
    builder = argv_builder or default_worker_argv
    keys = [_task_key(record) for record in records]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise AuditStop(stage, duplicates[0], str(ops), f"duplicate task keys {duplicates}")
    work_root.mkdir(parents=True, exist_ok=True)
    print(
        f"AUDIT_BATCH start stage={stage} processes={len(records)} intra_threads={intra_threads} tasks={len(records)}",
        flush=True,
    )
    launched: list[dict] = []
    outcomes: list[dict] = []
    try:
        for record in records:
            key = _task_key(record)
            group = str(record["group"])
            frequency = str(record["frequency"])
            slot = work_root / f"{group}_{frequency}"
            slot.mkdir(parents=True, exist_ok=True)
            task_path = slot / "task.json"
            receipt_path = slot / "receipt.json"
            log_path = slot / "worker.log"
            write_json(task_path, record)
            argv = list(builder(stage, record, ops, intra_threads, task_path, receipt_path))
            if not argv or any(not isinstance(part, str) for part in argv):
                raise AuditStop(stage, key, str(log_path), "worker command must be a list of strings")
            handle = log_path.open("w", encoding="utf-8")
            try:
                try:
                    proc = subprocess.Popen(
                        argv,
                        cwd=str(code_root()),
                        env=_worker_env(intra_threads),
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                except OSError as exc:
                    raise AuditStop(stage, key, str(log_path), f"failed to start worker: {exc}") from exc
            finally:
                handle.close()
            launched.append({
                "proc": proc,
                "key": key,
                "group": group,
                "frequency": frequency,
                "log": str(log_path),
                "receipt": receipt_path,
            })
            print(
                f"AUDIT_TASK start stage={stage} group={group} frequency={frequency} pid={proc.pid}",
                flush=True,
            )
        for item in launched:
            code = item["proc"].wait()
            print(
                f"AUDIT_TASK exit stage={stage} group={item['group']} frequency={item['frequency']} "
                f"pid={item['proc'].pid} exit={code}",
                flush=True,
            )
            receipt, receipt_error = _try_json(item["receipt"])
            intra = None if not isinstance(receipt, dict) else receipt.get("torch_intra_threads")
            inter = None if not isinstance(receipt, dict) else receipt.get("torch_interop_threads")
            outcomes.append({
                "stage": stage,
                "key": item["key"],
                "group": item["group"],
                "frequency": item["frequency"],
                "pid": int(item["proc"].pid),
                "exit_code": int(code),
                "log": item["log"],
                "torch_intra_threads": intra,
                "torch_interop_threads": inter,
                "receipt_error": receipt_error,
            })
    except BaseException:
        _reap([item["proc"] for item in launched])
        raise
    failures = []
    for outcome in outcomes:
        if outcome["exit_code"] != 0:
            failures.append(outcome)
            continue
        if outcome["torch_intra_threads"] != intra_threads or outcome["torch_interop_threads"] != 1:
            outcome["problem"] = (
                f"torch intra={outcome['torch_intra_threads']} interop={outcome['torch_interop_threads']}"
            )
            failures.append(outcome)
            continue
        if int(outcome["pid"]) == os.getpid():
            outcome["problem"] = "task ran in the coordinator process"
            failures.append(outcome)
    if failures:
        first = failures[0]
        detail = "; ".join(
            f"{row['key']} exit={row['exit_code']} log={row['log']}"
            + (f" {row['problem']}" if row.get("problem") else "")
            for row in failures
        )
        raise AuditStop(stage, str(first["key"]), str(first["log"]), detail, outcomes=outcomes)
    pids = ",".join(str(row["pid"]) for row in outcomes)
    print(
        f"AUDIT_BATCH done stage={stage} processes={len(outcomes)} intra_threads={intra_threads} "
        f"tasks={len(outcomes)} pids={pids}",
        flush=True,
    )
    return outcomes


def run_formal_stage(stage: str, records: list[dict], ops: Path, audit_id: str) -> list[dict]:
    """Launch one formal batch after its task keys are complete and unique."""
    _require_formal_coverage(stage, records)
    spec = STAGE_POOLS[stage]
    return run_batch(
        stage,
        records,
        ops,
        intra_threads=int(spec["intra_threads"]),
        work_root=_batch_work_root(audit_id) / stage,
    )


def drive_batches(plans: list[dict], ops: Path, *, work_root: Path, argv_builder, finalize=None) -> list[dict]:
    """Run plans in order. ``finalize`` runs only after every plan has returned."""
    assignments: list[dict] = []
    for plan in plans:
        assignments.extend(run_batch(
            str(plan["stage"]),
            list(plan["records"]),
            ops,
            intra_threads=int(plan["intra_threads"]),
            work_root=Path(work_root) / str(plan["stage"]),
            argv_builder=argv_builder,
        ))
    if finalize is not None:
        finalize(assignments)
    return assignments


def _arm_stop_signals() -> dict:
    def handler(signum, _frame):
        raise _CoordinatorStop(signum)

    previous = {}
    for number in (signal.SIGINT, signal.SIGTERM):
        previous[number] = signal.signal(number, handler)
    return previous


def _restore_stop_signals(previous: dict) -> None:
    for number, old in previous.items():
        signal.signal(number, old)


def record_failure(ops: Path, exc: AuditStop, *, audit_id: str = "") -> None:
    ops = Path(ops)
    ops.mkdir(parents=True, exist_ok=True)
    payload = {"stage": exc.stage, "key": exc.key, "path": exc.path, "detail": exc.detail}
    if audit_id:
        payload["audit_id"] = audit_id
    if exc.outcomes:
        payload["outcomes"] = exc.outcomes
    write_json(ops / "audit" / "failure.json", payload)


def _listed_for_commit(relative: str) -> bool:
    if relative.startswith(".") or "/." in relative:
        return False
    if relative.endswith(".tmp") or ".tmp." in relative:
        return False
    if relative in {"COMMIT_MANIFEST.json", "audit/failure.json", "audit/success.json", ".coordinator.lock"}:
        return False
    if relative.startswith("audit/replay/") or relative.startswith("audit/probe_deep/"):
        return False
    return True


def _round_stage(relative: str) -> str:
    if relative == "REPORT.md":
        return "report"
    if relative in {"selection.json", "audit/selection.json"}:
        return "select"
    if relative == "state.json":
        return "inventory"
    if relative.startswith("audit/light/"):
        return "light"
    if relative.startswith("audit/decompose/"):
        return "decompose"
    if relative.startswith("audit/deep/"):
        return "deep"
    if relative.startswith("audit/markers/"):
        name = Path(relative).name
        for kind in ("light", "decompose", "deep", "report", "identity"):
            if name.startswith(kind):
                return kind
        return "marker"
    named = {
        "audit/runtime.json": "runtime",
        "audit/manifest.json": "inventory",
        "audit/run_evidence.json": "identity",
        "audit/training_support.json": "inventory",
        "audit/init_identity.json": "identity",
    }
    return named.get(relative, "metadata")


def write_commit_manifest(ops: Path, *, root: Path | None = None) -> dict:
    """Repo-relative paths for this round, with a stage and the file total."""
    ops = Path(ops)
    base = (code_root() if root is None else Path(root)).resolve()
    rows = []
    for path in sorted(ops.rglob("*")):
        if not path.is_file():
            continue
        relative_round = path.relative_to(ops).as_posix()
        if not _listed_for_commit(relative_round):
            continue
        rows.append({
            "path": path.resolve().relative_to(base).as_posix(),
            "round_path": relative_round,
            "stage": _round_stage(relative_round),
            "bytes": path.stat().st_size,
        })
    rows.sort(key=lambda row: row["path"])
    body = {
        "audit_id": ops.name,
        "file_count": len(rows),
        "commit_also": ["COMMIT_MANIFEST.json", "audit/success.json"],
        "exclude": [".coordinator.lock", "audit/failure.json", "audit/replay/"],
        "files": rows,
    }
    write_json(ops / "COMMIT_MANIFEST.json", body)
    return body


def verify_commit_manifest(ops: Path, manifest: dict, *, root: Path | None = None) -> None:
    ops = Path(ops)
    base = (code_root() if root is None else Path(root)).resolve()
    files = manifest.get("files")
    if not isinstance(files, list) or int(manifest.get("file_count") or -1) != len(files):
        raise AuditStop(
            "report", ops.name, str(ops / "COMMIT_MANIFEST.json"),
            "manifest file_count does not match the file list",
        )
    seen = set()
    for row in files:
        repo_path = str(row.get("path") or "")
        if not repo_path or repo_path in seen or repo_path.startswith("/") or ".." in Path(repo_path).parts:
            raise AuditStop("report", ops.name, repo_path, "manifest path is not a relative repo path")
        seen.add(repo_path)
        path = base / repo_path
        if not path.is_file():
            raise AuditStop("report", ops.name, repo_path, "listed file is missing")
        if path.stat().st_size != int(row.get("bytes") or -1):
            raise AuditStop("report", ops.name, repo_path, "listed byte size does not match")
        if not row.get("stage"):
            raise AuditStop("report", ops.name, repo_path, "listed file has no stage")
    on_disk, error = _try_json(ops / "COMMIT_MANIFEST.json")
    if error or not isinstance(on_disk, dict) or int(on_disk.get("file_count") or -1) != len(files):
        raise AuditStop("report", ops.name, str(ops / "COMMIT_MANIFEST.json"), "manifest on disk does not match")


def _receipt_body(ops: Path) -> dict | None:
    body, error = _try_json(Path(ops) / "audit" / "success.json")
    if error or not isinstance(body, dict) or body.get("status") != "passed":
        return None
    return body


def round_is_complete(ops: Path) -> bool:
    """True only when the success receipt, report, and manifest agree."""
    ops = Path(ops)
    body = _receipt_body(ops)
    if body is None:
        return False
    if body.get("audit_id") != ops.name or body.get("report") != "REPORT.md" or body.get("manifest") != "COMMIT_MANIFEST.json":
        return False
    report = ops / "REPORT.md"
    manifest_path = ops / "COMMIT_MANIFEST.json"
    if not report.is_file() or report.stat().st_size <= 0 or not manifest_path.is_file():
        return False
    manifest, error = _try_json(manifest_path)
    if error or not isinstance(manifest, dict):
        return False
    return int(body.get("file_count") or -1) == int(manifest.get("file_count") or -2)


def seal_round(ops: Path, *, audit_id: str, root: Path | None = None, code_head: str | None = None) -> dict:
    """Write and re-read the manifest, then write the success receipt."""
    ops = Path(ops)
    manifest = write_commit_manifest(ops, root=root)
    verify_commit_manifest(ops, manifest, root=root)
    report = ops / "REPORT.md"
    listed = ops / "COMMIT_MANIFEST.json"
    if not report.is_file() or report.stat().st_size <= 0:
        raise AuditStop("report", audit_id, str(report), "report is missing before the success receipt")
    if not listed.is_file():
        raise AuditStop("report", audit_id, str(listed), "manifest is missing before the success receipt")
    text = report.read_text(encoding="utf-8")
    if not text.strip() or "blob/" in text:
        raise AuditStop("report", audit_id, str(report), "report failed re-check")
    again, error = _try_json(listed)
    if error or not isinstance(again, dict) or int(again.get("file_count") or -1) != len(again.get("files") or []):
        raise AuditStop("report", audit_id, str(listed), f"manifest failed re-check: {error or 'count'}")
    receipt = {
        "status": "passed",
        "audit_id": audit_id,
        "report": "REPORT.md",
        "manifest": "COMMIT_MANIFEST.json",
        "file_count": int(again["file_count"]),
        "code_head": code_head,
    }
    write_json(ops / "audit" / "success.json", receipt)
    if not round_is_complete(ops):
        raise AuditStop("report", audit_id, str(ops / "audit" / "success.json"), "success receipt failed re-check")
    return receipt


def _report_appendix() -> str:
    links = (
        ("选组", "audit/selection.json"),
        ("线程与 PID", "audit/runtime.json"),
        ("run 与 checkpoint", "audit/manifest.json"),
        ("身份", "audit/init_identity.json"),
        ("证据", "audit/run_evidence.json"),
        ("训练日支持", "audit/training_support.json"),
        ("提交清单", "COMMIT_MANIFEST.json"),
    )
    lines = ["## 复核", "", "路径相对本轮目录。"]
    for label, relative in links:
        if relative.startswith("/") or ".." in Path(relative).parts:
            raise AuditStop("report", "", relative, "report link is not relative to the round directory")
        lines.append(f"- [{label}]({relative})")
    return "\n".join(lines)


def _write_runtime(ops: Path, assignments: list[dict], audit_id: str) -> None:
    document = _runtime_document(assignments)
    document.update({
        "audit_id": audit_id,
        "code_head": git_head(code_root()),
        "formula_version": FORMULA,
        "seeds": list(SEEDS),
        "splits": list(SPLITS),
        "roots": {
            "TRAFFICFLOW_CODE_ROOT": str(code_root()),
            "TRAFFICFLOW_DATA_ROOT": str(data_root()),
            "TRAFFICFLOW_OUTPUT_ROOT": str(output_root()),
            "TRAFFICFLOW_TMP_ROOT": str(tmp_root()),
        },
    })
    write_json(ops / "audit" / "runtime.json", document)


def finalize_round(ops: Path, records: list[dict], selection: dict, assignments: list[dict], audit_id: str) -> None:
    """Write the Chinese report and the commit manifest, then the success receipt."""
    _require_products(ops, records, selection)
    from analysis.mstt_time_decomposition.report import write_report

    write_report(ops, report_dir=ops, appendix=_report_appendix())
    _write_runtime(ops, assignments, audit_id)
    text = (ops / "REPORT.md").read_text(encoding="utf-8")
    if "## 深度替换" not in text or "## 表的成分" not in text or "## 复核" not in text or "blob/" in text:
        raise AuditStop("report", audit_id, str(ops / "REPORT.md"), "report is missing a required section")
    seal_round(ops, audit_id=audit_id, code_head=git_head(code_root()))


def _kept_report(ops: Path) -> str:
    return (ops.resolve().relative_to(code_root().resolve()) / "REPORT.md").as_posix()


def execute(args) -> int:
    """Offline audit. Not invoked by ``--startup-check``."""
    stage = "environment"
    ops: Path | None = None
    lock = None
    signals = None
    assignments: list[dict] = []
    audit_id = ""
    try:
        signals = _arm_stop_signals()
        configure_torch(COORDINATOR_INTRA_THREADS)
        if Path.cwd().resolve() != code_root():
            raise AuditStop("environment", "", str(Path.cwd()), "cwd is not the code root")
        _assert_coordinator_threads()
        audit_id = resolve_audit_id(getattr(args, "audit_id", None))
        ops = formal_directory(audit_id)
        if _receipt_body(ops) is not None and not round_is_complete(ops):
            raise AuditStop(
                "environment", audit_id, str(ops / "audit" / "success.json"),
                "success receipt is present but the report or manifest does not match; leaving the directory in place",
            )
        if round_is_complete(ops):
            print(f"AUDIT_KEPT {_kept_report(ops)}", flush=True)
            return 0
        lock = _CoordinatorLock(ops)
        if round_is_complete(ops):
            print(f"AUDIT_KEPT {_kept_report(ops)}", flush=True)
            return 0
        stale_failure = ops / "audit" / "failure.json"
        if stale_failure.is_file():
            stale_failure.unlink()
        _write_runtime(ops, assignments, audit_id)
        stage = "inventory"
        records, gaps, source = locate_runs(getattr(args, "source_state", None))
        _data, data_gaps = inspect_data()
        gaps.extend(data_gaps)
        write_json(ops / "audit" / "manifest.json", {"source_state": source, "runs": records, "gaps": gaps})
        write_json(ops / "state.json", _projection(records))
        if gaps or any(row.get("status") != "located" for row in records) or len(records) != 24:
            raise AuditStop("inventory", "", str(ops / "audit" / "manifest.json"), "one or more runs are missing, conflicting, or incomplete")
        stage = "identity"
        from analysis.mstt_time_decomposition.identity import write_fresh_identity

        write_fresh_identity(ops)
        write_json(ops / "audit" / "run_evidence.json", {
            "evidence": "saved_run_directories",
            "note": "Fresh init hashes in init_identity.json are a new CPU draw. They are not the historical checkpoints, and Control is not claimed to share A–E initial parameters.",
            "runs": records,
        })
        _data, _unused = inspect_data()
        write_json(ops / "audit" / "training_support.json", {"frequencies": _data["training_support"]})
        stage = "light"
        assignments.extend(run_formal_stage("light", records, ops, audit_id))
        _write_runtime(ops, assignments, audit_id)
        stage = "decompose"
        assignments.extend(run_formal_stage("decompose", records, ops, audit_id))
        _write_runtime(ops, assignments, audit_id)
        stage = "select"
        from analysis.mstt_time_decomposition.select import choose

        selection = choose(ops)
        if any(group == "Control" for group in selection["groups"]) or len(selection["groups"]) != 2:
            raise AuditStop("select", "", str(ops), "selection did not name two A–E groups")
        write_json(ops / "audit" / "selection.json", selection)
        stage = "deep"
        by_key = {row["key"]: row for row in records}
        deep_records = [
            by_key[f"{group}|{frequency}"]
            for group in selection["groups"]
            for frequency in FREQS
        ]
        assignments.extend(run_formal_stage("deep", deep_records, ops, audit_id))
        stage = "report"
        finalize_round(ops, records, selection, assignments, audit_id)
    except AuditStop as exc:
        if ops is None or (lock is None and "already holds" in exc.detail):
            print(f"AUDIT_FAILED stage={exc.stage} key={exc.key} path={exc.path} detail={exc.detail}", flush=True)
            return 1
        if exc.outcomes:
            known = {(row.get("stage"), row.get("key"), row.get("pid")) for row in assignments}
            assignments.extend(
                row for row in exc.outcomes
                if (row.get("stage"), row.get("key"), row.get("pid")) not in known
            )
        try:
            if audit_id:
                _write_runtime(ops, assignments, audit_id)
        except (AuditStop, OSError):
            pass
        record_failure(ops, exc, audit_id=audit_id)
        print(f"AUDIT_FAILED stage={exc.stage} key={exc.key} path={exc.path} detail={exc.detail}", flush=True)
        return 1
    except _CoordinatorStop as exc:
        if ops is not None:
            record_failure(
                ops,
                AuditStop("interrupted", "", str(ops), f"signal {exc.signum}"),
                audit_id=audit_id,
            )
        print(f"AUDIT_FAILED stage=interrupted detail=signal {exc.signum}", flush=True)
        return 1
    except Exception as exc:  # noqa: BLE001
        if ops is None:
            print(f"AUDIT_FAILED stage={stage} detail={type(exc).__name__}: {exc}", flush=True)
            return 1
        record_failure(
            ops,
            AuditStop(stage, "", str(ops), f"{type(exc).__name__}: {exc}"),
            audit_id=audit_id,
        )
        print(f"AUDIT_FAILED stage={stage} detail={type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        if lock is not None:
            lock.close()
        if signals is not None:
            _restore_stop_signals(signals)
    print(f"AUDIT_OK {_kept_report(ops)}", flush=True)
    return 0
