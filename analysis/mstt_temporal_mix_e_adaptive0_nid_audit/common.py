"""Paths, hashes, and atomic writes for the Adaptive0 NID audit.

Heavy arrays go under the input root's audit directory. The repository receives
only the report, light tables, and the road-class maps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

OPS_NAME = "mstt_temporal_mix_e_adaptive0_nid_audit"
PRIMARY_EXPERIMENT = "state_aux_gate_tod8_jointhour8_adaptive0_pretrain"
E_EXPERIMENT = "state_aux_gate_tod8_jointhour8_projected_all"
NID_FFN96_EXPERIMENT = "pretrain_road16_value32_tsf48_ffn96"
NID_FFN64_EXPERIMENT = "pretrain_road16_value32_tsf48"
PRIMARY_QUEUE = "mstt_temporal_mix_e_adaptive0"
E_QUEUE = "mstt_time_decomposition"
NID_FFN96_QUEUE = "mstt_id_pretrain_ffn96"
NID_FFN64_QUEUE = "mstt_id_pretrain"
NID_KEY = "embedding.node_embedding.weight"
INFLOW_CHECKPOINT = "best_checkpoint.pt"
LOSS_CHECKPOINT = "best_by_loss_checkpoint.pt"
FREQUENCIES = ("30min", "1h", "2h", "day")
DEFAULT_FREQUENCIES = ("30min", "1h")
HISTORICAL_AUDIT_ID = "gpu2-adaptive0-nid-30min-1h"
FOUR_FREQUENCY_AUDIT_ID = "gpu1-adaptive0-nid-four-frequency"
FOUR_FREQUENCY_SCOPE = "four_frequency_provisional"
FOCUS_CANDIDATES = (("raw", 4), ("row_l2", 5), ("raw", 7))
DATASETS = {
    "30min": "variable_30min_p5_p15",
    "1h": "variable_1h_p5_p15",
    "2h": "variable_2h_p5_p15",
    "day": "variable_day_p5_p15",
}
EVAL_SEEDS = (42, 43, 44, 45, 46)
CLUSTER_SEEDS = tuple(range(42, 62))
K_GRID = tuple(range(2, 17))
PREPROCESSES = ("raw", "row_l2")
N_NODES = 1406
NID_DIM = 16
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
REPO = Path(__file__).resolve().parents[2]
THREAD_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS",
)


def apply_thread_limit(threads: int) -> None:
    value = str(int(threads))
    for name in THREAD_VARS:
        os.environ[name] = value


def cache_root(audit_id: str, override: Path | None = None, *, four: bool = True) -> Path:
    from experiment_archive import scratch, require
    base = scratch(OPS_NAME, safe_id(audit_id))
    path = Path(override).expanduser().absolute()/safe_id(audit_id) if override else base/"cache"
    require(path.resolve() == path and not path.is_relative_to(REPO), path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def report_root(audit_id: str) -> Path:
    return REPO / "analysis" / OPS_NAME / "report" / safe_id(audit_id)


def audited_file(report, name):
    from experiment_archive import evidence, safe
    from experiment_delivery import originals
    report = Path(report).absolute()
    if report.is_relative_to(REPO):
        try:
            report = originals(report)
        except FileNotFoundError:
            return evidence(report/name)
    return safe(report, name)


def safe_id(audit_id: str) -> str:
    text = str(audit_id).strip()
    if not text or text in {".", ".."} or "/" in text or "\\" in text or ".." in text.split("/"):
        raise ValueError(f"audit id must be a single path component, got {audit_id!r}")
    return text


def scope_name(frequencies: Iterable[str]) -> str:
    ordered = tuple(frequencies)
    if ordered == ("30min", "1h"):
        return "two_frequency_provisional"
    if ordered == FREQUENCIES:
        return FOUR_FREQUENCY_SCOPE
    return "partial_frequency_provisional"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def array_sha256(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(tuple(int(item) for item in values.shape)).encode())
    digest.update(str(values.dtype).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def canonical_sha(payload: Mapping[str, Any]) -> str:
    body = json.dumps(json_ready(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text_sha256(body)


def json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return value


def atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path, default: Any = None) -> Any:
    file = Path(path)
    if not file.is_file():
        return default
    try:
        return json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npy")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array))
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **{key: np.asarray(value) for key, value in arrays.items()})
    os.replace(temporary, path)


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]], fields: list[str] | None = None) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            fields.extend(key for key in row if key not in fields)
    if not fields:
        path.write_text("", encoding="utf-8")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict[str, str]]:
    file = Path(path)
    if not file.is_file():
        return []
    with file.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _cell(value: Any) -> Any:
    value = json_ready(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else value


def done_matches(path: Path, fingerprint: str) -> bool:
    payload = read_json(path, {})
    return isinstance(payload, Mapping) and payload.get("status") == "complete" and payload.get("fingerprint") == fingerprint


def mark_done(path: Path, fingerprint: str, extra: Mapping[str, Any] | None = None) -> None:
    body = {"status": "complete", "fingerprint": fingerprint}
    if extra:
        body.update(dict(extra))
    atomic_json(path, body)


def mark_failed(path: Path, reason: str, extra: Mapping[str, Any] | None = None) -> None:
    body = {"status": "failed", "reason": str(reason)}
    if extra:
        body.update(dict(extra))
    atomic_json(path, body)


def finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def relative_delta(left: float | None, right: float | None) -> float | None:
    if left is None or right is None or right == 0.0:
        return None
    return (left - right) / abs(right)


def renumber_by_min_index(labels: np.ndarray) -> np.ndarray:
    """Class 0 holds the smallest node index, then the next unused class, and so on."""
    labels = np.asarray(labels, dtype=np.int64)
    order = []
    seen = set()
    for index, label in enumerate(labels.tolist()):
        if label not in seen:
            seen.add(label)
            order.append(label)
    # The walk above is first-occurrence order, which is the minimum node index.
    remap = {old: new for new, old in enumerate(order)}
    return np.asarray([remap[int(label)] for label in labels.tolist()], dtype=np.int64)


def assert_partition(labels: np.ndarray, k: int, n_nodes: int = N_NODES) -> None:
    values = np.asarray(labels)
    if values.shape != (n_nodes,):
        raise ValueError(f"labels shape {values.shape} != ({n_nodes},)")
    if values.dtype.kind not in "iu":
        raise ValueError(f"labels dtype {values.dtype} is not an integer dtype")
    found = set(int(item) for item in values.tolist())
    if found != set(range(int(k))):
        raise ValueError(f"labels cover {sorted(found)}, expected 0..{int(k) - 1}")
