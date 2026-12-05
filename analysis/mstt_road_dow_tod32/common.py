"""Shared helpers for the RoadDowTod32 audit: run lookup, table loading, markers, thread caps.

Audit outputs live on the data disk under ``training_results_3s/audits/mstt_road_dow_tod32``; the git tree keeps only
code and the lightweight report. Every worker caps BLAS threads before importing numpy or torch.
"""

from __future__ import annotations

import os as _os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ[_name] = _os.environ.get("AUDIT_BLAS_THREADS", "2")

import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root  # noqa: E402

EXPERIMENT = "state_aux_gate_road_dow_tod32_projected_all_monitor"
CONTROL = "state_aux_gate_adaptive32_projected_all_monitor"
FREQUENCIES = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
DATASET = dict(FREQUENCIES)
RESULTS = data_root() / "xuancheng26/training_results_3s/datasets"
AUDIT_DATA = data_root() / "xuancheng26/training_results_3s/audits/mstt_road_dow_tod32"
OPS = data_root() / "xuancheng26/training_results_3s/operations/mstt_road_dow_tod32"
TABLE_KEY = "adaptive.adaptive_embedding"
DOW, TOD, ROADS, WIDTH = 7, 288, 1406, 32


def torch_threads() -> None:
    import torch

    torch.set_num_threads(int(_os.environ.get("AUDIT_BLAS_THREADS", "2")))


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{_os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
    _os.replace(temporary, path)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def marker_path(out_root, key: str) -> Path:
    safe = key.replace("|", "__").replace("/", "_")
    return Path(out_root) / "markers" / f"{safe}.done.json"


def write_marker(out_root, key: str, **payload) -> None:
    write_json(marker_path(out_root, key), {"status": "complete", "key": key, "finished_at": now(), **payload})


def run_directories(freq: str, experiment: str) -> list[Path]:
    root = RESULTS / DATASET[freq]
    from MSTT.trainer import run_is_complete

    found = [
        path for path in root.glob(f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{experiment}/seed_42/*")
        if path.is_dir() and "_smoke" not in path.parts and run_is_complete(path)
    ]
    return sorted(found)


def new_run(freq: str) -> Path:
    found = run_directories(freq, EXPERIMENT)
    if not found:
        raise SystemExit(f"no finished {EXPERIMENT} run for {freq}")
    return found[-1]


def control_run(freq: str) -> Path | None:
    found = run_directories(freq, CONTROL)
    return found[-1] if found else None


def load_table(run_dir: Path, which: str = "best_checkpoint.pt"):
    """Week-slot table of a checkpoint as a float32 torch tensor ``[2016, N, 32]``."""
    import torch

    from reimplementation.common.utils.checkpoint import load_checkpoint

    payload = load_checkpoint(Path(run_dir) / which, map_location="cpu")
    table = payload["model_state_dict"][TABLE_KEY].detach().float().contiguous()
    return table, int(payload.get("epoch", -1))


def load_init(run_dir: Path):
    import numpy as np
    import torch

    return torch.from_numpy(np.load(Path(run_dir) / "monitoring/road_dow_tod/tables/init.npy")).float()


def grid(table):
    """``[2016, N, 32]`` -> ``[7, 288, N, 32]`` view (day of week, time of day, road, width)."""
    return table.reshape(DOW, TOD, table.shape[1], table.shape[2])


def window_root(freq: str):
    return data_root() / "xuancheng26/training_data_3s/datasets" / DATASET[freq] / "sampling_seeds/seed_42/flow/window_data"


def edge_ids() -> list[str]:
    import csv

    path = data_root() / "xuancheng26/training_data_3s/graph/r_nodes.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["node_index"]) for r in rows] == list(range(len(rows)))
    return [str(r["edge_id"]) for r in rows]


def split_truth(freq: str, split: str):
    """Full-network label for every target slot of a split: dates, weekdays, ``inflow[date, 288, N]`` (NaN where none)."""
    import datetime

    import numpy as np

    root = window_root(freq)
    manifest = read_json(root / "split_manifest.json")
    dates = [str(item) for item in manifest[split]]
    weekday = np.array([datetime.datetime.strptime(item, "%Y_%m_%d").weekday() for item in dates])
    inflow = np.full((len(dates), TOD, ROADS), np.nan, dtype=np.float32)
    for index, date in enumerate(dates):
        with np.load(root / "p5_p15" / split / date / "all.npz") as payload:
            slots = np.asarray(payload["target_slot"], dtype=np.int64)
            inflow[index, slots] = np.asarray(payload["y_raw"])[:, 0, :, 0]
    return dates, weekday, inflow


def weekday_means(weekday, inflow):
    """Mean over dates per weekday: ``mean[7, 288, N]`` (NaN without data) and ``count[7, 288]`` of independent dates."""
    import numpy as np

    mean = np.full((DOW, TOD, ROADS), np.nan, dtype=np.float64)
    count = np.zeros((DOW, TOD), dtype=np.int64)
    for d in range(DOW):
        rows = np.flatnonzero(weekday == d)
        if rows.size == 0:
            continue
        block = inflow[rows].astype(np.float64)
        valid = ~np.isnan(block[:, :, 0])
        count[d] = valid.sum(axis=0)
        with np.errstate(invalid="ignore"):
            mean[d] = np.where(count[d][:, None] > 0, np.nansum(block, axis=0) / np.maximum(count[d][:, None], 1), np.nan)
    return mean, count
