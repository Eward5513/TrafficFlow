"""Shared helpers for the RoadTOD32 / NID32 audit: run lookup, tables, road buckets, markers, thread caps.

CPU2 holds all evidence. Only the Markdown report and experiment index enter Git.
Every worker caps BLAS threads before importing numpy or torch (the
scheduler sets ``AUDIT_BLAS_THREADS`` from the CPU lease; the process is already bound by ``sched_setaffinity``).
"""

from __future__ import annotations

import os as _os

_THREADS = _os.environ.get("AUDIT_BLAS_THREADS", "2")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
    _os.environ[_name] = _THREADS

import csv
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root  # noqa: E402

A_EXP = "state_aux_gate_road_tod32_projected_all_monitor"
B_EXP = "state_aux_gate_nid32_zero32_projected_all"
D_EXP = "state_aux_gate_adaptive32_projected_all_monitor"
RDT_EXP = "state_aux_gate_road_dow_tod32_projected_all_monitor"
NID16_EXP = "staged_nid_d80_ffn160_a"
EXPERIMENTS = {"A": A_EXP, "B": B_EXP, "D": D_EXP, "RDT": RDT_EXP, "NID16": NID16_EXP}
FREQUENCIES = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
DATASET = dict(FREQUENCIES)
SEEDS = (42, 43, 44, 45, 46)
STATE_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
RESULTS = data_root() / "xuancheng26/training_results_3s/datasets"
AUDIT_NAME = "mstt_road_tod32_nid32"
from experiment_archive import scratch
AUDIT_DATA = scratch("mstt_road_tod32_nid32") / "products"
OPS = data_root() / "xuancheng26/training_results_3s/operations" / AUDIT_NAME
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
REPORT_DIR = scratch("mstt_road_tod32_nid32")
TABLE_KEY = {"A": "adaptive.adaptive_embedding", "B": "embedding.node_embedding.weight",
             "RDT": "adaptive.adaptive_embedding", "NID16": "embedding.node_embedding.weight"}
SLOTS, ROADS, WIDTH = 288, 1406, 32
PEAKS = {"morning_peak_07_09": (84, 108), "evening_peak_17_19": (204, 228)}
BUCKETS = {
    "road_flow_tercile": ("low", "mid", "high"),
    "period": ("morning_peak_07_09", "evening_peak_17_19", "off_peak"),
    "peak": ("peak", "off_peak"),
    "current_inflow_observed": ("zero", "nonzero"),
    "current_speed_observed": ("zero", "nonzero"),
}


def torch_threads() -> None:
    import torch

    torch.set_num_threads(int(_THREADS))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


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


def write_npz(path, **arrays) -> None:
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{_os.getpid()}.tmp.npz")
    np.savez(temporary, **arrays)
    _os.replace(temporary, path)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_csv(path, rows: list[dict], fields: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            fields.extend(key for key in row if key not in fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def marker_path(out_root, key: str) -> Path:
    safe = key.replace("|", "__").replace("/", "_")
    return Path(out_root) / "markers" / f"{safe}.done.json"


def write_marker(out_root, key: str, **payload) -> None:
    write_json(marker_path(out_root, key), {"status": "complete", "key": key, "finished_at": now(), **payload})


# ------------------------------------------------------------------ runs
from data_root import training_glob


def finished_runs(freq: str, experiment: str) -> list[Path]:
    from MSTT.trainer import run_is_complete

    root = RESULTS / DATASET[freq]
    found = [
        path for path in training_glob(root, f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{experiment}/seed_42/*")
        if path.is_dir() and "_smoke" not in path.parts and run_is_complete(path)
    ]
    return sorted(found)


def group_run(freq: str, group: str) -> Path:
    """The finished run of a group. A and B follow the queue state (the run it verified), the others take the latest."""
    if group in ("A", "B"):
        state = read_json(OPS / "state.json")
        for job in state.get("jobs", []):
            if job.get("group") == group and job.get("frequency") == freq and job.get("train_status") == "completed":
                return Path(job["run_directory"])
    found = finished_runs(freq, EXPERIMENTS[group])
    if not found:
        raise SystemExit(f"no finished {EXPERIMENTS[group]} run for {freq}")
    return found[-1]


def maybe_run(freq: str, group: str) -> Path | None:
    try:
        return group_run(freq, group)
    except SystemExit:
        return None


def checkpoint_path(run_dir: Path, which: str = "inflow") -> Path:
    return Path(run_dir) / ("best_checkpoint.pt" if which == "inflow" else "best_by_loss_checkpoint.pt")


def load_state_dict(run_dir: Path, which: str = "inflow") -> dict:
    from reimplementation.common.utils.checkpoint import load_checkpoint

    return load_checkpoint(checkpoint_path(run_dir, which), map_location="cpu")


def load_table(run_dir: Path, group: str, which: str = "inflow"):
    """Float32 torch table and epoch of a checkpoint: A ``[288, N, 32]``, B ``[N, 32]``."""
    payload = load_state_dict(run_dir, which)
    table = payload["model_state_dict"][TABLE_KEY[group]].detach().float().contiguous()
    return table, int(payload.get("epoch", -1))


def load_init(run_dir: Path, group: str):
    """Initial table, exact. A: saved at construction. B: saved by the run, else by another B run (same seed and layout)."""
    import numpy as np
    import torch

    if group == "A":
        return torch.from_numpy(np.load(Path(run_dir) / "monitoring/road_tod/tables/init.npy")).float(), "own run"
    own = Path(run_dir) / "monitoring/nid_zero_tail/tables/init.npy"
    if own.is_file():
        return torch.from_numpy(np.load(own)).float(), "own run"
    # The NID table starts from trunc_normal_(std=0.02) drawn after seed_everything(42) with an identical architecture on
    # every frequency, so every B run has the same initial table. Take it from a sibling run and say so.
    for freq, _dataset in FREQUENCIES:
        other = maybe_run(freq, "B")
        if other is None:
            continue
        candidate = Path(other) / "monitoring/nid_zero_tail/tables/init.npy"
        if candidate.is_file():
            return torch.from_numpy(np.load(candidate)).float(), f"sibling run {freq} (same seed and layout)"
    raise SystemExit("no saved NID32 initial table in any B run")


def node_ids() -> list[str]:
    path = data_root() / "xuancheng26/training_data_3s/graph/r_nodes.csv"
    rows = read_csv(path)
    assert [int(r["node_index"]) for r in rows] == list(range(len(rows)))
    return [str(r["edge_id"]) for r in rows]


# ------------------------------------------------------------------ data
def window_root(freq: str, seed: int = 42) -> Path:
    return data_root() / "xuancheng26/training_data_3s/datasets" / DATASET[freq] / f"sampling_seeds/seed_{seed}/flow/window_data"


def split_dates(freq: str) -> dict[str, list[str]]:
    manifest = read_json(window_root(freq) / "split_manifest.json")
    return {split: [str(item) for item in manifest[split]] for split in ("train", "validation", "test")}


def weekday_of(date: str) -> int:
    return datetime.datetime.strptime(date, "%Y_%m_%d").weekday()


def road_train_stats(freq: str):
    """Training-date inflow per road, one label per (date, target slot), so overlapping windows are not double counted.

    Returns mean inflow ``[N]`` and nonzero share ``[N]``; cached on the data disk.
    """
    import numpy as np

    cache = AUDIT_DATA / "cache" / f"road_train_inflow_{freq}.npz"
    if cache.is_file():
        with np.load(cache) as payload:
            return payload["mean"], payload["nonzero_share"]
    root = window_root(freq)
    total = np.zeros(ROADS)
    nonzero = np.zeros(ROADS)
    count = 0
    for date in split_dates(freq)["train"]:
        with np.load(root / "p5_p15" / "train" / date / "all.npz") as payload:
            slots = np.asarray(payload["target_slot"], dtype=np.int64)
            if len(np.unique(slots)) != len(slots):
                raise SystemExit(f"{date} repeats a target slot")
            flow = np.asarray(payload["y_raw"])[:, 0, :, 0].astype(np.float64)
        total += flow.sum(axis=0)
        nonzero += (flow > 0).sum(axis=0)
        count += flow.shape[0]
    mean, share = total / count, nonzero / count
    write_npz(cache, mean=mean, nonzero_share=share, labels=np.asarray(count))
    return mean, share


def rank_buckets(mean, parts: int):
    """Equal-count rank buckets 0..parts-1 of roads by training mean inflow (stable ties)."""
    import numpy as np

    order = np.argsort(mean, kind="mergesort")
    ranks = np.empty(mean.shape[0])
    ranks[order] = np.arange(mean.shape[0])
    return np.minimum((ranks * parts / mean.shape[0]).astype(np.int64), parts - 1)


def period_of_slot(slot: int) -> int:
    for index, (low, high) in enumerate(PEAKS.values()):
        if low <= slot < high:
            return index
    return len(PEAKS)
