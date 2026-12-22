"""Shared helpers for the 5%-35% day / DOW audit: thread caps, run registry, paths, small IO.

Everything here is CPU only. ``cap_threads`` must run before numpy or torch is imported by the
caller; every entry point of this package calls it first. Run directories, checkpoints and the
datasets are read only. Keep full evidence on CPU2 and deliver Markdown locally.
"""

from __future__ import annotations

import os as _os

CAP_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS", "NUMBA_NUM_THREADS",
           "OMP_THREAD_LIMIT", "TOKENIZERS_PARALLELISM", "PYTHONHASHSEED")


def cap_threads() -> None:
    """One implicit thread everywhere, no CUDA, set before numpy/torch are imported."""
    _os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in CAP_ENV:
        _os.environ[name] = "false" if name == "TOKENIZERS_PARALLELISM" else ("0" if name == "PYTHONHASHSEED" else "1")


cap_threads()

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data_root import data_root  # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_ad32_p5_p35_day_dow_audit")
EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
FREQS = ("30min", "1h", "2h", "day")
BANDS = ("p5_p15", "p5_p35")
BAND_LABEL = {"p5_p15": "5%-15%", "p5_p35": "5%-35%"}
OLD_PUBLISH_COMMIT = "82160677f5eac9ca8d9bec699acea20556f838d4"
SAMPLING_SEEDS = (42, 43, 44, 45, 46)
STATE_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
# Historical headline numbers copied from the task statement; the audit recomputes them from raw metrics.
HISTORICAL = {
    "30min": {"p5_p35": 2.301, "p5_p15": 2.452, "gap": -0.151, "run": "20261203T234244_8e00da70"},
    "1h": {"p5_p35": 2.328, "p5_p15": 2.443, "gap": -0.116, "run": "20261203T234244_f986bbfe"},
    "2h": {"p5_p35": 2.260, "p5_p15": 2.417, "gap": -0.157, "run": "20261203T234244_177836b2"},
    "day": {"p5_p35": 2.602, "p5_p15": 2.445, "gap": 0.157, "run": "20261203T234244_ad2d0165"},
}
# Same-frequency 5%-15% controls, as pinned in analysis/mstt_ad32_p5_p35/publish_results.py.
NARROW_RUN = {
    "30min": "20261203T051221_6051f452",
    "1h": "20261203T051221_2afe5701",
    "2h": "20261203T051221_2e04b5d5",
    "day": "20261203T051221_8b7a9dc1",
}
WIDE_RUN = {f: HISTORICAL[f]["run"] for f in FREQS}
RESULTS = data_root() / "xuancheng26/training_results_3s/datasets"
DATASETS = data_root() / "xuancheng26/training_data_3s/datasets"
AUDIT_DATA = OUT / "products"


def dataset_id(freq: str, band: str) -> str:
    return f"variable_{freq}_{band}"


def run_id(freq: str, band: str) -> str:
    return (NARROW_RUN if band == "p5_p15" else WIDE_RUN)[freq]


from data_root import training_glob


def run_dir(freq: str, band: str) -> Path:
    root = RESULTS / dataset_id(freq, band)
    found = [p for p in training_glob(root, f"physical_*/MSTT/in_all_sp_c__out_all/{band}/{EXPERIMENT}/seed_42/{run_id(freq, band)}")
             if p.is_dir()]
    if len(found) != 1:
        raise RuntimeError(f"{freq} {band}: {len(found)} run directories")
    return found[0]


def window_root(freq: str, band: str, seed: int = 42) -> Path:
    return DATASETS / dataset_id(freq, band) / f"sampling_seeds/seed_{seed}/flow/window_data"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{_os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")
    _os.replace(tmp, path)


def _json_default(value):
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"not JSON serializable: {type(value)}")


def write_csv(path, rows: list[dict], fields: list[str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields, seen = [], set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["status"], lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})


def read_csv(path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def split_dates(freq: str = "day", band: str = "p5_p15") -> dict[str, list[str]]:
    manifest = read_json(window_root(freq, band) / "split_manifest.json")
    return {s: [str(d) for d in manifest[s]] for s in ("train", "validation", "test")}


def weekday_of(date: str) -> int:
    import datetime

    return datetime.datetime.strptime(date, "%Y_%m_%d").weekday()


WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def thread_snapshot() -> dict:
    """Linux thread count of this process (NLWP) and, when readable, of its cgroup."""
    out = {"pid": _os.getpid()}
    try:
        out["nlwp"] = int(Path(f"/proc/{_os.getpid()}/status").read_text().split("Threads:")[1].split()[0])
    except Exception:  # noqa: BLE001
        out["nlwp"] = None
    try:
        rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        base = Path("/sys/fs/cgroup") / rel.lstrip("/")
        out["pids_current"] = int((base / "pids.current").read_text())
        out["pids_max"] = (base / "pids.max").read_text().strip()
        peak = base / "pids.peak"
        out["pids_peak"] = int(peak.read_text()) if peak.exists() else None
    except Exception:  # noqa: BLE001
        pass
    return out
