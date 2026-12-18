"""Read-only per-field window cache for the time-decomposition runs.

The dated NPZ loader concatenates every day in RAM and peaks again while the
copies overlap. This cache writes one pre-sized ``.npy`` per field, one day at
a time, then reopens it read-only. Compressed NPZ is not mapped directly.
Index columns stay in memory; they are small. Sample ``__getitem__`` still
returns a copy, with the same keys as ``AlignedStateWindowDataset``.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import os
import shutil
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data_root import data_root
from reimplementation.common.data.r_only_npz_dataset import SPLITS, invert_target, load_json, load_npz, rate_tag
from reimplementation.common.data.state_windows import (
    ALL_SP_C_CHANNELS,
    ALL_SP_C_INPUT,
    channel_count,
    read_all_sp_c_input_scaler,
    read_state_target_scaler,
)
from reimplementation.common.errors import ReimplementationError
from reimplementation.common.utils.hashing import sha256_file

SCHEMA = 1
FIELDS = ("x", "x_raw", "y", "y_raw", "day_index", "window_start_slot", "target_slot")
BIG = ("x", "x_raw", "y", "y_raw")
INDEX = ("day_index", "window_start_slot", "target_slot")
DISK_MARGIN = 20 * (1024 ** 3)


def cache_root() -> Path:
    from task_runtime import scheduler_dir

    if os.environ.get("MSTT_REP_CACHE"):
        return Path(os.environ["MSTT_REP_CACHE"])
    return scheduler_dir("mstt_time_decomposition") / "window_cache"


class MappedStateWindows(Dataset):
    def __init__(self, directory: Path, manifest: dict):
        self.directory = Path(directory)
        self.manifest = manifest
        self.data_root = Path(manifest["data_root"])
        self.rate = str(manifest["rate"])
        self.split = str(manifest["split"])
        self.input_type = str(manifest["input_type"])
        self.target_type = str(manifest["target_type"])
        self._arrays = {
            name: np.load(self.directory / f"{name}.npy", mmap_mode="r")
            for name in BIG
        }
        for name in INDEX:
            self._arrays[name] = np.load(self.directory / f"{name}.npy")
        self.x = self._arrays["x"]
        self.x_raw = self._arrays["x_raw"]
        self.y = self._arrays["y"]
        self.y_raw = self._arrays["y_raw"]
        self.day_index = self._arrays["day_index"]
        self.window_start_slot = self._arrays["window_start_slot"]
        self.target_slot = self._arrays["target_slot"]

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x": torch.from_numpy(np.array(self.x[index], copy=True)),
            "y": torch.from_numpy(np.array(self.y[index], copy=True)),
            "x_raw": torch.from_numpy(np.array(self.x_raw[index], copy=True)),
            "y_raw": torch.from_numpy(np.array(self.y_raw[index], copy=True)),
            "day_index": torch.tensor(int(self.day_index[index]), dtype=torch.int64),
            "window_start_slot": torch.tensor(int(self.window_start_slot[index]), dtype=torch.int64),
            "target_slot": torch.tensor(int(self.target_slot[index]), dtype=torch.int64),
            "sample_index": torch.tensor(int(index), dtype=torch.int64),
        }

    def reopen(self, path: Path) -> "MappedStateWindows":
        return open_mapped_split(
            Path(path),
            self.rate,
            self.split,
            input_type=self.input_type,
            target_type=self.target_type,
            n_his=int(self.x.shape[1]),
            num_nodes=int(self.x.shape[2]),
            output_steps=int(self.y.shape[1]),
            expected_count=len(self),
        )


def open_mapped_split(
    data_root_path: Path,
    rate: str,
    split: str,
    *,
    input_type: str,
    target_type: str,
    n_his: int,
    num_nodes: int,
    output_steps: int,
    expected_count: int | None,
    cache_directory: Path | None = None,
) -> MappedStateWindows:
    if split not in SPLITS:
        raise ReimplementationError(f"unknown split {split}")
    root = Path(data_root_path)
    tag = rate_tag(rate)
    manifest_days = [str(day) for day in load_json(root / "split_manifest.json")[split]]
    fingerprint = _fingerprint(root, tag, split, input_type, target_type, manifest_days, n_his, num_nodes, output_steps)
    storage = cache_directory or cache_root()
    ready = storage / fingerprint
    manifest_path = ready / "manifest.json"
    def cached():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["fingerprint"] != fingerprint or not _manifest_fresh(manifest, root):
                return None
            dataset = MappedStateWindows(ready, manifest)
            _spot_check(dataset, n_his, num_nodes, output_steps, expected_count)
            return dataset
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError, ReimplementationError, EOFError):
            if not os.environ.get("MSTT_REP_CACHE"):
                raise
            return None

    existing = cached()
    if existing is not None:
        return existing
    storage.mkdir(parents=True, exist_ok=True)
    lock_path = storage / (f"{fingerprint}.lock" if os.environ.get("MSTT_REP_CACHE") else "build.lock")
    lock_path.touch()
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing = cached()
        if existing is not None:
            return existing
        dataset = _build(
            ready, root, tag, split, input_type, target_type, manifest_days, fingerprint,
            n_his, num_nodes, output_steps, expected_count,
        )
        return dataset


def _fingerprint(root, rate, split, input_type, target_type, days, n_his, num_nodes, output_steps) -> str:
    digest = hashlib.sha256()
    if os.environ.get("MSTT_REP_CACHE"):
        digest.update(os.environ["MSTT_REP_INPUT_SHA"].encode())
    digest.update(f"{SCHEMA}|{root}|{rate}|{split}|{input_type}|{target_type}|{n_his}|{num_nodes}|{output_steps}".encode())
    for day in days:
        digest.update(day.encode())
    return digest.hexdigest()[:24]


def _manifest_fresh(manifest: dict, root: Path) -> bool:
    if os.environ.get("MSTT_REP_CACHE"):
        folder = Path(manifest["directory"])
        if folder != cache_root() / manifest["fingerprint"] or not cache_intact(manifest):
            return False
    if int(manifest.get("schema", -1)) != SCHEMA:
        return False
    if Path(manifest.get("data_root", "")) != root:
        return False
    for item in manifest.get("sources", []):
        path = Path(item["path"])
        if not path.is_file() or path.stat().st_size != int(item["size"]):
            return False
    return all((Path(manifest["directory"]) / f"{name}.npy").is_file() for name in FIELDS)


def cache_intact(manifest):
    for name in FIELDS:
        file = Path(manifest["directory"]) / f"{name}.npy"
        if not file.is_file():
            return False
        stat = file.stat()
        if manifest.get("inventory", {}).get(name) != [stat.st_size, stat.st_mtime_ns]:
            return False
    return True


def _npy_header(npz_path: Path, key: str) -> tuple[tuple[int, ...], str]:
    with zipfile.ZipFile(npz_path) as archive:
        with archive.open(f"{key}.npy") as handle:
            magic = handle.read(6)
            if magic != b"\x93NUMPY":
                raise ReimplementationError(f"{npz_path} {key} is not an npy array")
            major, _minor = struct.unpack("BB", handle.read(2))
            if major == 1:
                length = struct.unpack("<H", handle.read(2))[0]
            else:
                length = struct.unpack("<I", handle.read(4))[0]
            header = ast.literal_eval(handle.read(length).decode("latin1").strip())
    return tuple(int(item) for item in header["shape"]), str(header["descr"])


def _build(ready, root, rate, split, input_type, target_type, days, fingerprint, n_his, num_nodes, output_steps, expected_count):
    partial = ready.with_name(ready.name + f".partial-{os.getpid()}")
    if os.environ.get("MSTT_REP_SHARE96"):
        import uuid
        partial = ready.with_name(ready.name + ".partial-" + uuid.uuid4().hex)
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        dataset = _fill(
            partial, root, rate, split, input_type, target_type, days, fingerprint,
            n_his, num_nodes, output_steps, expected_count,
        )
    except Exception:
        if not os.environ.get("MSTT_REP_SHARE96"):
            shutil.rmtree(partial, ignore_errors=True)
        raise
    dataset.manifest["directory"] = ready.as_posix()
    if os.environ.get("MSTT_REP_CACHE"):
        stats = {name: (partial / f"{name}.npy").stat() for name in FIELDS}
        dataset.manifest["inventory"] = {name: [s.st_size, s.st_mtime_ns] for name, s in stats.items()}
        if os.environ.get("MSTT_REP_SHARE96"):
            dataset.manifest["content_sha256"] = {}
            for name in FIELDS:
                with (partial / f"{name}.npy").open("rb") as stream:
                    dataset.manifest["content_sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (partial / "manifest.json").write_text(json.dumps(dataset.manifest, indent=2) + "\n", encoding="utf-8")
    if ready.exists():
        if os.environ.get("MSTT_REP_SHARE96"):
            raise ValueError(f"immutable mapping failed verification: {ready}")
        shutil.rmtree(ready)
    os.replace(partial, ready)
    return MappedStateWindows(ready, json.loads((ready / "manifest.json").read_text(encoding="utf-8")))


def _fill(partial, root, rate, split, input_type, target_type, days, fingerprint, n_his, num_nodes, output_steps, expected_count):
    input_channels = channel_count(input_type)
    output_channels = channel_count(target_type)
    sources = []
    shapes = {name: None for name in BIG}
    total = 0
    per_day = []
    for day in days:
        directory = root / rate / split / day
        incoming_path = directory / f"{input_type}.npz"
        outgoing_path = incoming_path if input_type == target_type else directory / f"{target_type}.npz"
        x_shape, x_descr = _npy_header(incoming_path, "x")
        y_shape, y_descr = _npy_header(outgoing_path, "y")
        if x_descr not in ("<f4", "|f4", "float32") or y_descr not in ("<f4", "|f4", "float32"):
            raise ReimplementationError(f"{directory} window dtype is {x_descr}/{y_descr}, expected float32")
        if len(x_shape) != 4 or int(x_shape[1]) != int(n_his) or int(x_shape[2]) != int(num_nodes) or int(x_shape[-1]) != input_channels:
            raise ReimplementationError(f"{incoming_path} x shape {x_shape} is not the prepared window")
        if len(y_shape) != 4 or int(y_shape[0]) != int(x_shape[0]) or int(y_shape[1]) != int(output_steps) or int(y_shape[-1]) != output_channels:
            raise ReimplementationError(f"{outgoing_path} y shape {y_shape} does not match x")
        count = int(x_shape[0])
        per_day.append((day, incoming_path, outgoing_path, count))
        total += count
        for path in {incoming_path, outgoing_path}:
            sources.append({"path": path.as_posix(), "size": path.stat().st_size, "sha256": sha256_file(path)})
        shapes["x"] = (total, *x_shape[1:])
        shapes["y"] = (total, *y_shape[1:])
    if expected_count is not None and total != int(expected_count):
        raise ReimplementationError(f"{rate}/{split} sample count {total} != manifest {expected_count}")
    bytes_needed = 0
    for name, shape in (("x", shapes["x"]), ("x_raw", shapes["x"]), ("y", shapes["y"]), ("y_raw", shapes["y"])):
        bytes_needed += int(np.prod(shape)) * 4
    free = shutil.disk_usage(partial).free
    if free < bytes_needed + DISK_MARGIN:
        raise ReimplementationError(
            f"window cache needs {bytes_needed + DISK_MARGIN} bytes but the data disk has {free} free"
        )
    maps = {}
    for name, shape in (("x", shapes["x"]), ("x_raw", shapes["x"]), ("y", shapes["y"]), ("y_raw", shapes["y"])):
        maps[name] = np.lib.format.open_memmap(partial / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)
    indexes = {name: np.empty((total,), dtype=np.int64) for name in INDEX}
    cursor = 0
    finite_rows = 0
    for day, incoming_path, outgoing_path, count in per_day:
        incoming = load_npz(incoming_path)
        outgoing = incoming if incoming_path == outgoing_path else load_npz(outgoing_path)
        if input_type == ALL_SP_C_INPUT:
            stored = incoming.get("channels")
            names = () if stored is None else tuple(str(item) for item in np.asarray(stored).tolist())
            if names != ALL_SP_C_CHANNELS:
                raise ReimplementationError(f"{incoming_path} channels {names} != {ALL_SP_C_CHANNELS}")
        stop = cursor + count
        for name, source in (("x", incoming), ("x_raw", incoming), ("y", outgoing), ("y_raw", outgoing)):
            array = np.asarray(source[name])
            if not _finite_rows(array):
                raise ReimplementationError(f"{day} {name} has NaN or inf")
            maps[name][cursor:stop] = array
            finite_rows += int(array.shape[0])
            del array
        for name in INDEX:
            left = np.asarray(incoming[name]).reshape(-1)
            right = np.asarray(outgoing[name]).reshape(-1)
            if not np.array_equal(left, right):
                raise ReimplementationError(f"{day} input/target {name} differ")
            indexes[name][cursor:stop] = left
        del incoming, outgoing
        cursor = stop
    if not np.array_equal(indexes["target_slot"], indexes["window_start_slot"] + (int(n_his) - 1)):
        raise ReimplementationError(f"{rate}/{split} target_slot is not the last history slot")
    for name, array in maps.items():
        array.flush()
        del array
    for name, array in indexes.items():
        np.save(partial / f"{name}.npy", array)
    manifest = {
        "schema": SCHEMA,
        "fingerprint": fingerprint,
        "directory": partial.as_posix(),
        "data_root": root.as_posix(),
        "rate": rate,
        "split": split,
        "input_type": input_type,
        "target_type": target_type,
        "days": days,
        "count": total,
        "sources": sources,
        "finite_rows_checked": finite_rows,
        "n_his": int(n_his),
        "num_nodes": int(num_nodes),
    }
    (partial / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    dataset = MappedStateWindows(partial, manifest)
    _scaler_probe(dataset, root, rate, input_type, target_type)
    _spot_check(dataset, n_his, num_nodes, output_steps, expected_count)
    return dataset


def _finite_rows(array: np.ndarray, rows: int = 64) -> bool:
    for start in range(0, int(array.shape[0]), rows):
        if not np.isfinite(array[start:start + rows]).all():
            return False
    return True


def _scaler_probe(dataset: MappedStateWindows, root: Path, rate: str, input_type: str, target_type: str) -> None:
    if input_type == ALL_SP_C_INPUT:
        mean, std = read_all_sp_c_input_scaler(root, rate)
        probe = np.array(dataset.x[:8], copy=True, dtype=np.float64) * std + mean
        if float(np.max(np.abs(probe - np.array(dataset.x_raw[:8], copy=True)))) > 1e-3:
            raise ReimplementationError(f"{rate} all_sp_c x is not z-scored with the merged input scaler")
    mean, std = read_state_target_scaler(root, target_type)
    recovered = invert_target(np.array(dataset.y[:8], copy=True), mean, std)
    if float(np.max(np.abs(np.asarray(recovered) - np.array(dataset.y_raw[:8], copy=True)))) > 1e-3:
        raise ReimplementationError(f"{rate} {target_type} scaler does not recover y_raw")


def _spot_check(dataset: MappedStateWindows, n_his: int, num_nodes: int, output_steps: int, expected_count: int | None) -> None:
    if expected_count is not None and len(dataset) != int(expected_count):
        raise ReimplementationError(f"mapped count {len(dataset)} != {expected_count}")
    if tuple(dataset.x.shape[1:]) != (int(n_his), int(num_nodes), int(dataset.x.shape[-1])):
        raise ReimplementationError(f"mapped x shape {dataset.x.shape} lost the prepared layout")
    if int(dataset.y.shape[1]) != int(output_steps):
        raise ReimplementationError("mapped y output steps drifted")
    picks = [0, len(dataset) - 1, 42 % len(dataset)]
    for index in picks:
        for name in BIG:
            if not np.isfinite(np.array(getattr(dataset, name)[index], copy=True)).all():
                raise ReimplementationError(f"mapped {name}[{index}] is not finite")
        if int(dataset.target_slot[index]) != int(dataset.window_start_slot[index]) + int(n_his) - 1:
            raise ReimplementationError("mapped target_slot probe failed")
