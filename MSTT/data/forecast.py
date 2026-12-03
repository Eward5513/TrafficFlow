"""Next-slot forecast views over the published reconstruction windows.

The source NPZ files stay last-observed-step reconstruction. This module only
reads them and the shared full-day labels. Method A keeps the partial
observation window and replaces the label with the following slot. Method B
reads a frozen reconstructor cache of physical four-state predictions.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from data_root import data_root, sampling_root_from_window, sampling_window_root, xuancheng26_training_3s_root
from reimplementation.common.data.r_only_npz_dataset import load_json
from reimplementation.common.data.state_windows import read_state_target_scaler
from reimplementation.common.errors import ReimplementationError

HORIZON = 1
HISTORY = 12
STEPS_PER_DAY = 288
PAIRED_PROTOCOL = "paired_h1"
BASE_PROTOCOL = "base_h1"
PARTIAL_SOURCE = "partial_observation"
RECON_SOURCE = "frozen_reconstruction"
RECONSTRUCTOR_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
RECONSTRUCTOR_RUNS = {
    "variable_30min_p5_p15": "20261203T051221_6051f452",
    "variable_1h_p5_p15": "20261203T051221_2afe5701",
    "variable_2h_p5_p15": "20261203T051221_2e04b5d5",
    "variable_day_p5_p15": "20261203T051221_8b7a9dc1",
}
PAIRED_PER_DAY = 265
BASE_PER_DAY = 276
SPLIT_DAYS = {"train": 20, "validation": 4, "test": 5}
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def forecast_enabled(config: Mapping[str, Any]) -> bool:
    return int(config.get("forecast_horizon") or 0) == HORIZON


def protocol_bounds(protocol: str) -> tuple[int, int]:
    if protocol == PAIRED_PROTOCOL:
        return 23, 287
    if protocol == BASE_PROTOCOL:
        return 12, 287
    raise ValueError(f"unknown forecast protocol {protocol!r}")


def keep_mask(window_start: np.ndarray, protocol: str) -> np.ndarray:
    """Rows of a reconstruction day whose history can supply one next-slot label."""
    start = np.asarray(window_start)
    forecast = start + HISTORY
    history_end = start + HISTORY - 1
    low, high = protocol_bounds(protocol)
    return (forecast >= low) & (forecast <= high) & (history_end >= 0) & (history_end < STEPS_PER_DAY)


def expected_count(split: str, protocol: str) -> int:
    per_day = PAIRED_PER_DAY if protocol == PAIRED_PROTOCOL else BASE_PER_DAY
    return int(SPLIT_DAYS[split] * per_day)


def training_root_from_window(window_root: Path) -> Path:
    sampling = sampling_root_from_window(window_root)
    return sampling.parents[2]


def sequence_path(window_root: Path, split: str, day: str) -> Path:
    return training_root_from_window(window_root) / "shared" / "sequence_targets_12step" / split / f"{day}.npz"


def cache_root() -> Path:
    return (
        data_root()
        / "xuancheng26"
        / "training_results_3s"
        / "operations"
        / "mstt_ad32_forecast_h1_p5_p15"
        / "reconstruction_cache"
    )


def reconstructor_dir(dataset_id: str, run_id: str) -> Path:
    return (
        data_root()
        / "xuancheng26/training_results_3s/datasets"
        / dataset_id
        / "physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15"
        / RECONSTRUCTOR_EXPERIMENT
        / "seed_42"
        / run_id
    )


def _normalize(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((raw - mean.reshape((1,) * (raw.ndim - 1) + (-1,))) / std.reshape((1,) * (raw.ndim - 1) + (-1,))).astype(np.float32)


def _scaler(window_root: Path) -> tuple[np.ndarray, np.ndarray]:
    mean, std = read_state_target_scaler(window_root, "all")
    return np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)


class NextStepForecastDataset(Dataset):
    """One split of next-slot samples. ``reopen`` builds the same labels for another sampling seed."""

    def __init__(
        self,
        data_root: Path,
        rate: str,
        split: str,
        *,
        protocol: str,
        source: str,
        num_nodes: int = 1406,
        dataset_id: str = "",
        reconstructor_run_id: str = "",
        checkpoint_sha256: str = "",
    ) -> None:
        self.data_root = Path(data_root)
        self.rate = str(rate)
        self.split = str(split)
        self.protocol = str(protocol)
        self.source = str(source)
        self.num_nodes = int(num_nodes)
        self.dataset_id = str(dataset_id)
        self.reconstructor_run_id = str(reconstructor_run_id)
        self.checkpoint_sha256 = str(checkpoint_sha256)
        self.input_type = "all_sp_c" if source == PARTIAL_SOURCE else "all"
        self.target_type = "all"
        self.n_his = HISTORY
        arrays = _load_split(self)
        self.x = arrays["x"]
        self.x_raw = arrays["x_raw"]
        self.y = arrays["y"]
        self.y_raw = arrays["y_raw"]
        self.day_index = arrays["day_index"]
        self.date = arrays["date"]
        self.window_start_slot = arrays["window_start_slot"]
        self.history_end_slot = arrays["history_end_slot"]
        self.target_slot = arrays["forecast_target_slot"]
        self.forecast_target_slot = self.target_slot
        per_day = PAIRED_PER_DAY if protocol == PAIRED_PROTOCOL else BASE_PER_DAY
        day_count = len(set(self.date.tolist()))
        if int(self.x.shape[0]) != per_day * day_count:
            raise ReimplementationError(
                f"{split} forecast count {self.x.shape[0]} != {per_day} per day across {day_count} days"
            )
        if day_count == SPLIT_DAYS[split] and int(self.x.shape[0]) != expected_count(split, protocol):
            raise ReimplementationError(f"{split} forecast count {self.x.shape[0]} != {expected_count(split, protocol)}")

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
            "history_end_slot": torch.tensor(int(self.history_end_slot[index]), dtype=torch.int64),
            "target_slot": torch.tensor(int(self.target_slot[index]), dtype=torch.int64),
            "sample_index": torch.tensor(int(index), dtype=torch.int64),
        }

    def reopen(self, data_root: Path) -> "NextStepForecastDataset":
        return NextStepForecastDataset(
            data_root,
            self.rate,
            self.split,
            protocol=self.protocol,
            source=self.source,
            num_nodes=self.num_nodes,
            dataset_id=self.dataset_id,
            reconstructor_run_id=self.reconstructor_run_id,
            checkpoint_sha256=self.checkpoint_sha256,
        )

    def identity_rows(self) -> list[tuple[str, int]]:
        return [(str(day), int(slot)) for day, slot in zip(self.date.tolist(), self.target_slot.tolist())]


def _load_split(dataset: NextStepForecastDataset) -> dict[str, np.ndarray]:
    manifest = load_json(dataset.data_root / "split_manifest.json")
    days = [str(day) for day in manifest[dataset.split]]
    mean, std = _scaler(dataset.data_root)
    pieces: dict[str, list[np.ndarray]] = {key: [] for key in (
        "x", "x_raw", "y", "y_raw", "day_index", "date", "window_start_slot", "history_end_slot", "forecast_target_slot",
    )}
    for day in days:
        directory = dataset.data_root / dataset.rate / dataset.split / day
        with np.load(directory / "all_sp_c.npz") as observed, np.load(directory / "all.npz") as reference, np.load(sequence_path(dataset.data_root, dataset.split, day)) as full:
            start = np.asarray(observed["window_start_slot"])
            if not np.array_equal(start, np.arange(start.shape[0])):
                raise ReimplementationError(f"{day} reconstruction windows are not contiguous")
            mask = keep_mask(start, dataset.protocol)
            chosen = np.nonzero(mask)[0]
            forecast = start[chosen] + HISTORY
            history_end = start[chosen] + HISTORY - 1
            labels = np.asarray(full["full_raw"][forecast], dtype=np.float32)[:, None, :, :]
            reference_rows = forecast - (HISTORY - 1)
            reference_raw = np.asarray(reference["y_raw"][reference_rows], dtype=np.float32)
            if int(np.max(np.abs(reference_raw.astype(np.float64) - labels.astype(np.float64)))) != 0:
                gap = float(np.max(np.abs(reference_raw.astype(np.float64) - labels.astype(np.float64))))
                raise ReimplementationError(f"{day} next-slot label differs from full_raw and all.npz by {gap}")
            if dataset.source == PARTIAL_SOURCE:
                model_x = np.asarray(observed["x"][chosen], dtype=np.float32)
                model_raw = np.asarray(observed["x_raw"][chosen], dtype=np.float32)
            else:
                model_raw = _windows_from_cache(_read_recon(dataset, day), history_end)
                model_x = _normalize(model_raw, mean, std)
            pieces["x"].append(model_x)
            pieces["x_raw"].append(model_raw)
            pieces["y_raw"].append(labels)
            pieces["y"].append(_normalize(labels, mean, std))
            pieces["day_index"].append(np.asarray(observed["day_index"])[chosen])
            pieces["date"].append(np.full(chosen.shape, day))
            pieces["window_start_slot"].append(start[chosen].astype(np.int64))
            pieces["history_end_slot"].append(history_end.astype(np.int64))
            pieces["forecast_target_slot"].append(forecast.astype(np.int64))
    return {key: np.concatenate(values, axis=0) for key, values in pieces.items()}


def _cache_file(dataset: NextStepForecastDataset, day: str) -> Path:
    sampling = sampling_root_from_window(dataset.data_root)
    seed_name = dataset.data_root.parents[1].name
    return cache_root() / dataset.dataset_id / seed_name / dataset.split / f"{day}.npz"


def _read_recon(dataset: NextStepForecastDataset, day: str) -> np.ndarray:
    path = _cache_file(dataset, day)
    if not path.is_file():
        raise ReimplementationError(f"missing reconstruction cache {path}")
    with np.load(path) as payload:
        slots = np.asarray(payload["slot_ids"])
        values = np.asarray(payload["recon_raw"], dtype=np.float32)
    if not np.array_equal(slots, np.arange(11, 288)):
        raise ReimplementationError(f"{path} slot_ids are not 11..287")
    if values.shape != (277, dataset.num_nodes, 4):
        raise ReimplementationError(f"{path} recon_raw shape {values.shape}")
    return values


def _windows_from_cache(recon: np.ndarray, history_end: np.ndarray) -> np.ndarray:
    """``recon`` is slot 11..287. A window ending at ``h`` reads slots ``h-11``..``h``."""
    windows = np.empty((history_end.shape[0], HISTORY, recon.shape[1], 4), dtype=np.float32)
    for step in range(HISTORY):
        slot = history_end - (HISTORY - 1 - step)
        windows[:, step] = recon[slot - 11]
    return windows


def build_reconstruction_cache(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """Run the frozen same-frequency D model once per reconstruction window."""
    from MSTT.config import restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import TaskRun

    dataset_id = str(config["dataset_id"])
    run_id = str(config.get("reconstructor_run_id") or RECONSTRUCTOR_RUNS[dataset_id])
    source = reconstructor_dir(dataset_id, run_id)
    checkpoint = source / "best_checkpoint.pt"
    if not checkpoint.is_file():
        raise ReimplementationError(f"missing reconstructor checkpoint {checkpoint}")
    checkpoint_sha = _sha256_file(checkpoint)
    raw = json.loads((source / "resolved_config.json").read_text(encoding="utf-8"))
    saved = with_legacy_defaults(raw)
    restored = json.loads(json.dumps(saved))
    from MSTT.config import load_config

    model_config = load_config(None)
    model_config.update({key: restored[key] for key in model_config if key in restored})
    restore_saved_model_fields(model_config, raw)
    model_config["device"] = str(device)
    model_config["dataset_id"] = dataset_id
    model_config["run_id"] = run_id
    model_config["forecast_horizon"] = 0
    holder = TaskRun(model_config, task="AllSpC2All", rate="p5_p15", output_root=Path(model_config["output_root"]), splits=())
    holder.run_dir = source
    model = holder.build_model()
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    before = _parameter_sha(model)
    mean, std = holder.mean_y, holder.std_y
    manifest = load_json(holder.data_root / "split_manifest.json")
    written = []
    for split in ("train", "validation", "test"):
        seeds = (int(config.get("train_sampling_seed", 42)),) if split == "train" else (42, 43, 44, 45, 46)
        for seed in seeds:
            root = sampling_window_root(sampling_root_from_window(holder.data_root), seed)
            for day in manifest[split]:
                destination = cache_root() / dataset_id / f"seed_{seed}" / split / f"{day}.npz"
                if _cache_current(destination, checkpoint_sha):
                    written.append(destination.as_posix())
                    continue
                _write_one_day(
                    model, root, "p5_p15", split, str(day), destination, mean, std, device, checkpoint_sha,
                )
                written.append(destination.as_posix())
    after = _parameter_sha(model)
    if after != before:
        raise ReimplementationError("frozen reconstructor parameters changed while the cache was built")
    del model
    return {"checkpoint": checkpoint.as_posix(), "checkpoint_sha256": checkpoint_sha, "parameter_sha256": before, "files": len(written)}


def ensure_test_cache(config: Mapping[str, Any], device: torch.device) -> None:
    """Lazy test caches, generated only after checkpoint selection."""
    if str(config.get("forecast_input_source") or "") != RECON_SOURCE:
        return
    # Reuse the same writer by temporarily asking for the test split through a narrow call.
    dataset_id = str(config["dataset_id"])
    run_id = str(config.get("reconstructor_run_id") or RECONSTRUCTOR_RUNS[dataset_id])
    source = reconstructor_dir(dataset_id, run_id)
    checkpoint = source / "best_checkpoint.pt"
    checkpoint_sha = _sha256_file(checkpoint)
    from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import TaskRun

    raw = json.loads((source / "resolved_config.json").read_text(encoding="utf-8"))
    restored = with_legacy_defaults(raw)
    model_config = load_config(None)
    model_config.update({key: restored[key] for key in model_config if key in restored})
    restore_saved_model_fields(model_config, raw)
    model_config["device"] = str(device)
    model_config["dataset_id"] = dataset_id
    model_config["run_id"] = run_id
    model_config["forecast_horizon"] = 0
    holder = TaskRun(model_config, task="AllSpC2All", rate="p5_p15", output_root=Path(model_config["output_root"]), splits=())
    model = holder.build_model()
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    mean, std = holder.mean_y, holder.std_y
    manifest = load_json(holder.data_root / "split_manifest.json")
    for seed in (42, 43, 44, 45, 46):
        root = sampling_window_root(sampling_root_from_window(holder.data_root), seed)
        for day in manifest["test"]:
            destination = cache_root() / dataset_id / f"seed_{seed}" / "test" / f"{day}.npz"
            if _cache_current(destination, checkpoint_sha):
                continue
            _write_one_day(model, root, "p5_p15", "test", str(day), destination, mean, std, device, checkpoint_sha)


def _cache_current(path: Path, checkpoint_sha: str) -> bool:
    side = path.with_suffix(".json")
    if not path.is_file() or not side.is_file():
        return False
    meta = json.loads(side.read_text(encoding="utf-8"))
    return meta.get("checkpoint_sha256") == checkpoint_sha and meta.get("slots") == "11..287"


def _write_one_day(model, window_root: Path, rate: str, split: str, day: str, destination: Path, mean, std, device, checkpoint_sha: str) -> None:
    from MSTT.trainer import time_features

    path = window_root / rate / split / day / "all_sp_c.npz"
    with np.load(path) as payload:
        values = np.asarray(payload["x"], dtype=np.float32)
        starts = np.asarray(payload["window_start_slot"], dtype=np.int64)
        weekdays = np.asarray(payload["day_index"], dtype=np.int64)
    if values.shape[0] != 277:
        raise ReimplementationError(f"{path} has {values.shape[0]} windows, expected 277")
    outputs = []
    batch = 32
    for begin in range(0, values.shape[0], batch):
        stop = min(begin + batch, values.shape[0])
        batch_map = {
            "x": torch.from_numpy(values[begin:stop]).to(device),
            "window_start_slot": torch.from_numpy(starts[begin:stop]).to(device),
            "target_slot": torch.from_numpy(starts[begin:stop] + HISTORY - 1).to(device),
            "day_index": torch.from_numpy(weekdays[begin:stop]).to(device),
        }
        tod, dow = time_features(batch_map, HISTORY)
        with torch.inference_mode():
            pred = model.forward_with_aux(batch_map["x"], tod, dow)["final_pred"]
        physical = pred.float().cpu().numpy() * std.reshape(1, 1, -1) + mean.reshape(1, 1, -1)
        outputs.append(physical.astype(np.float32))
    recon = np.concatenate(outputs, axis=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, slot_ids=np.arange(11, 288, dtype=np.int64), recon_raw=recon, date=np.asarray(day), split=np.asarray(split))
    os.replace(temporary, destination)
    side = destination.with_suffix(".json")
    side.write_text(json.dumps({
        "checkpoint_sha256": checkpoint_sha,
        "slots": "11..287",
        "count": 277,
        "units": "raw vehicle counts after the full target scaler",
        "prediction": "projected final_pred",
        "date": day,
        "split": split,
    }, indent=2) + "\n", encoding="utf-8")


def _parameter_sha(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_real_forecast(dataset_id: str = "variable_30min_p5_p15") -> dict[str, Any]:
    """Check every published day without retaining the observation tensors."""
    root = sampling_window_root(
        xuancheng26_training_3s_root() / "datasets" / dataset_id / "sampling_seeds",
        42,
    )
    manifest = load_json(root / "split_manifest.json")
    max_gap = 0.0
    counts = {}
    first = None
    for split, days in (("train", manifest["train"]), ("validation", manifest["validation"]), ("test", manifest["test"])):
        total = 0
        for day in days:
            directory = root / "p5_p15" / split / str(day)
            with np.load(directory / "all_sp_c.npz") as observed, np.load(directory / "all.npz") as reference, np.load(sequence_path(root, split, str(day))) as full:
                start = np.asarray(observed["window_start_slot"])
                if not np.array_equal(start, np.arange(start.shape[0])):
                    raise ReimplementationError(f"{dataset_id} {day} windows are not contiguous")
                mask = keep_mask(start, PAIRED_PROTOCOL)
                forecast = start[mask] + HISTORY
                labels = np.asarray(full["full_raw"][forecast], dtype=np.float32)
                reference_raw = np.asarray(reference["y_raw"][forecast - (HISTORY - 1), 0], dtype=np.float32)
                gap = float(np.max(np.abs(reference_raw.astype(np.float64) - labels.astype(np.float64))))
                max_gap = max(max_gap, gap)
                if gap != 0.0:
                    raise ReimplementationError(f"{dataset_id} {day} label gap {gap}")
                total += int(mask.sum())
                if first is None:
                    first = (str(day), int(forecast[0]), int(start[mask][0]), int(forecast[-1]), int(start[mask][-1]))
        counts[split] = total
        if total != expected_count(split, PAIRED_PROTOCOL):
            raise ReimplementationError(f"{dataset_id} {split} count {total}")
    if first != ("2023_04_01", 23, 11, 287, 275):
        raise ReimplementationError(f"unexpected first-day bounds {first}")
    return {"dataset_id": dataset_id, "counts": counts, "max_label_gap": max_gap, "first_day": first}


def forecast_index_spans(window_root: Path, rate: str, split: str, protocol: str) -> list[dict[str, Any]]:
    """Day spans in forecast-dataset order. Slots come from the published windows; tensors are not copied."""
    manifest = load_json(Path(window_root) / "split_manifest.json")
    spans = []
    offset = 0
    for day in manifest[split]:
        path = Path(window_root) / rate / split / str(day) / "all_sp_c.npz"
        with np.load(path) as payload:
            start = np.asarray(payload["window_start_slot"])
            weekday = np.asarray(payload["day_index"])
        mask = keep_mask(start, protocol)
        chosen = start[mask]
        count = int(chosen.shape[0])
        spans.append(
            {
                "date": str(day),
                "start": offset,
                "count": count,
                "target_slot": chosen + HISTORY,
                "window_start_slot": chosen.astype(np.int64),
                "day_index": weekday[mask],
            }
        )
        offset += count
    return spans


def index_hash(dataset: NextStepForecastDataset) -> str:
    digest = hashlib.sha256()
    for day, slot in dataset.identity_rows():
        digest.update(f"{day}:{slot}\n".encode("utf-8"))
    return digest.hexdigest()
