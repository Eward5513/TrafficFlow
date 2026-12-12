"""Official work/rest label for every window, from the published calendar and the split manifest.

The label follows the natural day of the window, not ``day_index`` (that value is the weekday, and one weekday contains
both a rest day and a work day in this month). Windows do not cross midnight, so one label covers all 12 steps.
Sampling seeds share the dates and the window index, so reopening a seed keeps the same label vector.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from reimplementation.common.data.state_windows import AlignedStateWindowDataset

CALENDAR = Path(__file__).resolve().parents[1] / "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"
CHECKS = {"2023_04_05": 1, "2023_04_23": 0, "2023_04_29": 1}


def load_calendar() -> dict[str, dict]:
    import csv

    rows = {}
    with CALENDAR.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["date"]] = row
    for date, rest in CHECKS.items():
        if int(rows[date]["arranged_rest"]) != rest:
            raise RuntimeError(f"calendar {date} arranged_rest is not {rest}")
    return rows


def calendar_sha256() -> str:
    digest = hashlib.sha256()
    with CALENDAR.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _day_index(starts: np.ndarray) -> np.ndarray:
    """Position of each window inside the split, from the midnight reset of the start slot."""
    return np.concatenate([[0], np.cumsum(starts[1:] <= starts[:-1])]).astype(np.int64)


class DayTypeWindows(Dataset):
    """Thin view over a dated window dataset. Adds ``day_type`` and survives ``reopen``."""

    def __init__(self, base, day_type: np.ndarray, calendar_sha: str):
        if len(base) != len(day_type):
            raise RuntimeError(f"day type length {len(day_type)} != windows {len(base)}")
        self.base = base
        self.day_type = np.asarray(day_type, dtype=np.int64)
        self.calendar_sha256 = calendar_sha

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        item = self.base[index]
        if "routes" in vars(self):
            item["fixed_route_ids"] = self.routes[index]
        item["day_type"] = torch.tensor(int(self.day_type[index]), dtype=torch.int64)
        return item

    def reopen(self, path: Path):
        other = self.base.reopen(path) if hasattr(self.base, "reopen") else AlignedStateWindowDataset(
            path, self.base.rate, self.base.split, input_type=self.base.input_type, target_type=self.base.target_type,
            n_his=self.base.x.shape[1], num_nodes=self.base.x.shape[2], output_steps=self.base.y.shape[1],
            expected_count=len(self.base),
        )
        view = DayTypeWindows(other, self.day_type, self.calendar_sha256)
        for field in ("routes", "dates"):
            if field in vars(self):
                setattr(view, field, vars(self)[field])
        return view


def attach(dataset, split: str):
    """Return a view whose ``day_type`` follows the manifest order. The base dataset is not copied."""
    import json

    calendar = load_calendar()
    manifest = json.loads((Path(dataset.data_root) / "split_manifest.json").read_text(encoding="utf-8"))
    dates = [str(item) for item in manifest[split]]
    for date in dates:
        row = calendar.get(date)
        if row is None:
            raise RuntimeError(f"{split} date {date} is not in the calendar")
        if int(row["dow"]) != int(__import__("datetime").datetime.strptime(date, "%Y_%m_%d").weekday()):
            raise RuntimeError(f"{date} weekday does not match the calendar")
    index = _day_index(np.asarray(dataset.window_start_slot, dtype=np.int64))
    if int(index.max()) + 1 != len(dates):
        raise RuntimeError(f"{split} has {int(index.max()) + 1} window days, the manifest has {len(dates)}")
    labels = np.asarray([int(calendar[dates[i]]["arranged_rest"]) for i in index], dtype=np.int64)
    # The stored weekday must agree with the manifest date. A mismatch means the window order is not the manifest order.
    weekday = np.asarray(dataset.day_index, dtype=np.int64) % 7
    expected = np.asarray([int(calendar[dates[i]]["dow"]) for i in index], dtype=np.int64)
    if not np.array_equal(weekday, expected):
        raise RuntimeError(f"{split} day_index does not follow the manifest dates")
    return DayTypeWindows(dataset, labels, calendar_sha256())


def day_type_from_batch(batch, steps: int) -> torch.Tensor | None:
    if "day_type" not in batch:
        return None
    value = batch["day_type"].long().reshape(-1)
    return value[:, None].expand(-1, int(steps)).contiguous()


def digest_of_labels(dataset) -> str:
    payload = np.ascontiguousarray(getattr(dataset, "day_type", np.asarray([], dtype=np.int64)))
    return hashlib.sha256(payload.tobytes()).hexdigest()
