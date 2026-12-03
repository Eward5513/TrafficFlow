"""Synthetic checks for the next-slot forecast index and time features."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from MSTT.config import default_config, finalize_monitor, validate_config
from MSTT.data.dataset import time_features
from MSTT.data.forecast import (
    BASE_PER_DAY,
    PAIRED_PER_DAY,
    RECON_SOURCE,
    NextStepForecastDataset,
    keep_mask,
    _windows_from_cache,
)


class ForecastIndexTests(unittest.TestCase):
    def test_paired_and_base_counts(self) -> None:
        starts = np.arange(277)
        self.assertEqual(int(keep_mask(starts, "paired_h1").sum()), PAIRED_PER_DAY)
        self.assertEqual(int(keep_mask(starts, "base_h1").sum()), BASE_PER_DAY)
        paired = starts[keep_mask(starts, "paired_h1")]
        self.assertEqual(int(paired[0]), 11)
        self.assertEqual(int(paired[-1]), 275)
        self.assertEqual(int(paired[0] + 12), 23)
        self.assertEqual(int(paired[-1] + 12), 287)

    def test_time_features_use_history_and_the_next_slot(self) -> None:
        batch = {
            "window_start_slot": torch.tensor([11, 275]),
            "history_end_slot": torch.tensor([22, 286]),
            "target_slot": torch.tensor([23, 287]),
            "day_index": torch.tensor([0, 5]),
        }
        slots, _weekday = time_features(batch, 12)
        self.assertTrue(torch.equal(slots[:, -1], batch["history_end_slot"]))
        self.assertTrue(torch.equal(slots[:, 0], batch["window_start_slot"]))

    def test_reconstruction_windows_follow_each_history_end(self) -> None:
        recon = np.arange(277 * 2 * 4, dtype=np.float32).reshape(277, 2, 4)
        history_end = np.array([22, 286])
        windows = _windows_from_cache(recon, history_end)
        self.assertEqual(windows.shape, (2, 12, 2, 4))
        self.assertTrue(np.array_equal(windows[0, 0], recon[0]))
        self.assertTrue(np.array_equal(windows[0, -1], recon[11]))
        self.assertTrue(np.array_equal(windows[1, 0], recon[264]))
        self.assertTrue(np.array_equal(windows[1, -1], recon[275]))

    def test_configs_keep_the_adaptive32_widths(self) -> None:
        direct = default_config()
        direct.update(
            {
                "target_mode": "next-observed-step",
                "forecast_horizon": 1,
                "forecast_sample_protocol": "paired_h1",
                "forecast_input_source": "partial_observation",
                "d_model": 96,
                "adaptive_embedding_dim": 32,
                "base_embedding_dim": 64,
                "use_adaptive_embedding": True,
                "adaptive_embedding_fusion": "concat",
                "embedding_fusion": "concat",
                "value_embedding_mode": "state_aux_gate",
                "value_embedding_dim": 32,
                "ffn_hidden_dim": 176,
                "num_heads": 4,
                "conservation_mode": "projected",
                "selection_metric": "mean_validation_mae",
                "early_stop_patience": None,
                "monitor_enabled": True,
            }
        )
        finalize_monitor(direct, {"monitor_enabled": True})
        validate_config(direct)
        recon = dict(direct)
        recon["forecast_input_source"] = RECON_SOURCE
        recon["reconstructor_run_id"] = "20261203T051221_6051f452"
        recon["value_embedding_mode"] = "separate_mlp"
        validate_config(recon)


def _write_fixture(root: Path, label_bias: float) -> Path:
    training = root / "training_data_3s"
    window = training / "datasets" / "fixture" / "sampling_seeds" / "seed_42" / "flow" / "window_data"
    day = window / "p5_p15" / "train" / "day_a"
    seq = training / "shared" / "sequence_targets_12step" / "train"
    day.mkdir(parents=True, exist_ok=True)
    seq.mkdir(parents=True, exist_ok=True)
    starts = np.arange(277)
    full = np.arange(288 * 2 * 4, dtype=np.float32).reshape(288, 2, 4) + float(label_bias)
    observed = np.zeros((277, 12, 2, 6), dtype=np.float32)
    for row, start in enumerate(starts):
        observed[row, :, :, 0] = full[start:start + 12, :, 0]
    y_raw = full[starts + 11][:, None, :, :]
    common = {
        "window_start_slot": starts,
        "target_slot": starts + 11,
        "day_index": np.zeros(277, dtype=np.int64),
    }
    np.savez(
        day / "all_sp_c.npz",
        x=observed,
        x_raw=observed.copy(),
        channels=np.asarray(["inflow", "outflow", "accumulation_start", "accumulation_end", "average_speed_raw", "speed_observation_count"]),
        **common,
    )
    np.savez(day / "all.npz", y=y_raw, y_raw=y_raw, **common)
    np.savez(seq / "day_a.npz", full_raw=full, channels=np.asarray(["inflow", "outflow", "accumulation_start", "accumulation_end"]))
    (window / "split_manifest.json").write_text('{"train": ["day_a"], "validation": [], "test": []}\n', encoding="utf-8")
    channels = ["inflow", "outflow", "accumulation_start", "accumulation_end"]
    (window / "state_normalization.json").write_text(
        '{"fit_split": "train", "target": {'
        + ", ".join(f'"{name}": {{"mean": 0.0, "std": 1.0}}' for name in channels)
        + '}}\n',
        encoding="utf-8",
    )
    return window


class ForecastFixtureTests(unittest.TestCase):
    def test_label_change_does_not_change_the_input_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            window = _write_fixture(root, 0.0)
            first = NextStepForecastDataset(window, "p5_p15", "train", protocol="paired_h1", source="partial_observation", num_nodes=2)
            sequence = root / "training_data_3s/shared/sequence_targets_12step/train/day_a.npz"
            with np.load(sequence) as payload:
                full = np.array(payload["full_raw"])
                channels = np.array(payload["channels"])
            full[23] += 10
            np.savez(sequence, full_raw=full, channels=channels)
            target = window / "p5_p15/train/day_a/all.npz"
            with np.load(target) as payload:
                stored = {key: np.array(payload[key]) for key in payload.files}
            stored["y_raw"][12] = full[23][None, :, :]
            stored["y"][12] = stored["y_raw"][12]
            np.savez(target, **stored)
            second = NextStepForecastDataset(window, "p5_p15", "train", protocol="paired_h1", source="partial_observation", num_nodes=2)
            self.assertTrue(np.array_equal(first.x, second.x))
            self.assertGreater(float(np.max(np.abs(first.y_raw[0] - second.y_raw[0]))), 0.0)

    def test_future_observation_is_outside_the_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            window = _write_fixture(root, 0.0)
            original = NextStepForecastDataset(window, "p5_p15", "train", protocol="paired_h1", source="partial_observation", num_nodes=2)
            path = window / "p5_p15" / "train" / "day_a" / "all_sp_c.npz"
            with np.load(path) as payload:
                stored = {key: np.array(payload[key]) for key in payload.files}
            stored["x"][23] += 5
            stored["x_raw"][23] += 5
            np.savez(path, **stored)
            changed = NextStepForecastDataset(window, "p5_p15", "train", protocol="paired_h1", source="partial_observation", num_nodes=2)
            self.assertTrue(np.array_equal(original.x[0], changed.x[0]))


if __name__ == "__main__":
    unittest.main()
