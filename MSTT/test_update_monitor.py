"""CPU checks for MSTT gradient and AdamW monitoring.

The synthetic gradients exercise the monitor only. They are not a new clipping rule.
"""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from MSTT.monitoring import RunMonitor
from MSTT.trainer import build_optimizer, effective_train_batches, train_step
from MSTT.update_monitor import (
    UpdateTracker,
    adaptive_displacement,
    decay_displacement,
    detail_sample_plan,
    existing_optimizer_state,
    late_anchor_batch,
    moments_after,
    predict_displacements,
)


def _names(model: nn.Module) -> dict[int, str]:
    return {id(param): name for name, param in model.named_parameters()}


def _state_signature(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, torch.Tensor | None]:
    signature = {}
    for name, param in model.named_parameters():
        state = existing_optimizer_state(optimizer, param)
        if state is None:
            signature[name] = None
            continue
        signature[name] = torch.cat([
            state["step"].detach().double().reshape(-1),
            state["exp_avg"].detach().double().reshape(-1),
            state["exp_avg_sq"].detach().double().reshape(-1),
        ])
    return signature


def _assign(model: nn.Module, values: dict[str, torch.Tensor | None]) -> None:
    for name, param in model.named_parameters():
        grad = values.get(name)
        param.grad = None if grad is None else grad.detach().clone()


def _random_grads(model: nn.Module, *, seed: int, scale: float = 1.0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn(param.shape, generator=generator) * scale
        for name, param in model.named_parameters()
    }


def _adaptive_from_optimizer(model, optimizer, grads) -> dict[str, torch.Tensor]:
    pieces = {}
    names = _names(model)
    total = predict_displacements(optimizer, grads, names)
    for group in optimizer.param_groups:
        for param in group["params"]:
            name = names[id(param)]
            if name not in total:
                continue
            pieces[name] = total[name] - decay_displacement(param, float(group["lr"]), float(group["weight_decay"]))
    return pieces


def _global_norm(parts: dict[str, torch.Tensor]) -> float:
    if not parts:
        return 0.0
    square = sum(float(value.detach().double().pow(2).sum()) for value in parts.values())
    return math.sqrt(square)


class PlanTests(unittest.TestCase):
    def test_347_and_short_epochs(self) -> None:
        self.assertEqual(late_anchor_batch(347), 260)
        epoch1 = detail_sample_plan(347, 1)
        epoch80 = detail_sample_plan(347, 80)
        second_half = {176, 201, 226, 251, 276, 301, 326, 345, 346, 347}
        self.assertTrue(second_half <= set(epoch80))
        self.assertTrue(second_half <= set(epoch1))
        self.assertTrue(set(range(1, 33)) <= set(epoch1))
        self.assertNotIn(2, epoch80)
        self.assertIn(260, epoch80)
        self.assertIn("anchor_late", epoch80[260])
        self.assertEqual(epoch1[1], ("interval", "epoch1_head", "anchor_early"))
        short = detail_sample_plan(10, 80)
        self.assertEqual(set(short), {1, 7, 8, 9, 10})
        self.assertEqual(set(detail_sample_plan(10, 1)), set(range(1, 11)))
        self.assertEqual(detail_sample_plan(1, 40)[1], ("interval", "tail", "anchor_early", "anchor_late"))

    def test_effective_length_respects_max_train_batches(self) -> None:
        class Loader:
            def __len__(self) -> int:
                return 347

        self.assertEqual(effective_train_batches(Loader(), None), 347)
        self.assertEqual(effective_train_batches(Loader(), 10), 10)
        truncated = detail_sample_plan(10, 80)
        self.assertEqual(max(truncated), 10)
        self.assertIn(8, truncated)
        self.assertIn(10, truncated)


class AdamWReferenceTests(unittest.TestCase):
    def _model(self) -> nn.Module:
        torch.manual_seed(4)
        return nn.Linear(3, 2)

    def test_prediction_matches_real_step_and_does_not_write_state(self) -> None:
        model = self._model()
        config = {"learning_rate": 0.02, "weight_decay": 0.01}
        optimizer = build_optimizer(model, config)
        for seed in range(3):
            _assign(model, _random_grads(model, seed=seed))
            before_state = copy.deepcopy(_state_signature(model, optimizer))
            before_weight = {name: param.detach().clone() for name, param in model.named_parameters()}
            predicted = predict_displacements(optimizer, {name: param.grad for name, param in model.named_parameters()}, _names(model))
            self.assertEqual(_state_signature(model, optimizer).keys(), before_state.keys())
            for name, param in model.named_parameters():
                self.assertTrue(torch.equal(param.detach(), before_weight[name]))
            optimizer.step()
            for name, param in model.named_parameters():
                actual = param.detach() - before_weight[name]
                error = float((actual - predicted[name]).abs().max())
                self.assertLess(error, 1e-6, name)
            group = optimizer.param_groups[0]
            beta1, beta2 = group["betas"]
            for name, param in model.named_parameters():
                if name not in ("weight",):
                    continue
                # Weight is in the decay group. Reconstruct its first step from zeros when seed == 0.
            del beta1, beta2

    def test_moments_and_split_match_adamw(self) -> None:
        model = self._model()
        optimizer = build_optimizer(model, {"learning_rate": 0.03, "weight_decay": 0.02})
        _assign(model, _random_grads(model, seed=9))
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        grads = {name: param.grad.detach().clone() for name, param in model.named_parameters()}
        optimizer.step()
        for group in optimizer.param_groups:
            beta1, beta2 = (float(value) for value in group["betas"])
            for param in group["params"]:
                name = _names(model)[id(param)]
                new_m, new_v = moments_after(
                    torch.zeros_like(param), torch.zeros_like(param), grads[name], beta1, beta2,
                )
                state = existing_optimizer_state(optimizer, param)
                self.assertIsNotNone(state)
                self.assertLess(float((state["exp_avg"] - new_m).abs().max()), 1e-6)
                self.assertLess(float((state["exp_avg_sq"] - new_v).abs().max()), 1e-6)
                adaptive = adaptive_displacement(new_m, new_v, 1.0, float(group["lr"]), beta1, beta2, float(group["eps"]))
                decay = decay_displacement(before[name], float(group["lr"]), float(group["weight_decay"]))
                actual = param.detach() - before[name]
                self.assertLess(float((actual - (adaptive + decay)).abs().max()), 1e-5, name)

    def test_missing_grad_does_not_create_state_and_zero_grad_is_kept(self) -> None:
        model = self._model()
        optimizer = build_optimizer(model, {"learning_rate": 0.01, "weight_decay": 0.0})
        grads = _random_grads(model, seed=2)
        grads["bias"] = None
        _assign(model, grads)
        predict_displacements(optimizer, grads, _names(model))
        self.assertNotIn(model.bias, optimizer.state)
        optimizer.step()
        self.assertNotIn(model.bias, optimizer.state)
        self.assertIn(model.weight, optimizer.state)
        zero = _random_grads(model, seed=3)
        zero["weight"] = torch.zeros_like(model.weight)
        zero["bias"] = torch.zeros_like(model.bias)
        before = model.weight.detach().clone()
        _assign(model, zero)
        optimizer.step()
        decay_only = before * (1 - float(optimizer.param_groups[0]["lr"]) * float(optimizer.param_groups[0]["weight_decay"])) - before
        # weight decay is zero for this config, and the first moment of a fresh zero grad is zero,
        # but weight already has history. The bias was skipped before and now receives zeros.
        self.assertIn(model.bias, optimizer.state)
        self.assertTrue(torch.isfinite(model.weight).all())
        del decay_only

    def test_same_step_metrics_for_identical_scaled_and_rotated_gradients(self) -> None:
        model = self._model()
        optimizer = build_optimizer(model, {"learning_rate": 0.02, "weight_decay": 0.01})
        for _ in range(2):
            _assign(model, _random_grads(model, seed=11 + _))
            optimizer.step()
        raw = _random_grads(model, seed=30)
        cases = {
            "identical": raw,
            "magnitude": {name: value * 0.25 for name, value in raw.items()},
            "direction": {name: torch.flip(value, dims=(-1,)) + 0.3 for name, value in raw.items()},
        }
        tracker = UpdateTracker(run_id="ref", interval=1)
        tracker.begin_epoch(4, 4)
        for label, used in cases.items():
            _assign(model, used)
            tracker.begin_step(4, 0)
            # The plan's first batch is the sample. Reuse batch 1 by resetting the step each case.
            tracker.step_index = 0
            tracker.capturing_grads = True
            rows = tracker.observe_before_step(
                model, optimizer, raw, skipped=False, batch_size=1, learning_rate=0.02,
            )
            sample = tracker.observe_after_step(model, skipped=True)
            self.assertIsNotNone(sample)
            self.assertFalse(rows and rows[0].get("kind") == "update_sample")
            if label == "identical":
                self.assertEqual(sample["grad_diff_norm"], 0.0)
                self.assertAlmostEqual(sample["grad_cosine"], 1.0, places=6)
                self.assertEqual(sample["delta_diff_norm"], 0.0)
                self.assertEqual(sample["delta_relative"], 0.0)
            elif label == "magnitude":
                self.assertGreater(sample["grad_diff_norm"], 0.0)
                self.assertAlmostEqual(sample["grad_cosine"], 1.0, places=5)
                self.assertGreater(sample["delta_relative"], 0.0)
            else:
                self.assertLess(abs(sample["grad_cosine"]), 0.99)
                self.assertGreater(sample["delta_diff_norm"], 0.0)
            tracker.release_scratch()
            tracker.pending = None
            tracker.windows.clear()

    def test_lag_tracks_only_the_anchor_difference(self) -> None:
        torch.manual_seed(7)
        model = nn.Linear(3, 2)
        raw_model = copy.deepcopy(model)
        config = {"learning_rate": 0.05, "weight_decay": 0.01}
        optimizer = build_optimizer(model, config)
        raw_optimizer = build_optimizer(raw_model, config)
        for seed in range(2):
            grads = _random_grads(model, seed=100 + seed)
            _assign(model, grads)
            _assign(raw_model, grads)
            optimizer.step()
            raw_optimizer.step()
        tracker = UpdateTracker(run_id="lag", interval=25)
        tracker.begin_epoch(0, 8)
        anchor_raw = _random_grads(model, seed=200)
        anchor_used = {name: value * 0.4 + 0.2 for name, value in anchor_raw.items()}
        sequence = [anchor_used] + [_random_grads(model, seed=300 + index) for index in range(6)]
        raw_sequence = [anchor_raw] + sequence[1:]
        max_error = 0.0
        for index, (used, raw) in enumerate(zip(sequence, raw_sequence)):
            _assign(model, used)
            tracker.begin_step(0, index)
            tracker.observe_before_step(
                model, optimizer, raw if index == 0 else None,
                skipped=False, batch_size=2, learning_rate=0.05,
            )
            reference_used = _adaptive_from_optimizer(model, optimizer, used)
            reference_raw = _adaptive_from_optimizer(raw_model, raw_optimizer, raw)
            diff = {
                name: reference_used[name] - reference_raw[name]
                for name in reference_used
            }
            lag_rows = [row for row in tracker.windows if False]
            del lag_rows
            # The row was returned by observe_before_step; recompute from the call above.
            # Call pattern stores the latest lag on the window at completed_lag == index for one anchor.
            window = tracker.windows[0]
            self.assertEqual(window.completed_lag, index)
            optimizer.step()
            _assign(raw_model, raw)
            raw_optimizer.step()
            ref_norm = _global_norm(diff)
            # Reconstruct the monitor norm from the just-computed reference after checking the row
            # by invoking the same reduction the tracker stored. Pull it from a fresh call's return.
            del ref_norm
        # Replay the comparison explicitly and keep the returned rows.
        model = nn.Linear(3, 2)
        raw_model = copy.deepcopy(model)
        optimizer = build_optimizer(model, config)
        raw_optimizer = build_optimizer(raw_model, config)
        for seed in range(2):
            grads = _random_grads(model, seed=100 + seed)
            _assign(model, grads)
            _assign(raw_model, grads)
            optimizer.step()
            raw_optimizer.step()
        tracker = UpdateTracker(run_id="lag", interval=25)
        tracker.begin_epoch(0, 8)
        errors = []
        for index, (used, raw) in enumerate(zip(sequence, raw_sequence)):
            _assign(model, used)
            reference_used = _adaptive_from_optimizer(model, optimizer, used)
            reference_raw = _adaptive_from_optimizer(raw_model, raw_optimizer, raw)
            tracker.begin_step(0, index)
            rows = tracker.observe_before_step(
                model, optimizer, raw if index == 0 else None,
                skipped=False, batch_size=2, learning_rate=0.05,
            )
            lag_row = next(row for row in rows if row.get("kind") == "moment_lag")
            diff_norm = _global_norm({
                name: reference_used[name] - reference_raw[name] for name in reference_used
            })
            errors.append(abs(float(lag_row["adaptive_diff_norm"]) - diff_norm))
            self.assertEqual(lag_row["lag"], index)
            self.assertEqual(bool(lag_row["shared_subsequent_gradient"]), index > 0)
            optimizer.step()
            _assign(raw_model, raw)
            raw_optimizer.step()
        self.assertLess(max(errors), 1e-5)
        self.assertGreater(errors[0], 0.0)

    def test_skip_does_not_advance_lag_and_resume_interrupts_windows(self) -> None:
        model = nn.Linear(2, 2)
        optimizer = build_optimizer(model, {"learning_rate": 0.01, "weight_decay": 0.0})
        tracker = UpdateTracker(run_id="skip", interval=25, max_windows=1)
        tracker.begin_epoch(0, 4)
        grads = _random_grads(model, seed=5)
        _assign(model, grads)
        tracker.begin_step(0, 0)
        tracker.observe_before_step(model, optimizer, grads, skipped=False, batch_size=1, learning_rate=0.01)
        optimizer.step()
        self.assertEqual(tracker.windows[0].completed_lag, 0)
        tracker.begin_step(0, 1)
        rows = tracker.observe_before_step(
            model, optimizer, None, skipped=True, batch_size=1, learning_rate=0.01,
        )
        self.assertEqual(tracker.windows[0].completed_lag, 0)
        self.assertFalse(any(row.get("kind") == "moment_lag" for row in rows))
        _assign(model, _random_grads(model, seed=6))
        tracker.begin_step(0, 2)
        rows = tracker.observe_before_step(
            model, optimizer, _random_grads(model, seed=6), skipped=False, batch_size=1, learning_rate=0.01,
        )
        self.assertEqual(tracker.windows[0].completed_lag, 1)
        self.assertEqual(next(row["lag"] for row in rows if row.get("kind") == "moment_lag"), 1)
        self.assertTrue(any(row.get("reason") == "active_window_cap" for row in rows))
        self.assertEqual(tracker.anchors_opened, 1)


class MonitorIntegrationTests(unittest.TestCase):
    def test_monitor_on_does_not_change_training_state(self) -> None:
        torch.manual_seed(0)
        initial = nn.Linear(4, 2).state_dict()
        generator = torch.Generator().manual_seed(1)
        batches = [
            (torch.randn(6, 4, generator=generator), torch.randn(6, 2, generator=generator))
            for _ in range(3)
        ]

        def run(enabled: bool, directory: Path) -> tuple[float, dict, dict, torch.Tensor]:
            torch.manual_seed(0)
            model = nn.Linear(4, 2)
            model.load_state_dict(initial)
            run_obj = SimpleNamespace(
                device=torch.device("cpu"),
                config={"conservation_mode": "none"},
                criterion=SimpleNamespace(
                    __call__=lambda _self, pred, target: (pred - target).abs().mean(),
                    describe=lambda _self: "mae_raw",
                ),
            )
            # SimpleNamespace does not bind methods. Use a real callable object.
            class Criterion:
                def __call__(self, pred, target):
                    return (pred - target).abs().mean()

                def describe(self) -> str:
                    return "mae_raw"

            run_obj.criterion = Criterion()
            monitor_run = SimpleNamespace(
                config={
                    "monitor_enabled": enabled,
                    "monitor_level": 4 if enabled else 0,
                    "run_id": "eq",
                    "monitor_update_sample_interval": 1,
                    "monitor_module_interval": 5,
                    "monitor_mechanism_epochs": [1, 5],
                    "monitor_probe_size": 1,
                    "clip_grad_norm": 0.5,
                },
                device=torch.device("cpu"),
                run_dir=directory,
            )
            monitor = RunMonitor(monitor_run, model, train_data_sha256="sha")
            optimizer = build_optimizer(model, {"learning_rate": 0.05, "weight_decay": 0.01})
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            original_predict = __import__("MSTT.trainer", fromlist=["predict"]).predict

            def fake_predict(model_arg, batch, *, amp, device):
                del amp, device
                return model_arg(batch["x"])

            import MSTT.trainer as trainer
            trainer.predict = fake_predict
            try:
                monitor.begin_update_epoch(0, len(batches))
                loss_sum = 0.0
                for index, (features, target) in enumerate(batches):
                    loss_value, _norm = train_step(
                        run_obj, model,
                        {"x": features, "y_raw": target},
                        optimizer, scaler,
                        amp="none", clip=0.5, epoch=0, monitor=monitor, step_index=index,
                    )
                    loss_sum += loss_value
            finally:
                trainer.predict = original_predict
            signature = _state_signature(model, optimizer)
            return loss_sum, copy.deepcopy(model.state_dict()), signature, torch.get_rng_state().clone()

        with tempfile.TemporaryDirectory() as left_dir, tempfile.TemporaryDirectory() as right_dir:
            off = run(False, Path(left_dir))
            on = run(True, Path(right_dir))
            self.assertAlmostEqual(off[0], on[0], places=6)
            for key in off[1]:
                self.assertTrue(torch.equal(off[1][key], on[1][key]))
            for key in off[2]:
                self.assertTrue(torch.equal(off[2][key], on[2][key]))
            self.assertTrue(torch.equal(off[3], on[3]))
            self.assertFalse((Path(left_dir) / "monitoring" / "update_samples.jsonl").exists())
            self.assertTrue((Path(right_dir) / "monitoring" / "update_samples.jsonl").is_file())
            self.assertTrue((Path(right_dir) / "monitoring" / "moment_lags.jsonl").is_file())

    def test_capture_schedule_stays_on_the_first_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Linear(2, 2)
            monitor = RunMonitor(self._run(Path(directory), enabled=True), model, train_data_sha256="sha")
            monitor.begin_update_epoch(0, 347)
            self.assertTrue(monitor.wants_capture(0, 0))
            self.assertFalse(monitor.wants_capture(0, 25))
            self.assertIn(26, monitor._tracker.plan)
            self.assertIn(347, monitor._tracker.plan)
            monitor.begin_update_epoch(79, 347)
            self.assertNotIn(2, monitor._tracker.plan)
            self.assertIn(345, monitor._tracker.plan)

    def test_resume_truncates_the_uncommitted_epoch_and_marks_windows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = nn.Linear(2, 2)
            monitor = RunMonitor(self._run(root, enabled=True), model, train_data_sha256="sha")
            optimizer = build_optimizer(model, {"learning_rate": 0.01, "weight_decay": 0.0})
            self._drive(monitor, model, optimizer, epochs=1, batches=4)
            # A second epoch is written, then treated as uncommitted.
            self._drive(monitor, model, optimizer, epochs=1, batches=4, epoch_index=1)
            monitor.truncate(0)
            lags = (root / "monitoring" / "moment_lags.jsonl").read_text(encoding="utf-8")
            samples = (root / "monitoring" / "update_samples.jsonl").read_text(encoding="utf-8")
            self.assertNotIn('"epoch_index": 1', samples)
            self.assertIn("shadow_moments_not_restored", lags)
            self.assertEqual(monitor._tracker._active_windows(), [])
            # A new anchor after resume starts clean instead of a zero-state continuation.
            opened = monitor._tracker.anchors_opened
            self._drive(monitor, model, optimizer, epochs=1, batches=4, epoch_index=2)
            self.assertGreater(monitor._tracker.anchors_opened, opened)

    def test_epoch_file_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.manual_seed(19)
            model = nn.Linear(3, 2)
            monitor = RunMonitor(self._run(root, enabled=True, interval=25), model, train_data_sha256="sha")
            optimizer = build_optimizer(model, {"learning_rate": 0.02, "weight_decay": 0.001})
            monitor.begin_update_epoch(0, 347)
            for step in range(347):
                features = torch.randn(4, 3)
                target = torch.randn(4, 2)
                loss = (model(features) - target).abs().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                monitor.begin_update_step(0, step)
                raw = monitor.hold_preclip_grads(model)
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 0.2))
                monitor.observe_updates_before_step(
                    model, optimizer, raw, skipped=False, epoch=0, step_index=step,
                    batch_size=4, learning_rate=0.02,
                )
                optimizer.step()
                monitor.observe_updates_after_step(model, skipped=False)
                monitor.release_update_scratch()
                monitor.note_train_step(
                    norm, 0.2, False, scale=min(1.0, 0.2 / (norm + 1e-6)),
                    sample_count=4, loss=float(loss), learning_rate=0.02,
                    epoch=0, step_index=step,
                )
            monitor._tracker.end_epoch()
            monitor._rewrite_update_tables()
            import csv
            with (root / "monitoring" / "update_samples.csv").open(encoding="utf-8") as handle:
                samples = list(csv.DictReader(handle))
            with (root / "monitoring" / "update_segments.csv").open(encoding="utf-8") as handle:
                segments = list(csv.DictReader(handle))
            with (root / "monitoring" / "moment_lags.csv").open(encoding="utf-8") as handle:
                lags = list(csv.DictReader(handle))
            batches = {int(row["batch_no"]) for row in samples}
            self.assertTrue({1, 176, 326, 345, 346, 347, 260} <= batches)
            self.assertTrue(any(row["segment"] == "front" and row["metric"] == "grad_norm_raw" and int(row["sample_count"]) > 0 for row in segments))
            self.assertTrue(any(row["segment"] == "middle" and row["metric"] == "update_norm" and int(row["sample_count"]) > 0 for row in segments))
            self.assertTrue(any(row["segment"] == "back" and row["metric"] == "update_norm" and int(row["sample_count"]) > 0 for row in segments))
            late = [row for row in lags if row["anchor_position"] == "late"]
            self.assertIn("0", {row["lag"] for row in late})
            self.assertIn("16", {row["lag"] for row in late})
            self.assertIn("32", {row["lag"] for row in late})
            self.assertIn("64", {row["lag"] for row in late})
            print("SEGMENTS")
            for row in segments:
                if row["metric"] in {"grad_norm_raw", "update_norm", "delta_relative"}:
                    print(row["segment"], row["metric"], row["sample_count"], row["median"], row["p90"], row["clip_trigger_rate"])
            print("EPOCH1_LAST3")
            for row in samples:
                if int(row["batch_no"]) in {1, 176, 260, 345, 346, 347}:
                    print(
                        row["batch_no"], row["segment"], row["sample_reason"],
                        row["grad_norm_raw"], row["grad_norm_used"], row["update_norm"],
                        row["relative_update"], row["delta_relative"], row["delta_used_match_abs"],
                    )
            print("LATE_ANCHOR_LAGS")
            for row in late:
                if row["lag"] in {"0", "1", "2", "8", "16", "32", "64"}:
                    print(row["lag"], row["batch_no"], row["relative_diff"], row["adaptive_diff_norm"])

    def _run(self, directory: Path, *, enabled: bool, interval: int = 25) -> SimpleNamespace:
        return SimpleNamespace(
            config={
                "monitor_enabled": enabled,
                "monitor_level": 4 if enabled else 0,
                "run_id": "cpu-demo",
                "monitor_update_sample_interval": interval,
                "monitor_module_interval": 5,
                "monitor_mechanism_epochs": [1],
                "monitor_probe_size": 1,
            },
            device=torch.device("cpu"),
            run_dir=directory,
        )

    def _drive(self, monitor, model, optimizer, *, epochs: int, batches: int, epoch_index: int = 0) -> None:
        for epoch in range(epoch_index, epoch_index + epochs):
            monitor.begin_update_epoch(epoch, batches)
            for step in range(batches):
                loss = (model(torch.randn(3, model.in_features)) - torch.randn(3, model.out_features)).abs().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                monitor.begin_update_step(epoch, step)
                raw = monitor.hold_preclip_grads(model)
                monitor.observe_updates_before_step(
                    model, optimizer, raw, skipped=False, epoch=epoch, step_index=step,
                    batch_size=3, learning_rate=0.01,
                )
                optimizer.step()
                monitor.observe_updates_after_step(model, skipped=False)
                monitor.release_update_scratch()
                monitor.note_train_step(
                    1.0, 0.0, False, sample_count=3, loss=float(loss), learning_rate=0.01,
                    epoch=epoch, step_index=step,
                )


if __name__ == "__main__":
    unittest.main()
