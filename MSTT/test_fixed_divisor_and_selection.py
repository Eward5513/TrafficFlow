"""Fixed channel divisors and the two validation checkpoint rules."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from MSTT.data.input_normalization import (  # noqa: E402
    divide_raw,
    fixed_divisor_normalization,
    load_probe_window,
    parse_scale_divisors,
)
from MSTT.trainer import (  # noqa: E402
    BEST_BY_INFLOW_FILE,
    BEST_BY_LOSS_FILE,
    PENDING_LOSS_FILE,
    commit_epoch_checkpoints,
    earliest_minimum,
    recover_uncommitted_best,
    run_is_complete,
    stamp_checkpoint,
)
from reimplementation.common.utils.checkpoint import load_checkpoint  # noqa: E402

DIVISORS = [1.0, 1.0, 1.0, 1.0, 2.0, 300.0]


def _payload(epoch: int, *, best_epoch: int, best_metric: float, loss_epoch: int, loss_metric: float) -> dict:
    return {
        "model_state_dict": {"marker": torch.tensor([float(epoch)])},
        "optimizer_state_dict": {},
        "scheduler_state_dict": None,
        "epoch": epoch,
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "best_by_loss_epoch": loss_epoch,
        "best_by_loss_metric": loss_metric,
        "config": {"input_normalization_mode": "fixed_divisor", "input_scale_divisors": DIVISORS},
        "penetration_rate": "p5_p15",
        "seed": 42,
        "model_parameter_count": 1,
        "graph_sha256": "g",
        "data_file_sha256": "d",
        "normalization_sha256": "n",
        "code_version": "test",
    }


def test_divisors() -> None:
    raw = np.array([0.0, 1.0, 2.0, 3.0, 40.0, 150.0], dtype=np.float32)
    original = raw.copy()
    scaled = divide_raw(raw, DIVISORS)
    assert np.allclose(scaled, [0.0, 1.0, 2.0, 3.0, 20.0, 0.5])
    assert np.array_equal(raw, original)
    assert np.allclose(divide_raw(np.zeros(6), DIVISORS), 0.0)
    assert float(divide_raw(np.array([0, 0, 0, 0, 0, 600.0]), DIVISORS)[-1]) == 2.0
    spec = fixed_divisor_normalization(parse_scale_divisors(DIVISORS))
    again = spec.transform(raw)
    assert np.allclose(again, scaled)
    assert raw.sum() == original.sum()


def test_objective_can_disagree_with_final_mae() -> None:
    rows = [
        {"epoch": 0, "selection_value": 2.0, "val_loss": 1.0, "val_raw_mae": 3.0, "val_objective_loss": 2.5, "val_inflow_mae": 2.0},
        {"epoch": 1, "selection_value": 2.2, "val_loss": 1.4, "val_raw_mae": 1.0, "val_objective_loss": 1.9, "val_inflow_mae": 2.2},
        {"epoch": 2, "selection_value": 2.2, "val_loss": 1.4, "val_raw_mae": 1.0, "val_objective_loss": 1.9, "val_inflow_mae": 2.2},
    ]
    assert int(earliest_minimum(rows, "val_loss")["epoch"]) == 0
    assert int(earliest_minimum(rows, "val_objective_loss")["epoch"]) == 1
    assert int(earliest_minimum(rows, "selection_value")["epoch"]) == 0


def test_checkpoint_rules(tmp: Path) -> None:
    last = _payload(1, best_epoch=1, best_metric=2.0, loss_epoch=1, loss_metric=1.5)
    body = stamp_checkpoint(last, "best_by_inflow", 2.0)
    loss = stamp_checkpoint(last, "best_by_loss", 1.5)
    commit_epoch_checkpoints(tmp, last, inflow_payload=body, loss_payload=loss)
    assert int(load_checkpoint(tmp / BEST_BY_INFLOW_FILE)["epoch"]) == 1
    assert int(load_checkpoint(tmp / BEST_BY_LOSS_FILE)["epoch"]) == 1

    # Same round, only the loss rule moves.
    last2 = _payload(2, best_epoch=1, best_metric=2.0, loss_epoch=2, loss_metric=1.2)
    commit_epoch_checkpoints(tmp, last2, loss_payload=stamp_checkpoint(last2, "best_by_loss", 1.2))
    assert int(load_checkpoint(tmp / BEST_BY_INFLOW_FILE)["epoch"]) == 1
    assert int(load_checkpoint(tmp / BEST_BY_LOSS_FILE)["epoch"]) == 2

    # A future pending is dropped. A pending that matches last is installed.
    future = _payload(4, best_epoch=1, best_metric=2.0, loss_epoch=4, loss_metric=0.1)
    from reimplementation.common.utils.checkpoint import save_checkpoint

    save_checkpoint(tmp / PENDING_LOSS_FILE, stamp_checkpoint(future, "best_by_loss", 0.1))
    note = recover_uncommitted_best(tmp)
    assert note and "uncommitted" in note
    assert not (tmp / PENDING_LOSS_FILE).is_file()
    assert int(load_checkpoint(tmp / BEST_BY_LOSS_FILE)["epoch"]) == 2

    pending = _payload(2, best_epoch=1, best_metric=2.0, loss_epoch=2, loss_metric=1.2)
    save_checkpoint(tmp / PENDING_LOSS_FILE, stamp_checkpoint(pending, "best_by_loss", 1.2))
    note = recover_uncommitted_best(tmp)
    assert note and "installed" in note
    assert int(load_checkpoint(tmp / BEST_BY_LOSS_FILE)["epoch"]) == 2

    meta = {"status": "completed", "checkpoint_format": 2}
    (tmp / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    for name in (
        "training_history.json", "validation_sampling_metrics.json", "test_sampling_metrics.json",
    ):
        (tmp / name).write_text("{}", encoding="utf-8")
    (tmp / "checkpoint_comparison.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    assert run_is_complete(tmp)
    (tmp / "last_checkpoint.pt").unlink()
    assert run_is_complete(tmp)


def test_real_windows() -> None:
    base = Path("/data5/tzhang174/TrafficFlow/xuancheng26/training_data_3s/datasets/variable_30min_p5_p15/sampling_seeds")
    spec = fixed_divisor_normalization(DIVISORS)
    checks = (
        ("train", 43),
        ("validation", 42),
        ("test", 46),
    )
    seen = []
    for split, seed in checks:
        root = base / f"seed_{seed}" / "flow" / "window_data" / "p5_p15" / split
        path = next(root.glob("*/all_sp_c.npz"))
        with np.load(path, mmap_mode="r") as payload:
            raw = np.array(payload["x_raw"][0], dtype=np.float32, copy=True)
            stored = np.array(payload["x"][0], dtype=np.float32, copy=True)
        raw_before = raw.copy()
        model = spec.transform(raw, out_dtype=raw.dtype)
        assert np.array_equal(raw, raw_before)
        error = float(np.max(np.abs(model.astype(np.float64) - raw.astype(np.float64) / np.asarray(DIVISORS))))
        assert error <= 1e-5, error
        outgoing = path.with_name("all.npz")
        loaded = load_probe_window(path, outgoing, 0, spec)
        probe_error = float(np.max(np.abs(np.asarray(loaded["x"], dtype=np.float64) - np.asarray(model, dtype=np.float64))))
        assert probe_error <= 1e-5
        assert not np.allclose(model, stored)
        seen.append({"split": split, "seed": seed, "file": path.name, "parent": path.parent.name, "max_abs_error": error, "channels": list(raw.shape)})
    print(json.dumps({"real_windows": seen}, ensure_ascii=False))


def main() -> None:
    test_divisors()
    test_objective_can_disagree_with_final_mae()
    tmp = Path("/tmp/mstt_selection_rules")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        test_checkpoint_rules(tmp)
    finally:
        import shutil
        shutil.rmtree(tmp)
    test_real_windows()
    print("fixed_divisor_and_selection_ok")


if __name__ == "__main__":
    main()
