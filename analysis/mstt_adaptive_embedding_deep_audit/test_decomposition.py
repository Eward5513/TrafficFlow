"""Checks for the adaptive ANOVA split and a no-fixed-point road shuffle."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decomposition as dec
import interventions as iv


def test_anova_is_orthogonal_and_reconstructs() -> None:
    rng = np.random.default_rng(0)
    table = rng.normal(size=(12, 17, 5))
    report = dec.decomposition_report(table)
    if report["max_abs_reconstruction"] > 1e-10:
        raise AssertionError(report["max_abs_reconstruction"])
    if report["energy_gap_anova"] > 1e-8 or report["energy_gap_static"] > 1e-8:
        raise AssertionError((report["energy_gap_anova"], report["energy_gap_static"]))
    if np.max(np.abs(report["road_mean_A"])) > 1e-10:
        raise AssertionError("A is not centered over roads")
    if np.max(np.abs(report["time_mean_B"])) > 1e-10:
        raise AssertionError("B is not centered over time")
    if np.max(np.abs(report["time_mean_C"])) > 1e-10 or np.max(np.abs(report["road_mean_C"])) > 1e-10:
        raise AssertionError("C is not centered")
    scaled = dec.component_scale(table, "A", 1.0)
    if np.max(np.abs(scaled - table)) > 1e-10:
        raise AssertionError("alpha=1 changed the table")


def test_derangement_and_extreme_pairs() -> None:
    rng = np.random.default_rng(1)
    labels = np.array([0, 0, 0, 1, 1, 2])
    assignment = iv.grouped_road_permutation(labels, rng)
    if not np.all(assignment[:3] != np.arange(3)) or set(assignment[:3]) != {0, 1, 2}:
        raise AssertionError(assignment)
    paired = iv.extreme_flow_pairing(np.array([1.0, 5.0, 2.0, 9.0]))
    if paired.tolist() != [3, 2, 1, 0]:
        raise AssertionError(paired.tolist())
    table = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    moved = iv.permute_roads(table, np.array([2, 0, 1]))
    if not np.allclose(moved[:, 0], table[:, 2]):
        raise AssertionError("road permutation did not move the whole time axis")


def test_road_mask_uses_the_road_axis() -> None:
    import torch
    from run_audit import apply_road_mask

    error = torch.arange(16 * 1 * 1406 * 4, dtype=torch.float32).reshape(16, 1, 1406, 4)
    chosen = torch.zeros(1406, dtype=torch.bool)
    chosen[:3] = True
    selected = apply_road_mask(error, chosen)
    if tuple(selected.shape) != (16, 1, 3, 4):
        raise AssertionError(selected.shape)
    if not torch.equal(selected[:, :, 0, :], error[:, :, 0, :]):
        raise AssertionError("masked roads are not axis -2")
    try:
        error[..., chosen]
    except IndexError:
        pass
    else:
        raise AssertionError("indexing the channel axis with a road mask should fail")


def main() -> None:
    test_anova_is_orthogonal_and_reconstructs()
    test_derangement_and_extreme_pairs()
    test_road_mask_uses_the_road_axis()
    print("decomposition checks passed")


if __name__ == "__main__":
    main()
