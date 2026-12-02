"""Lightweight adaptive-table energy and rank summary.

The effective-rank definition matches the adaptive-embedding audit:
``exp(entropy of the normalized squared singular values)``. This module does
not store singular vectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _energy(values: np.ndarray) -> float:
    return float(np.square(np.asarray(values, dtype=np.float64)).sum())


def _spectrum(matrix: np.ndarray) -> dict[str, Any]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"spectrum matrix must be 2-D, got {values.shape}")
    _left, singular, _right = np.linalg.svd(values, full_matrices=False)
    energy = np.square(singular)
    total = float(energy.sum())
    share = energy / total if total else np.zeros_like(energy)
    safe = np.maximum(share, 1e-300)
    entropy = float(-(share * np.log(safe)).sum()) if total else 0.0
    cumulative = np.cumsum(share) if share.size else share
    thresholds = {}
    for level, name in ((0.50, "50"), (0.75, "75"), (0.90, "90"), (0.95, "95"), (0.99, "99")):
        hit = np.nonzero(cumulative >= level - 1e-12)[0]
        thresholds[name] = int(hit[0] + 1) if hit.size else int(cumulative.size)
    width = int(min(values.shape))
    effective = float(np.exp(entropy)) if total else 0.0
    stable = float(total / np.square(singular[0])) if singular.size and singular[0] else 0.0
    return {
        "effective_rank": effective,
        "stable_rank": stable,
        "configured_dimension": width,
        "effective_rank_over_dimension": effective / width if width else None,
        "thresholds": thresholds,
        "singular_values": [float(item) for item in singular.tolist()],
    }


def summarize_adaptive_table(table: np.ndarray) -> dict[str, Any]:
    """ANOVA energy shares and rank summaries for one ``[T, N, D]`` table."""
    values = np.asarray(table, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError(f"adaptive table must be [T, N, D], got {values.shape}")
    steps, nodes, width = (int(item) for item in values.shape)
    global_mean = values.mean(axis=(0, 1))
    road = values.mean(axis=0) - global_mean.reshape(1, -1)
    position = values.mean(axis=1) - global_mean.reshape(1, -1)
    interaction = values - global_mean.reshape(1, 1, -1) - road.reshape(1, nodes, width) - position.reshape(steps, 1, width)
    total = _energy(values)
    part_energy = {
        "G": _energy(np.broadcast_to(global_mean.reshape(1, 1, width), values.shape)),
        "A": _energy(np.broadcast_to(road.reshape(1, nodes, width), values.shape)),
        "B": _energy(np.broadcast_to(position.reshape(steps, 1, width), values.shape)),
        "C": _energy(interaction),
    }
    static = values.mean(axis=0)
    residual = values - static.reshape(1, nodes, width)
    static_energy = steps * _energy(static)
    residual_energy = _energy(residual)
    feature = _spectrum(values.reshape(steps * nodes, width))
    road_effect = _spectrum(road)
    interaction_feature = _spectrum(interaction.reshape(steps * nodes, width))
    time_axis = _spectrum(values.reshape(steps, nodes * width))
    return {
        "status": "present",
        "shape": [steps, nodes, width],
        "parameter_count": int(values.size),
        "parameter_rms": float(np.sqrt(np.mean(np.square(values)))),
        "energy_total": total,
        "energy_gap_anova": abs(sum(part_energy.values()) - total),
        "energy_gap_static": abs(static_energy + residual_energy - total),
        "energy_share": {name: (value / total if total else None) for name, value in part_energy.items()},
        "static_share": static_energy / total if total else None,
        "residual_share": residual_energy / total if total else None,
        "road_parameter_rms_mean": float(np.sqrt(np.mean(np.square(values), axis=(0, 2))).mean()),
        "position_parameter_rms_mean": float(np.sqrt(np.mean(np.square(values), axis=(1, 2))).mean()),
        "spectra": {
            "full_feature": feature,
            "road_component_A": road_effect,
            "interaction_C": interaction_feature,
            "time_axis": time_axis,
        },
    }
