"""Build a replacement adaptive table from the original table.

Every function starts from the saved table. Nothing here updates a module.
"""

from __future__ import annotations

import numpy as np

from decomposition import (
    as_table,
    broadcast_parts,
    component_scale,
    reconstruct_feature_rank,
    reconstruct_time_rank,
    rms_match,
    static_residual,
    two_factor,
)


def _compose(parts: dict[str, np.ndarray], shape: tuple[int, int, int], keep: set[str]) -> np.ndarray:
    broadcast = broadcast_parts(parts, shape)
    total = np.zeros(shape, dtype=np.float64)
    for name in keep:
        total = total + broadcast[name]
    return total


def replace_parts(table: np.ndarray, keep: set[str]) -> np.ndarray:
    values = as_table(table)
    return _compose(two_factor(values), values.shape, keep)


def remove_part(table: np.ndarray, name: str) -> np.ndarray:
    values = as_table(table)
    keep = {"G", "A", "B", "C"} - {name}
    return _compose(two_factor(values), values.shape, keep)


def static_only(table: np.ndarray) -> np.ndarray:
    values = as_table(table)
    static, _residual = static_residual(values)
    return np.broadcast_to(static.reshape(1, *static.shape), values.shape).copy()


def residual_only(table: np.ndarray) -> np.ndarray:
    _static, residual = static_residual(as_table(table))
    return residual


def global_only(table: np.ndarray) -> np.ndarray:
    return replace_parts(table, {"G"})


def zero_like(table: np.ndarray) -> np.ndarray:
    return np.zeros_like(as_table(table))


def roll_time(table: np.ndarray, shift: int) -> np.ndarray:
    return np.roll(as_table(table), int(shift), axis=0)


def reverse_time(table: np.ndarray) -> np.ndarray:
    return as_table(table)[::-1].copy()


def permute_time_global(table: np.ndarray, order: np.ndarray) -> np.ndarray:
    values = as_table(table)
    if list(sorted(int(i) for i in order)) != list(range(values.shape[0])):
        raise ValueError("time permutation is not a permutation of the window")
    return values[np.asarray(order, dtype=np.int64)].copy()


def permute_time_per_road(table: np.ndarray, orders: np.ndarray) -> np.ndarray:
    values = as_table(table)
    orders = np.asarray(orders, dtype=np.int64)
    if orders.shape != (values.shape[1], values.shape[0]):
        raise ValueError(f"per-road orders {orders.shape} do not match roads and positions")
    out = np.empty_like(values)
    for road in range(values.shape[1]):
        out[:, road] = values[orders[road], road]
    return out


def permute_roads(table: np.ndarray, source_for_destination: np.ndarray, *, component: str = "E") -> np.ndarray:
    """Copy road ``source_for_destination[i]`` onto road ``i``.

    ``component='E'`` moves the whole table. ``A`` or ``C`` moves only that
    ANOVA piece and leaves the others in place. A road's 12 positions move together.
    """
    values = as_table(table)
    source = np.asarray(source_for_destination, dtype=np.int64)
    if source.shape != (values.shape[1],) or set(int(i) for i in source) != set(range(values.shape[1])):
        raise ValueError("road assignment is not a permutation")
    if component == "E":
        return values[:, source].copy()
    parts = two_factor(values)
    if component == "A":
        parts["A"] = parts["A"][source]
    elif component == "C":
        parts["C"] = parts["C"][:, source]
    else:
        raise ValueError(component)
    return _compose(parts, values.shape, {"G", "A", "B", "C"})


def derangement(indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of ``indices`` with no fixed point when that is possible."""
    values = np.asarray(indices, dtype=np.int64).copy()
    if values.size < 2:
        return values
    for _ in range(32):
        shuffled = values.copy()
        rng.shuffle(shuffled)
        if np.all(shuffled != values):
            return shuffled
    # A rotation has no fixed point when the group is larger than one.
    return np.roll(values, 1)


def grouped_road_permutation(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(labels)
    assignment = np.arange(labels.shape[0], dtype=np.int64)
    for label in np.unique(labels):
        members = np.nonzero(labels == label)[0]
        assignment[members] = derangement(members, rng)
    return assignment


def extreme_flow_pairing(score: np.ndarray) -> np.ndarray:
    """Swap the largest score with the smallest, the next pair, and so on."""
    order = np.argsort(np.asarray(score, dtype=np.float64), kind="mergesort")
    assignment = np.arange(order.size, dtype=np.int64)
    left = 0
    right = order.size - 1
    while left < right:
        low = int(order[left])
        high = int(order[right])
        assignment[low] = high
        assignment[high] = low
        left += 1
        right -= 1
    return assignment


def replace_selected_roads(table: np.ndarray, roads: np.ndarray, filler: np.ndarray) -> np.ndarray:
    values = as_table(table).copy()
    fill = as_table(filler)
    values[:, np.asarray(roads, dtype=np.int64)] = fill[:, np.asarray(roads, dtype=np.int64)]
    return values


def feature_low_rank(table: np.ndarray, rank: int, *, mode: str, flow_direction: np.ndarray | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    values = as_table(table)
    steps, nodes, width = values.shape
    flat = values.reshape(steps * nodes, width)
    if mode == "top_variance":
        return reconstruct_feature_rank(values, rank, centered=True)
    if mode == "top_singular":
        return reconstruct_feature_rank(values, rank, centered=False)
    if mode == "low_variance":
        mean = flat.mean(axis=0, keepdims=True)
        centered = flat - mean
        u, singular, vt = np.linalg.svd(centered, full_matrices=False)
        keep = min(int(rank), vt.shape[0])
        chosen = vt[-keep:]
        projected = centered @ chosen.T @ chosen
        return (projected + mean).reshape(steps, nodes, width)
    if mode == "random":
        if rng is None:
            raise ValueError("random subspace needs a generator")
        basis = rng.normal(size=(width, width))
        q, _r = np.linalg.qr(basis)
        chosen = q[:, : int(rank)]
        mean = flat.mean(axis=0, keepdims=True)
        centered = flat - mean
        projected = centered @ chosen @ chosen.T
        return (projected + mean).reshape(steps, nodes, width)
    if mode == "flow":
        if flow_direction is None:
            raise ValueError("flow mode needs a direction")
        direction = np.asarray(flow_direction, dtype=np.float64).reshape(-1)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        mean = flat.mean(axis=0, keepdims=True)
        centered = flat - mean
        residual = centered - (centered @ direction.reshape(-1, 1)) @ direction.reshape(1, -1)
        _u, _s, vt = np.linalg.svd(residual, full_matrices=False)
        extra = max(0, int(rank) - 1)
        chosen = [direction]
        if extra:
            chosen.extend(vt[i] for i in range(extra))
        basis = np.stack(chosen, axis=1)
        q, _r = np.linalg.qr(basis)
        projected = centered @ q @ q.T
        return (projected + mean).reshape(steps, nodes, width)
    raise ValueError(mode)


def compress_component(table: np.ndarray, component: str, rank: int) -> np.ndarray:
    values = as_table(table)
    parts = two_factor(values)
    if component == "A":
        matrix = parts["A"]
        mean = matrix.mean(axis=0, keepdims=True)
        parts["A"] = (truncate_centered(matrix, rank))
    elif component == "C":
        steps, nodes, width = values.shape
        flat = parts["C"].reshape(steps * nodes, width)
        mean = flat.mean(axis=0, keepdims=True)
        parts["C"] = truncate_centered(flat, rank).reshape(steps, nodes, width)
    else:
        raise ValueError(component)
    return _compose(parts, values.shape, {"G", "A", "B", "C"})


def truncate_centered(matrix: np.ndarray, rank: int) -> np.ndarray:
    mean = matrix.mean(axis=0, keepdims=True)
    from decomposition import truncate_right

    return truncate_right(matrix - mean, rank) + mean


def scaled(table: np.ndarray, name: str, alpha: float) -> np.ndarray:
    return component_scale(table, name, alpha)


def with_road_component(table: np.ndarray, road_component: np.ndarray) -> np.ndarray:
    """Replace ANOVA road effect ``A`` and keep G, B, and C."""
    values = as_table(table)
    parts = two_factor(values)
    replacement = np.asarray(road_component, dtype=np.float64)
    if replacement.shape != parts["A"].shape:
        raise ValueError(f"A replacement {replacement.shape} != {parts['A'].shape}")
    parts["A"] = replacement - replacement.mean(axis=0, keepdims=True)
    return _compose(parts, values.shape, {"G", "A", "B", "C"})


def matched(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return rms_match(candidate, reference)
