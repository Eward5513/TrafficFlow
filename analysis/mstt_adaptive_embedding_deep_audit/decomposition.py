"""Parameter-space decomposition of an adaptive table ``[T, N, D]``.

Energy is a sum of squares. It is not a count of parameters and not a
prediction contribution.
"""

from __future__ import annotations

import numpy as np

T_AXIS = 0
N_AXIS = 1
D_AXIS = 2


def as_table(values: np.ndarray) -> np.ndarray:
    table = np.asarray(values, dtype=np.float64)
    if table.ndim != 3:
        raise ValueError(f"adaptive table must be [T, N, D], got {table.shape}")
    return table


def two_factor(table: np.ndarray) -> dict[str, np.ndarray]:
    """``E = G + A + B + C`` with the usual balanced ANOVA centering."""
    values = as_table(table)
    global_mean = values.mean(axis=(T_AXIS, N_AXIS))
    road = values.mean(axis=T_AXIS) - global_mean.reshape(1, -1)
    position = values.mean(axis=N_AXIS) - global_mean.reshape(1, -1)
    interaction = values - global_mean.reshape(1, 1, -1) - road.reshape(1, *road.shape) - position.reshape(position.shape[0], 1, position.shape[1])
    return {"G": global_mean, "A": road, "B": position, "C": interaction}


def broadcast_parts(parts: dict[str, np.ndarray], shape: tuple[int, int, int]) -> dict[str, np.ndarray]:
    steps, nodes, width = shape
    return {
        "G": np.broadcast_to(parts["G"].reshape(1, 1, width), shape).copy(),
        "A": np.broadcast_to(parts["A"].reshape(1, nodes, width), shape).copy(),
        "B": np.broadcast_to(parts["B"].reshape(steps, 1, width), shape).copy(),
        "C": parts["C"],
    }


def static_residual(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``S`` is the mean over window positions. ``R = E - S``."""
    values = as_table(table)
    static = values.mean(axis=T_AXIS)
    residual = values - static.reshape(1, *static.shape)
    return static, residual


def energy(values: np.ndarray) -> float:
    return float(np.square(np.asarray(values, dtype=np.float64)).sum())


def decomposition_report(table: np.ndarray) -> dict[str, float | np.ndarray]:
    values = as_table(table)
    parts = two_factor(values)
    broadcast = broadcast_parts(parts, values.shape)
    reconstructed = broadcast["G"] + broadcast["A"] + broadcast["B"] + broadcast["C"]
    total = energy(values)
    part_energy = {name: energy(broadcast[name]) for name in ("G", "A", "B", "C")}
    centered = values - parts["G"].reshape(1, 1, -1)
    centered_energy = energy(centered)
    static, residual = static_residual(values)
    steps = values.shape[0]
    static_energy = steps * energy(static)
    residual_energy = energy(residual)
    return {
        "parts": parts,
        "broadcast": broadcast,
        "reconstructed": reconstructed,
        "max_abs_reconstruction": float(np.max(np.abs(reconstructed - values))),
        "energy_total": total,
        "energy_centered": centered_energy,
        "part_energy": part_energy,
        "static": static,
        "residual": residual,
        "energy_static": static_energy,
        "energy_residual": residual_energy,
        "energy_gap_anova": abs(sum(part_energy.values()) - total),
        "energy_gap_static": abs(static_energy + residual_energy - total),
        "road_mean_A": parts["A"].mean(axis=0),
        "time_mean_B": parts["B"].mean(axis=0),
        "time_mean_C": parts["C"].mean(axis=T_AXIS),
        "road_mean_C": parts["C"].mean(axis=N_AXIS),
    }


def shares(report: dict) -> dict[str, float]:
    total = float(report["energy_total"])
    centered = float(report["energy_centered"])
    out = {}
    for name, value in report["part_energy"].items():
        out[f"{name}_share_of_total"] = float(value) / total
        if name == "G":
            out[f"{name}_share_of_centered"] = 0.0
        else:
            out[f"{name}_share_of_centered"] = float(value) / centered if centered else float("nan")
    out["static_share_of_total"] = float(report["energy_static"]) / total
    out["residual_share_of_total"] = float(report["energy_residual"]) / total
    return out


def road_component_share(table: np.ndarray) -> np.ndarray:
    """Per road, residual energy divided by that road's parameter energy."""
    values = as_table(table)
    static, residual = static_residual(values)
    residual_energy = np.square(residual).sum(axis=(0, 2))
    total_energy = np.square(values).sum(axis=(0, 2))
    return np.divide(residual_energy, total_energy, out=np.zeros_like(residual_energy), where=total_energy > 0)


def dimension_static_share(table: np.ndarray) -> np.ndarray:
    values = as_table(table)
    static, _residual = static_residual(values)
    steps = values.shape[0]
    static_energy = steps * np.square(static).sum(axis=0)
    total_energy = np.square(values).sum(axis=(0, 1))
    return np.divide(static_energy, total_energy, out=np.zeros_like(static_energy), where=total_energy > 0)


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.square(a).sum() * np.square(b).sum()))
    if denom == 0.0:
        return float("nan")
    return float((a * b).sum() / denom)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).ravel()
    b = np.asarray(right, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(a, b) / denom)


def linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    denom = float(np.linalg.norm(xtx) * np.linalg.norm(yty))
    if denom == 0.0:
        return float("nan")
    return float(np.square(np.linalg.norm(xty)) / denom)


def position_similarity(table: np.ndarray) -> dict[str, np.ndarray]:
    values = as_table(table)
    _static, residual = static_residual(values)
    centered = values - values.mean(axis=1, keepdims=True)
    steps = values.shape[0]
    pearson = np.eye(steps)
    cosine = np.eye(steps)
    cka = np.eye(steps)
    distance = np.zeros((steps, steps))
    centered_pearson = np.eye(steps)
    residual_pearson = np.eye(steps)
    for i in range(steps):
        for j in range(i + 1, steps):
            pearson[i, j] = pearson[j, i] = _corr(values[i], values[j])
            cosine[i, j] = cosine[j, i] = _cosine(values[i], values[j])
            cka[i, j] = cka[j, i] = linear_cka(values[i], values[j])
            distance[i, j] = distance[j, i] = float(np.linalg.norm(values[i] - values[j]))
            centered_pearson[i, j] = centered_pearson[j, i] = _corr(centered[i], centered[j])
            residual_pearson[i, j] = residual_pearson[j, i] = _corr(residual[i], residual[j])
    return {
        "pearson": pearson,
        "cosine": cosine,
        "linear_cka": cka,
        "l2": distance,
        "centered_pearson": centered_pearson,
        "residual_pearson": residual_pearson,
        "position_rms": np.sqrt(np.mean(np.square(values), axis=(1, 2))),
    }


def _spectrum(matrix: np.ndarray) -> dict[str, np.ndarray | float]:
    values = np.asarray(matrix, dtype=np.float64)
    _u, singular, _vt = np.linalg.svd(values, full_matrices=False)
    energy_components = np.square(singular)
    total = float(energy_components.sum())
    share = energy_components / total if total else energy_components
    cumulative = np.cumsum(share)
    return {
        "singular_values": singular,
        "energy_share": share,
        "cumulative": cumulative,
        "effective_rank": float(np.exp(-np.sum(share * np.log(np.maximum(share, 1e-300))))) if total else 0.0,
        "stable_rank": float(total / np.square(singular[0])) if singular.size and singular[0] else 0.0,
    }


def thresholds(cumulative: np.ndarray) -> dict[str, int]:
    out = {}
    for level, name in ((0.5, "50"), (0.75, "75"), (0.9, "90"), (0.95, "95"), (0.99, "99")):
        hit = np.nonzero(cumulative >= level - 1e-12)[0]
        out[name] = int(hit[0] + 1) if hit.size else int(cumulative.size)
    return out


def feature_spectra(table: np.ndarray) -> dict[str, dict]:
    values = as_table(table)
    parts = two_factor(values)
    steps, nodes, width = values.shape
    matrices = {
        "A": parts["A"],
        "E_time_node": values.reshape(steps * nodes, width),
        "C_time_node": parts["C"].reshape(steps * nodes, width),
        "E_by_road": values.transpose(1, 0, 2).reshape(nodes, steps * width),
    }
    report = {}
    for name, matrix in matrices.items():
        raw = _spectrum(matrix)
        centered = matrix - matrix.mean(axis=0, keepdims=True)
        pca = _spectrum(centered)
        report[name] = {"svd": raw, "pca": pca, "svd_thresholds": thresholds(raw["cumulative"]), "pca_thresholds": thresholds(pca["cumulative"])}
    return report


def time_spectrum(table: np.ndarray, kind: str) -> dict:
    values = as_table(table)
    if kind == "residual_without_road":
        _static, values = static_residual(values)
    elif kind == "interaction":
        values = two_factor(values)["C"]
    elif kind != "raw":
        raise ValueError(kind)
    steps, nodes, width = values.shape
    matrix = values.reshape(steps, nodes * width)
    spectrum = _spectrum(matrix.T)  # singular vectors over the 12 positions live in columns of U of the [12, ND] SVD
    direct = _spectrum(matrix)
    return {"over_positions": direct, "thresholds": thresholds(direct["cumulative"]), "matrix_rows": steps}


def truncate_right(matrix: np.ndarray, rank: int) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    rank = int(min(rank, min(values.shape)))
    u, singular, vt = np.linalg.svd(values, full_matrices=False)
    return (u[:, :rank] * singular[:rank]) @ vt[:rank]


def reconstruct_feature_rank(table: np.ndarray, rank: int, *, centered: bool) -> np.ndarray:
    values = as_table(table)
    steps, nodes, width = values.shape
    flat = values.reshape(steps * nodes, width)
    mean = flat.mean(axis=0, keepdims=True) if centered else 0.0
    low = truncate_right(flat - mean, rank)
    return (low + mean).reshape(steps, nodes, width)


def reconstruct_time_rank(table: np.ndarray, rank: int) -> np.ndarray:
    values = as_table(table)
    steps, nodes, width = values.shape
    flat = values.reshape(steps, nodes * width)
    low = truncate_right(flat, rank)
    return low.reshape(steps, nodes, width)


def hosvd_reconstruct(table: np.ndarray, ranks: tuple[int, int, int]) -> np.ndarray:
    values = as_table(table)
    factors = []
    for mode, rank in enumerate(ranks):
        unfolded = np.moveaxis(values, mode, 0).reshape(values.shape[mode], -1)
        u, _s, _vt = np.linalg.svd(unfolded, full_matrices=False)
        keep = min(int(rank), u.shape[1])
        factors.append(u[:, :keep])
    core = values
    for mode, factor in enumerate(factors):
        core = np.tensordot(factor.T, core, axes=(1, mode))
        core = np.moveaxis(core, 0, mode)
    rebuilt = core
    for mode, factor in enumerate(factors):
        rebuilt = np.tensordot(factor, rebuilt, axes=(1, mode))
        rebuilt = np.moveaxis(rebuilt, 0, mode)
    return rebuilt


def rms_match(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    cand = np.asarray(candidate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    scale = np.sqrt(np.mean(np.square(ref)) / max(float(np.mean(np.square(cand))), 1e-30))
    return cand * scale


def component_scale(table: np.ndarray, name: str, alpha: float) -> np.ndarray:
    """``E' = E + (alpha - 1) * component``. ``alpha=1`` leaves E unchanged."""
    values = as_table(table)
    if name in {"A", "B", "C", "G"}:
        parts = two_factor(values)
        component = broadcast_parts(parts, values.shape)[name]
    elif name == "S":
        static, _residual = static_residual(values)
        component = np.broadcast_to(static.reshape(1, *static.shape), values.shape).copy()
    elif name == "R":
        _static, component = static_residual(values)
    else:
        raise ValueError(name)
    return values + (float(alpha) - 1.0) * component
