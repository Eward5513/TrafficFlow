"""Time-vector grid and its additive day-type / slot / interaction split."""

from __future__ import annotations

import numpy as np


def grid_from_state(state: dict, layout: str) -> np.ndarray:
    """Return V[day, slot, 16]. Control uses seven weekdays; A–E use two day types."""
    weights = {key: value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value) for key, value in state.items()}

    def get(suffix: str) -> np.ndarray:
        matches = [value for key, value in weights.items() if key.endswith(suffix)]
        if len(matches) != 1:
            raise KeyError(suffix)
        return matches[0]

    if layout == "tod_dow":
        tod, dow = get("tod_embedding.weight"), get("dow_embedding.weight")
        out = np.zeros((7, 288, 16), dtype=np.float64)
        for day in range(7):
            out[day, :, :8] = tod
            out[day, :, 8:] = dow[day]
        return out
    if layout == "tod_daytype":
        tod, kind = get("time_tables.tod"), get("time_tables.daytype")
        out = np.zeros((2, 288, 16), dtype=np.float64)
        for day in range(2):
            out[day, :, :8] = tod
            out[day, :, 8:] = kind[day]
        return out
    if layout == "hour_daytype":
        hour, kind = get("time_tables.hour"), get("time_tables.daytype")
        out = np.zeros((2, 288, 16), dtype=np.float64)
        for day in range(2):
            out[day, :, :8] = np.repeat(hour, 12, axis=0)
            out[day, :, 8:] = kind[day]
        return out
    if layout == "joint_slot":
        table = get("time_tables.joint")
        return table.reshape(2, 288, 16).astype(np.float64)
    if layout == "joint_hour":
        table = get("time_tables.joint")
        out = np.zeros((2, 288, 16), dtype=np.float64)
        for day in range(2):
            out[day] = np.repeat(table[day * 24:(day + 1) * 24], 12, axis=0)
        return out
    if layout == "tod_jointhour":
        tod, joint = get("time_tables.tod"), get("time_tables.jointhour")
        out = np.zeros((2, 288, 16), dtype=np.float64)
        for day in range(2):
            out[day, :, :8] = tod
            out[day, :, 8:] = np.repeat(joint[day * 24:(day + 1) * 24], 12, axis=0)
        return out
    raise ValueError(layout)


def decompose(vector: np.ndarray) -> dict[str, np.ndarray]:
    mean = vector.mean(axis=(0, 1), keepdims=True)
    day = vector.mean(axis=1, keepdims=True) - mean
    slot = vector.mean(axis=0, keepdims=True) - mean
    interaction = vector - mean - day - slot
    flat = slot.reshape(-1, slot.shape[-1])
    hour = flat.reshape(-1, 12, flat.shape[-1]).mean(axis=1)
    hour_broadcast = np.repeat(hour, 12, axis=0).reshape(slot.shape)
    within = slot - hour_broadcast
    return {"mean": mean, "day": day, "slot": slot, "interaction": interaction, "hour": hour_broadcast, "within": within}


def energy(part: np.ndarray, total: np.ndarray) -> float | None:
    """Share of ``part`` after broadcasting onto the full day-slot-channel grid.

    A constant table has no centered energy. The ratio is undefined, not zero.
    """
    total = np.asarray(total)
    denom = float(np.square(total).sum())
    if denom == 0.0:
        return None
    broadcast = np.broadcast_to(np.asarray(part), total.shape)
    return float(np.square(broadcast).sum() / denom)


def component_report(vector: np.ndarray) -> dict:
    """Energy of P, T and R on one grid, plus the hour split of T."""
    parts = decompose(vector)
    centered = vector - parts["mean"]
    slot_gap = float(np.max(np.abs((parts["hour"] + parts["within"]) - parts["slot"])))
    reported = {}
    zero = float(np.square(centered).sum()) == 0.0
    for name in ("day", "slot", "interaction"):
        reported[name] = energy(parts[name], centered)
    return {
        "zero_total_energy": zero,
        "energy": reported,
        "energy_sum": None if zero else float(sum(value for value in reported.values() if value is not None)),
        "hour_reconstructs_slot_max_abs": slot_gap,
    }


EXPECTED_TIME_PARAMETERS = {
    "tod_dow": 2360,
    "tod_daytype": 2320,
    "hour_daytype": 208,
    "joint_slot": 9216,
    "joint_hour": 768,
    "tod_jointhour": 2688,
}

_TIME_SUFFIXES = {
    "tod_dow": ("tod_embedding.weight", "dow_embedding.weight"),
    "tod_daytype": ("time_tables.tod", "time_tables.daytype"),
    "hour_daytype": ("time_tables.hour", "time_tables.daytype"),
    "joint_slot": ("time_tables.joint",),
    "joint_hour": ("time_tables.joint",),
    "tod_jointhour": ("time_tables.tod", "time_tables.jointhour"),
}


def time_parameter_count(state: dict, layout: str) -> int:
    """Parameter count of the Time16 tables for one layout."""
    suffixes = _TIME_SUFFIXES[layout]

    def get(suffix: str):
        matches = [value for key, value in state.items() if str(key).endswith(suffix)]
        if len(matches) != 1:
            raise KeyError(suffix)
        return matches[0]

    total = 0
    for suffix in suffixes:
        value = get(suffix)
        array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        total += int(array.size)
    return total


def _hour_split(part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(part, dtype=np.float64)
    if int(array.shape[1]) % 12 != 0:
        raise ValueError("slot axis is not a multiple of 12")
    folded = array.reshape(array.shape[0], array.shape[1] // 12, 12, array.shape[-1])
    hour = folded.mean(axis=2)
    broadcast = np.repeat(hour, 12, axis=1)
    return broadcast, array - broadcast


def _within_hour_max_abs(part: np.ndarray) -> float:
    _, within = _hour_split(part)
    return float(np.max(np.abs(within)))


def grid_diagnostics(vector: np.ndarray) -> dict:
    """Rank, spectrum, and hour split of T and R. Energies use ``component_report``."""
    parts = decompose(vector)
    reported = component_report(vector)
    centered = np.asarray(vector, dtype=np.float64) - parts["mean"]
    flat = centered.reshape(-1, centered.shape[-1])
    singular = np.linalg.svd(flat, compute_uv=False)
    squares = np.square(singular)
    total = float(squares.sum())
    if total == 0.0:
        fractions: list[float] = []
        rank = 0.0
    else:
        fractions = [float(value) for value in (squares / total)]
        rank = float((total * total) / float(np.square(squares).sum()))
    interaction_hour, interaction_within = _hour_split(parts["interaction"])
    reported.update({
        "effective_rank": rank,
        "singular_value": [float(value) for value in singular],
        "singular_energy_fraction": fractions,
        "hour_energy": energy(parts["hour"], centered),
        "within_energy": energy(parts["within"], centered),
        "interaction_hour_energy": energy(interaction_hour, centered),
        "interaction_within_energy": energy(interaction_within, centered),
        "interaction_within_hour_max_abs": _within_hour_max_abs(parts["interaction"]),
        "slot_within_hour_max_abs": _within_hour_max_abs(parts["slot"]),
    })
    return reported
