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


def energy(part: np.ndarray, total: np.ndarray) -> float:
    denom = float(np.square(total).sum())
    if denom == 0.0:
        return 0.0
    return float(np.square(part).sum() / denom)
