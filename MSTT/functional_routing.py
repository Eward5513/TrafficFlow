"""AFR protocol, absolute window identity and training-only assignment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from MSTT.model.functional_routing import choose

MODES = ("shared152", "ffn_random", "ffn_competition", "head_random", "head_competition")
FREQUENCIES = ("30min", "1h", "2h", "day")


def validate_protocol(config):
    mode = config["functional_routing"]
    letter = "abcde"[MODES.index(mode)]
    base = Path(__file__).parent / "configs/time_decomposition/tod_jointhour.json"
    expected = json.loads(base.read_text(encoding="utf-8"))
    for key in ("output_root", "device"):
        expected.pop(key)
    expected.update(experiment_id=f"timee_afr_v1_{letter}_{mode}", result_write_mode="direct_final",
                    window_storage="ram", forecast_horizon=0, tsf_mode="shared", joint_obs_lower_bound=False,
                    tsf_io_gate=False, road_class_routing_enabled=False, physical_definition_version="independent_fcd_v1")
    wrong = [key for key, value in expected.items() if config.get(key) != value]
    if (wrong or config.get("dataset_id") not in {f"variable_{f}_p5_p15" for f in FREQUENCIES}
            or not 1 <= config["validation_cache_gib"] <= 128):
        raise ValueError(f"invalid AFR dataset, cache or fixed TimeE settings: {wrong}")


def bits(roads, date, slot):
    if not 0 <= int(slot) < 288:
        raise ValueError("invalid target slot")

    def bit(road):
        key = f"afr_v1|route_seed=20261212|{road}|{date}|{int(slot)}"
        return hashlib.blake2b(key.encode("utf-8")).digest()[-1] & 1
    return np.fromiter(map(bit, roads), dtype=np.uint8, count=len(roads))


def attach_routes(dataset, roads, dates, routed):
    from MSTT.time_calendar import _day_index

    dataset.dates = [dates[i] for i in _day_index(np.asarray(dataset.window_start_slot))]
    keys = list(zip(dataset.dates, map(int, dataset.target_slot)))
    if len(keys) != len(set(keys)) or not np.array_equal(dataset.target_slot, dataset.window_start_slot + 11):
        raise ValueError("duplicate or misaligned absolute window")
    if routed:
        dataset.routes = torch.from_numpy(np.stack([bits(roads, *key) for key in keys]))
    return dataset


def panel(dataset):
    """Evenly cover days, rotate time strata across the chosen dates."""
    days = list(dict.fromkeys(dataset.dates))
    n = min(8, len(dataset))
    if n == len(dataset):
        return list(range(n))
    chosen = []
    for i, day in enumerate(np.linspace(0, len(days)-1, n).round().astype(int)):
        rows = [j for j, d in enumerate(dataset.dates) if d == days[day] and j not in chosen]
        if not rows:
            rows = [j for j in range(len(dataset)) if j not in chosen]
        target = ((i * 3) % 8 + .5) * 36
        chosen.append(min(rows, key=lambda j: abs(int(dataset.target_slot[j]) - target)))
    return chosen


def dual(model, batch):
    from MSTT.trainer import _day_type, time_features

    tod, dow = time_features(batch, 12)
    return model.candidates(batch["x"], tod, dow, day_type=_day_type(model, batch),
                            fixed_route_ids=batch["fixed_route_ids"])


def losses(run, pair, batch):
    target = batch["y_raw"]
    if target.shape != (pair.route.shape[0], 1, pair.route.shape[1], 4):
        raise ValueError("target must be [B,1,N,4]")

    def error(key):
        return torch.stack([run.criterion.elementwise(o[key].unsqueeze(1), target)[:, 0].mean(-1)
                            for o in pair.outputs], -1)
    final, raw = error("final_pred"), error("raw_pred")
    loss = final + .5 * raw
    if not torch.isfinite(loss).all():
        raise FloatingPointError("non-finite candidate loss")
    return loss, final, raw


def winners(loss, fixed):
    values = loss.detach()
    tie = (values[..., 0] - values[..., 1]).abs() <= 1e-6 * (1 + values.abs().amax(-1))
    return torch.where(tie, fixed.long(), values.argmin(-1)), tie


def train_candidates(run, model, batch, epoch):
    pair = dual(model, batch)
    loss, final, raw = losses(run, pair, batch)
    winner, tie = winners(loss, batch["fixed_route_ids"])
    assigned = winner if pair.logits is not None else pair.route

    def reduce(values):
        return values.mean() if epoch < 5 else choose(values.unbind(-1), assigned).mean()

    task = reduce(loss)
    parts = dict(task_loss=task, supervised_mae=reduce(final), raw_mae=reduce(raw), total_loss=task)
    backward = task
    if pair.logits is not None:
        ce = F.cross_entropy(pair.logits.flatten(0, 1), winner.flatten())
        parts["route_ce"] = ce
        backward = task + .1 * ce
    parts["total_backward_loss"] = backward
    run.routing_monitor.observe(pair, winner, tie, assigned, epoch)
    return backward, parts, {"final_pred": pair.selected()["final_pred"].unsqueeze(1)}
