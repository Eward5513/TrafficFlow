"""Deterministic case windows. Ranking uses the five-seed mean prediction, then the plot shows the seed range."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_ad32_error_structure_audit.common import STD_FLOOR, base_row
from analysis.mstt_ad32_error_structure_audit.data_alignment import FrequencyData, prior_lookup


def analyze(data: FrequencyData, figure_dir: Path) -> dict[str, list[dict[str, Any]]]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    specs = _candidates(data)
    index_rows = []
    summary_rows = []
    for case_type, picks in specs.items():
        for rank, pick in enumerate(picks, start=1):
            case_id = f"{data.frequency}_{case_type}_{rank}"
            figure = figure_dir / f"{case_id}.png"
            _plot(data, pick, figure, case_id)
            index_rows.append(base_row(
                model_group="D", dataset_id=data.dataset_id, frequency=data.frequency,
                checkpoint_type="best_by_inflow", channel="inflow", split="test",
                sampling_seed="42-46", aggregation="case", slice_type="case", slice_name=case_type,
                status="complete", case_id=case_id, rank=rank, date=pick["date"],
                target_slot=pick["slot"], road_index=pick["road"], road_id=data.road_ids[pick["road"]],
                score=pick["score"], figure=figure.name,
                note=pick["rule"],
            ))
            summary_rows.append({**index_rows[-1], "truth": pick["truth"], "pred_d": pick["pred_d"], "observed": pick["observed"]})
    if not index_rows:
        index_rows.append(base_row(frequency=data.frequency, dataset_id=data.dataset_id, status="missing", slice_type="case", note="no case passed the filters"))
    return {"case_index.csv": index_rows, "case_summary.csv": summary_rows}


def _candidates(data: FrequencyData) -> dict[str, list[dict[str, Any]]]:
    d_model = data.models[("D", "best_by_inflow")]
    pred = d_model.pred.mean(axis=0)[..., 0]
    truth = data.truth[..., 0]
    error = pred - truth
    mean, std = prior_lookup(data, "hourly")
    mu, sigma = mean[..., 0], std[..., 0]
    usable = sigma > STD_FLOOR
    above = usable & (truth > mu + sigma)
    below = usable & (truth < mu - sigma)
    obs = data.obs_state.mean(axis=0)[..., 0]
    spread = d_model.pred[..., 0].max(axis=0) - d_model.pred[..., 0].min(axis=0)
    same_under = (d_model.pred[..., 0] < truth - 1e-4).all(axis=0)
    a_model = data.models.get(("A", "best_by_inflow"))
    post = data.extra_dpost if hasattr(data, "extra_dpost") else None
    found = {
        "high_underestimate": _pick(data, above & (data.road_decile >= 8), -error, "above hourly history, road decile >= 8, most negative signed error"),
        "low_overestimate": _pick(data, below & (data.road_decile <= 3), error, "below hourly history, road decile <= 3, most positive signed error"),
        "penetration_up_flat_truth": _pick(data, ((data.penetration_delta > 0.01)[:, None]) & (np.abs(_delta_true(data)) < 1), np.abs(error), "schedule p rises by >0.01 and |true change| < 1"),
        "penetration_down_flat_truth": _pick(data, ((data.penetration_delta < -0.01)[:, None]) & (np.abs(_delta_true(data)) < 1), np.abs(error), "schedule p falls by >0.01 and |true change| < 1"),
        "observed_but_wrong": _pick(data, obs >= 20, np.abs(error), "mean observed inflow across seeds is at least 20"),
        "seeds_agree": _pick(data, same_under, np.abs(error), "all five seeds underestimate"),
        "seeds_disagree": _pick(data, np.ones(truth.shape, dtype=bool), spread, "largest five-seed prediction range"),
    }
    if a_model is not None:
        gap = np.abs(a_model.pred.mean(0)[..., 0] - truth) - np.abs(error)
        found["gate_better"] = _pick(data, np.ones(truth.shape, dtype=bool), -gap, "largest drop in absolute error from D to A, five-seed means")
        found["gate_worse"] = _pick(data, np.ones(truth.shape, dtype=bool), gap, "largest rise in absolute error from D to A, five-seed means")
    else:
        found["gate_better"] = []
        found["gate_worse"] = []
    if post is not None:
        post_err = np.abs(post.mean(0)[..., 0] - truth)
        gap = post_err - np.abs(error)
        found["dpost_better"] = _pick(data, np.ones(truth.shape, dtype=bool), -gap, "D-post absolute error below D")
        found["dpost_worse"] = _pick(data, np.ones(truth.shape, dtype=bool), gap, "D-post absolute error above D")
    else:
        found["dpost_better"] = []
        found["dpost_worse"] = []
    limit = 2 if data.frequency == "30min" else 1
    return {key: value[:limit] for key, value in found.items()}


def _pick(data, mask, score, rule) -> list[dict[str, Any]]:
    score = np.asarray(score, dtype=np.float64)
    valid = mask & np.isfinite(score)
    if not valid.any():
        return []
    flat = np.where(valid, score, -np.inf).reshape(-1)
    order = np.argsort(-flat, kind="mergesort")
    chosen = []
    used_roads = set()
    used_dates = set()
    windows, roads = data.truth.shape[:2]
    for index in order[:5000]:
        if not np.isfinite(flat[index]):
            break
        window = int(index // roads)
        road = int(index % roads)
        day = str(data.dates[window])
        if road in used_roads or (day, road) in used_dates:
            continue
        used_roads.add(road)
        used_dates.add((day, road))
        pred = data.models[("D", "best_by_inflow")].pred[:, window, road, 0]
        chosen.append({
            "window": window, "road": road, "date": day, "slot": int(data.slots[window]),
            "score": float(flat[index]), "rule": rule,
            "truth": float(data.truth[window, road, 0]),
            "pred_d": float(pred.mean()),
            "observed": float(data.obs_state[:, window, road, 0].mean()),
        })
        if len(chosen) == 2:
            break
    return chosen


def _delta_true(data: FrequencyData) -> np.ndarray:
    from analysis.mstt_ad32_error_structure_audit.observation_analysis import _previous_truth

    previous = _previous_truth(data)
    delta = data.truth[..., 0] - previous
    delta[~np.isfinite(delta)] = 0
    return delta


def _plot(data: FrequencyData, pick: dict[str, Any], path: Path, case_id: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    day = pick["date"]
    road = pick["road"]
    indexes = np.flatnonzero(data.dates == day)
    order = np.argsort(data.slots[indexes], kind="mergesort")
    indexes = indexes[order]
    center = int(np.where(indexes == pick["window"])[0][0])
    lo = max(0, center - 6)
    hi = min(indexes.size, center + 7)
    chosen = indexes[lo:hi]
    slots = data.slots[chosen]
    mean, std = prior_lookup(data, "hourly")
    truth = data.truth[chosen, road, 0]
    mu = mean[chosen, road, 0]
    sigma = std[chosen, road, 0]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    ax.fill_between(slots, mu - sigma, mu + sigma, color="#c6dbef", label="Train hour mean ± std")
    ax.plot(slots, mu, color="#6baed6", lw=1, label="Train hour mean")
    ax.plot(slots, truth, color="black", lw=1.6, label="True inflow")
    ax.plot(slots, data.obs_state[0, chosen, road, 0], color="#bdbdbd", lw=1, label="Observed inflow, seed 42")
    d_pred = data.models[("D", "best_by_inflow")].pred[:, chosen, road, 0]
    ax.fill_between(slots, d_pred.min(0), d_pred.max(0), color="#fdae6b", alpha=0.35, label="D seed range")
    ax.plot(slots, d_pred.mean(0), color="#e6550d", lw=1.4, label="D mean")
    if ("A", "best_by_inflow") in data.models:
        ax.plot(slots, data.models[("A", "best_by_inflow")].pred[:, chosen, road, 0].mean(0), color="#31a354", lw=1.2, label="A mean")
    if ("B", "best_by_inflow") in data.models:
        ax.plot(slots, data.models[("B", "best_by_inflow")].pred[:, chosen, road, 0].mean(0), color="#756bb1", lw=1.2, label="B mean")
    if getattr(data, "extra_dpost", None) is not None:
        ax.plot(slots, data.extra_dpost[:, chosen, road, 0].mean(0), color="#3182bd", lw=1.1, ls="--", label="D-post mean")
    ax.axvline(pick["slot"], color="#969696", lw=0.8)
    ax.set_ylabel("Vehicles")
    ax.set_title(f"{case_id}  {data.road_ids[road]}  {day}")
    ax.legend(fontsize=7, ncol=2)
    ax2 = axes[1]
    ax2.plot(slots, data.penetration[chosen], color="#08519c", label="Schedule p")
    ax2.plot(slots, data.obs_count[0, chosen, road] / max(float(data.obs_count[0, chosen, road].max()), 1.0), color="#636363", label="Seed-42 count, scaled")
    ax2.set_ylabel("p / scaled count")
    ax2.set_xlabel("Target slot")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
