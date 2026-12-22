"""Daily traffic facts, independent of the model: full-network inflow curves, calendar templates and a K=2 shape cluster.

The curves come from the previous audit's ``full_flow_curves.npz`` (29 natural days x 288 five-minute slots, one full
curve per day, no sampling seed). Two ranges are reported separately: the full 288 slots, and the 277 slots a model can
predict (slot 11..287, the target of a 12-step window). Templates are built from training days only, one vote per day;
a training day is scored against the template that leaves it out, validation and test days against the frozen template.
The cluster is fit on the training days' normalized curves only (K=2, fixed seed, several inits) and validation/test
days are assigned to the frozen centers.
"""

from __future__ import annotations

import numpy as np

from analysis.mstt_workday_holiday_cpu_audit import common as C

RANGES = {"predictable_277": np.arange(11, 288)}
PEAKS = {"morning_peak_07_09": (84, 108), "evening_peak_17_19": (204, 228)}
QUANTILES = (0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98)
KMEANS_SEED = 42
KMEANS_INITS = 16


def load_curves() -> dict[str, np.ndarray]:
    from experiment_archive import evidence
    payload = np.load(evidence(C.CODE / "analysis/mstt_ad32_p5_p35_day_dow_audit/tables/full_flow_curves.npz"), allow_pickle=False)
    dates = [str(d) for d in payload["dates"]]
    curves = np.asarray(payload["curves"], dtype=np.float64)
    if curves.shape != (len(dates), 288) or len(set(dates)) != len(dates):
        raise SystemExit(f"unexpected curve cache {curves.shape}")
    present = [d for split in ("train", "validation", "test") for d in C.split_dates()[split]]
    if dates != present:
        raise SystemExit("curve cache dates differ from the split manifest")
    # The cache keeps 288 columns but only the 277 predictable slots (11..287) are filled; the first 11 are empty
    # because a 12-step window has no target there. The full day is therefore not available from this cache.
    if not np.isfinite(curves[:, 11:]).all() or (curves[:, 11:] < 0).any() or np.isfinite(curves[:, :11]).any():
        raise SystemExit("curve cache layout is not 11 empty slots followed by 277 values")
    return dict(zip(dates, curves))


def wape(a, b) -> float:
    return float(np.abs(a - b).sum() / max(a.sum(), 1e-30))


def shape_l1(a, b) -> float:
    return float(np.abs(a / a.sum() - b / b.sum()).sum())


def period_share(curve) -> dict:
    """Shares of the 277 predictable slots. The first 11 slots of the day are absent from the cache."""
    total = np.nansum(curve)
    out = {}
    covered = np.zeros(curve.shape[0], dtype=bool)
    for name, (low, high) in PEAKS.items():
        out[name] = float(np.nansum(curve[low:high]) / total)
        covered[low:high] = True
    covered[:11] = True
    out["off_peak"] = float(np.nansum(curve[~covered]) / total)
    return out


def hourly(curve) -> list[float]:
    return [None if np.isnan(v) else float(v) for v in np.nansum(curve.reshape(24, 12), axis=1)]


def template_errors(curves: dict, scope: np.ndarray) -> list[dict]:
    """Error of each day against each training-only template, inside one slot range."""
    split_of = {d: s for s, ds in C.split_dates().items() for d in ds}
    train = [d for d in curves if split_of[d] == "train"]
    labels = {d: C.calendar_row(d, split_of[d]) for d in curves}
    groups = {
        "overall": lambda d: 0,
        "dow": lambda d: labels[d]["dow"],
        "plain_weekend": lambda d: labels[d]["plain_weekend"],
        "arranged_rest": lambda d: labels[d]["arranged_rest"],
    }
    rows = []
    for name, key in groups.items():
        members = {}
        for label in sorted({key(d) for d in curves}):
            members[label] = [d for d in train if key(d) == label]
        for date, curve in curves.items():
            own = [d for d in members[key(date)] if d != date] if split_of[date] == "train" else members[key(date)]
            if not own:
                rows.append({"date": date, "template": name, "scope": scope_name(scope), "status": "missing",
                             "train_days_in_group": len(members[key(date)])})
                continue
            ref = np.mean([curves[d][scope] for d in own], axis=0)
            target = curve[scope]
            rows.append({"date": date, "split": split_of[date], "template": name, "scope": scope_name(scope),
                         "status": "ok", "train_days_in_group": len(own), "wape": wape(target, ref),
                         "shape_l1": shape_l1(target, ref), "level_ratio": float(target.sum() / ref.sum())})
    return rows


def scope_name(scope) -> str:
    return next(name for name, idx in RANGES.items() if len(idx) == len(scope) and int(idx[0]) == int(scope[0]))


def class_distances(curves: dict, scope: np.ndarray) -> list[dict]:
    """Distance of every day to the two frozen training centers of each binary rule."""
    split_of = {d: s for s, ds in C.split_dates().items() for d in ds}
    train = [d for d in curves if split_of[d] == "train"]
    rows = []
    for rule in ("plain_weekend", "arranged_rest"):
        centers = {}
        for label in (0, 1):
            members = [d for d in train if C.calendar_row(d, "train")[rule] == label]
            centers[label] = np.mean([curves[d][scope] for d in members], axis=0) if members else None
        for date, curve in curves.items():
            target = curve[scope]
            row = {"date": date, "split": split_of[date], "rule": rule, "scope": scope_name(scope),
                   "label": C.calendar_row(date, split_of[date])[rule]}
            for label in (0, 1):
                row[f"wape_to_{label}"] = None if centers[label] is None else wape(target, centers[label])
                row[f"shape_l1_to_{label}"] = None if centers[label] is None else shape_l1(target, centers[label])
            if centers[0] is not None and centers[1] is not None:
                row["closer_by_wape"] = int(row["wape_to_1"] < row["wape_to_0"])
                row["closer_by_shape"] = int(row["shape_l1_to_1"] < row["shape_l1_to_0"])
                row["wape_margin"] = row["wape_to_1"] - row["wape_to_0"]
                row["shape_margin"] = row["shape_l1_to_1"] - row["shape_l1_to_0"]
            rows.append(row)
    return rows


def cluster(curves: dict, scope: np.ndarray) -> dict:
    """K=2 on the training days' normalized curves; validation and test are assigned to the frozen centers."""
    split_of = {d: s for s, ds in C.split_dates().items() for d in ds}
    train = [d for d in curves if split_of[d] == "train"]
    data = np.stack([curves[d][scope] / curves[d][scope].sum() for d in curves])
    train_idx = [i for i, d in enumerate(curves) if d in train]
    best = None
    for init in range(KMEANS_INITS):
        rng = np.random.default_rng(KMEANS_SEED + init)
        centers = data[rng.choice(train_idx, size=2, replace=False)].copy()
        for _ in range(100):
            dist = ((data[train_idx, None, :] - centers[None]) ** 2).sum(axis=2)
            assign = dist.argmin(axis=1)
            new = np.stack([data[train_idx][assign == k].mean(axis=0) if (assign == k).any() else centers[k]
                            for k in (0, 1)])
            if np.allclose(new, centers):
                centers = new
                break
            centers = new
        inertia = float(((data[train_idx] - centers[assign]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centers, init)
    inertia, centers, init = best
    dist = ((data[:, None, :] - centers[None]) ** 2).sum(axis=2)
    assigned = dist.argmin(axis=1)
    majority = {}
    for k in (0, 1):
        members = [train[i] for i in range(len(train)) if assigned[train_idx][i] == k]
        votes = [C.calendar_row(d, "train")["arranged_rest"] for d in members]
        majority[k] = None if not votes else int(round(np.mean(votes)))
    readable = majority[0] != majority[1] and None not in majority.values()
    return {"inertia": inertia, "init_chosen": init, "inits": KMEANS_INITS, "seed": KMEANS_SEED,
            "majority_arranged_rest": majority, "clusters_match_calendar": readable,
            "assignment": {d: int(assigned[i]) for i, d in enumerate(curves)},
            "distance": {d: dist[i].tolist() for i, d in enumerate(curves)}}


def main() -> None:
    curves = load_curves()
    split_of = {d: s for s, ds in C.split_dates().items() for d in ds}
    facts = []
    for date, curve in curves.items():
        row = C.calendar_row(date, split_of[date])
        row.update({"total_predictable_277": float(curve[11:].sum()), "slots_available": "11..287",
                    "hourly_predictable_277": hourly(curve), **{f"share_{k}": v for k, v in period_share(curve).items()}})
        facts.append(row)
    C.write_csv(C.OUT / "tables" / "daily_traffic.csv", facts)
    errors, distances = [], []
    for scope in RANGES.values():
        errors += template_errors(curves, scope)
        distances += class_distances(curves, scope)
    C.write_csv(C.OUT / "tables" / "template_errors.csv", errors)
    C.write_csv(C.OUT / "tables" / "class_distances.csv", distances)
    result = cluster(curves, RANGES["predictable_277"])
    rows = [{"date": d, "split": split_of[d], "cluster": result["assignment"][d],
             "distance_0": result["distance"][d][0], "distance_1": result["distance"][d][1],
             "arranged_rest": C.calendar_row(d, split_of[d])["arranged_rest"]} for d in curves]
    C.write_csv(C.OUT / "tables" / "shape_clusters.csv", rows)
    C.write_json(C.OUT / "tables" / "shape_cluster.json", {k: v for k, v in result.items() if k not in ("assignment", "distance")})
    C.write_json(C.AUDIT_DATA / "profile_done.json", {"status": "complete", "code_version": C.CODE_VERSION, "days": len(curves)})
    print(f"[profile] {len(curves)} days, clusters match calendar: {result['clusters_match_calendar']} "
          f"(majority {result['majority_arranged_rest']})", flush=True)


if __name__ == "__main__":
    main()
