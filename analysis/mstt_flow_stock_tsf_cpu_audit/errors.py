"""Full-split stock errors and frozen stock interventions for one checkpoint, split, and seed.

The network weights stay fixed. Interventions edit the pre-projection physical stock
and either reuse the original correction weights or rerun the projection MLP.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from analysis.mstt_flow_stock_tsf_cpu_audit import common as C
from analysis.mstt_ad32_p5_p35_day_dow_audit.replay import open_dataset, open_model, road_deciles, torch_setup, window_dates


EDITS = [("alpha", "n0", 0.0), ("alpha", "n1", 0.0), ("alpha", "both", 0.0),
         ("alpha", "n0", 0.5), ("alpha", "n1", 0.5), ("alpha", "both", 0.5),
         ("alpha", "n0", 1.0), ("alpha", "n1", 1.0), ("alpha", "both", 1.0),
         ("common", "both", 1.0), ("net", "both", 1.0)]


def apply_edit(raw, true, kind, which, alpha):
    out = raw.copy()
    if kind == "alpha":
        if which in ("n0", "both"):
            out[..., 2] = raw[..., 2] + alpha * (true[..., 2] - raw[..., 2])
        if which in ("n1", "both"):
            out[..., 3] = raw[..., 3] + alpha * (true[..., 3] - raw[..., 3])
        return out
    if kind == "common":
        common = 0.5 * ((raw[..., 2] - true[..., 2]) + (raw[..., 3] - true[..., 3]))
        out[..., 2] = raw[..., 2] - common
        out[..., 3] = raw[..., 3] - common
        return out
    mean = 0.5 * (raw[..., 2] + raw[..., 3])
    delta = true[..., 3] - true[..., 2]
    out[..., 2] = mean - 0.5 * delta
    out[..., 3] = mean + 0.5 * delta
    return out


class ChannelSum:
    def __init__(self):
        self.abs = np.zeros(4, dtype=np.float64)
        self.sq = np.zeros(4, dtype=np.float64)
        self.signed = np.zeros(4, dtype=np.float64)
        self.abs_true = np.zeros(4, dtype=np.float64)
        self.under = np.zeros(4, dtype=np.float64)
        self.true_zero = np.zeros(4, dtype=np.float64)
        self.pos_abs = np.zeros(4, dtype=np.float64)
        self.pos_n = np.zeros(4, dtype=np.float64)
        self.n = 0

    def add(self, err, true):
        err = np.asarray(err, dtype=np.float64)
        true = np.asarray(true, dtype=np.float64)
        if err.size == 0:
            return
        axes = tuple(range(err.ndim - 1))
        self.abs += np.abs(err).sum(axis=axes)
        self.sq += np.square(err).sum(axis=axes)
        self.signed += err.sum(axis=axes)
        self.abs_true += np.abs(true).sum(axis=axes)
        self.under += (err < 0).sum(axis=axes)
        zero = true == 0
        self.true_zero += zero.sum(axis=axes)
        self.pos_abs += (np.abs(err) * ~zero).sum(axis=axes)
        self.pos_n += (~zero).sum(axis=axes)
        self.n += int(np.prod(err.shape[:-1]))

    def row(self) -> dict:
        out = {"n": self.n}
        for index, name in enumerate(C.CHANNELS):
            n = self.n
            out[f"{name}_mae"] = self.abs[index] / n if n else None
            out[f"{name}_rmse"] = float(np.sqrt(self.sq[index] / n)) if n else None
            out[f"{name}_bias"] = self.signed[index] / n if n else None
            out[f"{name}_wape"] = self.abs[index] / self.abs_true[index] if self.abs_true[index] else None
            out[f"{name}_true_zero_fraction"] = self.true_zero[index] / n if n else None
            out[f"{name}_positive_mae"] = self.pos_abs[index] / self.pos_n[index] if self.pos_n[index] else None
            out[f"{name}_under_rate"] = self.under[index] / n if n else None
        return out


def edit_key(kind, which, alpha, weights) -> str:
    return f"{kind}_{which}_a{alpha:g}_{weights}"


def template_of(freq: str, band: str):
    root = C.window_root(freq, band, 42) / band / "train"
    total = np.zeros((288, 1406, 4), dtype=np.float64)
    count = np.zeros(288, dtype=np.float64)
    for date in C.split_dates(freq, band)["train"]:
        with np.load(root / date / "all.npz") as blob:
            y = np.asarray(blob["y_raw"], dtype=np.float64)[:, 0]
            slots = np.asarray(blob["target_slot"])
        for slot in np.unique(slots):
            rows = y[slots == slot]
            total[int(slot)] += rows.mean(axis=0)
            count[int(slot)] += 1
    return total, count


def score(args) -> dict:
    started = time.time()
    torch = torch_setup()
    from MSTT.data.dataset import time_features
    from MSTT.model.conservation import conservation_residual, project_conservation
    from torch.utils.data import default_collate

    run, model, run_dir = open_model(args.freq, args.band)
    before = C.sha256_file(run_dir / "best_checkpoint.pt")
    dataset = open_dataset(run, args.freq, args.band, args.split, args.seed)
    dates = C.split_dates(args.freq, args.band)[args.split]
    date_index = window_dates(dataset)
    deciles, _mean = road_deciles(args.freq, args.band)
    joint = bool(getattr(model.projection, "joint_obs_lower_bound", False))
    mean = model.projection.target_mean.detach().cpu().numpy()
    std = model.projection.target_std.detach().cpu().numpy()
    final_sum = ChannelSum()
    raw_sum = ChannelSum()
    by_date = {date: {"final": ChannelSum(), "raw": ChannelSum(), "common_abs": 0.0, "net_abs": 0.0,
                      "e0": 0.0, "e1": 0.0, "e0e1": 0.0, "e0sq": 0.0, "e1sq": 0.0, "n": 0,
                      "delta_true_abs": 0.0, "delta_true_zero": 0, "label_gap": 0.0}
               for date in dates}
    strata = {}
    interventions = {edit_key(*edit, mode): {"in_abs": 0.0, "out_abs": 0.0, "base_in": 0.0, "base_out": 0.0,
                                              "better": 0, "worse": 0, "tie": 0, "n": 0, "negative": 0,
                                              "identity": 0.0, "weight_gap": 0.0}
                     for edit in EDITS for mode in ("fixed", "recompute")}
    per_date_edit = {}
    alpha0 = 0.0
    label_gap = 0.0
    wi_sum = np.zeros(4, dtype=np.float64)
    wi_hist = np.zeros(10, dtype=np.int64)
    wi_n = 0
    template = template_of(args.freq, args.band) if args.seed == 42 else None
    template_abs = np.zeros(4, dtype=np.float64)
    template_n = 0
    batch_size = 8

    def stratum(name, level):
        key = (name, str(level))
        if key not in strata:
            strata[key] = ChannelSum()
        return strata[key]

    with torch.inference_mode():
        for lo in range(0, len(dataset), batch_size):
            ids = list(range(lo, min(lo + batch_size, len(dataset))))
            batch = {key: value for key, value in default_collate([dataset[i] for i in ids]).items()}
            tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
            hidden = model._encode(batch["x"], tod, dow)
            raw_norm = model.head(hidden)
            projected = model.projection(hidden, raw_norm, observed_raw=batch.get("x_raw"))
            raw = run.criterion.denormalize(projected["raw_pred"]).cpu().numpy()
            final = run.criterion.denormalize(projected["final_pred"]).cpu().numpy()
            weights = projected["correction_weights"].cpu().numpy()
            features = hidden[:, -1].detach()
            true = batch["y_raw"][:, 0].numpy()
            obs = batch["x_raw"][:, -1, :, :4].numpy()
            slots = batch["target_slot"].numpy()
            final_sum.add(final - true, true)
            raw_sum.add(raw - true, true)
            label = np.max(np.abs((true[..., 3] - true[..., 2]) - (true[..., 0] - true[..., 1])))
            label_gap = max(label_gap, float(label))
            wi_sum += weights.reshape(-1, 4).sum(axis=0)
            wi_hist += np.histogram(weights[..., 0], bins=10, range=(0.0, 1.0))[0]
            wi_n += int(weights[..., 0].size)
            e0 = raw[..., 2] - true[..., 2]
            e1 = raw[..., 3] - true[..., 3]
            for local, index in enumerate(ids):
                date = dates[int(date_index[index])]
                bucket = by_date[date]
                err_f = final[local] - true[local]
                err_r = raw[local] - true[local]
                bucket["final"].add(err_f, true[local])
                bucket["raw"].add(err_r, true[local])
                bucket["common_abs"] += np.abs(0.5 * (e0[local] + e1[local])).sum()
                bucket["net_abs"] += np.abs(e1[local] - e0[local]).sum()
                bucket["e0"] += e0[local].sum()
                bucket["e1"] += e1[local].sum()
                bucket["e0e1"] += (e0[local] * e1[local]).sum()
                bucket["e0sq"] += np.square(e0[local]).sum()
                bucket["e1sq"] += np.square(e1[local]).sum()
                bucket["n"] += int(e0[local].size)
                delta_true = true[local, :, 3] - true[local, :, 2]
                bucket["delta_true_abs"] += np.abs(delta_true).sum()
                bucket["delta_true_zero"] += int(np.sum(delta_true == 0))
                bucket["label_gap"] = max(bucket["label_gap"], float(np.max(np.abs(
                    (true[local, :, 3] - true[local, :, 2]) - (true[local, :, 0] - true[local, :, 1])))))
                period = C.period_of(int(slots[local]))
                stratum("period", period).add(err_f, true[local])
                for decile in range(10):
                    mask = deciles == decile
                    stratum("decile", decile).add(err_f[mask], true[local][mask])
                for channel in range(4):
                    zero = obs[local, :, channel] <= 0
                    stratum(f"obs_{C.CHANNELS[channel]}", "zero").add(err_f[zero], true[local][zero])
                    stratum(f"obs_{C.CHANNELS[channel]}", "positive").add(err_f[~zero], true[local][~zero])
                if template is not None and template[1][int(slots[local])] > 0:
                    pred = template[0][int(slots[local])] / template[1][int(slots[local])]
                    template_abs += np.abs(pred - true[local]).sum(axis=0)
                    template_n += int(true[local].shape[0])
            base_in = np.abs(final[..., 0] - true[..., 0])
            base_out = np.abs(final[..., 1] - true[..., 1])
            for kind, which, alpha in EDITS:
                edited = apply_edit(raw, true, kind, which, alpha)
                negative = int(np.sum(edited[..., 2:4] < 0))
                delta_r = (edited[..., 3] - edited[..., 2]) - (raw[..., 3] - raw[..., 2])
                fixed = project_conservation(
                    torch.tensor(edited, dtype=torch.float32), torch.tensor(weights, dtype=torch.float32)
                ).numpy()
                norm = (edited - mean) / std
                again = model.projection.project_aligned(
                    features, torch.tensor(norm, dtype=torch.float32), batch.get("x_raw")
                )
                recomputed = run.criterion.denormalize(again["final_pred"]).cpu().numpy()
                new_weights = again["correction_weights"].cpu().numpy()
                if alpha == 0.0 and kind == "alpha" and which == "both":
                    alpha0 = max(alpha0, float(np.max(np.abs(fixed - final))), float(np.max(np.abs(recomputed - final))))
                modes = {"fixed": fixed, "recompute": recomputed}
                for mode, pred in modes.items():
                    key = edit_key(kind, which, alpha, mode)
                    box = interventions[key]
                    box["in_abs"] += np.abs(pred[..., 0] - true[..., 0]).sum()
                    box["out_abs"] += np.abs(pred[..., 1] - true[..., 1]).sum()
                    box["base_in"] += base_in.sum()
                    box["base_out"] += base_out.sum()
                    delta = np.abs(pred[..., 0] - true[..., 0]) - base_in
                    box["better"] += int(np.sum(delta < -1e-8))
                    box["worse"] += int(np.sum(delta > 1e-8))
                    box["tie"] += int(np.sum(np.abs(delta) <= 1e-8))
                    box["n"] += int(delta.size)
                    box["negative"] += negative
                    if mode == "fixed" and not joint:
                        identity = np.abs((pred[..., 0] - final[..., 0]) - weights[..., 0] * delta_r)
                        box["identity"] = max(box["identity"], float(np.max(identity)))
                    if mode == "recompute":
                        box["weight_gap"] = max(box["weight_gap"], float(np.max(np.abs(new_weights - weights))))
                    for local, index in enumerate(ids):
                        date = dates[int(date_index[index])]
                        cell = per_date_edit.setdefault((date, key), {"in_abs": 0.0, "base": 0.0, "n": 0})
                        cell["in_abs"] += float(np.abs(pred[local, :, 0] - true[local, :, 0]).sum())
                        cell["base"] += float(base_in[local].sum())
                        cell["n"] += int(base_in[local].size)
            del hidden, projected, features, again

    roads = int(final_sum.n and (final_sum.abs.size and 1))
    n_cells = final_sum.n
    stored = C.read_json(run_dir / ("validation_sampling_metrics.json" if args.split == "validation" else "test_sampling_metrics.json"))
    stored_mae = float(stored["per_seed"][str(args.seed)]["inflow_mae"])
    inflow_mae = final_sum.abs[0] / n_cells
    gap = abs(inflow_mae - stored_mae)
    after = C.sha256_file(run_dir / "best_checkpoint.pt")
    identity_max = max(box["identity"] for box in interventions.values())
    ok = gap <= C.RECONCILE_MAE and alpha0 <= C.PROJ_ATOL and (joint or identity_max <= C.PROJ_ATOL) and before == after
    date_rows = []
    for date, bucket in by_date.items():
        n = bucket["n"]
        row = {"date": date, "n": n, **{f"final_{k}": v for k, v in bucket["final"].row().items()},
               **{f"raw_{k}": v for k, v in bucket["raw"].row().items()}}
        row["raw_common_mae"] = bucket["common_abs"] / n if n else None
        row["raw_net_mae"] = bucket["net_abs"] / n if n else None
        row["delta_true_mae"] = bucket["delta_true_abs"] / n if n else None
        row["delta_true_zero_fraction"] = bucket["delta_true_zero"] / n if n else None
        if n and bucket["e0sq"] > 0 and bucket["e1sq"] > 0:
            var0 = bucket["e0sq"] / n - (bucket["e0"] / n) ** 2
            var1 = bucket["e1sq"] / n - (bucket["e1"] / n) ** 2
            cov = bucket["e0e1"] / n - (bucket["e0"] / n) * (bucket["e1"] / n)
            row["raw_e0_e1_corr"] = cov / np.sqrt(var0 * var1) if var0 > 1e-12 and var1 > 1e-12 else None
        else:
            row["raw_e0_e1_corr"] = None
        date_rows.append(row)
    stratum_rows = []
    for (name, level), box in strata.items():
        stratum_rows.append({"stratum": name, "level": level, **box.row()})
    edit_rows = []
    for key, box in interventions.items():
        n = box["n"]
        edit_rows.append({
            "edit": key, "n": n,
            "inflow_mae": box["in_abs"] / n if n else None,
            "outflow_mae": box["out_abs"] / n if n else None,
            "base_inflow_mae": box["base_in"] / n if n else None,
            "delta_inflow_mae": (box["in_abs"] - box["base_in"]) / n if n else None,
            "delta_outflow_mae": (box["out_abs"] - box["base_out"]) / n if n else None,
            "better": box["better"], "worse": box["worse"], "tie": box["tie"],
            "better_fraction": box["better"] / n if n else None,
            "worse_fraction": box["worse"] / n if n else None,
            "tie_fraction": box["tie"] / n if n else None,
            "negative_stock_cells": box["negative"],
            "fixed_weight_inflow_identity_max_abs": box["identity"],
            "recomputed_weight_max_abs": box["weight_gap"],
        })
    date_edit_rows = [{"date": date, "edit": key, "inflow_mae": cell["in_abs"] / cell["n"],
                       "delta_inflow_mae": (cell["in_abs"] - cell["base"]) / cell["n"], "n": cell["n"]}
                      for (date, key), cell in per_date_edit.items()]
    result = {
        "status": "complete", "code_version": C.CODE_VERSION, "ok": ok, "reconcile_ok": gap <= C.RECONCILE_MAE,
        "freq": args.freq, "band": args.band, "split": args.split, "seed": args.seed,
        "checkpoint_sha256": before, "checkpoint_unchanged": before == after,
        "windows": len(dataset), "roads": int(deciles.shape[0]), "cells": n_cells,
        "stored_inflow_mae": stored_mae, "inflow_mae": inflow_mae, "reconcile_abs_gap": gap,
        "alpha0_max_abs": alpha0, "label_conservation_max_abs": label_gap,
        "fixed_identity_max_abs": identity_max, "joint_obs_lower_bound": joint,
        "final": final_sum.row(), "raw": raw_sum.row(),
        "wi_mean": (wi_sum / wi_n).tolist() if wi_n else None,
        "wi_hist_10": wi_hist.tolist(),
        "template_mae": (template_abs / template_n).tolist() if template_n else None,
        "template_cells": template_n,
        "by_date": date_rows, "strata": stratum_rows, "interventions": edit_rows,
        "intervention_by_date": date_edit_rows,
        "seconds": time.time() - started, "rss_gb": C.rss_gb(), "threads": C.thread_snapshot(),
        "observation_zero": "target-step x_raw of that same state channel <= 0; speed and count are not used",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(out.with_suffix(".json"), result)
    if not ok:
        raise SystemExit(f"error shard failed gap={gap} alpha0={alpha0} identity={identity_max}")
    print(f"[errors] {args.band}/{args.freq} {args.split} seed={args.seed} mae={inflow_mae:.4f} "
          f"gap={gap:.3e} alpha0={alpha0:.3e} sec={result['seconds']:.0f}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq", required=True)
    parser.add_argument("--band", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
