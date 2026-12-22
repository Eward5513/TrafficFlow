"""Offline adaptive-table audit: energy, spectra, road statistics, and probes.

Reads checkpoints and the shared full-day labels. Does not write into a run
directory and does not change a parameter.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import torch

CODE = Path("/home/tzhang174/TrafficFlow")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import decomposition as dec
from probes import cross_validate_classification, cross_validate_regression, out_of_fold_prediction

DATA = Path("/data5/tzhang174/TrafficFlow/xuancheng26")
SHARED = DATA / "training_data_3s/shared"
SEQ = SHARED / "sequence_targets_12step"
RESULTS = DATA / "training_results_3s/datasets"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
CACHE = scratch("mstt_adaptive_embedding_deep_audit") / "cache"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_adaptive_embedding_deep_audit")
PRIOR = CODE / "analysis/mstt_road_pattern_nid_audit"
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
PERIODS = ("30min", "1h", "2h", "day")
RUNS = {
    "30min": "20261117T144759_1e0955e2",
    "1h": "20261117T144759_4361df93",
    "2h": "20261117T144759_12c97223",
    "day": "20261117T144759_c9a19f09",
}
GROUPS = (
    ("adaptive", "adaptive."),
    ("node_id", "embedding.node_embedding"),
    ("time_of_day", "embedding.tod_embedding"),
    ("day_of_week", "embedding.dow_embedding"),
    ("value_mlp", "embedding.value_mlps"),
    ("auxiliary_gate", "embedding.auxiliary_gate"),
    ("temporal", "blocks.0.temporal"),
    ("spatial", "blocks.0.spatial"),
    ("ffn", "blocks.0.ffn"),
    ("head", "head."),
    ("projection", "projection."),
)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in fields})


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return "nan" if not np.isfinite(number) else format(number, ".10g")
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return value


def run_dir(period: str) -> Path:
    return (
        RESULTS
        / f"variable_{period}_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15"
        / "state_aux_gate_d128_projected_all/seed_42"
        / RUNS[period]
    )


def load_state(period: str) -> tuple[dict[str, torch.Tensor], dict]:
    path = run_dir(period) / "best_checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["model_state_dict"], checkpoint


def parameter_rows(period: str, state: dict[str, torch.Tensor]) -> list[dict]:
    total = sum(int(tensor.numel()) for tensor in state.values())
    rows = []
    assigned = 0
    for name, prefix in GROUPS:
        count = sum(int(tensor.numel()) for key, tensor in state.items() if key.startswith(prefix) or (prefix.endswith(".") and key.startswith(prefix)))
        # node/tod/dow prefixes do not end with a dot and can be exact modules.
        if prefix in {"embedding.node_embedding", "embedding.tod_embedding", "embedding.dow_embedding", "embedding.value_mlps", "embedding.auxiliary_gate", "blocks.0.temporal", "blocks.0.spatial", "blocks.0.ffn"}:
            count = sum(int(tensor.numel()) for key, tensor in state.items() if key == prefix or key.startswith(prefix + "."))
        assigned += count
        rows.append({"period": period, "module": name, "parameter_count": count, "fraction_of_model": count / total})
    other = total - assigned
    rows.append({"period": period, "module": "other", "parameter_count": other, "fraction_of_model": other / total})
    rows.append({"period": period, "module": "all", "parameter_count": total, "fraction_of_model": 1.0})
    return rows


def summarize_table(period: str, table: np.ndarray, inflow: np.ndarray, decile: np.ndarray) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    report = dec.decomposition_report(table)
    share = dec.shares(report)
    summary = [{"period": period, "statistic": key, "value": value} for key, value in share.items()]
    summary.extend(
        [
            {"period": period, "statistic": "energy_total", "value": report["energy_total"]},
            {"period": period, "statistic": "energy_static", "value": report["energy_static"]},
            {"period": period, "statistic": "energy_residual", "value": report["energy_residual"]},
            {"period": period, "statistic": "max_abs_reconstruction", "value": report["max_abs_reconstruction"]},
            {"period": period, "statistic": "energy_gap_anova", "value": report["energy_gap_anova"]},
            {"period": period, "statistic": "mean", "value": float(table.mean())},
            {"period": period, "statistic": "std", "value": float(table.std())},
            {"period": period, "statistic": "min", "value": float(table.min())},
            {"period": period, "statistic": "max", "value": float(table.max())},
            {"period": period, "statistic": "rms", "value": float(np.sqrt(np.mean(np.square(table))))},
            {"period": period, "statistic": "abs_p50", "value": float(np.quantile(np.abs(table), 0.5))},
            {"period": period, "statistic": "abs_p95", "value": float(np.quantile(np.abs(table), 0.95))},
            {"period": period, "statistic": "near_zero_1e-3", "value": float(np.mean(np.abs(table) < 1e-3))},
        ]
    )
    for name, value in report["part_energy"].items():
        summary.append({"period": period, "statistic": f"energy_{name}", "value": value})
    road_share = dec.road_component_share(table)
    road_rows = []
    for road in range(table.shape[1]):
        road_rows.append(
            {
                "period": period,
                "road_index": road,
                "residual_energy_share": float(road_share[road]),
                "adaptive_rms": float(np.sqrt(np.mean(np.square(table[:, road])))),
                "static_rms": float(np.sqrt(np.mean(np.square(report["static"][road])))),
                "inflow_mean": float(inflow[road]),
                "flow_decile": int(decile[road]),
            }
        )
    dimension_share = dec.dimension_static_share(table)
    variance = table.var(axis=(0, 1))
    dimension_rows = []
    order = np.argsort(-variance)
    for rank, dim in enumerate(order, start=1):
        dimension_rows.append(
            {
                "period": period,
                "dimension": int(dim),
                "variance_rank": rank,
                "variance": float(variance[dim]),
                "variance_share": float(variance[dim] / variance.sum()),
                "static_energy_share": float(dimension_share[dim]),
            }
        )
    group_rows = []
    for label in range(10):
        mask = decile == label
        group_rows.append(
            {
                "period": period,
                "flow_decile": label,
                "road_count": int(mask.sum()),
                "mean_residual_energy_share": float(road_share[mask].mean()) if mask.any() else float("nan"),
                "mean_adaptive_rms": float(np.sqrt(np.mean(np.square(table[:, mask])))) if mask.any() else float("nan"),
            }
        )
    arrays = {
        "report": report,
        "position_rms": np.sqrt(np.mean(np.square(table), axis=1)),
        "road_time_rms": np.sqrt(np.mean(np.square(table), axis=2)),
    }
    return summary, road_rows, dimension_rows, group_rows, arrays


def spectrum_rows(period: str, table: np.ndarray) -> tuple[list[dict], list[dict]]:
    spectra = dec.feature_spectra(table)
    singular_rows = []
    summary = []
    for name, payload in spectra.items():
        for kind in ("svd", "pca"):
            cumulative = payload[kind]["cumulative"]
            for index, (value, share, covered) in enumerate(
                zip(payload[kind]["singular_values"], payload[kind]["energy_share"], cumulative), start=1
            ):
                singular_rows.append(
                    {
                        "period": period,
                        "matrix": name,
                        "method": kind,
                        "component": index,
                        "singular_value": float(value),
                        "energy_share": float(share),
                        "cumulative_energy": float(covered),
                    }
                )
            summary.append(
                {
                    "period": period,
                    "matrix": name,
                    "method": kind,
                    "effective_rank": payload[kind]["effective_rank"],
                    "stable_rank": payload[kind]["stable_rank"],
                    **{f"dims_for_{key}": value for key, value in payload[f"{kind}_thresholds"].items()},
                }
            )
    for kind in ("raw", "residual_without_road", "interaction"):
        timed = dec.time_spectrum(table, kind)
        for index, (value, share, covered) in enumerate(
            zip(timed["over_positions"]["singular_values"], timed["over_positions"]["energy_share"], timed["over_positions"]["cumulative"]),
            start=1,
        ):
            singular_rows.append(
                {
                    "period": period,
                    "matrix": f"time_{kind}",
                    "method": "svd",
                    "component": index,
                    "singular_value": float(value),
                    "energy_share": float(share),
                    "cumulative_energy": float(covered),
                }
            )
        summary.append(
            {
                "period": period,
                "matrix": f"time_{kind}",
                "method": "svd",
                "effective_rank": timed["over_positions"]["effective_rank"],
                "stable_rank": timed["over_positions"]["stable_rank"],
                **{f"dims_for_{key}": value for key, value in timed["thresholds"].items()},
            }
        )
    return singular_rows, summary


def similarity_rows(period: str, table: np.ndarray) -> list[dict]:
    matrices = dec.position_similarity(table)
    rows = []
    for i in range(table.shape[0]):
        for j in range(table.shape[0]):
            rows.append(
                {
                    "period": period,
                    "position_i": i,
                    "position_j": j,
                    "pearson": float(matrices["pearson"][i, j]),
                    "cosine": float(matrices["cosine"][i, j]),
                    "linear_cka": float(matrices["linear_cka"][i, j]),
                    "l2": float(matrices["l2"][i, j]),
                    "centered_pearson": float(matrices["centered_pearson"][i, j]),
                    "residual_pearson": float(matrices["residual_pearson"][i, j]),
                    "position_i_rms": float(matrices["position_rms"][i]),
                }
            )
    return rows


def load_sequence(split: str) -> tuple[np.ndarray, np.ndarray]:
    manifest = json.loads((SHARED / "split_manifest.json").read_text(encoding="utf-8"))
    days = [str(day) for day in manifest[split]]
    cubes = []
    weekdays = []
    for day in days:
        with np.load(SEQ / split / f"{day}.npz") as payload:
            cube = np.asarray(payload["full_raw"], dtype=np.float64)
            weekdays.append(int(payload["day_index"]))
        if cube.shape != (288, 1406, 4):
            raise RuntimeError(f"{day} shape {cube.shape}")
        cubes.append(cube)
    return np.stack(cubes), np.asarray(weekdays)


def autocorrelation(series: np.ndarray, lag: int) -> np.ndarray:
    left = series[:, :-lag]
    right = series[:, lag:]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    numerator = (left * right).sum(axis=1)
    denominator = np.sqrt(np.square(left).sum(axis=1) * np.square(right).sum(axis=1))
    corr = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return np.nanmean(corr, axis=0)


def dynamic_features(train: np.ndarray) -> dict[str, np.ndarray]:
    inflow = train[:, :, :, 0]
    tod = inflow.mean(axis=0)
    residual = inflow - tod.reshape(1, 288, -1)
    features = {"tod_mean": tod}
    for lag in (1, 2, 3, 6, 9, 11, 12):
        features[f"acf_raw_lag_{lag}"] = autocorrelation(inflow, lag)
        features[f"acf_residual_lag_{lag}"] = autocorrelation(residual, lag)
    delta = np.diff(inflow, axis=1)
    features["delta_mean"] = delta.mean(axis=(0, 1))
    features["delta_std"] = delta.std(axis=(0, 1))
    for width, name in ((3, "15min"), (6, "30min"), (12, "60min")):
        change = inflow[:, width:] - inflow[:, :-width]
        features[f"change_std_{name}"] = change.std(axis=(0, 1))
    centered = inflow - inflow.mean(axis=1, keepdims=True)
    second = np.mean(np.square(centered), axis=(0, 1))
    third = np.mean(centered ** 3, axis=(0, 1))
    features["skew"] = np.divide(third, np.power(second, 1.5), out=np.full(second.shape, np.nan), where=second > 0)
    return features


def topology(inflow: np.ndarray) -> dict[str, np.ndarray]:
    graph = np.load(DATA / "training_data_3s/graph/r_graph.npz")
    adjacency = np.asarray(graph["adjacency"], dtype=np.float64)
    np.fill_diagonal(adjacency, 0.0)
    out_degree = adjacency.sum(axis=1)
    in_degree = adjacency.sum(axis=0)
    out_flow = adjacency @ inflow / np.maximum(out_degree, 1.0)
    in_flow = adjacency.T @ inflow / np.maximum(in_degree, 1.0)
    undirected = np.maximum(adjacency, adjacency.T)
    scale = np.maximum(undirected.sum(axis=1, keepdims=True), 1.0)
    vector = np.ones(adjacency.shape[0]) / adjacency.shape[0]
    for _ in range(40):
        vector = undirected.T @ vector
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
    return {
        "out_degree": out_degree,
        "in_degree": in_degree,
        "downstream_mean_inflow": out_flow,
        "upstream_mean_inflow": in_flow,
        "spectral_centrality": vector,
        "adjacency": adjacency,
    }


def save_figures(period: str, table: np.ndarray, inflow: np.ndarray, report: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = OUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    position_feature = np.sqrt(np.mean(np.square(table), axis=1))
    plt.figure(figsize=(8, 3))
    plt.imshow(position_feature, aspect="auto", cmap="magma")
    plt.colorbar(label="RMS")
    plt.xlabel("hidden dimension")
    plt.ylabel("window position")
    plt.title(f"{period} adaptive RMS")
    plt.tight_layout()
    plt.savefig(figure_dir / f"adaptive_rms_position_feature_{period}.png", dpi=120)
    plt.close()
    road_time = np.sqrt(np.mean(np.square(table), axis=2))
    order = np.argsort(inflow)
    plt.figure(figsize=(8, 4))
    plt.imshow(road_time[:, order].T, aspect="auto", cmap="viridis")
    plt.colorbar(label="RMS")
    plt.xlabel("window position")
    plt.ylabel("roads ordered by mean inflow")
    plt.title(f"{period} road-position norm")
    plt.tight_layout()
    plt.savefig(figure_dir / f"adaptive_road_time_norm_{period}.png", dpi=120)
    plt.close()
    plt.figure(figsize=(5, 4))
    plt.scatter(inflow, np.sqrt(np.mean(np.square(table), axis=(0, 2))), s=6, alpha=0.5)
    plt.xlabel("train mean inflow")
    plt.ylabel("adaptive RMS")
    plt.tight_layout()
    plt.savefig(figure_dir / f"adaptive_rms_vs_inflow_{period}.png", dpi=120)
    plt.close()
    parts = ["G", "A", "B", "C"]
    shares = [report["part_energy"][name] / report["energy_total"] for name in parts]
    plt.figure(figsize=(4, 3))
    plt.bar(parts, shares)
    plt.ylabel("share of sum of squares")
    plt.title(period)
    plt.tight_layout()
    plt.savefig(figure_dir / f"energy_parts_{period}.png", dpi=120)
    plt.close()


def stack_figure(rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    periods = list(PERIODS)
    parts = ["G", "A", "B", "C"]
    bottoms = np.zeros(len(periods))
    plt.figure(figsize=(6, 4))
    for part in parts:
        values = []
        for period in periods:
            match = [row["value"] for row in rows if row["period"] == period and row["statistic"] == f"{part}_share_of_total"]
            values.append(match[0])
        plt.bar(periods, values, bottom=bottoms, label=part)
        bottoms = bottoms + np.asarray(values)
    plt.ylabel("share of parameter energy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "figures" / "energy_stacked_by_frequency.png", dpi=120)
    plt.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    assignments = list(csv.DictReader((PRIOR / "road_cluster_assignments.csv").open(encoding="utf-8")))
    decile = np.asarray([int(row["flow_decile"]) for row in assignments], dtype=np.int64)
    scale_cluster = np.asarray([int(row["scale_cluster"]) for row in assignments], dtype=np.int64)
    stats = list(csv.DictReader((PRIOR / "road_statistics.csv").open(encoding="utf-8")))
    by_channel = {name: [row for row in stats if row["channel"] == name] for name in CHANNELS}
    inflow = np.asarray([float(row["mean"]) for row in by_channel["inflow"]])
    if decile.shape != inflow.shape:
        raise RuntimeError("decile assignment does not match road statistics")
    train, weekdays = load_sequence("train")
    dynamics = dynamic_features(train)
    graph = topology(inflow)
    np.save(CACHE / "train_inflow_profile.npy", dynamics["tod_mean"])
    np.save(CACHE / "flow_decile.npy", decile)
    np.save(CACHE / "scale_cluster.npy", scale_cluster)
    np.save(CACHE / "adjacency.npy", graph["adjacency"])
    parameter_summary = []
    energy_rows = []
    road_rows = []
    dimension_rows = []
    group_rows = []
    singular_rows = []
    rank_rows = []
    similarity = []
    feature_bank = {}
    for period in PERIODS:
        state, checkpoint = load_state(period)
        table = state["adaptive.adaptive_embedding"].detach().float().numpy().astype(np.float64)
        if tuple(table.shape) != (12, 1406, 64):
            raise RuntimeError(f"{period} adaptive shape {table.shape}")
        parameter_summary.extend(parameter_rows(period, state))
        summary, roads, dimensions, groups, arrays = summarize_table(period, table, inflow, decile)
        energy_rows.extend(summary)
        road_rows.extend(roads)
        dimension_rows.extend(dimensions)
        group_rows.extend(groups)
        singular, ranks = spectrum_rows(period, table)
        singular_rows.extend(singular)
        rank_rows.extend(ranks)
        similarity.extend(similarity_rows(period, table))
        save_figures(period, table, inflow, arrays["report"])
        np.save(CACHE / f"adaptive_{period}.npy", table.astype(np.float32))
        parts = arrays["report"]["parts"]
        direction = parts["A"].T @ (inflow - inflow.mean())
        direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
        np.save(CACHE / f"flow_direction_{period}.npy", direction)
        feature_bank[period] = {
            "nid": state["embedding.node_embedding.weight"].detach().float().numpy(),
            "A": parts["A"],
            "S": arrays["report"]["static"],
            "last": table[-1],
            "R": arrays["report"]["residual"].transpose(1, 0, 2).reshape(1406, -1),
            "C": parts["C"].transpose(1, 0, 2).reshape(1406, -1),
            "E": table.transpose(1, 0, 2).reshape(1406, -1),
        }
        print(f"decomposed {period}", flush=True)
    stack_figure(energy_rows)
    write_csv(OUT / "parameter_summary.csv", parameter_summary)
    write_csv(OUT / "adaptive_energy_decomposition.csv", energy_rows)
    write_csv(OUT / "adaptive_energy_by_road.csv", road_rows)
    write_csv(OUT / "adaptive_energy_by_dimension.csv", dimension_rows)
    write_csv(OUT / "adaptive_energy_by_flow_group.csv", group_rows)
    write_csv(OUT / "temporal_similarity.csv", similarity)
    write_csv(OUT / "singular_value_spectrum.csv", singular_rows)
    write_csv(OUT / "effective_rank_summary.csv", rank_rows)

    targets = {
        "inflow_mean": inflow,
        "inflow_std": np.asarray([float(row["std"]) for row in by_channel["inflow"]]),
        "inflow_p95": np.asarray([float(row["p95"]) for row in by_channel["inflow"]]),
        "inflow_zero_ratio": np.asarray([float(row["zero_ratio"]) for row in by_channel["inflow"]]),
        "weekend_minus_weekday": np.asarray([float(row["weekend_minus_weekday"]) for row in by_channel["inflow"]]),
        "acf_residual_lag_1": dynamics["acf_residual_lag_1"],
        "acf_raw_lag_1": dynamics["acf_raw_lag_1"],
        "change_std_15min": dynamics["change_std_15min"],
        "skew": dynamics["skew"],
        "out_degree": graph["out_degree"],
        "in_degree": graph["in_degree"],
        "downstream_mean_inflow": graph["downstream_mean_inflow"],
        "spectral_centrality": graph["spectral_centrality"],
    }
    active = inflow > 0.05
    probe_rows = []
    representations = {}
    primary = feature_bank["30min"]
    representations["nid"] = primary["nid"]
    representations["A"] = primary["A"]
    representations["S"] = primary["S"]
    representations["last"] = primary["last"]
    representations["R_flat"] = primary["R"]
    representations["C_flat"] = primary["C"]
    representations["E_flat"] = primary["E"]
    representations["nid_plus_A"] = np.concatenate([primary["nid"], primary["A"]], axis=1)
    representations["nid_plus_C"] = np.concatenate([primary["nid"], primary["C"]], axis=1)
    rng = np.random.default_rng(0)
    for seed in range(5):
        representations[f"random_{seed}"] = rng.normal(size=primary["A"].shape)
        shuffle = rng.permutation(1406)
        representations[f"shuffled_A_{seed}"] = primary["A"][shuffle]
        representations[f"shuffled_nid_{seed}"] = primary["nid"][shuffle]
    for name, matrix in representations.items():
        for target_name, target in targets.items():
            kind = "ridge" if not name.startswith("random") and not name.startswith("shuffled") else "ridge"
            scores = cross_validate_regression(matrix, target, kind=kind, seed=0)
            probe_rows.append({"representation": name, "target": target_name, "model": "ridge", "rank": "full", **scores})
        if name in {"nid", "A", "S", "last"}:
            for rank in (8, 16, 32):
                scores = cross_validate_regression(matrix, inflow, kind="ridge", seed=0, rank=rank)
                probe_rows.append({"representation": name, "target": "inflow_mean", "model": "ridge", "rank": rank, **scores})
            for target_name in ("inflow_mean", "inflow_std", "acf_residual_lag_1"):
                scores = cross_validate_regression(matrix, targets[target_name], kind="mlp", seed=0)
                probe_rows.append({"representation": name, "target": target_name, "model": "mlp", "rank": "full", **scores})
        print(f"probed {name}", flush=True)
    constant = cross_validate_regression(primary["A"], inflow, kind="constant", seed=0)
    probe_rows.append({"representation": "constant", "target": "inflow_mean", "model": "constant", "rank": "na", **constant})
    class_rows = []
    for name in ("nid", "A", "S", "random_0", "shuffled_A_0", "shuffled_nid_0"):
        for label_name, labels in (("scale_cluster", scale_cluster), ("shape_divmean_cluster", np.asarray([int(row["shape_divmean_cluster"]) for row in assignments]))):
            for kind in ("logistic", "majority", "mlp"):
                scores = cross_validate_classification(representations[name], labels, kind=kind, seed=0)
                class_rows.append({"representation": name, "target": label_name, "model": kind, **scores})
    write_csv(OUT / "embedding_probe_classification.csv", class_rows)
    write_csv(OUT / "statistical_probe_results.csv", [row for row in probe_rows if row["target"] in {"inflow_mean", "inflow_std", "inflow_p95", "inflow_zero_ratio", "weekend_minus_weekday", "skew"}])
    write_csv(OUT / "physical_topology_probe_results.csv", [row for row in probe_rows if row["target"] in {"out_degree", "in_degree", "downstream_mean_inflow", "spectral_centrality"}])
    write_csv(OUT / "dynamic_pattern_probe_results.csv", [row for row in probe_rows if row["target"] in {"acf_residual_lag_1", "acf_raw_lag_1", "change_std_15min"}])

    conditional = []
    base_sets = {
        "inflow_mean": inflow.reshape(-1, 1),
        "four_means": np.column_stack([np.asarray([float(row["mean"]) for row in by_channel[name]]) for name in CHANNELS]),
        "mean_std_zero": np.column_stack(
            [
                inflow,
                targets["inflow_std"],
                targets["inflow_zero_ratio"],
                np.asarray([float(row["std"]) for row in by_channel["outflow"]]),
            ]
        ),
    }
    conditional_targets = {
        "inflow_std": targets["inflow_std"],
        "inflow_p95": targets["inflow_p95"],
        "acf_residual_lag_1": targets["acf_residual_lag_1"],
        "change_std_15min": targets["change_std_15min"],
        "out_degree": targets["out_degree"],
        "spectral_centrality": targets["spectral_centrality"],
    }
    for base_name, base in base_sets.items():
        for target_name, target in conditional_targets.items():
            only_base = cross_validate_regression(base, target, kind="ridge", seed=0, mask=active if target_name.startswith("acf") or target_name.startswith("change") else None)
            only_embed = cross_validate_regression(primary["A"], target, kind="ridge", seed=0, mask=active if target_name.startswith("acf") or target_name.startswith("change") else None)
            both = cross_validate_regression(np.concatenate([base, primary["A"]], axis=1), target, kind="ridge", seed=0, mask=active if target_name.startswith("acf") or target_name.startswith("change") else None)
            conditional.append(
                {
                    "baseline": base_name,
                    "embedding": "A",
                    "target": target_name,
                    "r2_baseline": only_base["r2"],
                    "r2_embedding": only_embed["r2"],
                    "r2_both": both["r2"],
                    "incremental_r2": both["r2"] - only_base["r2"] if np.isfinite(both["r2"]) and np.isfinite(only_base["r2"]) else float("nan"),
                    "n": both["n"],
                }
            )
    write_csv(OUT / "conditional_probe_results.csv", conditional)

    feature_sets = {
        "G1a_inflow": inflow.reshape(-1, 1),
        "G1b_four_means": base_sets["four_means"],
        "G1c_mean_std": np.column_stack(
            [np.asarray([float(row[key]) for row in by_channel[name]]) for name in CHANNELS for key in ("mean", "std")]
        ),
        "G1d_static": np.column_stack(
            [
                np.asarray([float(row[key]) for row in by_channel[name]])
                for name in CHANNELS
                for key in ("mean", "std", "p95", "zero_ratio", "weekend_minus_weekday")
            ]
        ),
    }
    tod_flat = dynamics["tod_mean"].T
    active_mean = tod_flat[active].mean(axis=0)
    profile_unit = np.divide(tod_flat, np.maximum(inflow.reshape(-1, 1), 1e-6))
    profile_unit[~active] = 0.0
    feature_sets["G1e_static_profile"] = np.concatenate([feature_sets["G1d_static"], profile_unit], axis=1)
    feature_sets["G1f_static_topology"] = np.concatenate(
        [feature_sets["G1d_static"], graph["in_degree"].reshape(-1, 1), graph["out_degree"].reshape(-1, 1), graph["spectral_centrality"].reshape(-1, 1), graph["downstream_mean_inflow"].reshape(-1, 1)],
        axis=1,
    )
    feature_sets["G1g_all"] = np.concatenate([feature_sets["G1e_static_profile"], feature_sets["G1f_static_topology"][:, feature_sets["G1d_static"].shape[1] :]], axis=1)
    reconstruction_rows = []
    for period, bank in feature_bank.items():
        target = bank["A"]
        for name, features in feature_sets.items():
            predicted = out_of_fold_prediction(features, target, seed=0)
            residual = target - predicted
            cross = float(np.sum(predicted * residual))
            total = float(np.sum(np.square(target)))
            row = {
                "period": period,
                "feature_set": name,
                "prediction_energy": float(np.sum(np.square(predicted))),
                "residual_energy": float(np.sum(np.square(residual))),
                "cross_term": cross,
                "target_energy": total,
                "prediction_energy_share": float(np.sum(np.square(predicted)) / total) if total else float("nan"),
                "mean_road_l2": float(np.linalg.norm(residual, axis=1).mean()),
            }
            per_dim = []
            for dim in range(target.shape[1]):
                scores = cross_validate_regression(features, target[:, dim], kind="ridge", seed=0)
                per_dim.append(scores["r2"])
            row["mean_dimension_r2"] = float(np.nanmean(per_dim))
            row["median_dimension_r2"] = float(np.nanmedian(per_dim))
            reconstruction_rows.append(row)
            if period == "30min":
                np.save(CACHE / f"A_stat_{name}.npy", predicted.astype(np.float32))
                np.save(CACHE / f"A_residual_{name}.npy", residual.astype(np.float32))
        print(f"reconstructed {period}", flush=True)
    write_csv(OUT / "statistical_reconstruction_results.csv", reconstruction_rows)
    missing = [
        {"attribute": name, "status": "missing", "reason": "no road-aligned length, lane, speed, type, or signal attribute is in r_graph.npz or the shared package"}
        for name in ("length", "lane_count", "speed_limit", "road_type", "signal_control")
    ]
    missing.extend({"attribute": name, "status": "available", "reason": "computed from r_graph adjacency and train inflow"} for name in ("in_degree", "out_degree", "downstream_mean_inflow", "upstream_mean_inflow", "spectral_centrality"))
    write_csv(OUT / "physical_attribute_availability.csv", missing)
    (OUT / "offline_manifest.json").write_text(
        json.dumps(
            {
                "git_head": subprocess.check_output(["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True).strip(),
                "primary_runs": RUNS,
                "train_days": int(train.shape[0]),
                "weekday_days": int(np.sum(weekdays < 5)),
                "weekend_days": int(np.sum(weekdays >= 5)),
                "active_roads_inflow_gt_0.05": int(active.sum()),
                "profile_mean_for_reference": float(active_mean.mean()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("offline audit wrote tables", flush=True)


def export_replacements() -> None:
    """Cross-fit A for every primary checkpoint. Predictions for road i exclude road i."""
    assignments = list(csv.DictReader((PRIOR / "road_cluster_assignments.csv").open(encoding="utf-8")))
    stats = list(csv.DictReader((PRIOR / "road_statistics.csv").open(encoding="utf-8")))
    by_channel = {name: [row for row in stats if row["channel"] == name] for name in CHANNELS}
    inflow = np.asarray([float(row["mean"]) for row in by_channel["inflow"]])
    train, _weekdays = load_sequence("train")
    dynamics = dynamic_features(train)
    graph = topology(inflow)
    active = inflow > 0.05
    profile_unit = np.divide(dynamics["tod_mean"].T, np.maximum(inflow.reshape(-1, 1), 1e-6))
    profile_unit[~active] = 0.0
    static = np.column_stack(
        [
            np.asarray([float(row[key]) for row in by_channel[name]])
            for name in CHANNELS
            for key in ("mean", "std", "p95", "zero_ratio", "weekend_minus_weekday")
        ]
    )
    feature_sets = {
        "G1a_inflow": inflow.reshape(-1, 1),
        "G1b_four_means": np.column_stack([np.asarray([float(row["mean"]) for row in by_channel[name]]) for name in CHANNELS]),
        "G1c_mean_std": np.column_stack(
            [np.asarray([float(row[key]) for row in by_channel[name]]) for name in CHANNELS for key in ("mean", "std")]
        ),
        "G1d_static": static,
        "G1e_static_profile": np.concatenate([static, profile_unit], axis=1),
        "G1f_static_topology": np.concatenate(
            [static, graph["in_degree"].reshape(-1, 1), graph["out_degree"].reshape(-1, 1), graph["spectral_centrality"].reshape(-1, 1), graph["downstream_mean_inflow"].reshape(-1, 1)],
            axis=1,
        ),
    }
    feature_sets["G1g_all"] = np.concatenate(
        [feature_sets["G1e_static_profile"], feature_sets["G1f_static_topology"][:, static.shape[1] :]],
        axis=1,
    )
    for period in PERIODS:
        table = np.load(CACHE / f"adaptive_{period}.npy").astype(np.float64)
        target = dec.two_factor(table)["A"]
        for name, features in feature_sets.items():
            predicted = out_of_fold_prediction(features, target, seed=0)
            np.save(CACHE / f"A_stat_{period}_{name}.npy", predicted.astype(np.float32))
        print(f"exported {period}", flush=True)


if __name__ == "__main__":
    main()
