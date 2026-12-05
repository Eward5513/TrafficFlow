"""Cluster one trained identity table and describe the classes with train-day truth.

K-means sees only the learned 16-d rows. Flow, coordinates, weekday, and road
type are not clustering features. Validation and test never choose K.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

K_VALUES = (2, 3, 4, 6, 8, 10, 12, 16)
CLUSTER_SEEDS = (0, 1, 2, 3, 4)
N_INIT = 10
SILHOUETTE_TIE = 0.01


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster one MSTT identity table.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir)
    if _already_frozen(output_dir, run_dir):
        print(f"[id-cluster] frozen {output_dir}", flush=True)
        return
    axis, table, checkpoint = _load_table(run_dir)
    init = np.load(run_dir / "monitoring/identity/tables/init.npy")
    if init.shape != table.shape:
        raise SystemExit(f"init shape {init.shape} != checkpoint table {table.shape}")
    nodes = _read_nodes(run_dir)
    if axis == "road" and len(nodes) != int(table.shape[0]):
        raise SystemExit(f"road table {table.shape[0]} != node map {len(nodes)}")
    if axis == "week" and int(table.shape[0]) != 2016:
        raise SystemExit(f"week table has {table.shape[0]} rows, expected 2016")
    metrics, chosen = _scan(table)
    labels, representative_rows, centers = _materialize(table, chosen)
    _validate_delivery(table, labels, representative_rows)
    support = np.load(run_dir / "monitoring/identity/support_counts.npz")
    semantics = _semantics(run_dir, axis, table, labels, representative_rows, nodes, support)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_outputs(
        output_dir, run_dir, axis, table, init, labels, representative_rows, centers,
        metrics, chosen, nodes, support, semantics, checkpoint,
    )
    print(
        f"[id-cluster] axis={axis} k={chosen['k']} seed={chosen['seed']} "
        f"silhouette={chosen['mean_silhouette']:.4f} out={output_dir}",
        flush=True,
    )


def _already_frozen(output_dir: Path, run_dir: Path) -> bool:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = ("embedding.npy", "assignments.csv", "representatives.npy", "representatives.csv", "cluster_metrics.csv")
    if not manifest.get("frozen") or not all((output_dir / name).is_file() for name in required):
        return False
    checkpoint = run_dir / "best_checkpoint.pt"
    return manifest.get("checkpoint_sha256") == _file_sha256(checkpoint)


def _load_table(run_dir: Path):
    from reimplementation.common.utils.checkpoint import load_checkpoint

    resolved = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    model = resolved.get("model_config") if isinstance(resolved.get("model_config"), dict) else {}
    axis = str(model.get("pretrain_id_axis") or resolved.get("pretrain_id_axis") or "")
    if axis not in {"week", "road"}:
        raise SystemExit(f"{run_dir} is not a week/road pretraining run ({axis!r})")
    checkpoint = load_checkpoint(run_dir / "best_checkpoint.pt", map_location="cpu")
    key = "embedding.week_embedding.weight" if axis == "week" else "embedding.node_embedding.weight"
    weight = checkpoint["model_state_dict"][key].detach().cpu().numpy().astype(np.float32)
    return axis, weight, checkpoint


def _read_nodes(run_dir: Path) -> list[str]:
    path = run_dir / "monitoring/identity/nodes.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return [row["edge_id"] for row in csv.DictReader(handle)]


def _scan(table: np.ndarray) -> tuple[list[dict], dict]:
    import sklearn
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    values = np.asarray(table, dtype=np.float64)
    unique_rows = int(np.unique(values, axis=0).shape[0])
    fits: list[dict] = []
    by_k: dict[int, list[dict]] = {1: []}
    labels_by_key: dict[tuple[int, int], np.ndarray] = {}
    center = values.mean(axis=0, keepdims=True)
    inertia = float(np.square(values - center).sum())
    base = {
        "k": 1, "seed": 0, "n_init": 0, "inertia": inertia, "silhouette": None,
        "min_size": int(values.shape[0]), "max_size": int(values.shape[0]), "status": "reference",
    }
    fits.append(base)
    by_k[1].append(base)
    labels_by_key[(1, 0)] = np.zeros(values.shape[0], dtype=np.int64)
    for k in K_VALUES:
        by_k[k] = []
        for seed in CLUSTER_SEEDS:
            row = {"k": int(k), "seed": int(seed), "n_init": N_INIT, "status": "ok"}
            if unique_rows < k:
                row.update(inertia=None, silhouette=None, min_size=None, max_size=None, status="fewer_unique_rows_than_k")
                fits.append(row)
                by_k[k].append(row)
                continue
            try:
                model = KMeans(n_clusters=int(k), n_init=N_INIT, random_state=int(seed), algorithm="lloyd")
                labels = model.fit_predict(values).astype(np.int64)
                sizes = np.bincount(labels, minlength=k)
                row.update(
                    inertia=float(model.inertia_),
                    min_size=int(sizes.min()),
                    max_size=int(sizes.max()),
                )
                present = int(np.count_nonzero(sizes))
                if present < 2 or present >= int(values.shape[0]):
                    row["silhouette"] = None
                    row["status"] = "silhouette_undefined"
                else:
                    row["silhouette"] = float(silhouette_score(values, labels, metric="euclidean"))
                labels_by_key[(k, seed)] = labels
            except Exception as exc:
                row.update(inertia=None, silhouette=None, min_size=None, max_size=None, status=f"failed:{type(exc).__name__}")
            fits.append(row)
            by_k[k].append(row)
    summaries = []
    for k, rows in by_k.items():
        silhouettes = [float(row["silhouette"]) for row in rows if row.get("silhouette") is not None]
        label_sets = [labels_by_key[(k, int(row["seed"]))] for row in rows if (k, int(row["seed"])) in labels_by_key and row["status"] in {"ok", "reference", "silhouette_undefined"}]
        pair_ari = []
        if k == 1:
            mean_ari = None
        else:
            for left in range(len(label_sets)):
                for right in range(left + 1, len(label_sets)):
                    pair_ari.append(float(adjusted_rand_score(label_sets[left], label_sets[right])))
            mean_ari = float(np.mean(pair_ari)) if pair_ari else None
        sizes = [int(row["min_size"]) for row in rows if row.get("min_size") is not None]
        summaries.append({
            "k": int(k),
            "mean_silhouette": None if not silhouettes else float(np.mean(silhouettes)),
            "mean_ari": mean_ari,
            "successful_fits": len(label_sets),
            "min_size": None if not sizes else int(min(sizes)),
        })
    candidates = [row for row in summaries if row["k"] != 1 and row["mean_silhouette"] is not None]
    if not candidates:
        chosen_k = 1
        note = "no multi-cluster fit was defined; K=1 is only the compression reference"
    else:
        candidates.sort(key=lambda row: (-float(row["mean_silhouette"]), -1.0 if row["mean_ari"] is None else -float(row["mean_ari"]), int(row["k"])))
        chosen_k = int(candidates[0]["k"])
        best = float(candidates[0]["mean_silhouette"])
        ties = [int(row["k"]) for row in candidates if abs(float(row["mean_silhouette"]) - best) <= SILHOUETTE_TIE]
        note = "selected by mean silhouette, then mean ARI, then smaller K"
        if len(ties) > 1:
            note += f"; silhouette within {SILHOUETTE_TIE} of the leader: {ties}"
        if best < 0.1:
            note += "; silhouette below 0.1, so the partition is a weak candidate rather than clear clusters"
    pool = [row for row in by_k[chosen_k] if row.get("inertia") is not None and (chosen_k, int(row["seed"])) in labels_by_key]
    pool.sort(key=lambda row: (float(row["inertia"]), int(row["seed"])))
    winner = pool[0]
    chosen = {
        "k": chosen_k,
        "seed": int(winner["seed"]),
        "inertia": float(winner["inertia"]),
        "mean_silhouette": next(row["mean_silhouette"] for row in summaries if row["k"] == chosen_k),
        "mean_ari": next(row["mean_ari"] for row in summaries if row["k"] == chosen_k),
        "min_size": int(winner["min_size"]),
        "max_size": int(winner["max_size"]),
        "note": note,
        "sklearn": sklearn.__version__,
        "labels": labels_by_key[(chosen_k, int(winner["seed"]))],
    }
    for row in fits:
        if int(row["k"]) == chosen_k and int(row["seed"]) == int(winner["seed"]) and row.get("inertia") is not None:
            row["selected_fit"] = True
        else:
            row["selected_fit"] = False
    chosen["summaries"] = summaries
    return fits, chosen


def _materialize(table: np.ndarray, chosen: dict):
    values = np.asarray(table, dtype=np.float64)
    raw = np.asarray(chosen.pop("labels"), dtype=np.int64)
    k = int(chosen["k"])
    if k == 1:
        centers = values.mean(axis=0, keepdims=True)
        labels = np.zeros(values.shape[0], dtype=np.int64)
        representative_rows = [int(_nearest(values, np.arange(values.shape[0]), centers[0]))]
        return labels, representative_rows, centers
    raw_reps = []
    for label in range(k):
        members = np.flatnonzero(raw == label)
        if members.size == 0:
            raise SystemExit(f"selected fit has an empty class {label}")
        center = values[members].mean(axis=0)
        raw_reps.append(int(_nearest(values, members, center)))
    order = sorted(range(k), key=lambda label: (raw_reps[label], label))
    remap = {old: new for new, old in enumerate(order)}
    labels = np.asarray([remap[int(label)] for label in raw], dtype=np.int64)
    representative_rows = [raw_reps[old] for old in order]
    centers = np.vstack([values[labels == label].mean(axis=0) for label in range(k)])
    return labels, representative_rows, centers


def _nearest(values: np.ndarray, members: np.ndarray, center: np.ndarray) -> int:
    distance = np.linalg.norm(values[members] - center, axis=1)
    best = float(distance.min())
    tied = members[np.flatnonzero(np.abs(distance - best) <= 1e-12)]
    return int(tied.min())


def _validate_delivery(table: np.ndarray, labels: np.ndarray, representative_rows: list[int]) -> None:
    if labels.shape != (table.shape[0],) or set(labels.tolist()) != set(range(len(representative_rows))):
        raise SystemExit("assignments do not cover every row exactly once across classes")
    representatives = table[np.asarray(representative_rows, dtype=np.int64)]
    for label, row in enumerate(representative_rows):
        if int(labels[row]) != label or not np.array_equal(representatives[label], table[row]):
            raise SystemExit(f"representative {label} is not its own class member")


def _semantics(run_dir, axis, table, labels, representative_rows, nodes, support) -> dict:
    geometry = {
        "trained": _geometry(table),
        "init": _geometry(np.load(run_dir / "monitoring/identity/tables/init.npy")),
        "adjacent_distance": _adjacent(table) if axis == "week" else None,
        "init_adjacent_distance": _adjacent(np.load(run_dir / "monitoring/identity/tables/init.npy")) if axis == "week" else None,
    }
    if axis == "week":
        classes = _week_classes(run_dir, labels, representative_rows, support)
    else:
        classes = _road_classes(run_dir, labels, representative_rows, nodes, support)
    return {"geometry": geometry, "classes": classes}


def _geometry(table: np.ndarray) -> dict:
    from MSTT.identity_runtime import centered_spectrum

    return centered_spectrum(table)


def _adjacent(table: np.ndarray) -> dict:
    values = np.asarray(table, dtype=np.float64)

    def mean_distance(matrix: np.ndarray) -> float:
        pieces = []
        for day in range(7):
            block = matrix[day * 288:(day + 1) * 288]
            pieces.append(np.linalg.norm(block[1:] - block[:-1], axis=1))
        return float(np.mean(np.concatenate(pieces)))

    generator = np.random.default_rng(0)
    shuffled = values[generator.permutation(values.shape[0])]
    real = mean_distance(values)
    baseline = mean_distance(shuffled)
    return {
        "real_mean": real,
        "shuffled_mean": baseline,
        "ratio_real_over_shuffled": None if baseline == 0 else float(real / baseline),
        "shuffle_seed": 0,
        "definition": "mean Euclidean distance between consecutive 5-minute slots inside each weekday",
    }


def _week_classes(run_dir, labels, representative_rows, support) -> list[dict]:
    dates = (run_dir / "monitoring/identity/train_dates.txt").read_text(encoding="utf-8").split()
    curve = np.load(run_dir / "monitoring/identity/train_network_inflow_by_date.npy").astype(np.float64)
    from datetime import datetime

    weekdays = [datetime.strptime(day, "%Y_%m_%d").weekday() for day in dates]
    slot_value = np.full(2016, np.nan, dtype=np.float64)
    for weekday in range(7):
        chosen = [index for index, value in enumerate(weekdays) if value == weekday]
        if not chosen:
            continue
        slot_value[weekday * 288:(weekday + 1) * 288] = np.nanmean(curve[chosen], axis=0)
    global_mean = float(np.nanmean(slot_value))
    rows = []
    for label, representative in enumerate(representative_rows):
        members = np.flatnonzero(labels == label)
        dow = members // 288
        tod = members % 288
        values = slot_value[members]
        inflow = float(np.nanmean(values)) if np.isfinite(values).any() else None
        rows.append({
            "class_id": int(label),
            "size": int(members.size),
            "representative_row": int(representative),
            "representative_week_slot": int(representative),
            "representative_weekday": int(representative // 288),
            "representative_tod": int(representative % 288),
            "weekend_fraction": float(np.mean(dow >= 5)),
            "morning_fraction": float(np.mean((tod >= 7 * 12) & (tod < 9 * 12))),
            "evening_fraction": float(np.mean((tod >= 17 * 12) & (tod < 19 * 12))),
            "night_fraction": float(np.mean(tod < 5 * 12)),
            "mean_network_inflow": inflow,
            "inflow_ratio_to_global": None if inflow is None or not global_mean else float(inflow / global_mean),
            "slots_without_target_truth": int(np.sum(~np.isfinite(values))),
            "mean_history_hits": float(np.mean(support["history_hits"][members])),
        })
    return rows


def _road_classes(run_dir, labels, representative_rows, nodes, support) -> list[dict]:
    resolved = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    from reimplementation.common.data.r_only_npz_dataset import expected_split_counts, load_json
    from reimplementation.common.data.state_windows import open_split_dataset

    data_root = Path(resolved["data_root"])
    manifest = load_json(data_root / "split_manifest.json")
    dataset = open_split_dataset(
        data_root, resolved["penetration"], "train",
        {"input_type": "all_sp_c", "target_type": "all", "num_nodes": int(resolved["num_nodes"])},
        n_his=12, num_nodes=int(resolved["num_nodes"]),
        expected_count=int(expected_split_counts(manifest)["train"]),
        expected_train_sampling_seed=42,
    )
    truth = np.asarray(dataset.y_raw[:, 0, :, 0], dtype=np.float64)
    target = np.asarray(dataset.target_slot, dtype=np.int64)
    sums = np.zeros((288, truth.shape[1]), dtype=np.float64)
    np.add.at(sums, target, truth)
    counts = np.bincount(target, minlength=288).astype(np.float64)
    diurnal = np.full_like(sums, np.nan)
    valid = counts > 0
    diurnal[valid] = sums[valid] / counts[valid, None]
    level = np.nanmean(diurnal, axis=0)
    level_std = np.nanstd(diurnal, axis=0)
    scale = np.where(np.isfinite(level) & (level > 0), level, np.nan)
    normalized = diurnal / scale[None, :]
    global_level = float(np.nanmean(level))
    rows = []
    for label, representative in enumerate(representative_rows):
        members = np.flatnonzero(labels == label)
        member_level = level[members]
        zero = ~np.isfinite(member_level) | (member_level <= 0)
        shape = np.nanmean(normalized[:, members], axis=1)
        morning = float(np.nanmean(shape[7 * 12:9 * 12]))
        midday = float(np.nanmean(shape[11 * 12:14 * 12]))
        evening = float(np.nanmean(shape[17 * 12:19 * 12]))
        mean_level = float(np.nanmean(member_level)) if np.isfinite(member_level).any() else None
        rows.append({
            "class_id": int(label),
            "size": int(members.size),
            "representative_row": int(representative),
            "representative_edge_id": nodes[int(representative)],
            "mean_inflow": mean_level,
            "std_inflow": None if not np.isfinite(member_level).any() else float(np.nanstd(member_level)),
            "within_road_temporal_std_mean": float(np.nanmean(level_std[members])),
            "inflow_ratio_to_global": None if mean_level is None or not global_level else float(mean_level / global_level),
            "zero_flow_fraction": float(np.mean(zero)),
            "zero_flow_denominator": "roads whose mean target inflow is 0 or undefined are excluded from the normalized shape",
            "morning_over_midday": None if not np.isfinite(midday) or midday == 0 else float(morning / midday),
            "evening_over_midday": None if not np.isfinite(midday) or midday == 0 else float(evening / midday),
            "mean_positive_speed_count_steps": float(np.mean(support["positive_speed_count_steps"][members])),
            "anomalous": bool(members.size <= max(2, int(0.01 * len(nodes))) or float(np.mean(zero)) >= 0.5),
        })
    _atomic_npy(run_dir / "monitoring/identity/road_diurnal_mean.npy", diurnal.astype(np.float32))
    return rows


def _write_outputs(output_dir, run_dir, axis, table, init, labels, representative_rows, centers, metrics, chosen, nodes, support, semantics, checkpoint) -> None:
    representatives = table[np.asarray(representative_rows, dtype=np.int64)].astype(np.float32, copy=True)
    _atomic_npy(output_dir / "embedding.npy", table)
    _atomic_npy(output_dir / "representatives.npy", representatives)
    _atomic_npy(output_dir / "assignments.npy", labels)
    with (output_dir / "assignments.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["row", "class_id", "distance_to_centroid", "is_representative"]
        fields.insert(1, "week_slot" if axis == "week" else "edge_id")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        distance = np.linalg.norm(table.astype(np.float64) - centers[labels], axis=1)
        rep_set = set(representative_rows)
        for row in range(int(table.shape[0])):
            payload = {
                "row": row,
                "class_id": int(labels[row]),
                "distance_to_centroid": float(distance[row]),
                "is_representative": int(row in rep_set and representative_rows[int(labels[row])] == row),
            }
            if axis == "week":
                payload["week_slot"] = row
            else:
                payload["edge_id"] = nodes[row]
            writer.writerow(payload)
    with (output_dir / "representatives.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["class_id", "row", "distance_to_centroid"]
        fields.insert(2, "week_slot" if axis == "week" else "edge_id")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label, row in enumerate(representative_rows):
            payload = {
                "class_id": label,
                "row": int(row),
                "distance_to_centroid": float(np.linalg.norm(table[row].astype(np.float64) - centers[label])),
            }
            if axis == "week":
                payload["week_slot"] = int(row)
            else:
                payload["edge_id"] = nodes[int(row)]
            writer.writerow(payload)
    with (output_dir / "cluster_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["k", "seed", "n_init", "inertia", "silhouette", "min_size", "max_size", "status", "selected_fit", "mean_silhouette", "mean_ari"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        summary_by_k = {int(row["k"]): row for row in chosen["summaries"]}
        for row in metrics:
            summary = summary_by_k[int(row["k"])]
            writer.writerow({
                **{key: row.get(key) for key in ("k", "seed", "n_init", "inertia", "silhouette", "min_size", "max_size", "status", "selected_fit")},
                "mean_silhouette": summary["mean_silhouette"],
                "mean_ari": summary["mean_ari"],
            })
    _figures(output_dir, axis, labels, semantics)
    manifest = {
        "frozen": True,
        "axis": axis,
        "frequency_run_dir": run_dir.as_posix(),
        "checkpoint": (run_dir / "best_checkpoint.pt").as_posix(),
        "checkpoint_sha256": _file_sha256(run_dir / "best_checkpoint.pt"),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "embedding_sha256": _array_sha256(table),
        "assignment_sha256": _array_sha256(labels),
        "representative_sha256": _array_sha256(representatives),
        "row_order_sha256": _array_sha256(np.asarray(nodes if axis == "road" else np.arange(2016))),
        "init_sha256": _array_sha256(init),
        "k": int(chosen["k"]),
        "fit_seed": int(chosen["seed"]),
        "inertia": chosen["inertia"],
        "mean_silhouette": chosen["mean_silhouette"],
        "mean_ari": chosen["mean_ari"],
        "min_size": chosen["min_size"],
        "max_size": chosen["max_size"],
        "selection_note": chosen["note"],
        "k_grid": list(K_VALUES),
        "cluster_seeds": list(CLUSTER_SEEDS),
        "n_init": N_INIT,
        "distance": "euclidean",
        "preprocessing": "raw float32 rows; no centering and no flow, coordinate, weekday, or road-type features",
        "k1_reference": "mean vector and its nearest real row; silhouette and ARI are null",
        "representative_rule": "nearest member to the class mean; smallest row index breaks ties",
        "class_id_order": "reindexed by increasing representative row",
        "sklearn": chosen["sklearn"],
        "numpy": np.__version__,
        "python": platform.python_version(),
        "semantics": semantics,
        "support_history_rows": int(support["history_hits"].shape[0]),
    }
    _atomic_json(output_dir / "manifest.json", manifest)


def _figures(output_dir: Path, axis: str, labels: np.ndarray, semantics: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        (output_dir / "figure_error.txt").write_text(repr(exc), encoding="utf-8")
        return
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    if axis == "week":
        grid = labels.reshape(7, 288)
        figure, axes = plt.subplots(2, 1, figsize=(12, 5), constrained_layout=True)
        image = axes[0].imshow(grid, aspect="auto", interpolation="nearest")
        axes[0].set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        axes[0].set_xlabel("5-minute slot")
        axes[0].set_title("Week-slot class id")
        figure.colorbar(image, ax=axes[0], fraction=0.02)
        for item in semantics["classes"]:
            axes[1].scatter(item["class_id"], item["mean_network_inflow"], s=40 + item["size"] / 20)
        axes[1].set_xlabel("class id")
        axes[1].set_ylabel("mean network inflow")
        axes[1].set_title("Class traffic level (target slots; early-morning slots have no target)")
        figure.savefig(figure_dir / "week_classes.png", dpi=120)
        plt.close(figure)
    else:
        figure, axis_handle = plt.subplots(figsize=(8, 4), constrained_layout=True)
        sizes = [item["size"] for item in semantics["classes"]]
        levels = [0.0 if item["mean_inflow"] is None else item["mean_inflow"] for item in semantics["classes"]]
        axis_handle.bar(range(len(sizes)), levels)
        axis_handle.set_xlabel("class id")
        axis_handle.set_ylabel("mean target inflow")
        axis_handle.set_title("Road-class flow level; bar height is scale, not shape")
        figure.savefig(figure_dir / "road_class_level.png", dpi=120)
        plt.close(figure)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(array) -> str:
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(values.shape).encode())
    digest.update(str(values.dtype).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp.npy"
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(array))
    os.replace(temporary, path)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


if __name__ == "__main__":
    main()
