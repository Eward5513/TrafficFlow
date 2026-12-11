"""Q8–Q10. Equal-weight co-association, then one K-way average-linkage cut.

Each frequency contributes one matrix, however many draws it has, and only
Adaptive0 inflow draws enter that matrix. Reference partitions are matched
afterwards and are not rows of the co-association. A missing draw is omitted,
never stored as a zero matrix, and a K with fewer draws than requested does
not publish labels.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.clustering import load_draws
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    N_NODES,
    CLUSTER_SEEDS,
    FOUR_FREQUENCY_SCOPE,
    array_sha256,
    assert_partition,
    atomic_json,
    atomic_npy,
    atomic_npz,
    file_sha256,
    renumber_by_min_index,
    write_csv,
)


def build_candidate(
    *,
    cache: Path,
    report_candidate: Path,
    frequencies: list[str],
    preprocess: str,
    k: int,
    road_ids: list[str],
    expected_draws: int,
    scope: str,
    sources: dict[str, Any],
    completed: set[tuple[str, str, int]],
) -> dict[str, Any]:
    if len(road_ids) != N_NODES or len(set(road_ids)) != N_NODES:
        raise RuntimeError("refusing to publish labels without a proven unique road order")
    per_frequency = []
    for frequency in frequencies:
        shard = cache / "cluster" / "adaptive0" / frequency / preprocess / f"k_{k}"
        if (frequency, preprocess, k) not in completed or not (shard / "done.json").is_file():
            return _withheld(preprocess, k, f"adaptive0 {frequency} cluster shard is incomplete")
        loaded = load_draws(shard)
        if int(loaded["summary"].get("usable_draws") or 0) != int(expected_draws) or not bool(np.all(loaded["ok"])):
            return _withheld(preprocess, k, f"adaptive0 {frequency} has {loaded['summary'].get('usable_draws')} usable draws, expected {expected_draws}")
        per_frequency.append((frequency, loaded))
    matrices = [_coassociation(item[1]["labels"]) for item in per_frequency]
    combined = np.mean(np.stack(matrices), axis=0).astype(np.float64)
    _validate_coassociation(combined)
    distance = np.clip(1.0 - combined, 0.0, None)
    np.fill_diagonal(distance, 0.0)
    distance = np.ascontiguousarray((distance + distance.T) * 0.5)
    raw_labels = _average_linkage(distance, k)
    consensus = renumber_by_min_index(raw_labels)
    assert_partition(consensus, k)
    heavy = cache / "consensus" / "-".join(frequencies) / preprocess / f"k_{k}"
    heavy.mkdir(parents=True, exist_ok=True)
    atomic_npz(heavy / "coassociation.npz", coassociation=combined.astype(np.float32), distance=distance.astype(np.float32))
    frequency_payload = {}
    hits = np.zeros(N_NODES, dtype=np.int64)
    for frequency, loaded in per_frequency:
        winner = int(loaded["summary"]["winner_seed"])
        winner_index = int(np.flatnonzero(loaded["seeds"] == winner)[0])
        representative = loaded["labels"][winner_index].astype(np.int64)
        representative = renumber_by_min_index(representative)
        aligned_representative, representative_match = _hungarian(representative, consensus)
        draw_hits = np.zeros(N_NODES, dtype=np.int64)
        draw_ari = []
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

        for row, usable in zip(loaded["labels"], loaded["ok"]):
            if not bool(usable):
                continue
            aligned, _match = _hungarian(row.astype(np.int64), consensus)
            draw_hits += aligned == consensus
            draw_ari.append(float(adjusted_rand_score(consensus, row)))
        rate = draw_hits / float(expected_draws)
        hits += draw_hits
        frequency_payload[frequency] = {
            "representative": representative,
            "aligned_representative": aligned_representative,
            "match": representative_match,
            "stability": rate,
            "mean_ari_to_consensus": float(np.mean(draw_ari)) if draw_ari else None,
            "nmi_representative": float(normalized_mutual_info_score(consensus, representative)),
            "winner_seed": winner,
            "draws": int(expected_draws),
            "checkpoint_sha256": sources[f"adaptive0:{frequency}"]["inflow"]["checkpoint_sha256"],
            "epoch": sources[f"adaptive0:{frequency}"]["inflow"]["epoch"],
            "nid_sha256": sources[f"adaptive0:{frequency}"]["inflow"]["nid_sha256"],
        }
    total_draws = expected_draws * len(per_frequency)
    stability = hits / total_draws
    own, outside, margin, singleton = _margins(combined, consensus)
    aligned_rows = [payload["aligned_representative"] for payload in frequency_payload.values()]
    representatives_agree = np.ones(N_NODES, dtype=bool)
    if aligned_rows:
        for aligned in aligned_rows[1:]:
            representatives_agree &= aligned == aligned_rows[0]
    match_consensus = np.ones(N_NODES, dtype=bool)
    for aligned in aligned_rows:
        match_consensus &= aligned == consensus
    report_candidate.mkdir(parents=True, exist_ok=True)
    mapping_rows = []
    frequency_rows = []
    for index, road_id in enumerate(road_ids):
        mapping = {
            "node_index": index,
            "road_id": road_id,
            "class_id": int(consensus[index]),
            "stability": float(stability[index]),
            "margin": None if singleton[index] else float(margin[index]),
            "own_coassociation": None if singleton[index] else float(own[index]),
            "other_coassociation": None if not np.isfinite(outside[index]) else float(outside[index]),
            "singleton": int(singleton[index]),
            "representative_frequencies_agree": int(bool(representatives_agree[index])),
            "representatives_match_consensus": int(bool(match_consensus[index])),
        }
        frequency_row = {
            "node_index": index,
            "road_id": road_id,
            "consensus_class_id": int(consensus[index]),
        }
        for frequency, payload in frequency_payload.items():
            mapping[f"stability_{frequency}"] = float(payload["stability"][index])
            mapping[f"representative_{frequency}"] = int(payload["representative"][index])
            mapping[f"aligned_{frequency}"] = int(payload["aligned_representative"][index])
            frequency_row[f"{frequency}_representative_class_id"] = int(payload["representative"][index])
            frequency_row[f"{frequency}_aligned_class_id"] = int(payload["aligned_representative"][index])
        mapping_rows.append(mapping)
        frequency_rows.append(frequency_row)
    write_csv(report_candidate / "road_class_mapping.csv", mapping_rows)
    write_csv(report_candidate / "road_class_stability.csv", mapping_rows)
    write_csv(report_candidate / "frequency_labels.csv", frequency_rows)
    atomic_npy(report_candidate / "road_class_ids.npy", consensus.astype(np.int64))
    _verify_published(report_candidate, consensus, road_ids)
    unstable = [
        row for row in mapping_rows
        if row["singleton"] or row["stability"] < 0.5 or (row["margin"] is not None and row["margin"] < 0.05)
    ]
    write_csv(report_candidate / "unstable_roads.csv", unstable, list(mapping_rows[0]))
    manifest = {
        "status": "published",
        "scope": scope,
        "not_a_scope": "final_four_frequency",
        "preprocess": preprocess,
        "k": k,
        "n_nodes": N_NODES,
        "class_ids": list(range(k)),
        "class_sizes": [int(np.count_nonzero(consensus == label)) for label in range(k)],
        "empty_classes": 0,
        "frequencies": list(frequencies),
        "frequency_weight": "equal",
        "frequency_weights": dict.fromkeys(frequencies, 1 / len(frequencies)),
        "draw_weight_within_frequency": "equal",
        "expected_draws": expected_draws,
        "actual_draws": {frequency: int(expected_draws) for frequency in frequencies},
        "algorithm": "average-linkage agglomerative clustering on distance 1-S",
        "sklearn": _sklearn_version(),
        "label_order": "class 0 contains the smallest node_index among its members; remaining classes follow first occurrence",
        "node_order_sha256": sources["node_order_sha256"],
        "road_ids_sha256": sources["node_order_sha256"],
        "mapping_sha256": file_sha256(report_candidate / "road_class_mapping.csv"),
        "ids_sha256": file_sha256(report_candidate / "road_class_ids.npy"),
        "ids_array_sha256": array_sha256(consensus.astype(np.int64)),
        "coassociation_path": (heavy / "coassociation.npz").as_posix(),
        "coassociation_sha256": file_sha256(heavy / "coassociation.npz"),
        "stability_definition": "mean over frequencies of the fraction of draws whose Hungarian-aligned label equals the consensus class; not a calibrated probability",
        "representative_frequencies_agree_definition": "1 when every frequency's Hungarian-aligned representative label is the same, even if that shared label is not the consensus class",
        "representatives_match_consensus_definition": "1 when every frequency's Hungarian-aligned representative label equals the consensus class",
        "verified_identity": {
            frequency: {
                "graph_sha256": (sources[f"adaptive0:{frequency}"].get("verified_identity") or {}).get("graph_sha256"),
                "split_manifest_sha256": (sources[f"adaptive0:{frequency}"].get("verified_identity") or {}).get("split_manifest_sha256"),
                "evaluation_sampling_seeds": (sources[f"adaptive0:{frequency}"].get("verified_identity") or {}).get("evaluation_sampling_seeds"),
                "validation_dates": ((sources[f"adaptive0:{frequency}"].get("verified_identity") or {}).get("splits") or {}).get("validation"),
            }
            for frequency in frequencies
        },
        "margin_definition": "mean co-association to other members of the assigned class, excluding self, minus mean co-association to roads outside the class; NA for a singleton",
        "unstable_rule": "singleton or stability < 0.5 or margin < 0.05; the road still keeps its hard class_id",
        "unstable_count": len(unstable),
        "singleton_count": int(singleton.sum()),
        "mean_stability": float(stability.mean()),
        "frequencies_detail": {
            frequency: {
                "winner_seed": payload["winner_seed"],
                "draws": payload["draws"],
                "mean_ari_to_consensus": payload["mean_ari_to_consensus"],
                "nmi_representative": payload["nmi_representative"],
                "hungarian_match_representative_to_consensus": payload["match"],
                "checkpoint_sha256": payload["checkpoint_sha256"],
                "epoch": payload["epoch"],
                "nid_sha256": payload["nid_sha256"],
                "selection_rule": "best_by_inflow",
            }
            for frequency, payload in frequency_payload.items()
        },
        "hard_class": True,
        "static_road_attribute": True,
        "time_varying": False,
    }
    if scope == FOUR_FREQUENCY_SCOPE:
        from .delivery import CANDIDATE_FILES, validate_labels

        manifest.update({
            "graph_sha256": sources["graph_sha256"],
            "node_mapping_sha256": sources["node_mapping_sha256"],
            "cluster_seeds": list(CLUSTER_SEEDS),
            "files_sha256": {name: file_sha256(report_candidate / name) for name in CANDIDATE_FILES},
            "stability_lt_half_count": int(np.count_nonzero(2 * hits < total_draws)),
            "stability_eq_half_count": int(np.count_nonzero(2 * hits == total_draws)),
            "stability_le_half_count": int(np.count_nonzero(2 * hits <= total_draws)),
            "stability_all_draws_count": int(np.count_nonzero(hits == total_draws)),
            "representatives_match_consensus_count": int(match_consensus.sum()),
            "class_stability": [
                {"class_id": label, "stability_p10_p50_p90": np.quantile(
                    stability[consensus == label], [0.1, 0.5, 0.9],
                ).tolist()}
                for label in range(k)
            ],
        })
        for frequency in frequencies:
            manifest["frequencies_detail"][frequency]["run_id"] = sources[f"adaptive0:{frequency}"]["run_id"]
        validate_labels(report_candidate, manifest, road_ids)
    atomic_json(report_candidate / "manifest.json", manifest)
    atomic_json(heavy / "manifest.json", manifest)
    return manifest


def _withheld(preprocess: str, k: int, reason: str) -> dict[str, Any]:
    return {"status": "withheld", "preprocess": preprocess, "k": k, "reason": reason}


def _coassociation(labels: np.ndarray) -> np.ndarray:
    draws, nodes = labels.shape
    if nodes != N_NODES or draws < 1:
        raise RuntimeError(f"draw matrix shape {labels.shape} is not usable")
    matrix = np.zeros((nodes, nodes), dtype=np.float64)
    for draw in labels:
        for label in np.unique(draw):
            members = np.flatnonzero(draw == label)
            matrix[np.ix_(members, members)] += 1.0
    return matrix / float(draws)


def _validate_coassociation(matrix: np.ndarray) -> None:
    if matrix.shape != (N_NODES, N_NODES):
        raise RuntimeError(f"co-association shape {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise RuntimeError("co-association has a non-finite value")
    if not np.allclose(matrix, matrix.T, atol=1e-6):
        raise RuntimeError("co-association is not symmetric")
    if not np.allclose(np.diag(matrix), 1.0, atol=1e-6):
        raise RuntimeError("co-association diagonal is not 1")
    if float(matrix.min()) < -1e-6 or float(matrix.max()) > 1.0 + 1e-6:
        raise RuntimeError("co-association left [0, 1]")


def _average_linkage(distance: np.ndarray, k: int) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    kwargs: dict[str, Any] = {"n_clusters": int(k), "linkage": "average"}
    parameters = inspect.signature(AgglomerativeClustering).parameters
    if "metric" in parameters:
        kwargs["metric"] = "precomputed"
    elif "affinity" in parameters:
        kwargs["affinity"] = "precomputed"
    else:
        raise RuntimeError("sklearn AgglomerativeClustering has neither metric nor affinity")
    labels = AgglomerativeClustering(**kwargs).fit_predict(distance)
    return np.asarray(labels, dtype=np.int64)


def _hungarian(labels: np.ndarray, consensus: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    from scipy.optimize import linear_sum_assignment

    labels = np.asarray(labels, dtype=np.int64)
    k = int(consensus.max()) + 1
    present = sorted(set(int(item) for item in labels.tolist()))
    if present != list(range(k)):
        renumbered = renumber_by_min_index(labels)
    else:
        renumbered = labels
    contingency = np.zeros((k, k), dtype=np.int64)
    for source, target in zip(renumbered.tolist(), consensus.tolist()):
        contingency[int(source), int(target)] += 1
    source_index, target_index = linear_sum_assignment(-contingency)
    mapping = {int(source): int(target) for source, target in zip(source_index, target_index)}
    aligned = np.asarray([mapping[int(label)] for label in renumbered.tolist()], dtype=np.int64)
    return aligned, {str(key): value for key, value in mapping.items()}


def _margins(matrix: np.ndarray, consensus: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    own = np.full(N_NODES, np.nan)
    other = np.full(N_NODES, np.nan)
    margin = np.full(N_NODES, np.nan)
    singleton = np.zeros(N_NODES, dtype=bool)
    for label in range(int(consensus.max()) + 1):
        members = np.flatnonzero(consensus == label)
        outsiders = np.flatnonzero(consensus != label)
        if members.size == 1:
            singleton[members] = True
            if outsiders.size:
                other[members] = matrix[np.ix_(members, outsiders)].mean(axis=1)
            continue
        block = matrix[np.ix_(members, members)].copy()
        np.fill_diagonal(block, np.nan)
        own[members] = np.nanmean(block, axis=1)
        if outsiders.size:
            other[members] = matrix[np.ix_(members, outsiders)].mean(axis=1)
            margin[members] = own[members] - other[members]
    return own, other, margin, singleton


def _verify_published(directory: Path, consensus: np.ndarray, road_ids: list[str]) -> None:
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import read_csv

    stored = np.load(directory / "road_class_ids.npy", allow_pickle=False)
    if stored.dtype != np.dtype("int64") or not np.array_equal(stored, consensus.astype(np.int64)):
        raise RuntimeError("published npy does not match the consensus labels")
    rows = read_csv(directory / "road_class_mapping.csv")
    if [int(row["node_index"]) for row in rows] != list(range(N_NODES)):
        raise RuntimeError("mapping csv does not cover node_index 0..1405 in order")
    if [row["road_id"] for row in rows] != [str(item) for item in road_ids]:
        raise RuntimeError("mapping csv road ids do not match the proven node order")
    if [int(row["class_id"]) for row in rows] != consensus.astype(int).tolist():
        raise RuntimeError("mapping csv class_id does not match the npy")
    found = set(int(row["class_id"]) for row in rows)
    if found != set(range(int(consensus.max()) + 1)):
        raise RuntimeError("published classes are not a contiguous 0..K-1 cover")


def _sklearn_version() -> str:
    import sklearn

    return sklearn.__version__


def agreement_rows(cache: Path, summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """ARI/NMI need no label alignment. Reference rows stay out of the consensus matrix."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    winners = {}
    for summary in summaries:
        if summary.get("status") != "complete":
            continue
        source, frequency, preprocess, k = (summary[key] for key in ("source", "frequency", "preprocess", "k"))
        shard = cache / "cluster" / source / frequency / preprocess / f"k_{k}"
        loaded = load_draws(shard)
        winner = int(summary["winner_seed"])
        index = int(np.flatnonzero(loaded["seeds"] == winner)[0])
        winners[(source, frequency, preprocess, k)] = loaded["labels"][index].astype(np.int64)
    rows = []
    keys = list(winners)
    for index, left in enumerate(keys):
        for right in keys[index + 1:]:
            if left[2] != right[2] or left[3] != right[3]:
                continue
            same_frequency = left[1] == right[1]
            same_source = left[0] == right[0]
            if not same_frequency and not same_source:
                continue
            family = "cross_frequency" if same_source else "cross_source"
            if family == "cross_source" and "adaptive0" not in {left[0], right[0]}:
                continue
            rows.append({
                "family": family,
                "preprocess": left[2],
                "k": left[3],
                "left_source": left[0],
                "left_frequency": left[1],
                "right_source": right[0],
                "right_frequency": right[1],
                "ari": float(adjusted_rand_score(winners[left], winners[right])),
                "nmi": float(normalized_mutual_info_score(winners[left], winners[right])),
                "enters_consensus": False,
            })
    return rows
