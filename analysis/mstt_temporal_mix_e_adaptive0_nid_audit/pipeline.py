"""CPU stages. GPU replay is a separate process and is not started here."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.clustering import cluster_shard, default_seeds
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    K_GRID,
    PREPROCESSES,
    atomic_json,
    file_sha256,
    read_json,
    scope_name,
    write_csv,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.consensus import agreement_rows, build_candidate
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.identity import extract_source, performance_table
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.locate import locate_sources
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.recommend import build_recommendation, candidate_table
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.report import write_report
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.representation import similarity_row, snapshot_rows, spectrum_row, write_representation
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.semantics import (
    class_profiles,
    flow_quantile_labels,
    pooled_validation,
    train_cache,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.semantics import _error_rows


CODE_VERSION = "adaptive0-nid-audit-1"


def run_cpu(namespace: Any) -> int:
    cache = Path(namespace.cache)
    report = Path(namespace.report)
    frequencies = list(namespace.frequencies)
    scope = scope_name(frequencies)
    located = locate_sources(
        frequencies,
        primary_overrides=namespace.primary_overrides,
        reference_overrides=namespace.reference_overrides,
    )
    atomic_json(cache / "locate.json", located)
    identities = []
    for key, record in located["sources"].items():
        source, frequency = key.split(":", 1)
        identities.append(_identity(cache, source, frequency, record, primary=source == "adaptive0", rerun=namespace.rerun))
    roads, road_blocker = _shared_roads(identities)
    blockers = list(located["blockers"])
    if road_blocker:
        blockers.append(road_blocker)
    notes = list(located["notes"])
    if blockers:
        _finish_blocked(cache, report, frequencies, scope, identities, blockers, notes)
        return 1
    assert roads is not None
    spectrum, similarity, tables = _representation(cache, identities, roads)
    summaries = _cluster(cache, identities, roads, namespace)
    clustered_sources = sorted({item["source"] for item in summaries if item.get("status") == "complete"})
    agreement = agreement_rows(cache, frequencies, clustered_sources)
    try:
        train = train_cache(cache / "semantics" / "train", roads, rerun=namespace.rerun)
    except Exception as exc:
        train = {"status": "missing", "reason": str(exc)}
    if train.get("status") != "complete":
        notes.append(f"train profiles: {train.get('reason')}")
    consensus_manifests = []
    profile_rows = []
    quantile_ari: dict[tuple[str, int], float | None] = {}
    consensus_sources = {"node_order_sha256": roads["road_ids_sha256"], **{
        f"adaptive0:{item['frequency']}": item for item in identities if item.get("source") == "adaptive0"
    }}
    for preprocess in PREPROCESSES:
        for k in K_GRID:
            candidate_dir = report / "candidates" / preprocess / f"k_{k}"
            try:
                manifest = build_candidate(
                    cache=cache,
                    report_candidate=candidate_dir,
                    frequencies=frequencies,
                    preprocess=preprocess,
                    k=int(k),
                    road_ids=roads["road_ids"],
                    expected_draws=len(default_seeds()),
                    scope=scope,
                    sources=consensus_sources,
                )
            except Exception as exc:
                manifest = {"status": "withheld", "preprocess": preprocess, "k": int(k), "reason": str(exc)}
            if manifest.get("status") != "published" and candidate_dir.exists():
                shutil.rmtree(candidate_dir)
            consensus_manifests.append(manifest)
            if manifest.get("status") != "published" or train.get("status") != "complete":
                continue
            labels = np.load(candidate_dir / "road_class_ids.npy")
            try:
                from sklearn.metrics import adjusted_rand_score

                profile_rows.extend(class_profiles(cache / "semantics" / "train", labels, preprocess=preprocess, k=int(k), frequency_scope="consensus"))
                quantile = flow_quantile_labels(cache / "semantics" / "train", int(k))
                quantile_ari[(preprocess, int(k))] = float(adjusted_rand_score(labels, quantile))
                if preprocess == "raw":
                    profile_rows.extend(class_profiles(
                        cache / "semantics" / "train", quantile, preprocess="flow_quantile", k=int(k), frequency_scope="train_inflow_equal_count",
                    ))
            except Exception as exc:
                notes.append(f"profiles {preprocess} K={k}: {exc}")
    error_rows, error_coverage = _errors(identities, consensus_manifests, report)
    recommendation = build_recommendation(
        summaries=[item for item in summaries if item.get("source") == "adaptive0"],
        agreement=agreement,
        consensus=consensus_manifests,
        quantile_ari=quantile_ari,
        frequencies=frequencies,
        scope=scope,
        min_class_fraction=float(namespace.min_class_fraction),
        missing_sources=notes,
    )
    _write_tables(report, identities, spectrum, similarity, summaries, agreement, profile_rows, quantile_ari, recommendation, error_rows)
    snapshots = _snapshots(cache, identities, tables)
    write_representation(cache / "representation", spectrum, similarity, snapshots)
    if snapshots:
        write_csv(report / "tables" / "snapshot_trajectory.csv", snapshots)
    coverage = _coverage(frequencies, identities, train, error_coverage, snapshots, notes)
    atomic_json(report / "coverage.json", coverage)
    atomic_json(cache / "coverage.json", coverage)
    qc = _qc(identities, roads, consensus_manifests, summaries, frequencies)
    atomic_json(report / "QC.json", qc)
    failed = [item for item in summaries if item.get("source") == "adaptive0" and item.get("status") != "complete"]
    withheld = [item for item in consensus_manifests if item.get("status") != "published"]
    blocker_lines = ["# 阻塞", ""]
    if failed or withheld:
        blocker_lines.append("主实验身份核对通过。下面的候选没有发布标签，缺失没有当成 0。")
        for item in failed:
            blocker_lines.append(f"- cluster {item.get('source')} {item.get('frequency')} {item.get('preprocess')} K={item.get('k')}: {item.get('reason') or item.get('status')}")
        for item in withheld:
            blocker_lines.append(f"- consensus {item.get('preprocess')} K={item.get('k')}: {item.get('reason') or item.get('status')}")
    else:
        blocker_lines.append("没有阻塞项。")
    if notes:
        blocker_lines.extend(["", "## 不可判定的参照", ""])
        blocker_lines.extend(f"- {note}" for note in notes)
    (report / "BLOCKERS.md").write_text("\n".join(blocker_lines) + "\n", encoding="utf-8")
    published = [item for item in consensus_manifests if item.get("status") == "published"]
    unstable_counts = [int(item.get("unstable_count") or 0) for item in published]
    atomic_json(report / "manifest.json", {
        "code_version": CODE_VERSION,
        "scope": scope,
        "frequencies": frequencies,
        "seeds": {"cluster": list(default_seeds()), "evaluation": [42, 43, 44, 45, 46], "model": 42, "train_sampling": 42},
        "k": list(K_GRID),
        "preprocess": list(PREPROCESSES),
        "algorithm": "sklearn KMeans n_init=1 k-means++ euclidean; consensus average linkage on 1-S",
        "node_order_sha256": roads["road_ids_sha256"],
        "node_mapping_sha256": roads.get("node_mapping_sha256"),
        "graph_sha256": roads.get("graph_sha256"),
        "published_candidates": len(published),
        "unstable_note": None if not published else f"已发布地图的不稳定或边界道路数（按各自清单）最小 {min(unstable_counts)}，最大 {max(unstable_counts)}。",
        "test_used_for_selection": False,
    })
    atomic_json(report / "provisional_recommendation.json", recommendation)
    atomic_json(cache / "provisional_recommendation.json", recommendation)
    write_report(report)
    return 1 if failed or not published else 0


def _identity(cache: Path, source: str, frequency: str, record: dict[str, Any], *, primary: bool, rerun: bool) -> dict[str, Any]:
    destination = cache / "identity" / source / frequency
    manifest = read_json(destination / "manifest.json", {})
    checkpoint = Path(record["run_dir"]) / "best_checkpoint.pt" if record.get("status") == "ready" and record.get("run_dir") else None
    reusable = (
        not rerun
        and manifest.get("status") == record.get("status")
        and manifest.get("status") in {"ready", "unavailable", "blocked"}
        and (checkpoint is None or (manifest.get("inflow") or {}).get("checkpoint_sha256") == file_sha256(checkpoint))
    )
    if not reusable:
        manifest = extract_source(record, destination, primary=primary)
    manifest["source"] = source
    manifest["frequency"] = frequency
    manifest["metrics_dir"] = destination.as_posix()
    return manifest


def _shared_roads(identities: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
    primary = [item for item in identities if item.get("source") == "adaptive0" and item.get("status") == "ready"]
    if len(primary) != len({item["frequency"] for item in identities if item.get("source") == "adaptive0"}):
        return None, "one or more Adaptive0 frequencies failed the identity check"
    hashes = {item["road_ids_sha256"] for item in primary}
    if len(hashes) != 1:
        return None, "Adaptive0 frequencies do not share a road order; labels were not published"
    roads = read_json(Path(primary[0]["metrics_dir"]) / "roads.json", {})
    if not roads.get("road_ids") or roads.get("road_ids_sha256") != primary[0]["road_ids_sha256"]:
        return None, "roads.json does not match the identity manifest"
    for item in identities:
        if item.get("source") == "adaptive0" or item.get("status") != "ready":
            continue
        if item.get("road_ids_sha256") != primary[0]["road_ids_sha256"]:
            item["status"] = "blocked"
            item["reason"] = "road order differs from Adaptive0; this reference was not compared"
    return roads, None


def _representation(cache: Path, identities: list[dict[str, Any]], roads: dict[str, Any]) -> tuple[list, list, dict]:
    tables = {}
    spectrum = []
    for item in identities:
        if item.get("status") != "ready":
            continue
        table = np.load(Path(item["metrics_dir"]) / "nid.npy")
        name = f"{item['source']}:{item['frequency']}"
        tables[name] = {
            "name": name, "source": item["source"], "frequency": item["frequency"],
            "table": table, "road_ids_sha256": item["road_ids_sha256"], "role": "inflow",
        }
        spectrum.append(spectrum_row(item["source"], item["frequency"], "inflow", table))
        loss_path = Path(item["metrics_dir"]) / "nid_by_loss.npy"
        if item["source"] == "adaptive0" and loss_path.is_file():
            loss = np.load(loss_path)
            loss_name = f"adaptive0_by_loss:{item['frequency']}"
            tables[loss_name] = {
                "name": loss_name, "source": "adaptive0_by_loss", "frequency": item["frequency"],
                "table": loss, "road_ids_sha256": item["road_ids_sha256"], "role": "by_loss",
            }
            spectrum.append(spectrum_row("adaptive0_by_loss", item["frequency"], "by_loss", loss))
    similarity = []
    names = list(tables)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1:]:
            left, right = tables[left_name], tables[right_name]
            same_source = left["source"] == right["source"]
            same_frequency = left["frequency"] == right["frequency"]
            if not same_source and not same_frequency:
                continue
            similarity.append(similarity_row(left, right))
    write_representation(cache / "representation", spectrum, similarity, [])
    return spectrum, similarity, tables


def _cluster(cache: Path, identities: list[dict[str, Any]], roads: dict[str, Any], namespace: Any) -> list[dict[str, Any]]:
    specs = []
    for item in identities:
        if item.get("status") != "ready" or item.get("road_ids_sha256") != roads["road_ids_sha256"]:
            continue
        specs.extend(_specs_for(cache, item, Path(item["metrics_dir"]) / "nid.npy", item["inflow"]["nid_sha256"], item["source"], "inflow", namespace.rerun))
        loss_path = Path(item["metrics_dir"]) / "nid_by_loss.npy"
        if item["source"] == "adaptive0" and loss_path.is_file() and (item.get("loss") or {}).get("nid_sha256"):
            specs.extend(_specs_for(
                cache, item, loss_path, item["loss"]["nid_sha256"], "adaptive0_by_loss", "by_loss", namespace.rerun,
            ))
    atomic_json(cache / "expected_tasks.json", {"cluster": len(specs), "frequencies": list(namespace.frequencies)})
    if int(namespace.workers) <= 1:
        results = [cluster_shard(spec) for spec in specs]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=int(namespace.workers), mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(cluster_shard, specs))
    summaries = []
    for spec, result in zip(specs, results):
        if result.get("status") in {"complete", "partial"} and "draws" in result:
            summaries.append(result)
            continue
        loaded = read_json(Path(spec["destination"]) / "summary.json", {})
        if loaded:
            summaries.append(loaded)
        else:
            summaries.append({
                "status": result.get("status") or "failed",
                "reason": result.get("reason"),
                "source": spec["source"],
                "frequency": spec["frequency"],
                "preprocess": spec["preprocess"],
                "k": spec["k"],
            })
    return summaries


def _specs_for(cache, item, table_path: Path, nid_sha: str, source: str, role: str, rerun: bool) -> list[dict[str, Any]]:
    specs = []
    for preprocess in PREPROCESSES:
        for k in K_GRID:
            specs.append({
                "source": source,
                "frequency": item["frequency"],
                "role": role,
                "preprocess": preprocess,
                "k": int(k),
                "table_path": table_path.as_posix(),
                "nid_sha256": nid_sha,
                "seeds": list(default_seeds()),
                "destination": (cache / "cluster" / source / item["frequency"] / preprocess / f"k_{k}").as_posix(),
                "rerun": bool(rerun),
            })
    return specs


def _errors(identities, consensus_manifests, report: Path):
    rows = []
    coverage = {"status": "missing", "reason": "no published consensus map"}
    published = [item for item in consensus_manifests if item.get("status") == "published"]
    if not published:
        return rows, coverage
    any_ready = False
    reasons = []
    for item in identities:
        if item.get("status") != "ready" or item.get("source") not in {"adaptive0", "e"}:
            continue
        pooled = pooled_validation(Path(item["run_dir"]), item["inflow"]["checkpoint_sha256"], item["frequency"])
        if pooled["status"] != "ready":
            reasons.append(f"{item['source']} {item['frequency']}: {pooled['reason']}")
            continue
        any_ready = True
        for manifest in published:
            labels = np.load(report / "candidates" / manifest["preprocess"] / f"k_{manifest['k']}" / "road_class_ids.npy")
            for row in _error_rows(
                labels, pooled["absolute"], pooled["signed"], pooled["under"], pooled["over"], pooled["count"],
                manifest["preprocess"], manifest["k"], item["frequency"],
            ):
                row["model"] = item["source"]
                row["per_seed_mae"] = ";".join(f"{entry['seed']}={entry['mae']:.6f}" for entry in pooled["per_seed"])
                rows.append(row)
    if rows:
        coverage = {"status": "ready", "reason": None, "notes": reasons}
    elif reasons:
        coverage = {"status": "missing", "reason": "; ".join(reasons)}
    elif not any_ready:
        coverage = {"status": "missing", "reason": "validation archives for the inflow checkpoint were not found"}
    return rows, coverage


def _snapshots(cache: Path, identities, tables) -> list[dict[str, Any]]:
    rows = []
    for item in identities:
        if item.get("source") != "adaptive0" or item.get("status") != "ready":
            continue
        snapshots = item.get("epoch_snapshots") or []
        if not snapshots:
            continue
        final_labels = {}
        for k in K_GRID:
            shard = cache / "cluster" / "adaptive0" / item["frequency"] / "raw" / f"k_{k}" / "draws.npz"
            summary = read_json(cache / "cluster" / "adaptive0" / item["frequency"] / "raw" / f"k_{k}" / "summary.json", {})
            if not shard.is_file() or not summary:
                continue
            with np.load(shard) as payload:
                seeds = np.asarray(payload["seeds"])
                labels = np.asarray(payload["labels"])
            match = np.flatnonzero(seeds == int(summary["winner_seed"]))
            if match.size:
                final_labels[int(k)] = labels[int(match[0])].astype(np.int64)
        table = tables[f"adaptive0:{item['frequency']}"]["table"]
        for row in snapshot_rows(table, final_labels, snapshots):
            row["frequency"] = item["frequency"]
            rows.append(row)
    return rows


def _write_tables(report, identities, spectrum, similarity, summaries, agreement, profiles, quantile_ari, recommendation, error_rows) -> None:
    table_dir = report / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    write_csv(table_dir / "performance.csv", performance_table(identities))
    write_csv(table_dir / "representation_spectrum.csv", spectrum)
    write_csv(table_dir / "representation_similarity.csv", similarity)
    metric_rows = []
    for summary in summaries:
        for draw in summary.get("draws") or []:
            metric_rows.append({
                "source": summary.get("source"),
                "frequency": summary.get("frequency"),
                "role": summary.get("role"),
                "preprocess": summary.get("preprocess"),
                "k": summary.get("k"),
                "seed": draw.get("seed"),
                "status": draw.get("status"),
                "inertia": draw.get("inertia"),
                "silhouette": draw.get("silhouette"),
                "davies_bouldin": draw.get("davies_bouldin"),
                "calinski_harabasz": draw.get("calinski_harabasz"),
                "min_size": draw.get("min_size"),
                "max_size": draw.get("max_size"),
                "min_fraction": draw.get("min_fraction"),
                "mean_within_pairwise_distance": draw.get("mean_within_pairwise_distance"),
                "mean_between_centroid_distance": draw.get("mean_between_centroid_distance"),
                "selected_draw": int(draw.get("seed") == summary.get("winner_seed") and draw.get("status") == "ok"),
                "mean_pairwise_ari": summary.get("mean_pairwise_ari"),
                "zero_norm_rows": (summary.get("preprocess_detail") or {}).get("zero_norm_rows"),
            })
    write_csv(table_dir / "clustering_metrics.csv", metric_rows)
    write_csv(table_dir / "partition_agreement.csv", agreement)
    write_csv(table_dir / "candidate_summary.csv", candidate_table(recommendation))
    write_csv(table_dir / "class_traffic_profiles.csv", profiles)
    write_csv(table_dir / "class_error_profiles.csv", error_rows)
    write_csv(table_dir / "flow_quantile_reference.csv", [
        {"preprocess": key[0], "k": key[1], "ari_vs_train_inflow_quantile": value}
        for key, value in sorted(quantile_ari.items())
    ])


def _coverage(frequencies, identities, train, error_coverage, snapshots, notes) -> dict[str, Any]:
    return {
        "frequencies": list(frequencies),
        "sources": [
            {
                "source": item.get("source"),
                "frequency": item.get("frequency"),
                "status": item.get("status"),
                "reason": item.get("reason"),
                "run_id": item.get("run_id"),
                "epoch": (item.get("inflow") or {}).get("epoch"),
                "checkpoint_sha256": (item.get("inflow") or {}).get("checkpoint_sha256"),
                "nid_sha256": (item.get("inflow") or {}).get("nid_sha256"),
                "selection_rule": (item.get("inflow") or {}).get("selection_rule"),
            }
            for item in identities
        ],
        "train": {key: value for key, value in train.items() if key != "fingerprint"},
        "validation_errors": error_coverage,
        "epoch_snapshots": {
            f"{item.get('source')}:{item.get('frequency')}": len(item.get("epoch_snapshots") or [])
            for item in identities if item.get("source") == "adaptive0"
        },
        "snapshot_rows": len(snapshots),
        "reference_notes": notes,
        "gpu": {},
    }


def _qc(identities, roads, consensus_manifests, summaries, frequencies) -> dict[str, Any]:
    primary = [item for item in identities if item.get("source") == "adaptive0"]
    checks = [
        {
            "name": "adaptive0_runs",
            "status": "pass" if all(item.get("status") == "ready" for item in primary) and len(primary) == len(frequencies) else "fail",
            "detail": ", ".join(f"{item.get('frequency')}={item.get('status')}" for item in primary),
        },
        {
            "name": "node_order",
            "status": "pass" if roads and roads.get("road_ids_sha256") else "fail",
            "detail": None if not roads else roads.get("road_ids_sha256"),
        },
        {
            "name": "adaptive0_width",
            "status": "pass" if all((item.get("inflow") or {}).get("nid_sha256") for item in primary) else "fail",
            "detail": "NID key embedding.node_embedding.weight (1406, 16); adaptive table absent",
        },
        {
            "name": "consensus_maps",
            "status": "pass" if any(item.get("status") == "published" for item in consensus_manifests) else "fail",
            "detail": f"{sum(item.get('status') == 'published' for item in consensus_manifests)} published",
        },
        {
            "name": "adaptive0_cluster_shards",
            "status": "pass" if all(item.get("status") == "complete" for item in summaries if item.get("source") == "adaptive0") else "fail",
            "detail": f"{sum(item.get('source') == 'adaptive0' and item.get('status') != 'complete' for item in summaries)} incomplete",
        },
    ]
    return {"status": "pass" if all(item["status"] == "pass" for item in checks) else "fail", "checks": checks}


def _finish_blocked(cache, report, frequencies, scope, identities, blockers, notes) -> None:
    report.mkdir(parents=True, exist_ok=True)
    (report / "BLOCKERS.md").write_text("# 阻塞\n\n" + "\n".join(f"- {item}" for item in blockers + notes) + "\n", encoding="utf-8")
    atomic_json(report / "QC.json", {"status": "fail", "checks": [{"name": "identity", "status": "fail", "detail": "; ".join(blockers)}]})
    atomic_json(report / "coverage.json", {"frequencies": list(frequencies), "sources": [
        {"source": item.get("source"), "frequency": item.get("frequency"), "status": item.get("status"), "reason": item.get("reason")}
        for item in identities
    ]})
    atomic_json(report / "manifest.json", {"code_version": CODE_VERSION, "scope": scope, "frequencies": list(frequencies), "published_candidates": 0})
    atomic_json(report / "provisional_recommendation.json", {
        "scope": scope, "selected": None, "alternatives": [], "rule": "labels were withheld because the identity check failed",
        "missing_sources": notes, "frequencies": list(frequencies), "candidates": [], "gpu_candidates": [],
        "test_used_for_selection": False,
    })
    write_report(report)
