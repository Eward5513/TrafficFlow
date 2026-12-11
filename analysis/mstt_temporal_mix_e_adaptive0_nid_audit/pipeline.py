"""CPU stages. GPU replay is a separate process and is not started here."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.clustering import cluster_shard, default_seeds
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    K_GRID,
    FOUR_FREQUENCY_SCOPE,
    FREQUENCIES,
    HISTORICAL_AUDIT_ID,
    REPO,
    array_sha256,
    report_root,
    N_NODES,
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
    class_error_tables,
    class_profiles,
    diurnal_curve_rows,
    flow_quantile_labels,
    load_validation_pair,
    pair_validation,
    road_profiles,
    train_cache,
)


CODE_VERSION = "adaptive0-nid-audit-2"


def run_cpu(namespace: Any) -> int:
    cache = Path(namespace.cache)
    report = Path(namespace.report)
    frequencies = list(namespace.frequencies)
    scope = scope_name(frequencies)
    four = scope == FOUR_FREQUENCY_SCOPE
    previous_manifest = read_json(report / "manifest.json", {})
    if previous_manifest and previous_manifest.get("frequencies") != frequencies:
        raise ValueError("this audit ID already belongs to a different frequency set")
    if four and (read_json(report / "QC.json", {}).get("status") == "pass" or (report / "selected_classification").exists()):
        raise ValueError("completed four-frequency audit is immutable; use a new audit ID to recompute")
    atomic_json(report / "QC.json", {"status": "running", "checks": []})
    try:
        return _audit(namespace, cache, report, frequencies, scope, four)
    except Exception as exc:
        _finish_blocked(cache, report, frequencies, scope, [], [str(exc)], [])
        raise


def _audit(namespace, cache, report, frequencies, scope, four) -> int:
    located = locate_sources(
        frequencies,
        primary_overrides=namespace.primary_overrides,
        reference_overrides=namespace.reference_overrides,
        archive_root=namespace.archive_root,
    )
    atomic_json(cache / "locate.json", located)
    identities = []
    for key, record in located["sources"].items():
        source, frequency = key.split(":", 1)
        identities.append(_identity(cache, source, frequency, record, primary=source == "adaptive0"))
    roads, road_blocker = _shared_roads(identities, frequencies)
    blockers = list(located["blockers"])
    if road_blocker:
        blockers.append(road_blocker)
    notes = list(located["notes"])
    notes.extend(f"{item['source']} {item['frequency']}: {item.get('comparison_reason') or item.get('reason')}"
                 for item in identities if item['source'] != "adaptive0" and (
                     item["status"] == "not_comparable" or item.get("metrics_comparable") is False
                 ))
    if blockers:
        _finish_blocked(cache, report, frequencies, scope, identities, blockers, notes)
        return 1
    assert roads is not None
    if four:
        from .delivery import mapping_roads

        shutil.copyfile(roads["node_mapping"], report / "node_mapping.csv")
        if mapping_roads(report / "node_mapping.csv") != roads["road_ids"] or (
            file_sha256(report / "node_mapping.csv") != roads["node_mapping_sha256"]
        ):
            raise ValueError("shared node_mapping.csv failed the publication check")
    spectrum, similarity, tables = _representation(cache, identities)
    summaries = _cluster(cache, identities, roads, namespace)
    completed = {(item["frequency"], item["preprocess"], int(item["k"]))
                 for item in summaries if item.get("status") == "complete" and item["source"] == "adaptive0"}
    agreement = agreement_rows(cache, summaries)
    train_dates, train_reason = _shared_train_dates(identities, frequencies)
    if train_dates is None:
        train = {"status": "missing", "reason": train_reason, "verified_train_dates": None, "train_dates": [], "missing_dates": []}
    else:
        try:
            train = train_cache(cache / "semantics" / "train", roads, train_dates, rerun=namespace.rerun)
        except Exception as exc:
            train = {"status": "missing", "reason": str(exc), "verified_train_dates": train_dates}
    if train.get("status") != "complete":
        notes.append(f"train profiles: {train.get('reason')}")
    traffic = None
    if train.get("status") == "complete":
        try:
            traffic = road_profiles(cache / "semantics" / "train")
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            train.update(status="missing", reason=str(exc))
            notes.append(f"train profiles: {exc}")
    consensus_manifests = []
    profile_rows = []
    diurnal_rows = []
    quantile_ari: dict[tuple[str, int], float | None] = {}
    partitions = {}
    consensus_sources = {
        "node_order_sha256": roads["road_ids_sha256"],
        "graph_sha256": roads["graph_sha256"],
        "node_mapping_sha256": roads["node_mapping_sha256"],
        **{f"adaptive0:{item['frequency']}": item for item in identities if item["source"] == "adaptive0"},
    }
    for preprocess in PREPROCESSES:
        for k in K_GRID:
            candidate_dir = report / "candidates" / preprocess / f"k_{k}"
            try:
                candidate_dir.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".consensus-", dir=candidate_dir.parent) as temporary:
                    staged = Path(temporary)
                    manifest = build_candidate(
                        cache=cache,
                        report_candidate=staged,
                        frequencies=frequencies,
                        preprocess=preprocess,
                        k=int(k),
                        road_ids=roads["road_ids"],
                        expected_draws=len(default_seeds()),
                        scope=scope,
                        sources=consensus_sources,
                        completed=completed,
                    )
                    if manifest.get("status") == "published":
                        candidate_dir.mkdir(exist_ok=True)
                        for path in sorted(staged.iterdir(), key=lambda file: file.name == "manifest.json"):
                            os.replace(path, candidate_dir / path.name)
            except Exception as exc:
                manifest = {"status": "withheld", "preprocess": preprocess, "k": int(k), "reason": str(exc)}
            consensus_manifests.append(manifest)
            if manifest.get("status") != "published":
                continue
            labels = np.load(candidate_dir / "road_class_ids.npy", allow_pickle=False)
            partitions[(preprocess, int(k))] = labels
            if traffic is None:
                continue
            try:
                from sklearn.metrics import adjusted_rand_score

                profile_rows.extend(class_profiles(traffic, labels, preprocess=preprocess, k=int(k), frequency_scope="consensus"))
                diurnal_rows.extend(diurnal_curve_rows(traffic, labels, preprocess=preprocess, k=int(k), label_source="consensus"))
                quantile = flow_quantile_labels(traffic, int(k))
                quantile_ari[(preprocess, int(k))] = float(adjusted_rand_score(labels, quantile))
                if preprocess == "raw":
                    profile_rows.extend(class_profiles(
                        traffic, quantile, preprocess="flow_quantile", k=int(k), frequency_scope="train_inflow_equal_count",
                    ))
                    diurnal_rows.extend(diurnal_curve_rows(
                        traffic, quantile, preprocess="flow_quantile", k=int(k), label_source="train_inflow_equal_count",
                    ))
            except Exception as exc:
                notes.append(f"profiles {preprocess} K={k}: {exc}")
    error_rows, network_rows, pair_rows, error_coverage = _errors(identities, partitions)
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
    publication = _publication(summaries, consensus_manifests, frequencies)
    extra_coverage = {}
    if four:
        from .four_frequency import write_evidence

        extra_coverage = write_evidence(
            report, namespace.two_frequency_report or report_root(HISTORICAL_AUDIT_ID), roads,
            traffic,
            partitions, consensus_manifests, recommendation, agreement, profile_rows, diurnal_rows, pair_rows,
        )
    _write_tables(
        report, identities, spectrum, similarity, summaries, agreement, profile_rows, diurnal_rows,
        quantile_ari, recommendation, error_rows, network_rows, pair_rows,
    )
    snapshots = _snapshots(cache, identities, tables, completed)
    write_representation(cache / "representation", spectrum, similarity, snapshots)
    write_csv(report / "tables" / "snapshot_trajectory.csv", snapshots)
    coverage = _coverage(frequencies, identities, train, error_coverage, snapshots, notes)
    coverage.update(extra_coverage)
    atomic_json(report / "coverage.json", coverage)
    atomic_json(cache / "coverage.json", coverage)
    qc = _qc(identities, roads, publication, frequencies)
    if four:
        qc["checks"].extend([
            {"name": "label_contract", "status": "pass" if len(partitions) == 30 else "fail",
             "detail": f"{len(partitions)}/30 verified against the shared node mapping"},
            {"name": "frequency_pairs", "status": "pass" if extra_coverage["complete_frequency_pairs"] == 30 else "fail",
             "detail": f"{extra_coverage['complete_frequency_pairs']}/30 candidates with six distinct pairs"},
        ])
        qc["status"] = "pass" if all(check["status"] == "pass" for check in qc["checks"]) else "fail"
    blocker_lines = ["# 阻塞", ""]
    if not publication["complete"]:
        blocker_lines.append(
            f"主实验身份核对通过。预期 {publication['expected_candidates']} 份共识、"
            f"{publication['expected_shards']} 个主聚类分片；实际发布 {publication['published_candidates']} 份、"
            f"完成 {publication['complete_shards']} 个分片。已成功的候选仍然保留，缺失没有当成 0。"
        )
        for item in publication["missing_shards"]:
            blocker_lines.append(
                f"- cluster adaptive0 {item['frequency']} {item['preprocess']} K={item['k']}: {item['reason']}"
            )
        for item in publication["unpublished_candidates"]:
            blocker_lines.append(f"- consensus {item['preprocess']} K={item['k']}: {item['reason']}")
    else:
        blocker_lines.append("没有阻塞项。")
    if qc["status"] != "pass" and publication["complete"]:
        blocker_lines = ["# 阻塞", ""] + [
            f"- {check['name']}: {check['detail']}" for check in qc["checks"] if check["status"] != "pass"
        ]
    if notes:
        blocker_lines.extend(["", "## 不可判定的参照", ""])
        blocker_lines.extend(f"- {note}" for note in notes)
    (report / "BLOCKERS.md").write_text("\n".join(blocker_lines) + "\n", encoding="utf-8")
    published = [item for item in consensus_manifests if item.get("status") == "published"]
    unstable_counts = [int(item.get("unstable_count") or 0) for item in published]
    manifest = {
        "audit_id": namespace.audit_id,
        "code_version": CODE_VERSION,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "archive_source_root": located["archive_root"],
        "input_root": _input_root(),
        "workers": namespace.workers,
        "threads_per_worker": namespace.threads,
        "operator_thread_budget": namespace.operator_thread_budget,
        "available_logical_cpus": namespace.available_logical_cpus,
        "scope": scope,
        "frequencies": frequencies,
        "seeds": {"cluster": list(default_seeds()), "evaluation": [42, 43, 44, 45, 46], "model": 42, "train_sampling": 42},
        "k": list(K_GRID),
        "preprocess": list(PREPROCESSES),
        "algorithm": "sklearn KMeans n_init=1 k-means++ euclidean; consensus average linkage on 1-S",
        "node_order_sha256": roads["road_ids_sha256"],
        "node_mapping_sha256": roads.get("node_mapping_sha256"),
        "graph_sha256": roads.get("graph_sha256"),
        "published_candidates": publication["published_candidates"],
        "expected_candidates": publication["expected_candidates"],
        "expected_primary_shards": publication["expected_shards"],
        "complete_primary_shards": publication["complete_shards"],
        "publication_complete": qc["status"] == "pass",
        "unstable_note": None if not published else f"已发布地图的不稳定或边界道路数（按各自清单）最小 {min(unstable_counts)}，最大 {max(unstable_counts)}。",
        "test_used_for_selection": False,
    }
    if four:
        manifest.update({
            "split_manifest_sha256": next(item["verified_identity"]["split_manifest_sha256"]
                                          for item in identities if item["source"] == "adaptive0"),
            "primary_sources": {item["frequency"]: _provenance(item)
                                for item in identities if item["source"] == "adaptive0"},
            "candidate_manifests_sha256": {
                f"{item['preprocess']}/k_{item['k']}": file_sha256(
                    report / "candidates" / item["preprocess"] / f"k_{item['k']}" / "manifest.json"
                ) for item in published
            },
        })
    atomic_json(report / "manifest.json", manifest)
    atomic_json(report / "provisional_recommendation.json", recommendation)
    atomic_json(cache / "provisional_recommendation.json", recommendation)
    write_report(report, qc_override=qc)
    atomic_json(report / "QC.json", qc)
    return 0 if qc["status"] == "pass" else 1


def _shared_train_dates(identities: list[dict[str, Any]], frequencies: list[str]) -> tuple[list[str] | None, str | None]:
    """The joint profile uses the Adaptive0 train dates only when every requested frequency lists the same non-empty range."""
    found = {}
    missing = []
    for frequency in frequencies:
        item = next((row for row in identities if row.get("source") == "adaptive0" and row.get("frequency") == frequency), None)
        dates = ((item or {}).get("verified_identity") or {}).get("splits", {}).get("train") if isinstance((item or {}).get("verified_identity"), dict) else None
        if not isinstance(dates, list) or not dates or any(day is None or not str(day).strip() for day in dates):
            missing.append(frequency)
            continue
        found[frequency] = [str(day) for day in dates]
    if missing or len(found) != len(frequencies):
        return None, "verified train dates are missing for " + ", ".join(missing or list(frequencies))
    ranges = {tuple(dates) for dates in found.values()}
    if len(ranges) != 1:
        detail = "; ".join(f"{frequency}={dates}" for frequency, dates in found.items())
        return None, f"Adaptive0 train dates differ: {detail}"
    return next(iter(found.values())), None


def _input_root():
    from data_root import data_root

    return data_root()


def _provenance(item):
    verified = item["verified_identity"]
    return {
        "run_id": item["run_id"], "run_dir": item["run_dir"], "experiment_id": item["experiment_id"],
        "dataset_id": item["dataset_id"], "model_seed": 42, "train_sampling_seed": 42,
        "checkpoint_sha256": item["inflow"]["checkpoint_sha256"], "nid_sha256": item["inflow"]["nid_sha256"],
        "loss_checkpoint_sha256": item["loss"].get("checkpoint_sha256"),
        "loss_nid_sha256": item["loss"].get("nid_sha256"),
        "graph_sha256": verified["graph_sha256"], "node_order_sha256": item["road_ids_sha256"],
        "r_nodes_sha256": item["roads"]["r_nodes_sha256"],
        "schedule_sha256": item["roads"]["schedule_sha256"],
        "dataset_manifest_sha256": item["roads"]["dataset_manifest_sha256"],
        "node_mapping_sha256": item["roads"]["node_mapping_sha256"],
        "split_manifest_sha256": verified["split_manifest_sha256"], "splits": verified["splits"],
        "evaluation_sampling_seeds": verified["evaluation_sampling_seeds"],
    }


def _identity(cache: Path, source: str, frequency: str, record: dict[str, Any], *, primary: bool) -> dict[str, Any]:
    destination = cache / "identity" / source / frequency
    manifest = extract_source(record, destination, primary=primary)
    manifest["source"] = source
    manifest["frequency"] = frequency
    manifest["metrics_dir"] = destination.as_posix()
    return manifest


def _shared_roads(identities: list[dict[str, Any]], frequencies: list[str]) -> tuple[dict[str, Any] | None, str | None]:
    primary = [item for item in identities if item.get("source") == "adaptive0" and item.get("status") == "ready"]
    if {item["frequency"] for item in primary} != set(frequencies):
        failed = [f"{item['frequency']}: {item.get('reason')}" for item in identities
                  if item["source"] == "adaptive0" and item.get("status") != "ready"]
        return None, "Adaptive0 identity failed: " + ", ".join(failed)
    for field, get in (
        ("road order", lambda item: item["road_ids_sha256"]),
        ("training graph", lambda item: item["verified_identity"]["graph_sha256"]),
        ("node mapping", lambda item: item["roads"]["node_mapping_sha256"]),
        ("split manifest", lambda item: item["verified_identity"]["split_manifest_sha256"]),
    ):
        if len({get(item) for item in primary}) != 1:
            return None, f"Adaptive0 frequencies do not share the same {field}"
    roads = read_json(Path(primary[0]["metrics_dir"]) / "roads.json", {})
    if not roads.get("road_ids") or roads.get("road_ids_sha256") != primary[0]["road_ids_sha256"]:
        return None, "roads.json does not match the identity manifest"
    for item in identities:
        if item.get("source") == "adaptive0" or item.get("status") != "ready":
            continue
        if item["road_ids_sha256"] != roads["road_ids_sha256"] or item["verified_identity"]["graph_sha256"] != roads["graph_sha256"]:
            item["status"] = "not_comparable"
            item["reason"] = "road order or graph differs from Adaptive0"
    return roads, None


def _representation(cache: Path, identities: list[dict[str, Any]]) -> tuple[list, list, dict]:
    tables = {}
    spectrum = []
    for item in identities:
        if item.get("status") != "ready":
            continue
        table = np.load(Path(item["metrics_dir"]) / "nid.npy", allow_pickle=False)
        if array_sha256(table) != item["inflow"]["nid_sha256"]:
            raise ValueError("NID cache hash differs from the verified checkpoint")
        name = f"{item['source']}:{item['frequency']}"
        tables[name] = {
            "name": name, "source": item["source"], "frequency": item["frequency"],
            "table": table, "road_ids_sha256": item["road_ids_sha256"], "role": "inflow",
        }
        spectrum.append(spectrum_row(item["source"], item["frequency"], "inflow", table))
        loss_path = Path(item["metrics_dir"]) / "nid_by_loss.npy"
        if item["source"] == "adaptive0" and (item.get("loss") or {}).get("nid_sha256"):
            loss = np.load(loss_path, allow_pickle=False)
            if array_sha256(loss) != item["loss"]["nid_sha256"]:
                raise ValueError("loss NID cache hash differs from the verified checkpoint")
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
    return results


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
                "checkpoint_sha256": item["loss" if role == "by_loss" else "inflow"]["checkpoint_sha256"],
                "seeds": list(default_seeds()),
                "destination": (cache / "cluster" / source / item["frequency"] / preprocess / f"k_{k}").as_posix(),
                "rerun": bool(rerun),
            })
    return specs


def _errors(identities, partitions):
    class_rows, network_rows, pair_rows, notes = [], [], [], []
    if not partitions:
        return class_rows, network_rows, pair_rows, {"status": "missing", "reason": "no published consensus map", "notes": notes}
    by_source = {(item["source"], item["frequency"]): item for item in identities}
    for frequency in FREQUENCIES:
        adaptive = by_source.get(("adaptive0", frequency))
        if adaptive is None:
            continue
        reference = by_source.get(("e", frequency), {})
        comparable = reference.get("status") == "ready" and reference.get("metrics_comparable")
        if comparable and reference["verified_identity"]["splits"]["validation"] != adaptive["verified_identity"]["splits"]["validation"]:
            comparable = False
            reason = "Adaptive0 and E validation dates differ"
        else:
            reason = reference.get("comparison_reason") or reference.get("reason") or "same-frequency E validation is unavailable"
        left, right, paired = load_validation_pair(adaptive, reference if comparable else None)
        for model, bundle in (("adaptive0", left), ("e", right)):
            if bundle is None:
                continue
            for gap in bundle["gaps"]:
                notes.append(f"{model} {frequency} seed {gap['seed']}: {gap['reason']}")
            _, network = class_error_tables(bundle, np.zeros(N_NODES, dtype=np.int64), preprocess="all_roads", k=1, model=model)
            network_rows.extend(network)
            for (preprocess, k), labels in partitions.items():
                classes, _ = class_error_tables(bundle, labels, preprocess=preprocess, k=k, model=model)
                class_rows.extend(classes)
        if right is None:
            notes.append(f"pair {frequency}: {reason}")
            pair_rows.append({"frequency": frequency, "status": "unavailable", "reason": reason, "model_pair": "adaptive0-e"})
            continue
        for (preprocess, k), labels in partitions.items():
            pair_rows.extend(pair_validation(
                left, paired, labels, preprocess=preprocess, k=k,
                road_order_sha256=adaptive["road_ids_sha256"],
            ))
    status = "ready" if class_rows else "missing"
    return class_rows, network_rows, pair_rows, {"status": status, "reason": None if class_rows else "validation archives were not usable", "notes": notes}


def refresh_validation(cache: Path, report: Path, frequencies: list[str], *, replay_frequencies: set[str]) -> dict:
    """Refresh only validation evidence after optional recovery, using the CPU maps."""
    from .common import read_csv

    identities = []
    for frequency in frequencies:
        for source in ("adaptive0", "e"):
            item = read_json(cache / "identity" / source / frequency / "manifest.json", {})
            if item:
                item.update(source=source, frequency=frequency)
                if frequency in replay_frequencies:
                    item["validation_replay_root"] = cache / "gpu" / frequency / "validation" / source
                identities.append(item)
    roads, reason = _shared_roads([
        {**item, "metrics_dir": str(cache / "identity" / item["source"] / item["frequency"])}
        for item in identities
    ], frequencies)
    if roads is None:
        return {"status": "missing", "reason": reason}
    partitions = {}
    for preprocess in PREPROCESSES:
        for k in K_GRID:
            root = report / "candidates" / preprocess / f"k_{k}"
            if (root / "manifest.json").is_file():
                partitions[(preprocess, k)] = np.load(root / "road_class_ids.npy", allow_pickle=False)
    by_key = {(item["source"], item["frequency"]): item for item in identities}
    for frequency in frequencies:
        left = by_key[("adaptive0", frequency)]
        right = by_key.get(("e", frequency), {})
        if right.get("status") == "ready" and (
            right.get("road_ids_sha256") != left["road_ids_sha256"]
            or right.get("verified_identity", {}).get("graph_sha256") != left["verified_identity"]["graph_sha256"]
        ):
            right["status"] = "blocked"
            right["reason"] = "road order or graph differs from Adaptive0"
    errors, network, pairs, status = _errors(identities, partitions)
    for name, rows in (("profiles", errors), ("network", network), ("pairs", pairs)):
        write_csv(report / "tables" / f"class_error_{name}.csv", rows)
    evidence = report / "tables" / "shared_embedding_candidates.csv"
    if evidence.is_file():
        rows = read_csv(evidence)
        usable = {}
        for pair in pairs:
            if pair.get("seed") == "pooled" and pair.get("status") == "ready":
                usable.setdefault((pair["preprocess"], pair["k"]), set()).add(pair["frequency"])
        for row in rows:
            row["pooled_paired_validation_frequencies"] = sorted(usable.get((row["preprocess"], int(row["k"])), ()))
        write_csv(evidence, rows)
    return status


def _snapshots(cache: Path, identities, tables, completed) -> list[dict[str, Any]]:
    rows = []
    for item in identities:
        if item.get("source") != "adaptive0" or item.get("status") != "ready":
            continue
        snapshots = item.get("epoch_snapshots") or []
        if not snapshots:
            continue
        final_labels = {}
        for k in K_GRID:
            if (item["frequency"], "raw", k) not in completed:
                continue
            shard = cache / "cluster" / "adaptive0" / item["frequency"] / "raw" / f"k_{k}" / "draws.npz"
            summary = read_json(cache / "cluster" / "adaptive0" / item["frequency"] / "raw" / f"k_{k}" / "summary.json", {})
            if not shard.is_file() or not summary:
                continue
            with np.load(shard, allow_pickle=False) as payload:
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


def _write_tables(
    report, identities, spectrum, similarity, summaries, agreement, profiles, diurnal_rows,
    quantile_ari, recommendation, error_rows, network_rows, pair_rows,
) -> None:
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
                "mean_pairwise_nmi": summary.get("mean_pairwise_nmi"),
                "zero_norm_rows": (summary.get("preprocess_detail") or {}).get("zero_norm_rows"),
            })
    write_csv(table_dir / "clustering_metrics.csv", metric_rows)
    write_csv(table_dir / "partition_agreement.csv", agreement)
    write_csv(table_dir / "candidate_summary.csv", candidate_table(recommendation))
    write_csv(table_dir / "class_traffic_profiles.csv", profiles)
    write_csv(table_dir / "class_diurnal_curves.csv", diurnal_rows)
    write_csv(table_dir / "class_error_profiles.csv", error_rows)
    write_csv(table_dir / "class_error_network.csv", network_rows)
    write_csv(table_dir / "class_error_pairs.csv", pair_rows)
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
                "run_dir": item.get("run_dir"),
                "loss_checkpoint_sha256": (item.get("loss") or {}).get("checkpoint_sha256"),
                "loss_nid_sha256": (item.get("loss") or {}).get("nid_sha256"),
                "comparison_reason": item.get("comparison_reason"),
                "epoch": (item.get("inflow") or {}).get("epoch"),
                "checkpoint_sha256": (item.get("inflow") or {}).get("checkpoint_sha256"),
                "nid_sha256": (item.get("inflow") or {}).get("nid_sha256"),
                "selection_rule": (item.get("inflow") or {}).get("selection_rule"),
                "graph_sha256": (item.get("verified_identity") or {}).get("graph_sha256"),
                "split_manifest_sha256": (item.get("verified_identity") or {}).get("split_manifest_sha256"),
                "evaluation_sampling_seeds": (item.get("verified_identity") or {}).get("evaluation_sampling_seeds"),
                "metrics_comparable": item.get("metrics_comparable"),
            }
            for item in identities
        ],
        "train": {key: value for key, value in train.items() if key != "fingerprint"},
        "validation_errors": error_coverage,
        "epoch_snapshot_indices": {
            f"adaptive0:{item['frequency']}": sorted({snap["epoch"] for snap in item.get("epoch_snapshots", [])})
            for item in identities if item.get("source") == "adaptive0"
        },
        "epoch_snapshots": {
            f"{item.get('source')}:{item.get('frequency')}": len(item.get("epoch_snapshots") or [])
            for item in identities if item.get("source") == "adaptive0"
        },
        "snapshot_rows": len(snapshots),
        "reference_notes": notes,
        "dynamic_speed": {"status": "unavailable", "reason": "sequence_targets_12step has four state channels and no speed"},
        "gpu": {frequency: {"status": "not_requested"} for frequency in frequencies},
    }


def _publication(summaries: list[dict[str, Any]], consensus_manifests: list[dict[str, Any]], frequencies: list[str]) -> dict[str, Any]:
    """Primary shards are frequency x preprocess x K. References and GPU replay are outside this denominator."""
    expected_draws = len(default_seeds())
    expected_keys = [(frequency, preprocess, int(k)) for frequency in frequencies for preprocess in PREPROCESSES for k in K_GRID]
    by_key = {}
    for summary in summaries:
        if summary.get("source") != "adaptive0":
            continue
        try:
            key = (summary.get("frequency"), summary.get("preprocess"), int(summary.get("k")))
        except (TypeError, ValueError):
            continue
        by_key[key] = summary
    missing = []
    complete = 0
    for frequency, preprocess, k in expected_keys:
        summary = by_key.get((frequency, preprocess, k))
        if summary is None:
            missing.append({"frequency": frequency, "preprocess": preprocess, "k": k, "reason": "shard was not produced"})
            continue
        draws = int(summary.get("usable_draws") or 0)
        if summary.get("status") != "complete" or draws != expected_draws:
            missing.append({
                "frequency": frequency, "preprocess": preprocess, "k": k,
                "reason": summary.get("reason") or f"status={summary.get('status')} usable_draws={draws}, expected {expected_draws}",
            })
            continue
        complete += 1
    published = {}
    for item in consensus_manifests:
        try:
            published[(item.get("preprocess"), int(item.get("k")))] = item
        except (TypeError, ValueError):
            continue
    unpublished = []
    for preprocess in PREPROCESSES:
        for k in K_GRID:
            item = published.get((preprocess, int(k)))
            if item is None or item.get("status") != "published":
                unpublished.append({
                    "preprocess": preprocess, "k": int(k),
                    "reason": None if item is None else item.get("reason") or item.get("status"),
                })
    return {
        "expected_shards": len(expected_keys),
        "complete_shards": complete,
        "missing_shards": missing,
        "expected_candidates": len(PREPROCESSES) * len(K_GRID),
        "published_candidates": len(PREPROCESSES) * len(K_GRID) - len(unpublished),
        "unpublished_candidates": unpublished,
        "complete": not missing and not unpublished,
    }


def _qc(identities, roads, publication: dict[str, Any], frequencies: list[str]) -> dict[str, Any]:
    primary = [item for item in identities if item.get("source") == "adaptive0"]
    bound = []
    for item in primary:
        verified = item.get("verified_identity") or {}
        bound.append(bool(item.get("status") == "ready" and verified.get("graph_bound") and verified.get("comparable")))
    checks = [
        {
            "name": "adaptive0_runs",
            "status": "pass" if primary and len(primary) == len(frequencies) and all(item.get("status") == "ready" for item in primary) else "fail",
            "detail": ", ".join(f"{item.get('frequency')}={item.get('status')}" for item in primary),
        },
        {
            "name": "training_graph_identity",
            "status": "pass" if primary and all(bound) else "fail",
            "detail": None if not roads else roads.get("graph_sha256"),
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
            "status": "pass" if publication["complete"] else "fail",
            "detail": f"{publication['published_candidates']}/{publication['expected_candidates']} published",
        },
        {
            "name": "adaptive0_cluster_shards",
            "status": "pass" if publication["complete_shards"] == publication["expected_shards"] else "fail",
            "detail": f"{publication['complete_shards']}/{publication['expected_shards']} complete",
        },
    ]
    return {"status": "pass" if all(item["status"] == "pass" for item in checks) else "fail", "checks": checks}


def _finish_blocked(_cache, report, frequencies, scope, identities, blockers, notes) -> None:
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
