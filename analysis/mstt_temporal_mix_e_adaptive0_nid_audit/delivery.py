"""Validate the portable four-frequency contract and publish immutable copies."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .common import (
    CLUSTER_SEEDS, DATASETS, EVAL_SEEDS, FOUR_FREQUENCY_SCOPE, FREQUENCIES, K_GRID,
    N_NODES, OPS_NAME, PREPROCESSES, PRIMARY_EXPERIMENT, REPO, array_sha256,
    assert_partition, atomic_json, file_sha256, read_csv, read_json, safe_id, text_sha256,
)

CANDIDATE_FILES = (
    "road_class_mapping.csv", "road_class_ids.npy", "road_class_stability.csv",
    "frequency_labels.csv", "unstable_roads.csv",
)
REPORT_FILES = {
    "REPORT.md", "QC.json", "coverage.json", "BLOCKERS.md", "manifest.json",
    "provisional_recommendation.json", "node_mapping.csv", "tables/partition_agreement.csv",
    "tables/candidate_summary.csv", "tables/shared_embedding_candidates.csv",
}
PROVENANCE_FIELDS = (
    "run_id", "run_dir", "experiment_id", "dataset_id", "model_seed", "train_sampling_seed",
    "checkpoint_sha256", "nid_sha256", "graph_sha256", "node_mapping_sha256",
    "node_order_sha256", "split_manifest_sha256", "evaluation_sampling_seeds",
)
HEX = frozenset("0123456789abcdef")


def _is_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX


def mapping_roads(path: Path) -> list[str]:
    rows = read_csv(path)
    if [int(row["node_index"]) for row in rows] != list(range(N_NODES)):
        raise ValueError(f"{path}: node_index must cover 0..{N_NODES - 1} in model order")
    ids = [row["edge_id"] for row in rows]
    if len(set(ids)) != N_NODES or any(not road.strip() for road in ids):
        raise ValueError(f"{path}: duplicate or empty edge IDs")
    return ids


def _labels(directory: Path, manifest: dict, roads: list[str], *, verify_files: bool = True) -> np.ndarray:
    k = int(manifest["k"])
    labels = np.load(directory / "road_class_ids.npy", allow_pickle=False)
    assert_partition(labels, k)
    if labels.dtype != np.dtype("int64") or np.bincount(labels, minlength=k).tolist() != manifest["class_sizes"]:
        raise ValueError(f"{directory}: label dtype or class sizes do not match the manifest")
    for name, label_field in (
        ("road_class_mapping.csv", "class_id"), ("road_class_stability.csv", "class_id"),
        ("frequency_labels.csv", "consensus_class_id"),
    ):
        rows = read_csv(directory / name)
        if (
            [int(row["node_index"]) for row in rows] != list(range(N_NODES))
            or [row["road_id"] for row in rows] != roads
            or [int(row[label_field]) for row in rows] != labels.tolist()
        ):
            raise ValueError(f"{directory / name}: labels or model node order differ")
        if name == "frequency_labels.csv":
            for frequency in manifest["frequencies"]:
                for role in ("representative", "aligned"):
                    assert_partition(np.asarray([int(row[f"{frequency}_{role}_class_id"]) for row in rows]), k)
    if array_sha256(labels) != manifest["ids_array_sha256"]:
        raise ValueError(f"{directory}: label array hash differs")
    if verify_files:
        hashes = {name: file_sha256(directory / name) for name in CANDIDATE_FILES}
        if (
            hashes != manifest["files_sha256"]
            or hashes["road_class_mapping.csv"] != manifest["mapping_sha256"]
            or hashes["road_class_ids.npy"] != manifest["ids_sha256"]
        ):
            raise ValueError(f"{directory}: candidate file hashes differ")
    return labels


def validate_labels(directory: Path, manifest: dict, roads: list[str]) -> np.ndarray:
    return _labels(directory, manifest, roads)


def verified_report(report: Path, audit_id: str) -> tuple[dict, list[str]]:
    manifest = read_json(report / "manifest.json", {})
    qc = read_json(report / "QC.json", {})
    checks = {item["name"]: item["status"] for item in qc.get("checks", [])}
    required = {"adaptive0_runs", "training_graph_identity", "node_order", "adaptive0_width", "consensus_maps", "adaptive0_cluster_shards", "label_contract", "frequency_pairs"}
    count = len(PREPROCESSES) * len(K_GRID)
    if (
        manifest.get("audit_id") != audit_id
        or manifest.get("scope") != FOUR_FREQUENCY_SCOPE
        or manifest.get("frequencies") != list(FREQUENCIES)
        or manifest.get("publication_complete") is not True
        or qc.get("status") != "pass" or not required <= checks.keys()
        or any(value != "pass" for value in checks.values())
        or manifest.get("published_candidates") != count
        or manifest.get("complete_primary_shards") != len(FREQUENCIES) * count
        or not _is_sha(manifest.get("graph_sha256"))
        or not _is_sha(manifest.get("split_manifest_sha256"))
    ):
        raise ValueError(f"{report}: formal delivery requires passing four-frequency QC (4 runs, 120 shards, 30 maps)")
    roads = mapping_roads(report / "node_mapping.csv")
    if (
        file_sha256(report / "node_mapping.csv") != manifest.get("node_mapping_sha256")
        or text_sha256("\n".join(roads) + "\n") != manifest.get("node_order_sha256")
    ):
        raise ValueError("shared node mapping differs from the verified training node axis")
    sources = manifest.get("primary_sources", {})
    if set(sources) != set(FREQUENCIES):
        raise ValueError("four primary run identities are required")
    for frequency, item in sources.items():
        if (
            any(field not in item for field in PROVENANCE_FIELDS)
            or not item["run_id"] or not item["run_dir"]
            or item["experiment_id"] != PRIMARY_EXPERIMENT or item["dataset_id"] != DATASETS[frequency]
            or item["model_seed"] != 42 or item["train_sampling_seed"] != 42
            or item["evaluation_sampling_seeds"] != list(EVAL_SEEDS)
            or not all(_is_sha(item[field]) for field in ("checkpoint_sha256", "nid_sha256"))
            or any(item[field] != manifest[field] for field in (
                "graph_sha256", "node_order_sha256", "node_mapping_sha256", "split_manifest_sha256",
            ))
        ):
            raise ValueError(f"{frequency}: source identity is incomplete or inconsistent")
    keys = {f"{preprocess}/k_{k}" for preprocess in PREPROCESSES for k in K_GRID}
    if set(manifest.get("candidate_manifests_sha256", {})) != keys:
        raise ValueError("audit manifest must bind all 30 candidate manifests")
    return manifest, roads


def verified_candidate(report: Path, audit: dict, roads: list[str], preprocess: str, k: int) -> tuple[Path, dict]:
    key = f"{preprocess}/k_{k}"
    source = report / "candidates" / key
    manifest_path = source / "manifest.json"
    if file_sha256(manifest_path) != audit["candidate_manifests_sha256"][key]:
        raise ValueError(f"{source}: candidate manifest hash differs")
    value = read_json(manifest_path, {})
    if (
        value.get("status") != "published" or value.get("scope") != FOUR_FREQUENCY_SCOPE
        or value.get("preprocess") != preprocess or value.get("k") != k
        or value.get("n_nodes") != N_NODES or value.get("class_ids") != list(range(k))
        or value.get("hard_class") is not True or value.get("time_varying") is not False
        or value.get("frequencies") != list(FREQUENCIES)
        or value.get("cluster_seeds") != list(CLUSTER_SEEDS)
        or value.get("actual_draws") != dict.fromkeys(FREQUENCIES, len(CLUSTER_SEEDS))
        or any(value.get(name) != audit[name] for name in ("graph_sha256", "node_mapping_sha256", "node_order_sha256"))
    ):
        raise ValueError(f"{source}: incomplete or incompatible candidate")
    for frequency, primary in audit["primary_sources"].items():
        detail = value["frequencies_detail"][frequency]
        verified = value["verified_identity"][frequency]
        if (
            any(detail.get(field) != primary[field] for field in ("run_id", "checkpoint_sha256", "nid_sha256"))
            or any(verified.get(field) != primary[field] for field in (
                "graph_sha256", "split_manifest_sha256", "evaluation_sampling_seeds",
            ))
        ):
            raise ValueError(f"{source}: {frequency} does not match the audited input")
    validate_labels(source, value, roads)
    return source, value


def select(args) -> Path:
    if args.preprocess not in PREPROCESSES or args.k not in K_GRID:
        raise ValueError("--stage select requires --preprocess raw|row_l2 and --k 2..16")
    audit, roads = verified_report(args.report, args.audit_id)
    source, candidate = verified_candidate(args.report, audit, roads, args.preprocess, args.k)
    selection_id = safe_id(args.selection_id or f"{args.preprocess}-k{args.k}")
    destination = args.report / "selected_classification" / selection_id
    hashes = {**candidate["files_sha256"], "node_mapping.csv": audit["node_mapping_sha256"]}
    lineage = {
        "audit_id": args.audit_id, "selection_id": selection_id, "preprocess": args.preprocess, "k": args.k,
        "candidate_manifest_path": source.relative_to(args.report).as_posix() + "/manifest.json",
        "candidate_manifest_sha256": file_sha256(source / "manifest.json"),
        "audit_manifest_sha256": file_sha256(args.report / "manifest.json"),
        "qc_sha256": file_sha256(args.report / "QC.json"),
        "files_sha256": hashes,
    }
    selected = {
        **{key: value for key, value in candidate.items() if key not in {"coassociation_path", "coassociation_sha256", "not_a_scope"}},
        "scope": "selected_for_stage2", "status": "selected_for_stage2",
        "source_scope": FOUR_FREQUENCY_SCOPE, "selection": lineage,
        "primary_sources": audit["primary_sources"], "files_sha256": hashes,
        "paths": {"class_ids": "road_class_ids.npy", "road_classes": "road_class_mapping.csv", "node_mapping": "node_mapping.csv"},
        "token_index": {"class_axis": "node_index", "day_type": {"work": 0, "rest": 1}, "time_id": "24*day_type+hour", "joint_index": "48*class_id+time_id"},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".selection-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "payload"
        staged.mkdir()
        for name in CANDIDATE_FILES:
            shutil.copyfile(source / name, staged / name)
        shutil.copyfile(args.report / "node_mapping.csv", staged / "node_mapping.csv")
        atomic_json(staged / "manifest.json", selected)
        atomic_json(staged / "selection_manifest.json", lineage)
        _verify_selection(staged, args.report, audit, roads, selection_id)
        _install(staged, destination, _inventory(staged))
    return destination


def _verify_selection(path: Path, report: Path, audit: dict, roads: list[str], selection_id: str) -> None:
    value = read_json(path / "manifest.json", {})
    origin = read_json(path / "selection_manifest.json", {})
    if origin.get("preprocess") not in PREPROCESSES or origin.get("k") not in K_GRID:
        raise ValueError(f"{path}: invalid selection coordinates")
    key = f"{origin['preprocess']}/k_{origin['k']}"
    candidate = read_json(report / "candidates" / key / "manifest.json", {})
    if (
        value.get("status") != "selected_for_stage2" or value.get("scope") != "selected_for_stage2"
        or value.get("selection") != origin or origin.get("selection_id") != selection_id
        or origin.get("audit_id") != audit["audit_id"]
        or origin.get("audit_manifest_sha256") != file_sha256(report / "manifest.json")
        or origin.get("qc_sha256") != file_sha256(report / "QC.json")
        or origin.get("candidate_manifest_sha256") != audit["candidate_manifests_sha256"][key]
        or any(value.get(field) != candidate.get(field) for field in (
            "preprocess", "k", "class_sizes", "ids_array_sha256", "frequencies", "frequencies_detail",
            "node_order_sha256", "graph_sha256", "node_mapping_sha256",
        ))
        or value.get("primary_sources") != audit["primary_sources"]
    ):
        raise ValueError(f"{path}: selection does not match the audited candidate")
    expected = {**candidate["files_sha256"], "node_mapping.csv": audit["node_mapping_sha256"]}
    if origin.get("files_sha256") != expected or value.get("files_sha256") != expected:
        raise ValueError(f"{path}: selection hashes differ from the original candidate")
    if _hash_list(path, expected) != expected:
        raise ValueError(f"{path}: selected files failed SHA256 validation")
    _labels(path, value, roads, verify_files=False)


def _hash_list(root: Path, relative_paths) -> dict[str, str]:
    return {str(name): file_sha256(root / name) for name in relative_paths}


def _inventory(root: Path, *, report_only: bool = False) -> dict[str, str]:
    names = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if report_only and relative.parts[0] in {"selected_classification", "archive_manifest.json"}:
            continue
        if path.is_symlink():
            raise ValueError(f"refusing to copy symlink {path}")
        if path.is_file():
            if path.suffix not in {".md", ".json", ".csv", ".npy", ".png", ".svg", ".pdf"}:
                raise ValueError(f"unexpected artifact in lightweight package: {path}")
            if path.suffix == ".npy" and path.name != "road_class_ids.npy":
                raise ValueError(f"unexpected array in lightweight package: {path}")
            names.append(relative.as_posix())
    return _hash_list(root, names)


def _install(staged: Path, destination: Path, expected: dict, *, report_only: bool = False) -> None:
    if destination.is_symlink():
        raise ValueError(f"refusing to replace symlink {destination}")
    try:
        if not destination.exists():
            staged.rename(destination)
    except OSError:
        if not destination.is_dir():
            raise
    if _inventory(destination, report_only=report_only) != expected:
        raise ValueError(f"{destination} hashes differ; verify the installed package or use a new version")


def archive(args) -> Path:
    if args.archive_root is None:
        raise ValueError("--stage archive requires an explicit writable CPU2 --archive-root")
    root = args.archive_root.expanduser().resolve(strict=True)
    result_root = root / "xuancheng26" / "training_results_3s"
    if root.is_relative_to(REPO) or not (result_root / "datasets").is_dir():
        raise ValueError(f"expected a TrafficFlow result archive root, got {root}")
    audit, roads = verified_report(args.report, args.audit_id)
    for preprocess in PREPROCESSES:
        for k in K_GRID:
            verified_candidate(args.report, audit, roads, preprocess, k)
    files = _inventory(args.report, report_only=True)
    if not REPORT_FILES <= files.keys():
        raise ValueError(f"required report files missing: {sorted(REPORT_FILES - files.keys())}")
    selected = {}
    for path in sorted((args.report / "selected_classification").glob("*")):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if path.is_symlink():
            raise ValueError(f"refusing to copy symlink {path}")
        _verify_selection(path, args.report, audit, roads, path.name)
        selected[path.name] = _inventory(path)
    archive_id = safe_id(args.archive_id or args.audit_id)
    destination = result_root / "audits" / OPS_NAME / archive_id
    if destination.resolve() == args.report.resolve():
        raise ValueError("source report and final archive must be different directories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    archived = {
        "status": "complete", "audit_id": args.audit_id, "archive_id": archive_id,
        "archive_path": str(destination), "n_candidates": len(PREPROCESSES) * len(K_GRID),
        "n_roads_per_candidate": N_NODES, "file_count": len(files), "files_sha256": files,
    }
    with TemporaryDirectory(prefix=".archive-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "payload"
        staged.mkdir()
        _copy_inventory(args.report, staged, files)
        staged_audit, staged_roads = verified_report(staged, args.audit_id)
        if staged_audit != audit or staged_roads != roads:
            raise ValueError("source report changed during archival")
        if _inventory(args.report, report_only=True) != files:
            raise ValueError("source report changed during archival")
        atomic_json(staged / "archive_manifest.json", archived)
        if not destination.exists():
            for selection_id, hashes in selected.items():
                _copy_inventory(
                    args.report / "selected_classification" / selection_id,
                    staged / "selected_classification" / selection_id, hashes,
                )
                _verify_selection(staged / "selected_classification" / selection_id, staged, audit, roads, selection_id)
        _install(staged, destination, files, report_only=True)
    if read_json(destination / "archive_manifest.json", {}) != archived:
        raise ValueError(f"{destination}: report archive completion manifest differs")
    for selection_id, hashes in selected.items():
        parent = destination / "selected_classification"
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".archive-selection-", dir=parent) as temporary:
            staged = Path(temporary) / "payload"
            _copy_inventory(args.report / "selected_classification" / selection_id, staged, hashes)
            _verify_selection(staged, destination, audit, roads, selection_id)
            selection_archive = {
                "status": "complete", "selection_id": selection_id, "archive_path": str(parent / selection_id),
                "file_count": len(hashes), "files_sha256": hashes,
            }
            # The selection directory remains byte-identical to the portable input package.
            _install(staged, parent / selection_id, hashes)
            atomic_json(parent / f"{selection_id}.archive.json", selection_archive)
    return destination


def _copy_inventory(source: Path, staged: Path, files: dict[str, str]) -> None:
    for name in files:
        target = staged / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    if _inventory(staged) != files:
        raise ValueError(f"{source}: copied hashes or file count differ")
