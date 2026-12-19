"""Train-only road inflow deciles merged into four hard expert classes.

Decile edges match ``analysis/mstt_ad32_error_structure_audit/common.py``:
stable ``argsort(..., kind="mergesort")`` on the train-set mean inflow, then
equal-count slices ``decile * n // 10``. Classes are fixed:

- 0: D1–D3
- 1: D4–D5
- 2: D6–D7
- 3: D8–D10

Validation and test labels are not read. The arrays are a routing buffer, not
an embedding.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from data_root import xuancheng26_training_3s_root

DEFINITION = "road_inflow_decile4_v1"
NPZ_NAME = "road_inflow_decile4_v1.npz"
MANIFEST_NAME = "road_inflow_decile4_v1_manifest.json"
SUMMARY_NAME = "road_inflow_decile4_v1_summary.csv"
CLASS_NAMES = ("very_low_d1_d3", "low_d4_d5", "medium_d6_d7", "high_d8_d10")
CLASS_DECILES = ((1, 2, 3), (4, 5), (6, 7), (8, 9, 10))
EXPECTED_NODES = 1406
SOURCE_NPZ = "daily_hourly_inflow_stats_v1.npz"


def classes_directory(training_root: Path | None = None) -> Path:
    root = Path(training_root) if training_root is not None else xuancheng26_training_3s_root()
    return root / "shared" / "road_classes"


def default_class_path(training_root: Path | None = None) -> Path:
    return classes_directory(training_root) / NPZ_NAME


def flow_deciles(train_mean_inflow: np.ndarray) -> np.ndarray:
    """1-based deciles. Ties keep the lower original road index."""
    order = np.argsort(np.asarray(train_mean_inflow, dtype=np.float64), kind="mergesort")
    labels = np.empty(order.shape[0], dtype=np.int16)
    count = int(order.shape[0])
    for decile in range(10):
        labels[order[decile * count // 10:(decile + 1) * count // 10]] = decile + 1
    return labels


def class_ids_from_deciles(deciles: np.ndarray) -> np.ndarray:
    labels = np.asarray(deciles)
    classes = np.empty(labels.shape[0], dtype=np.int16)
    classes[(labels >= 1) & (labels <= 3)] = 0
    classes[(labels >= 4) & (labels <= 5)] = 1
    classes[(labels >= 6) & (labels <= 7)] = 2
    classes[(labels >= 8) & (labels <= 10)] = 3
    if np.any((labels < 1) | (labels > 10)):
        raise ValueError("flow deciles must be integers 1..10")
    return classes


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _class_stats(values: np.ndarray) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    quantiles = np.quantile(array, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
    }


def build_class_table(training_root: Path | None = None) -> dict[str, Any]:
    """Read the published train-only inflow table and align it to ``r_graph.npz``."""
    root = Path(training_root) if training_root is not None else xuancheng26_training_3s_root()
    source = root / "shared" / "inflow_statistics" / SOURCE_NPZ
    source_manifest_path = root / "shared" / "inflow_statistics" / "daily_hourly_inflow_stats_v1_manifest.json"
    if not source.is_file() or not source_manifest_path.is_file():
        raise ValueError(f"train inflow statistics are missing under {source.parent}")
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if str(source_manifest.get("source_split")) != "train":
        raise ValueError("inflow statistics manifest is not marked source_split=train")
    train_dates = [str(day) for day in source_manifest.get("train_dates") or []]
    validation_dates = {str(day) for day in source_manifest.get("validation_dates_excluded") or []}
    test_dates = {str(day) for day in source_manifest.get("test_dates_excluded") or []}
    if not train_dates:
        raise ValueError("inflow statistics manifest has no train dates")
    if set(train_dates) & validation_dates or set(train_dates) & test_dates:
        raise ValueError("inflow statistics train dates overlap validation or test")
    with np.load(root / "graph" / "r_graph.npz", allow_pickle=False) as graph_payload:
        graph_ids = [str(item) for item in graph_payload["edge_ids"].tolist()]
    with np.load(source, allow_pickle=False) as payload:
        road_ids = [str(item) for item in payload["road_ids"].tolist()]
        daily_raw = np.asarray(payload["daily_raw"], dtype=np.float64)
    if road_ids != graph_ids:
        raise ValueError("inflow statistics road_ids differ from r_graph.npz edge_ids")
    if len(road_ids) != EXPECTED_NODES or daily_raw.shape != (EXPECTED_NODES, 2):
        raise ValueError(f"expected {EXPECTED_NODES} roads and daily_raw [N, 2], got {len(road_ids)} {daily_raw.shape}")
    if not np.isfinite(daily_raw).all() or np.any(daily_raw[:, 0] < 0):
        raise ValueError("train mean inflow is not a finite non-negative value")
    means = daily_raw[:, 0].copy()
    deciles = flow_deciles(means)
    classes = class_ids_from_deciles(deciles)
    counts = np.bincount(classes, minlength=4)
    if int(counts.sum()) != EXPECTED_NODES or np.any(counts == 0):
        raise ValueError(f"class counts do not partition {EXPECTED_NODES} roads: {counts.tolist()}")
    if set(np.unique(classes).tolist()) != {0, 1, 2, 3}:
        raise ValueError("class ids are not exactly {0, 1, 2, 3}")
    return {
        "road_ids": road_ids,
        "road_indices": np.arange(EXPECTED_NODES, dtype=np.int32),
        "train_mean_inflow": means.astype(np.float64),
        "flow_decile": deciles.astype(np.int16),
        "road_class_id": classes.astype(np.int16),
        "class_counts": counts.astype(np.int32),
        "class_names": list(CLASS_NAMES),
        "source_path": source.as_posix(),
        "source_sha256": _sha256_file(source),
        "source_manifest": source_manifest,
        "train_dates": train_dates,
        "validation_dates_excluded": sorted(validation_dates),
        "test_dates_excluded": sorted(test_dates),
        "road_id_sha256": _sha256_text("\n".join(road_ids) + "\n"),
        "class_array_sha256": hashlib.sha256(np.ascontiguousarray(classes.astype(np.int16)).tobytes()).hexdigest(),
    }


def _write_summary(path: Path, table: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("road_index", "road_id", "train_mean_inflow", "flow_decile", "road_class_id", "class_name"),
        )
        writer.writeheader()
        names = list(table["class_names"])
        means = np.asarray(table["train_mean_inflow"])
        deciles = np.asarray(table["flow_decile"])
        classes = np.asarray(table["road_class_id"])
        for index, road_id in enumerate(table["road_ids"]):
            writer.writerow(
                {
                    "road_index": int(index),
                    "road_id": road_id,
                    "train_mean_inflow": f"{float(means[index]):.10g}",
                    "flow_decile": int(deciles[index]),
                    "road_class_id": int(classes[index]),
                    "class_name": names[int(classes[index])],
                }
            )


def generate_road_classes(training_root: Path | None = None) -> dict[str, Any]:
    """Write the shared class file. Re-running replaces it with the same bytes when inputs match."""
    table = build_class_table(training_root)
    directory = classes_directory(training_root)
    directory.mkdir(parents=True, exist_ok=True)
    npz_path = directory / NPZ_NAME
    temporary = directory / f".{NPZ_NAME}.{os.getpid()}.tmp.npz"
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            road_ids=np.asarray(list(table["road_ids"]), dtype=str),
            road_indices=np.asarray(table["road_indices"], dtype=np.int32),
            train_mean_inflow=np.asarray(table["train_mean_inflow"], dtype=np.float64),
            flow_decile=np.asarray(table["flow_decile"], dtype=np.int16),
            road_class_id=np.asarray(table["road_class_id"], dtype=np.int16),
            class_counts=np.asarray(table["class_counts"], dtype=np.int32),
            class_names=np.asarray(list(table["class_names"]), dtype=str),
        )
    os.replace(temporary, npz_path)
    digest = _sha256_file(npz_path)
    per_class = []
    means = np.asarray(table["train_mean_inflow"])
    classes = np.asarray(table["road_class_id"])
    for class_id, name in enumerate(CLASS_NAMES):
        stats = _class_stats(means[classes == class_id])
        stats.update(class_id=class_id, class_name=name, deciles=list(CLASS_DECILES[class_id]))
        per_class.append(stats)
    manifest = {
        "definition": DEFINITION,
        "algorithm": "train mean inflow ascending, mergesort argsort, equal-count deciles n//10, merge D1-D3/D4-D5/D6-D7/D8-D10",
        "sort_rule": "np.argsort(train_mean_inflow, kind='mergesort'); ties keep the smaller road index",
        "source_file": table["source_path"],
        "source_sha256": table["source_sha256"],
        "source_split": "train",
        "train_dates": table["train_dates"],
        "validation_dates_excluded": table["validation_dates_excluded"],
        "test_dates_excluded": table["test_dates_excluded"],
        "label_used": "daily_raw[:, 0], mean inflow over training 5-minute slots",
        "num_roads": EXPECTED_NODES,
        "class_counts": [int(item) for item in np.asarray(table["class_counts"]).tolist()],
        "class_names": list(CLASS_NAMES),
        "per_class_train_mean_inflow": per_class,
        "road_id_order_sha256": table["road_id_sha256"],
        "class_array_sha256": table["class_array_sha256"],
        "npz_sha256": digest,
        "npz_path": npz_path.as_posix(),
        "uses_validation_or_test_labels": False,
    }
    manifest_path = directory / MANIFEST_NAME
    temporary_manifest = directory / f".{MANIFEST_NAME}.{os.getpid()}.tmp"
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    summary_path = directory / SUMMARY_NAME
    _write_summary(summary_path, table)
    table["path"] = npz_path.as_posix()
    table["sha256"] = digest
    table["manifest_path"] = manifest_path.as_posix()
    table["summary_path"] = summary_path.as_posix()
    table["per_class"] = per_class
    return table


def load_road_classes(path: Path, *, expected_sha256: str = "") -> dict[str, Any]:
    """Load one class file and reject a hash, shape, or partition mismatch."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"road class file does not exist: {file_path}")
    digest = _sha256_file(file_path)
    if expected_sha256 and digest != str(expected_sha256):
        raise ValueError(f"road class sha256 {digest} != configured {expected_sha256}")
    with np.load(file_path, allow_pickle=False) as payload:
        road_ids = [str(item) for item in payload["road_ids"].tolist()]
        indices = np.asarray(payload["road_indices"], dtype=np.int32)
        means = np.asarray(payload["train_mean_inflow"], dtype=np.float64)
        deciles = np.asarray(payload["flow_decile"], dtype=np.int16)
        classes = np.asarray(payload["road_class_id"], dtype=np.int16)
        counts = np.asarray(payload["class_counts"], dtype=np.int32)
        names = [str(item) for item in payload["class_names"].tolist()]
    if names != list(CLASS_NAMES):
        raise ValueError(f"road class names {names} != {list(CLASS_NAMES)}")
    if len(road_ids) != EXPECTED_NODES or indices.shape != (EXPECTED_NODES,) or not np.array_equal(indices, np.arange(EXPECTED_NODES)):
        raise ValueError("road class indices are not 0..1405 in graph order")
    if classes.shape != (EXPECTED_NODES,) or deciles.shape != (EXPECTED_NODES,) or means.shape != (EXPECTED_NODES,):
        raise ValueError("road class arrays do not cover 1406 roads")
    if set(np.unique(classes).tolist()) != {0, 1, 2, 3}:
        raise ValueError(f"road class ids must be 0..3, got {sorted(set(classes.tolist()))}")
    counted = np.bincount(classes, minlength=4).astype(np.int32)
    if not np.array_equal(counted, counts) or int(counted.sum()) != EXPECTED_NODES:
        raise ValueError("stored class_counts do not match road_class_id")
    rebuilt = class_ids_from_deciles(deciles)
    if not np.array_equal(rebuilt, classes):
        raise ValueError("road_class_id is not the fixed merge of flow_decile")
    if not np.array_equal(flow_deciles(means), deciles):
        raise ValueError("flow_decile does not match the mergesort equal-count rule on train_mean_inflow")
    return {
        "path": file_path.as_posix(),
        "sha256": digest,
        "road_ids": road_ids,
        "road_indices": indices,
        "train_mean_inflow": means,
        "flow_decile": deciles,
        "road_class_id": classes,
        "class_counts": counts,
        "class_names": names,
        "road_id_sha256": _sha256_text("\n".join(road_ids) + "\n"),
        "class_array_sha256": hashlib.sha256(np.ascontiguousarray(classes).tobytes()).hexdigest(),
    }


def resolve_softmix_classes(config: dict[str, Any]) -> dict[str, Any]:
    """Pin the existing shared table to its train source before comparing run identities."""
    from data_root import PHYSICAL_DEFINITION_VERSION
    from MSTT.data.inflow_statistics import FREQUENCY_DATASETS, default_statistics_path, load_statistics

    path = default_class_path()
    if config.get("dataset_id") not in FREQUENCY_DATASETS:
        raise ValueError("road FFN fusion requires one of the four variable p5_p15 datasets")
    if config.get("road_class_path") and Path(config["road_class_path"]).resolve() != path.resolve():
        raise ValueError(f"road FFN fusion requires the shared table {path}")
    table = load_road_classes(path, expected_sha256=config.get("road_class_sha256") or "")
    manifest = json.loads(path.with_name(MANIFEST_NAME).read_text(encoding="utf-8"))
    source = load_statistics(default_statistics_path())
    metadata = source["manifest"]
    root = xuancheng26_training_3s_root()
    split = root / "shared" / "split_manifest.json"
    days = json.loads(split.read_text(encoding="utf-8"))
    with np.load(root / "graph" / "r_graph.npz", allow_pickle=False) as graph:
        ids = [str(item) for item in graph["edge_ids"].tolist()]
    if (len(set(ids)) != EXPECTED_NODES or ids != table["road_ids"] or ids != source["road_ids"]
            or not np.array_equal(source["daily_raw"][:, 0], table["train_mean_inflow"])):
        raise ValueError("road classes disagree with graph order or train-only mean inflow")
    identity = dict(definition=DEFINITION, source_split="train", source_sha256=source["sha256"],
                    npz_sha256=table["sha256"], uses_validation_or_test_labels=False,
                    road_id_order_sha256=table["road_id_sha256"], class_array_sha256=table["class_array_sha256"],
                    class_counts=[421, 282, 281, 422], train_dates=days["train"],
                    validation_dates_excluded=sorted(days["validation"]), test_dates_excluded=sorted(days["test"]))
    if table["class_counts"].tolist() != identity["class_counts"] or any(
        manifest.get(key) != value for key, value in identity.items()
    ):
        raise ValueError(f"road class manifest disagrees with {path}, graph or train source")
    if (not days["train"] or set(days["train"]) & (set(days["validation"]) | set(days["test"]))
            or metadata.get("statistics_channel") != "inflow" or metadata.get("sampling_seed") is not None
            or metadata.get("physical_definition_version") != PHYSICAL_DEFINITION_VERSION
            or metadata.get("road_mapping_sha256") != table["road_id_sha256"]
            or metadata.get("split_manifest_sha256") != _sha256_file(split)
            or any(metadata.get(key) != identity[key] for key in
                   ("train_dates", "validation_dates_excluded", "test_dates_excluded"))):
        raise ValueError("inflow statistics do not match the shared training split and road order")
    identity["split_manifest_sha256"] = metadata["split_manifest_sha256"]
    if config.get("road_class_identity", identity) != identity:
        raise ValueError("saved road class source, split or ordering changed")
    config.update(road_class_path=str(path), road_class_sha256=table["sha256"], road_class_identity=identity)
    return table


def verify_configured_road_classes(config: Mapping[str, Any]) -> None:
    """Reject an enabled expert run whose class file is missing or inconsistent."""
    enabled = bool(config.get("road_class_routing_enabled", False))
    expert_value = bool(config.get("road_class_expert_value", False))
    expert_ffn = bool(config.get("road_class_expert_ffn", False))
    expert_head = bool(config.get("road_class_expert_head", False))
    if not enabled and not (expert_value or expert_ffn or expert_head):
        if str(config.get("road_class_path") or "") or str(config.get("road_class_sha256") or ""):
            raise ValueError("road class path and sha256 must be empty when routing is off")
        if str(config.get("road_class_definition") or ""):
            raise ValueError("road_class_definition must be empty when routing is off")
        return
    if not enabled or not (expert_value or expert_ffn or expert_head):
        raise ValueError("road-class experts require routing and at least one of value, ffn, or head")
    if int(config.get("road_class_count") or 0) != 4:
        raise ValueError("road_class_count must be 4")
    if str(config.get("road_class_definition") or "") != DEFINITION:
        raise ValueError(f"road_class_definition must be {DEFINITION}")
    if expert_value and str(config.get("value_embedding_mode") or "") not in {"state_aux_gate", "state_aux_gate_independent_mlp"}:
        raise ValueError("value experts replace the four state MLPs and require state_aux_gate")
    if bool(config.get("tsf_io_gate", False)) or bool(config.get("joint_obs_lower_bound", False)):
        raise ValueError("road-class experts do not combine with the TSF IO gate or joint lower-bound projection")
    if bool(config.get("use_inflow_statistics_embedding", False)):
        raise ValueError("road-class experts do not add the historical statistics embedding")
    path = Path(str(config.get("road_class_path") or default_class_path()))
    load_road_classes(path, expected_sha256=str(config.get("road_class_sha256") or ""))


def main() -> None:
    table = generate_road_classes()
    print(json.dumps({
        "path": table["path"],
        "sha256": table["sha256"],
        "class_counts": [int(item) for item in table["class_counts"].tolist()],
        "class_array_sha256": table["class_array_sha256"],
        "source_sha256": table["source_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
