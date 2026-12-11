"""Q1. Load the inflow-selected NID table and prove its row order.

``best_checkpoint.pt`` is the validation-inflow checkpoint. The loss checkpoint
is extracted beside it and is not a source of labels. A failed node-order proof
blocks every road-class file.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    CHANNELS,
    EVAL_SEEDS,
    E_EXPERIMENT,
    NID_FFN64_EXPERIMENT,
    NID_FFN96_EXPERIMENT,
    INFLOW_CHECKPOINT,
    LOSS_CHECKPOINT,
    N_NODES,
    NID_DIM,
    NID_KEY,
    array_sha256,
    atomic_json,
    atomic_npy,
    file_sha256,
    finite_float,
    read_json,
    relative_delta,
    text_sha256,
    write_csv,
)


def extract_source(record: dict[str, Any], destination: Path, *, primary: bool) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    if record.get("status") != "ready" or not record.get("run_dir"):
        payload = {"status": "unavailable", "reason": record.get("reason"), "primary": primary, **record}
        atomic_json(destination / "manifest.json", payload)
        return payload
    run_dir = Path(record["run_dir"])
    try:
        roads = prove_node_order(run_dir)
        inflow = _load_role(run_dir, INFLOW_CHECKPOINT, expected_rule="best_by_inflow", roads=roads, primary=primary)
        loss = _load_role(run_dir, LOSS_CHECKPOINT, expected_rule="best_by_loss", roads=roads, primary=primary)
        verified = _verify_binding(run_dir, roads, inflow, loss, primary=primary)
        if not primary:
            _assert_reference(run_dir, record["experiment_id"], inflow)
        snapshots = _epoch_snapshots(run_dir, inflow["nid"])
        metrics = _metric_rows(run_dir, record, verified)
    except Exception as exc:
        payload = {**record, "status": "blocked" if primary else "not_comparable", "reason": str(exc), "primary": primary}
        atomic_json(destination / "manifest.json", payload)
        return payload
    atomic_npy(destination / "nid.npy", inflow["nid"])
    if loss.get("nid") is not None:
        atomic_npy(destination / "nid_by_loss.npy", loss["nid"])
    atomic_json(destination / "roads.json", roads)
    payload = {
        "status": "ready",
        "primary": primary,
        "reason": None,
        "run_dir": run_dir.as_posix(),
        "run_id": record.get("run_id"),
        "experiment_id": record.get("experiment_id"),
        "frequency": record.get("frequency"),
        "dataset_id": record.get("dataset_id"),
        "discovery": record.get("discovery"),
        "roads": {key: value for key, value in roads.items() if key != "road_ids"},
        "road_ids_sha256": roads["road_ids_sha256"],
        "n_nodes": len(roads["road_ids"]),
        "inflow": {key: value for key, value in inflow.items() if key != "nid"},
        "loss": {key: value for key, value in loss.items() if key != "nid"},
        "epoch_snapshots": snapshots,
        "q6_temporal_coverage": "epoch_tables" if len({item["epoch"] for item in snapshots}) > 1 else "insufficient_epoch_tables",
        "verified_identity": verified,
        "metrics_comparable": bool(verified.get("comparable")),
        "comparison_reason": verified.get("reason"),
    }
    atomic_json(destination / "manifest.json", payload)
    write_csv(destination / "metrics.csv", metrics)
    return payload


def prove_node_order(run_dir: Path) -> dict[str, Any]:
    """Re-run the training graph check. A mismatch raises instead of guessing an order."""
    from data_root import resolve_role_path, resolve_xuancheng_dataset, sampling_window_root
    from MSTT.data.graph import load_r_graph

    config = read_json(Path(run_dir) / "resolved_config.json", {})
    if not isinstance(config, dict) or not config:
        raise RuntimeError(f"{run_dir} has no resolved_config.json")
    for key in ("graph_path", "r_nodes", "data_root"):
        if not str(config.get(key) or "").strip():
            raise RuntimeError(f"resolved config has no {key}")
    graph_path = resolve_role_path(config["graph_path"], role="input", parameter="graph_path")
    nodes_path = resolve_role_path(config["r_nodes"], role="input", parameter="r_nodes")
    window_root = resolve_role_path(config["data_root"], role="input", parameter="data_root")
    source = resolve_xuancheng_dataset(dataset_id=config["dataset_id"])
    if window_root != sampling_window_root(Path(source["sampling_root"]), 42).resolve():
        raise RuntimeError("saved data_root does not map to the declared dataset's seed-42 windows")
    if config.get("schedule_sha256") != source["schedule_sha256"] or not source["schedule_sha256"]:
        raise RuntimeError("saved schedule hash differs from the declared dataset manifest")
    mapping = window_root / "node_mapping.csv"
    expected = int(config.get("num_nodes") or N_NODES)
    _graph, info = load_r_graph(
        graph_path,
        r_nodes_path=nodes_path,
        window_node_mapping=mapping,
        expected_nodes=expected,
        direction=str(config.get("spatial_direction") or "bidirectional"),
    )
    road_ids = [str(item) for item in info["node_ids"]]
    if len(road_ids) != N_NODES or len(set(road_ids)) != N_NODES:
        raise RuntimeError(f"node mapping has {len(road_ids)} rows and {len(set(road_ids))} unique ids")
    if any(not road_id or road_id == "None" for road_id in road_ids):
        raise RuntimeError("node mapping contains an empty road id")
    joined = "\n".join(road_ids) + "\n"
    return {
        "road_ids": road_ids,
        "road_ids_sha256": text_sha256(joined),
        "graph_path": graph_path.as_posix(),
        "graph_sha256": info.get("graph_sha256"),
        "schedule_sha256": source["schedule_sha256"],
        "dataset_manifest_sha256": file_sha256(source["manifest_path"]),
        "r_nodes": nodes_path.as_posix(),
        "r_nodes_sha256": file_sha256(nodes_path),
        "node_mapping": mapping.as_posix(),
        "node_mapping_sha256": file_sha256(mapping),
        "direction": str(config.get("spatial_direction") or "bidirectional"),
        "adjacency_definition": "adjacency[u, v] = 1 means traffic from u to v",
        "num_nodes": N_NODES,
    }


def _load_role(
    run_dir: Path,
    filename: str,
    *,
    expected_rule: str,
    roads: dict[str, Any],
    primary: bool,
) -> dict[str, Any]:
    path = Path(run_dir) / filename
    if not path.is_file():
        raise RuntimeError(f"missing {filename}")
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict) or NID_KEY not in state:
        raise RuntimeError(f"{filename} has no {NID_KEY}")
    forbidden = [key for key in state if "adaptive_embedding" in key or "zero_tail" in key]
    if primary and forbidden:
        raise RuntimeError(f"{filename} still contains {forbidden}")
    weight = state[NID_KEY].detach().cpu().numpy().astype(np.float32)
    if weight.shape != (N_NODES, NID_DIM):
        raise RuntimeError(f"{filename} {NID_KEY} shape {tuple(weight.shape)} != {(N_NODES, NID_DIM)}")
    if not np.isfinite(weight).all():
        raise RuntimeError(f"{filename} NID contains a non-finite value")
    if primary:
        _assert_adaptive0(read_json(run_dir / "resolved_config.json", {}), state)
    rule = str(checkpoint.get("selection_rule") or "")
    if rule != expected_rule:
        if primary or rule:
            raise RuntimeError(f"{filename} selection_rule={rule!r}, expected {expected_rule}")
        rule = expected_rule
    epoch = int(checkpoint["epoch"])
    _assert_history_epoch(run_dir, epoch, expected_rule, checkpoint.get("selection_metric_value"))
    config = read_json(run_dir / "resolved_config.json", {})
    if checkpoint.get("run_id") not in (None, config.get("run_id")):
        raise RuntimeError(f"{filename} run_id differs from the resolved run")
    graph_sha = checkpoint.get("graph_sha256")
    if graph_sha is not None:
        graph_sha = str(graph_sha)
    return {
        "present": True,
        "nid": weight,
        "file": path.as_posix(),
        "checkpoint_sha256": file_sha256(path),
        "nid_sha256": array_sha256(weight),
        "epoch": epoch,
        "selection_rule": rule,
        "selection_metric_value": finite_float(checkpoint.get("selection_metric_value")),
        "node_order_sha256": roads["road_ids_sha256"],
        "forbidden_keys": forbidden,
        "graph_sha256": graph_sha,
        "evaluation_sampling_seeds": _seed_list(checkpoint.get("evaluation_sampling_seeds")),
    }


def _assert_reference(run_dir: Path, experiment: str, inflow: dict[str, Any]) -> None:
    config = read_json(run_dir / "resolved_config.json", {})
    if experiment == E_EXPERIMENT:
        expected = {"d_model": 96, "adaptive_embedding_dim": 32, "use_adaptive_embedding": True, "time_layout": "tod_jointhour"}
        if not any("adaptive_embedding" in key for key in inflow["forbidden_keys"]):
            raise RuntimeError("E has no adaptive parameter")
    else:
        widths = {NID_FFN96_EXPERIMENT: 96, NID_FFN64_EXPERIMENT: 64}
        expected = {"d_model": 48, "ffn_hidden_dim": widths[experiment], "use_adaptive_embedding": False}
        if inflow["forbidden_keys"]:
            raise RuntimeError("independent NID has adaptive or zero-tail parameters")
    for field, value in expected.items():
        if config.get(field) != value:
            raise RuntimeError(f"reference {field}={config.get(field)!r}, expected {value!r}")


def _assert_adaptive0(config: dict, state: dict) -> None:
    expected = {
        "ffn_hidden_dim": 176, "num_heads": 4, "num_layers": 1,
        "use_rope": True, "use_qk_norm": True, "spatial_attention": "global",
        "conservation_mode": "projected", "projection_supervision": "all",
    }
    for field, value in expected.items():
        if config.get(field) != value:
            raise RuntimeError(f"Adaptive0 {field}={config.get(field)!r}, expected {value!r}")
    if config.get("use_adaptive_embedding") is not False:
        raise RuntimeError("Adaptive0 checkpoint has use_adaptive_embedding enabled")
    if config.get("adaptive_embedding_dim") is not None:
        raise RuntimeError("Adaptive0 checkpoint records a numeric adaptive_embedding_dim")
    if int(config.get("fixed_zero_tail_dim") or 0) != 0:
        raise RuntimeError("Adaptive0 checkpoint records a zero tail")
    if int(config.get("d_model") or 0) != 64:
        raise RuntimeError(f"Adaptive0 d_model is {config.get('d_model')}")
    if str(config.get("time_layout") or "") != "tod_jointhour":
        raise RuntimeError(f"time_layout is {config.get('time_layout')}")
    adaptive = ((config.get("architecture") or {}).get("embedding") or {}).get("adaptive") or {}
    if adaptive.get("enabled") is not False or int(adaptive.get("parameters") or 0) != 0:
        raise RuntimeError("architecture still enables an adaptive table")
    widths = ((config.get("architecture") or {}).get("embedding") or {}).get("concat_widths") or {}
    if int(widths.get("value") or 0) != 32 or int(widths.get("node") or 0) != 16 or int(widths.get("time") or 0) != 16:
        raise RuntimeError(f"concat widths are {widths}")
    shapes = {
        "embedding.time_tables.tod": (288, 8),
        "embedding.time_tables.jointhour": (48, 8),
    }
    for key, shape in shapes.items():
        if key not in state:
            raise RuntimeError(f"missing time table {key}")
        got = tuple(int(item) for item in state[key].shape)
        if got != shape:
            raise RuntimeError(f"{key} shape {got} != {shape}")


def _assert_history_epoch(run_dir: Path, epoch: int, rule: str, metric_value: Any) -> None:
    rows = read_json(run_dir / "training_history.json", [])
    if not isinstance(rows, list) or [int(row.get("epoch", -1)) for row in rows] != list(range(100)):
        raise RuntimeError("training history is not epochs 0..99")
    field = "best_by_inflow_epoch" if rule == "best_by_inflow" else "best_by_loss_epoch"
    value_field = "best_by_inflow_value" if rule == "best_by_inflow" else "best_by_loss_value"
    recorded = rows[-1].get(field)
    if recorded is None or int(recorded) != int(epoch):
        raise RuntimeError(f"history {field}={recorded} != checkpoint epoch {epoch}")
    recorded_value = finite_float(rows[-1].get(value_field))
    metric = finite_float(metric_value)
    if recorded_value is None or metric is None or abs(recorded_value - metric) > 1e-4:
        raise RuntimeError(f"history {value_field}={recorded_value} != checkpoint value {metric}")


def _epoch_snapshots(run_dir: Path, final_nid: np.ndarray) -> list[dict[str, Any]]:
    """Real saved NID arrays only. Selected checkpoints are not relabelled as a trajectory."""
    found = []
    roots = [Path(run_dir) / "monitoring"]
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.npy")):
            text = path.as_posix().lower()
            if any(token in text for token in ("grad", "update", "moment", "support", "activation")):
                continue
            if not any(token in text for token in ("identity", "node_embedding", "nid")):
                continue
            match = re.search(r"(?:^|[/_-])epoch[_-]?(\d+)(?:[/_.-]|$)", path.relative_to(root).as_posix().lower())
            if match is None or not 0 <= int(match[1]) < 100:
                continue
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                if tuple(array.shape) != final_nid.shape or not np.isfinite(array).all():
                    continue
                found.append({
                    "epoch": int(match[1]), "path": path.as_posix(),
                    "sha256": file_sha256(path), "bytes": path.stat().st_size,
                })
            except (OSError, ValueError):
                continue
    return sorted(found, key=lambda item: (item["epoch"], item["path"]))


def _verify_binding(run_dir: Path, roads: dict[str, Any], inflow: dict[str, Any], loss: dict[str, Any], *, primary: bool) -> dict[str, Any]:
    """Bind the NID rows to the graph hash stored at training, then check the split and evaluation seeds."""
    local = str(roads.get("graph_sha256") or "")
    if not local:
        _binding_failure("load_r_graph did not return graph_sha256", primary)
    checkpoint_graph = str(inflow.get("graph_sha256") or "")
    if not checkpoint_graph:
        _binding_failure("best_checkpoint.pt has no graph_sha256, so the NID row order is not bound to the training graph", primary)
    if checkpoint_graph != local:
        _binding_failure(f"checkpoint graph_sha256 {checkpoint_graph} != current graph {local}", primary)
    if str(loss.get("graph_sha256") or "") != local:
        _binding_failure(f"loss checkpoint graph_sha256 {loss['graph_sha256']} != current graph {local}", primary)
    meta = read_json(Path(run_dir) / "run_metadata.json", {})
    graph = meta.get("graph") if isinstance(meta, dict) and isinstance(meta.get("graph"), dict) else {}
    metadata_graph = graph.get("graph_sha256")
    if primary and not metadata_graph:
        raise RuntimeError("run_metadata.json has no graph.graph_sha256")
    if primary:
        config = read_json(run_dir / "resolved_config.json", {})
        for field in ("dataset_id", "run_id", "model_seed", "train_sampling_seed", "task"):
            if meta.get(field) != config.get(field):
                raise RuntimeError(f"run_metadata {field} differs from resolved config")
    if metadata_graph is not None and str(metadata_graph) != local:
        _binding_failure(f"run_metadata graph.graph_sha256 {metadata_graph} != checkpoint/current graph {local}", primary)
    split = _verify_split_and_seeds(run_dir, inflow, meta if isinstance(meta, dict) else {}, primary=primary)
    split.update({
        "graph_bound": True,
        "graph_sha256": local,
        "checkpoint_graph_sha256": checkpoint_graph,
        "metadata_graph_sha256": None if metadata_graph is None else str(metadata_graph),
    })
    return split


def _verify_split_and_seeds(run_dir: Path, inflow: dict[str, Any], meta: dict[str, Any], *, primary: bool) -> dict[str, Any]:
    from data_root import resolve_role_path
    from reimplementation.common.utils.hashing import sha256_file

    config = read_json(Path(run_dir) / "resolved_config.json", {})
    window_root = resolve_role_path(config["data_root"], role="input", parameter="data_root")
    manifest_path = window_root / "split_manifest.json"
    if not manifest_path.is_file():
        return _split_failure("split_manifest.json is missing from the training window root", primary)
    actual_hash = sha256_file(manifest_path)
    recorded_hash = str(meta.get("split_manifest_sha256") or "")
    manifest = read_json(manifest_path, {})
    if not isinstance(manifest, dict):
        return _split_failure("split_manifest.json is not an object", primary)
    try:
        splits = {name: [str(day) for day in manifest[name]] for name in ("train", "validation", "test")}
    except (KeyError, TypeError):
        return _split_failure("split_manifest.json has no train/validation/test date lists", primary)
    if not recorded_hash:
        return _split_failure("run_metadata.json has no split_manifest_sha256", primary, splits=splits, actual_hash=actual_hash)
    if recorded_hash != actual_hash:
        return _split_failure(
            f"split_manifest_sha256 {recorded_hash} != {manifest_path.name} {actual_hash}",
            primary, splits=splits, actual_hash=actual_hash,
        )
    sources = {}
    config_seeds = _seed_list(config.get("evaluation_sampling_seeds"))
    checkpoint_seeds = inflow.get("evaluation_sampling_seeds")
    metadata_seeds = _seed_list(meta.get("evaluation_sampling_seeds"))
    if config_seeds is not None:
        sources["config"] = config_seeds
    if checkpoint_seeds is not None:
        sources["checkpoint"] = checkpoint_seeds
    if metadata_seeds is not None:
        sources["metadata"] = metadata_seeds
    if "config" not in sources or "checkpoint" not in sources:
        return _split_failure("evaluation seeds are not present on at least the config and the checkpoint", primary, splits=splits, actual_hash=actual_hash)
    if any(not dates or len(set(dates)) != len(dates) for dates in splits.values()) or (
        sum(map(len, splits.values())) != len(set().union(*splits.values()))
    ):
        return _split_failure("split dates are empty, duplicated, or overlap", primary, splits=splits, actual_hash=actual_hash)
    if len({tuple(value) for value in sources.values()}) != 1:
        return _split_failure(f"evaluation seeds disagree across {sources}", primary, splits=splits, actual_hash=actual_hash)
    seeds = next(iter(sources.values()))
    if seeds != list(EVAL_SEEDS):
        return _split_failure(f"evaluation seeds {seeds} != {list(EVAL_SEEDS)}", primary, splits=splits, actual_hash=actual_hash)
    return {
        "comparable": True,
        "reason": None,
        "split_manifest_sha256": actual_hash,
        "metadata_split_manifest_sha256": recorded_hash,
        "splits": splits,
        "evaluation_sampling_seeds": seeds,
        "seed_sources": list(sources),
    }


def _binding_failure(reason: str, primary: bool) -> None:
    if primary:
        raise RuntimeError(reason)
    raise RuntimeError(reason)


def _split_failure(reason: str, primary: bool, *, splits: dict | None = None, actual_hash: str | None = None) -> dict[str, Any]:
    if primary:
        raise RuntimeError(reason)
    return {
        "comparable": False,
        "reason": reason,
        "graph_bound": True,
        "split_manifest_sha256": actual_hash,
        "splits": splits or {},
        "evaluation_sampling_seeds": None,
    }


def _seed_list(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = [item for item in value.split(",") if item.strip()]
    try:
        return [int(item) for item in value]
    except (TypeError, ValueError):
        return None


def _metric_rows(run_dir: Path, record: dict[str, Any], verified: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for split in ("validation", "test"):
        sampling = read_json(Path(run_dir) / f"{split}_sampling_metrics.json", {})
        mean = sampling.get("mean") if isinstance(sampling, dict) else None
        if not isinstance(mean, dict):
            rows.append({
                "frequency": record.get("frequency"),
                "experiment_id": record.get("experiment_id"),
                "run_id": record.get("run_id"),
                "split": split,
                "status": "missing",
                "used_for_selection": False,
            })
            continue
        item = {
            "frequency": record.get("frequency"),
            "experiment_id": record.get("experiment_id"),
            "run_id": record.get("run_id"),
            "split": split,
            "status": "ready",
            "aggregation": sampling.get("aggregation"),
            "used_for_selection": False,
            "evaluation_seeds": ",".join(str(seed) for seed in (verified.get("evaluation_sampling_seeds") or [])),
            "graph_sha256": verified.get("graph_sha256"),
            "split_manifest_sha256": verified.get("split_manifest_sha256"),
            "metrics_comparable": int(bool(verified.get("comparable"))),
        }
        for channel in ("mae", *CHANNELS):
            key = "mae" if channel == "mae" else f"{channel}_mae"
            item[key] = finite_float(mean.get(key))
        item["inflow_wape"] = finite_float(mean.get("inflow_wape"))
        item["wape"] = finite_float(mean.get("wape"))
        rows.append(item)
    return rows


def performance_table(identity_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair Adaptive0 with E and with the available independent NID. Test rows are descriptive."""
    by_key = {}
    records = {}
    for record in identity_records:
        records[(record.get("source"), record.get("frequency"))] = record
        if record.get("status") != "ready":
            continue
        metrics = read_csv_ready(Path(record["metrics_dir"]) / "metrics.csv") if record.get("metrics_dir") else []
        for row in metrics:
            by_key[(record["source"], row.get("frequency"), row.get("split"))] = row
    output = []
    frequencies = sorted({record["frequency"] for record in identity_records if record.get("frequency")})
    for frequency in frequencies:
        for split in ("validation", "test"):
            primary = records.get(("adaptive0", frequency), {})
            verified = primary.get("verified_identity") or {}
            left = by_key.get(("adaptive0", frequency, split))
            if left is None or left.get("status") != "ready":
                output.append({
                    "frequency": frequency, "split": split, "reference": "", "status": "primary_metrics_missing",
                    "graph_sha256": verified.get("graph_sha256"),
                    "split_manifest_sha256": verified.get("split_manifest_sha256"),
                    "evaluation_seeds": ",".join(str(seed) for seed in (verified.get("evaluation_sampling_seeds") or [])),
                })
                continue
            metrics = ("mae", "inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "inflow_wape")
            for metric in metrics:
                output.append({
                    "frequency": frequency, "split": split, "reference": "",
                    "metric": metric, "adaptive0": finite_float(left.get(metric)),
                    "status": "primary_only", "used_for_selection": False,
                    "evaluation_seeds": left.get("evaluation_seeds"),
                    "graph_sha256": verified.get("graph_sha256"),
                    "split_manifest_sha256": verified.get("split_manifest_sha256"),
                })
            for reference in ("e", "nid_ffn96", "nid_ffn64"):
                other = records.get((reference, frequency), {})
                right = by_key.get((reference, frequency, split))
                other_verified = other.get("verified_identity") or {}
                pair_reason = _performance_pair_reason(primary, other, split)
                if other.get("status") != "ready" or right is None or right.get("status") != "ready" or pair_reason:
                    output.append({
                        "frequency": frequency, "split": split, "reference": reference,
                        "status": "reference_not_comparable" if other.get("status") in {"ready", "not_comparable"} else "reference_unavailable",
                        "used_for_selection": False,
                        "reason": other.get("comparison_reason") or other.get("reason") or pair_reason or "reference metrics are not paired",
                        "delta": None, "relative_delta": None,
                        "graph_sha256": verified.get("graph_sha256"),
                        "split_manifest_sha256": verified.get("split_manifest_sha256"),
                        "reference_graph_sha256": other_verified.get("graph_sha256"),
                        "reference_split_manifest_sha256": other_verified.get("split_manifest_sha256"),
                        "evaluation_seeds": ",".join(str(seed) for seed in (verified.get("evaluation_sampling_seeds") or [])),
                        "reference_evaluation_seeds": ",".join(str(seed) for seed in (other_verified.get("evaluation_sampling_seeds") or [])),
                    })
                    continue
                for metric in metrics:
                    a = finite_float(left.get(metric))
                    b = finite_float(right.get(metric))
                    output.append({
                        "frequency": frequency,
                        "split": split,
                        "reference": reference,
                        "metric": metric,
                        "adaptive0": a,
                        "reference_value": b,
                        "delta": None if a is None or b is None else a - b,
                        "relative_delta": relative_delta(a, b),
                        "used_for_selection": False,
                        "status": "described",
                        "graph_sha256": verified.get("graph_sha256"),
                        "split_manifest_sha256": verified.get("split_manifest_sha256"),
                        "reference_graph_sha256": other_verified.get("graph_sha256"),
                        "reference_split_manifest_sha256": other_verified.get("split_manifest_sha256"),
                        "evaluation_seeds": ",".join(str(seed) for seed in (verified.get("evaluation_sampling_seeds") or [])),
                        "note": "width and the rest of the model also differ; the delta is not an Adaptive32 effect",
                    })
    return output


def _performance_pair_reason(primary: dict[str, Any], other: dict[str, Any], split: str) -> str | None:
    """A described delta needs the same non-empty dates for this split and the same 42–46 seeds."""
    if primary.get("metrics_comparable") is not True or other.get("metrics_comparable") is not True:
        return "metrics_comparable is not true for both models"
    left_dates = _split_dates(primary, split)
    right_dates = _split_dates(other, split)
    if left_dates is None or right_dates is None:
        return f"{split} date list is missing or empty: adaptive0={left_dates} reference={right_dates}"
    if left_dates != right_dates:
        return f"{split} dates differ: adaptive0={left_dates} reference={right_dates}"
    left_seeds = _recorded_seeds(primary)
    right_seeds = _recorded_seeds(other)
    if left_seeds is None or right_seeds is None:
        return f"evaluation_sampling_seeds are missing or are not 42-46: adaptive0={left_seeds} reference={right_seeds}"
    if left_seeds != right_seeds:
        return f"evaluation seeds differ: adaptive0={left_seeds} reference={right_seeds}"
    return None


def _split_dates(record: dict[str, Any], split: str) -> list[str] | None:
    verified = record.get("verified_identity") or {}
    dates = (verified.get("splits") or {}).get(split)
    if not isinstance(dates, list) or not dates:
        return None
    values = [str(item) for item in dates]
    if any(not item for item in values):
        return None
    return values


def _recorded_seeds(record: dict[str, Any]) -> list[int] | None:
    verified = record.get("verified_identity") or {}
    seeds = verified.get("evaluation_sampling_seeds")
    if not isinstance(seeds, list):
        return None
    try:
        values = [int(item) for item in seeds]
    except (TypeError, ValueError):
        return None
    if values != list(EVAL_SEEDS):
        return None
    return values


def read_csv_ready(path: Path) -> list[dict[str, str]]:
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import read_csv

    return read_csv(path)
