"""Validate the six capacity configs, parameter counts, and one historical checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from MSTT.adaptive_capacity import (  # noqa: E402
    CONFIG_DIR,
    GROUPS,
    INHERITED_ENGINEERING_NOTES,
    REFERENCE_CONFIG,
    REFERENCE_RUNS,
    build_group_config,
    config_sha256,
    unauthorized_changes,
    write_configs,
)
from data_root import data_root  # noqa: E402
from MSTT.config import load_config, validate_config  # noqa: E402
from MSTT.data.inflow_statistics import default_manifest_path, default_statistics_path, load_statistics  # noqa: E402
from MSTT.model.graph import build_spatial_graph  # noqa: E402
from MSTT.model.mstt import MSTT  # noqa: E402
from MSTT.trainer import build_optimizer, model_config  # noqa: E402
from MSTT.config import task_spec  # noqa: E402

OUT = PROJECT / "analysis" / "mstt_adaptive_capacity_heterogeneity_audit"


def _build(group: str, resolved: dict) -> MSTT:
    statistics = None
    if resolved["use_inflow_statistics_embedding"]:
        loaded = load_statistics(resolved["inflow_statistics_path"], expected_sha256=resolved["inflow_statistics_sha256"])
        statistics = {
            "daily_normalized": loaded["daily_normalized"],
            "hourly_normalized": loaded["hourly_normalized"],
        }
    graph = build_spatial_graph(np.zeros((int(resolved["num_nodes"]), int(resolved["num_nodes"])), dtype=np.int64))
    model_cfg = model_config(resolved, task_spec("AllSpC2All"))
    return MSTT(
        model_cfg,
        graph,
        target_mean=np.zeros(4, dtype=np.float32),
        target_std=np.ones(4, dtype=np.float32),
        inflow_statistics=statistics,
    )


def _historical_load() -> dict:
    from MSTT.config import restore_saved_model_fields, with_legacy_defaults
    from MSTT.trainer import TaskRun

    run_id = REFERENCE_RUNS["30min"]
    run_dir = (
        data_root()
        / "xuancheng26/training_results_3s/datasets/variable_30min_p5_p15/physical_independent_fcd_v1"
        / "MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_d128_projected_all/seed_42"
        / run_id
    )
    raw = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    saved = with_legacy_defaults(raw)
    config = load_config(None)
    config.update({key: saved[key] for key in config if key in saved})
    restore_saved_model_fields(config, raw)
    config["device"] = "cpu"
    config["num_workers"] = 0
    config["run_id"] = run_id
    config["dataset_id"] = "variable_30min_p5_p15"
    run = TaskRun(config, task="AllSpC2All", rate="p5_p15", output_root=Path(config["output_root"]), splits=())
    run.run_dir = run_dir
    checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    model = run.build_model()
    model_keys = set(model.state_dict())
    checkpoint_keys = set(checkpoint["model_state_dict"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    values = torch.zeros(1, 12, int(config["num_nodes"]), 6)
    tod = torch.arange(12, dtype=torch.long).view(1, 12)
    dow = torch.zeros(1, 12, dtype=torch.long)
    with torch.no_grad():
        first = model(values, tod, dow)
        second = model(values, tod, dow)
    return {
        "run_dir": run_dir.as_posix(),
        "strict_load": True,
        "statistics_module": model.inflow_statistics is None,
        "key_difference": sorted(model_keys.symmetric_difference(checkpoint_keys)),
        "prediction_repeat_max_abs": float((first - second).abs().max()),
        "prediction_finite": bool(torch.isfinite(first).all()),
        "loss_selected_checkpoint": (run_dir / "best_by_loss_checkpoint.pt").is_file(),
    }


def main() -> None:
    statistics = load_statistics(default_statistics_path())
    write_configs(CONFIG_DIR, statistics_path=statistics["path"], statistics_sha256=statistics["sha256"])
    reference = json.loads(REFERENCE_CONFIG.read_text(encoding="utf-8"))
    rows = []
    diffs = {}
    for group in ("A", "B", "C", "D", "E", "F"):
        path = CONFIG_DIR / GROUPS[group]["config_name"]
        config = load_config(path)
        validate_config(config)
        model = _build(group, config)
        optimizer = build_optimizer(model, config)
        optimized = sum(param.numel() for group_params in optimizer.param_groups for param in group_params["params"])
        adaptive = 0 if model.adaptive is None else int(model.adaptive.adaptive_embedding.numel())
        if adaptive != int(GROUPS[group]["expected_adaptive_params"]):
            raise SystemExit(f"{group} adaptive params {adaptive}")
        if optimized != model.parameter_count():
            raise SystemExit(f"{group} optimizer does not register every trainable parameter")
        if model.blocks[0].ffn.w_gate.out_features != 176:
            raise SystemExit(f"{group} FFN hidden dim changed")
        if model.blocks[0].temporal.head_dim != int(config["d_model"]) // 4:
            raise SystemExit(f"{group} head dim changed")
        diff = unauthorized_changes(reference, json.loads(path.read_text(encoding="utf-8")))
        if diff:
            raise SystemExit(f"{group} unauthorized config changes: {diff}")
        summary = model.embedding_summary()
        rows.append(
            {
                "group": group,
                "experiment_id": config["experiment_id"],
                "adaptive_dim": GROUPS[group]["adaptive_dim"],
                "d_model": int(config["d_model"]),
                "head_dim": int(model.blocks[0].temporal.head_dim),
                "ffn_hidden_dim": 176,
                "adaptive_parameters": adaptive,
                "statistics_parameters": 0 if model.inflow_statistics is None else model.inflow_statistics.parameter_count()["total"],
                "total_parameters": model.parameter_count(),
                "adaptive_status": summary["adaptive"]["status"],
                "statistics_status": summary["inflow_statistics"]["status"],
                "config_sha256": config_sha256(json.loads(path.read_text(encoding="utf-8"))),
                "config_path": path.as_posix(),
            }
        )
        diffs[group] = {
            "authorized_notes": INHERITED_ENGINEERING_NOTES,
            "adaptive_shape": summary["adaptive"]["shape"],
            "concat_order": summary["concat_order"],
            "concat_widths": summary["concat_widths"],
        }
        print(f"[preflight] {group} total={model.parameter_count()} adaptive={adaptive}", flush=True)
    print("[preflight] loading historical 30min checkpoint", flush=True)
    historical = _historical_load()
    if historical["key_difference"] or not historical["statistics_module"] or historical["prediction_repeat_max_abs"] != 0.0:
        raise SystemExit(f"historical checkpoint compatibility failed: {historical}")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "statistics": {
            "path": statistics["path"],
            "sha256": statistics["sha256"],
            "manifest": default_manifest_path().as_posix(),
            "train_days": statistics["manifest"]["train_dates"],
            "daily_sample_count": statistics["manifest"]["daily_sample_count"],
            "hourly_sample_count": statistics["manifest"]["hourly_sample_count"],
            "inflow_channel_index": statistics["manifest"]["inflow_channel_index"],
            "dataset_node_mapping_sha256": statistics["manifest"]["dataset_node_mapping_sha256"],
        },
        "reference_runs": REFERENCE_RUNS,
        "engineering_differences": INHERITED_ENGINEERING_NOTES,
        "groups": rows,
        "historical_checkpoint": historical,
        "structures": diffs,
    }
    (OUT / "preflight_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "inflow_statistics_manifest.json").write_text(
        Path(statistics["manifest_path"]).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    qc = {
        "status": "pass",
        "train_days": len(statistics["manifest"]["train_dates"]),
        "excluded_validation_days": statistics["manifest"]["validation_dates_excluded"],
        "excluded_test_days": statistics["manifest"]["test_dates_excluded"],
        "daily_sample_count": statistics["manifest"]["daily_sample_count"],
        "hourly_sample_count": statistics["manifest"]["hourly_sample_count"],
        "scale_fallback": {
            "daily": statistics["manifest"]["normalization"]["daily_scale_fallback"],
            "hourly": statistics["manifest"]["normalization"]["hourly_scale_fallback"],
        },
        "shared_node_mapping": len(set(statistics["manifest"]["dataset_node_mapping_sha256"].values())) == 1,
        "historical_strict_load": True,
    }
    (OUT / "inflow_statistics_qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"groups": rows, "historical": historical}, indent=2))


if __name__ == "__main__":
    main()
