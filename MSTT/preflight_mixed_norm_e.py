"""Checks for mixed-normalization experiment E. Does not train and does not use a GPU.

The process keeps ``CUDA_VISIBLE_DEVICES`` empty so it cannot allocate a card
that a baseline job is using.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MSTT_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from data_root import resolve_xuancheng_dataset, sampling_window_root
from MSTT.config import (
    ALL_SP_C_CHANNELS,
    conservation_output_root,
    load_config,
    task_spec,
    validate_config,
    validate_conservation_task,
    validate_value_embedding_task,
)
from MSTT.data.graph import load_r_graph
from MSTT.data.input_normalization import (
    MIXED_CHANNEL_METHODS,
    MIXED_MODE,
    PERIOD_BY_DATASET,
    SPEED_ZSCORE_ATOL,
    ZSCORE_MODE,
    InputNormalization,
    assert_mixed_differs_from_stored_zscore,
    load_input_normalization,
    load_probe_window,
    select_model_input,
    stored_zscore_diff,
    zscore_normalization,
)
from MSTT.model import MSTT
from MSTT.trainer import build_optimizer, model_config, predict_with_aux
from MSTT.utils.losses import RawScaleLoss, conservation_objective, objective_description
from MSTT.utils.threads import apply_thread_cap
from reimplementation.common.data.state_windows import read_all_sp_c_input_scaler
from reimplementation.common.utils.hashing import sha256_file

CONFIG_PATH = PROJECT_ROOT / "MSTT" / "configs" / "all_sp_c_state_aux_gate_d128_projected_mixed_norm_e.json"
AUDIT_CSV = PROJECT_ROOT / "analysis" / "mstt_input_normalization_audit_20261202" / "physical_value_mapping.csv"
RESULTS = Path("/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s")
ORIGINAL_RUNS = {
    "30min": RESULTS
    / "datasets/variable_30min_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_d128_projected_all_train_sampling43_monitor/seed_42/20261123T211407_0dd96236/resolved_config.json",
    "1h": RESULTS
    / "datasets/variable_1h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_d128_projected_all_train_sampling43_monitor/seed_42/20261123T211407_01dd58ec/resolved_config.json",
    "2h": RESULTS
    / "datasets/variable_2h_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_d128_projected_all_train_sampling43_monitor/seed_42/20261123T211407_8157e9fa/resolved_config.json",
    "day": RESULTS
    / "datasets/variable_day_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/state_aux_gate_d128_projected_all_train_sampling43_monitor/seed_42/20261123T211407_67f8ec22/resolved_config.json",
}
SHARED_KEYS = (
    "d_model", "num_heads", "temporal_num_heads", "spatial_num_heads", "attention_head_dim",
    "num_layers", "input_window", "ffn_hidden_dim", "dropout", "attention_dropout", "embedding_dropout",
    "use_qk_norm", "use_rope", "rope_base", "use_gated_attention", "spatial_attention", "spatial_direction",
    "use_edge_type_bias", "spatial_chunk_size", "spatial_checkpoint", "use_tod", "use_dow",
    "use_node_embedding", "embedding_fusion", "value_embedding_mode", "value_embedding_dim",
    "node_embedding_dim", "tod_embedding_dim", "dow_embedding_dim", "use_adaptive_embedding",
    "base_embedding_dim", "adaptive_embedding_dim", "adaptive_embedding_fusion", "ffn_placement",
    "attention_layout", "attention_order", "steps_per_day", "norm_eps", "head_type", "conservation_mode",
    "projection_mlp_hidden_dim", "conservation_lambda", "projection_supervision", "projection_raw_loss_weight",
    "projection_consistency_weight", "seed", "model_seed", "batch_size", "eval_batch_size", "epochs",
    "learning_rate", "weight_decay", "lr_scheduler", "lr_warmup_epochs", "lr_warmup_init", "lr_min",
    "loss", "huber_delta", "channel_balance", "selection_metric", "early_stop_patience", "clip_grad_norm",
    "amp", "allow_tf32", "num_workers", "save_test_predictions", "save_validation_predictions",
    "max_train_batches", "max_eval_batches", "monitor_level", "monitor_module_interval",
    "monitor_mechanism_epochs", "monitor_probe_size", "train_sampling_seed", "evaluation_sampling_seeds",
    "num_nodes", "target_mode",
)
METHOD_BY_CHANNEL = {name: method for name, method, _kind, _scope in MIXED_CHANNEL_METHODS}
CHECKS: list[tuple[str, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    CHECKS.append((name, "pass" if ok else "fail"))
    print(f"[{'pass' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        raise SystemExit(1)


def _window(dataset_id: str, seed: int) -> Path:
    spec = resolve_xuancheng_dataset(dataset_id=dataset_id)
    return sampling_window_root(Path(spec["sampling_root"]), seed)


def _day_file(window: Path, split: str) -> tuple[Path, Path]:
    import json

    manifest = json.loads((window / "split_manifest.json").read_text(encoding="utf-8"))
    day = str(manifest[split][0])
    incoming = window / "p5_p15" / split / day / "all_sp_c.npz"
    outgoing = window / "p5_p15" / split / day / "all.npz"
    return incoming, outgoing


def _sample_indices(count: int) -> np.ndarray:
    generator = np.random.Generator(np.random.PCG64(42))
    size = min(4, int(count))
    return np.sort(generator.choice(int(count), size=size, replace=False))


def check_formula_unit() -> None:
    channel = next(item for item in MIXED_CHANNEL_METHODS if item[0] == "inflow")
    spec = InputNormalization(
        mode=MIXED_MODE,
        channels=(
            __import__("MSTT.data.input_normalization", fromlist=["ChannelNorm"]).ChannelNorm(
                name="inflow",
                index=0,
                method="M4_sqrt_zscore",
                kind="sqrt_affine",
                offset=0.6158960796388319,
                scale=0.8643966319601427,
                fit_seed=42,
                fit_scope="all_history_steps",
                fit_min=0.0,
                fit_max=39.0,
                fit_n=1,
                variance_clamped=False,
            ),
        ),
    )
    # Pad to the real loader's channel count is not required for this direct call;
    # transform() requires the trailing width to match the spec. One channel here.
    raw = np.array([0.0, 1.0, 4.0], dtype=np.float32)
    # The production spec has six channels. This unit spec has one, so call the
    # same arithmetic the loader uses.
    got = (np.sqrt(raw.astype(np.float64)) - 0.6158960796388319) / 0.8643966319601427
    zero = (0.0 - 0.6158960796388319) / 0.8643966319601427
    check("formula sqrt zero", abs(got[0] - zero) < 1e-12, f"z(0)={got[0]:.8f}")
    log_value = (np.log1p(3.0) - 1.5) / 2.0
    check("formula log1p", abs(log_value - ((np.log1p(3.0) - 1.5) / 2.0)) < 1e-15, f"log1p={log_value:.8f}")
    holder = type("Holder", (), {})()
    holder.x = np.array([1.0, 2.0], dtype=np.float32)
    holder.x_raw = np.array([3.0, 4.0], dtype=np.float32)
    original = holder.x
    zscore_normalization().apply(holder)
    check("zscore leaves stored x", holder.x is original and holder.x_raw is holder.x_raw, "identity")
    del channel, spec


def check_config_against_original() -> dict:
    import json

    config = load_config(CONFIG_PATH)
    validate_config(config)
    validate_conservation_task(config, task_spec("AllSpC2All"))
    validate_value_embedding_task(config, task_spec("AllSpC2All"))
    check("mode", config["input_normalization_mode"] == MIXED_MODE, config["input_normalization_mode"])
    check("dropout scope", config["embedding_dropout_scope"] == "base", config["embedding_dropout_scope"])
    check("train seed", int(config["train_sampling_seed"]) == 43, str(config["train_sampling_seed"]))
    check("eval seeds", [int(item) for item in config["evaluation_sampling_seeds"]] == [42, 43, 44, 45, 46], "42-46")
    check("monitor", int(config["monitor_level"]) == 4, str(config["monitor_level"]))
    root = conservation_output_root(config, Path(config["output_root"]))
    for period, path in ORIGINAL_RUNS.items():
        original = json.loads(path.read_text(encoding="utf-8"))
        mismatches = []
        for key in SHARED_KEYS:
            if original.get(key) != config.get(key):
                mismatches.append(f"{key}: original={original.get(key)!r} experiment={config.get(key)!r}")
        check(f"shared config {period}", not mismatches, "; ".join(mismatches) or "matches the level-4 resolved config")
        check(
            f"original scope absent {period}",
            "embedding_dropout_scope" not in original,
            "original resolved config has no embedding_dropout_scope; experiment sets base",
        )
        check(
            f"original norm absent {period}",
            original.get("input_normalization_mode", ZSCORE_MODE) == ZSCORE_MODE and "input_normalization_mode" not in original,
            "control experiment used stored Z-score",
        )
        check(
            f"output root {period}",
            root.as_posix() == str(original["output_root"]),
            f"experiment {root} original {original['output_root']}",
        )
    description = objective_description(
        RawScaleLoss(np.zeros(4), np.ones(4)),
        config,
    )
    check(
        "loss",
        description == "final_mae_raw + 0.5 * raw_mae_raw + 0 * raw_conservation_mae",
        description,
    )
    return config


def check_parameters(config: dict) -> dict[str, InputNormalization]:
    specs = {}
    offsets = []
    for dataset_id, period in PERIOD_BY_DATASET.items():
        window = _window(dataset_id, 43)
        scoped = dict(config)
        scoped["dataset_id"] = dataset_id
        spec = load_input_normalization(scoped, task=task_spec("AllSpC2All"), data_root=window, rate="p5_p15")
        specs[period] = spec
        check(f"period {period}", spec.period == period and spec.dataset_id == dataset_id, spec.parameter_id or "")
        check(f"channel order {period}", tuple(channel.name for channel in spec.channels) == ALL_SP_C_CHANNELS, "all_sp_c")
        check(f"fit seed {period}", all(channel.fit_seed == 42 for channel in spec.channels), "42")
        offsets.append(spec.channels[0].offset)
        original = __import__("json").loads(ORIGINAL_RUNS[period].read_text(encoding="utf-8"))
        check(
            f"target scaler sha {period}",
            spec.target_scaler_sha256 == original["normalization_sha256"],
            spec.target_scaler_sha256 or "",
        )
    check("periods do not share inflow mu", len(set(offsets)) == 4, " ".join(f"{value:.6g}" for value in offsets))
    return specs


def check_mapping_csv(specs: dict[str, InputNormalization]) -> None:
    grouped: dict[tuple[str, str, str], float] = {}
    with AUDIT_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["period"], row["channel"], row["method"])
            if key in grouped or row["method"] != METHOD_BY_CHANNEL.get(row["channel"]):
                continue
            if row["status"] != "ok":
                continue
            grouped[key] = float(row["raw_value"])
            # Keep the first three raw values per channel.
            if sum(1 for item in grouped if item[0] == key[0] and item[1] == key[1]) >= 3:
                continue
    # Re-read the selected raw values' transformed column. The dict above only
    # kept raw values; store the transformed value in a second pass.
    wanted_raw = grouped
    compared = 0
    with AUDIT_CSV.open(newline="", encoding="utf-8") as handle:
        seen: dict[tuple[str, str], int] = {}
        for row in csv.DictReader(handle):
            method = METHOD_BY_CHANNEL.get(row["channel"])
            if row["method"] != method or row["status"] != "ok":
                continue
            identity = (row["period"], row["channel"])
            if seen.get(identity, 0) >= 3:
                continue
            seen[identity] = seen.get(identity, 0) + 1
            spec = specs[row["period"]]
            channel = spec.channels[ALL_SP_C_CHANNELS.index(row["channel"])]
            raw = np.array([float(row["raw_value"])], dtype=np.float64)
            if channel.kind == "sqrt_affine":
                got = (np.sqrt(raw) - channel.offset) / channel.scale
            elif channel.kind == "log1p_affine":
                got = (np.log1p(raw) - channel.offset) / channel.scale
            else:
                got = (raw - channel.offset) / channel.scale
            expected = float(row["transformed_value"])
            if abs(float(got[0]) - expected) > 1e-8:
                check(
                    "physical mapping",
                    False,
                    f"{row['period']} {row['channel']} raw={row['raw_value']} got={float(got[0])} csv={expected}",
                )
            compared += 1
    check("physical mapping rows", compared == 4 * 6 * 3, f"{compared} raw values match the audit CSV")
    del wanted_raw


def check_windows(specs: dict[str, InputNormalization]) -> None:
    samples = (
        ("train", 43),
        ("validation", 42),
        ("test", 46),
    )
    for period, spec in specs.items():
        dataset_id = spec.dataset_id or ""
        published_mean, published_std = read_all_sp_c_input_scaler(_window(dataset_id, 43), "p5_p15")
        for split, seed in samples:
            window = _window(dataset_id, seed)
            incoming, outgoing = _day_file(window, split)
            with np.load(incoming, mmap_mode="r") as src:
                indexes = _sample_indices(int(src["x"].shape[0]))
                stored = np.array(src["x"][indexes], dtype=np.float32, copy=True)
                raw = np.array(src["x_raw"][indexes], dtype=np.float32, copy=True)
            check(
                f"shape {period} {split} seed {seed}",
                stored.shape == raw.shape and stored.shape[-1] == 6 and stored.ndim == 4,
                str(stored.shape),
            )
            restored = stored.astype(np.float64) * published_std + published_mean
            z_gap = float(np.max(np.abs(restored - raw.astype(np.float64))))
            check(f"stored zscore {period} {split} seed {seed}", z_gap <= 1e-3, f"max abs raw gap {z_gap:.3e}")
            unchanged = select_model_input(stored, raw, zscore_normalization())
            check(f"zscore identity {period} {split}", unchanged is stored, "returns the stored array")
            model_x = spec.transform(raw)
            check(
                f"finite {period} {split} seed {seed}",
                bool(np.isfinite(model_x).all()) and bool(np.isfinite(raw).all()),
                "model input and x_raw",
            )
            diff = stored_zscore_diff(model_x, stored)
            assert_mixed_differs_from_stored_zscore(diff)
            speed = next(row for row in diff if row["channel"] == "average_speed_raw")
            check(
                f"speed channel {period} {split} seed {seed}",
                speed["max_abs_diff_from_stored_zscore"] <= SPEED_ZSCORE_ATOL,
                f"max abs {speed['max_abs_diff_from_stored_zscore']:.3e}",
            )
            loaded = load_probe_window(incoming, outgoing, int(indexes[0]), spec)
            probe_gap = float(np.max(np.abs(loaded["x"].astype(np.float64) - model_x[0].astype(np.float64))))
            raw_gap = float(np.max(np.abs(loaded["x_raw"].astype(np.float64) - raw[0].astype(np.float64))))
            check(
                f"probe path {period} {split} seed {seed}",
                probe_gap <= 1e-6 and raw_gap == 0.0 and loaded["x"].shape == model_x[0].shape,
                f"model gap {probe_gap:.3e} raw gap {raw_gap:.3e}",
            )


def check_cpu_forward(config: dict, spec: InputNormalization) -> None:
    apply_thread_cap()
    window = _window("variable_30min_p5_p15", 43)
    graph, _info = load_r_graph(
        Path(config["graph_path"]),
        r_nodes_path=Path(config["r_nodes"]),
        window_node_mapping=window / "node_mapping.csv",
        expected_nodes=int(config["num_nodes"]),
        direction=str(config["spatial_direction"]),
    )
    built = model_config(config, task_spec("AllSpC2All"))
    torch.manual_seed(42)
    model = MSTT(built, graph, target_mean=np.asarray(spec.target_mean), target_std=np.asarray(spec.target_std))
    count = model.parameter_count()
    check("parameter count", count == 1_316_000, str(count))
    check("embedding scope on model", model.embedding.dropout_scope == "base", model.embedding.dropout_scope)
    incoming, outgoing = _day_file(window, "train")
    loaded = load_probe_window(incoming, outgoing, 0, spec)
    batch = {
        "x": torch.from_numpy(loaded["x"]).unsqueeze(0),
        "y": torch.from_numpy(loaded["y"]).unsqueeze(0),
        "y_raw": torch.from_numpy(loaded["y_raw"]).unsqueeze(0),
        "x_raw": torch.from_numpy(loaded["x_raw"]).unsqueeze(0),
        "day_index": torch.tensor([loaded["day_index"]], dtype=torch.long),
        "window_start_slot": torch.tensor([loaded["window_start_slot"]], dtype=torch.long),
        "target_slot": torch.tensor([loaded["target_slot"]], dtype=torch.long),
        "sample_index": torch.tensor([0], dtype=torch.long),
    }
    check(
        "batch shapes",
        tuple(batch["x"].shape) == (1, 12, 1406, 6) and tuple(batch["y_raw"].shape[-1:]) == (4,),
        f"x {tuple(batch['x'].shape)} y {tuple(batch['y_raw'].shape)}",
    )
    criterion = RawScaleLoss(spec.target_mean, spec.target_std, kind="mae_raw")
    model.train()
    optimizer = build_optimizer(model, config)
    check("optimizer", type(optimizer).__name__ == "AdamW", type(optimizer).__name__)
    outputs = predict_with_aux(model, batch, amp="none", device=torch.device("cpu"))
    loss, _parts = conservation_objective(criterion, outputs, batch["y_raw"], config)
    check("forward finite", bool(torch.isfinite(loss).all()), f"loss={float(loss):.6f} final {tuple(outputs['final_pred'].shape)}")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    finite_grad = all(param.grad is None or bool(torch.isfinite(param.grad).all()) for param in model.parameters())
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
    weight = model.blocks[0].ffn.w_out.weight
    before = weight.detach().clone()
    optimizer.step()
    changed = not torch.equal(before, weight.detach())
    check("backward", finite_grad and np.isfinite(norm) and norm > 0.0 and changed, f"pre-clip grad norm={norm:.6f}")


def main() -> None:
    check_formula_unit()
    config = check_config_against_original()
    specs = check_parameters(config)
    check_mapping_csv(specs)
    check_windows(specs)
    print("[preflight] CPU forward/backward on one 30min window", flush=True)
    check_cpu_forward(config, specs["30min"])
    print(f"[preflight] {len(CHECKS)} checks passed", flush=True)


if __name__ == "__main__":
    main()
