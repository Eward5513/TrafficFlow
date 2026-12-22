"""Score frozen adaptive-table interventions and adaptive gradients.

Each intervention is built from the original table and installed on a fresh
copy of that table. The checkpoint file is not rewritten.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import interventions as iv
from decomposition import reconstruct_time_rank, two_factor
from evaluate_intervention import (
    adaptive_table,
    build_run,
    cache_loaders,
    checkpoint_fingerprint,
    install_table,
    load_model,
    run_directory,
    score_split,
    state_sha,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch, evidence
CACHE = scratch("mstt_adaptive_embedding_deep_audit") / "cache"
RUNS = {
    "30min": "20261117T144759_1e0955e2",
    "1h": "20261117T144759_4361df93",
    "2h": "20261117T144759_12c97223",
    "day": "20261117T144759_c9a19f09",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", required=True, choices=tuple(RUNS))
    parser.add_argument("--device", required=True)
    parser.add_argument("--split", default="test", choices=("test", "validation"))
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--limit-batches", type=int, default=None)
    parser.add_argument("--suite", default="core", choices=("core", "screen", "both"))
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gradients-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    return parser.parse_args()


def load_context(period: str) -> dict:
    decile = np.load(CACHE / "flow_decile.npy")
    cluster = np.load(CACHE / "scale_cluster.npy")
    profile = np.load(CACHE / "train_inflow_profile.npy")
    adjacency = np.load(CACHE / "adjacency.npy")
    stats = list(__import__("csv").DictReader(open(evidence("analysis/mstt_road_pattern_nid_audit/road_statistics.csv"), encoding="utf-8")))
    inflow = np.asarray([float(row["mean"]) for row in stats if row["channel"] == "inflow"])
    spread = np.asarray([float(row["std"]) for row in stats if row["channel"] == "inflow"])
    direction_path = CACHE / f"flow_direction_{period}.npy"
    direction = np.load(direction_path) if direction_path.is_file() else None
    stats_tables = {}
    for path in CACHE.glob(f"A_stat_{period}_*.npy"):
        stats_tables[path.stem.removeprefix(f"A_stat_{period}_")] = np.load(path)
    return {
        "decile": decile,
        "cluster": cluster,
        "profile": profile,
        "adjacency": adjacency,
        "inflow": inflow,
        "spread": spread,
        "direction": direction,
        "stats": stats_tables,
    }


def build_tables(table: np.ndarray, ctx: dict, suite: str) -> list[dict]:
    jobs = []

    def add(name: str, values: np.ndarray, **meta):
        jobs.append({"name": name, "table": np.asarray(values, dtype=np.float64), **meta})

    if suite == "screen":
        for component in ("A", "B", "C", "S", "R"):
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
                add(f"scale_{component}_{alpha}", iv.scaled(table, component, alpha), family="scaling", alpha=alpha, component=component)
        filler = iv.replace_parts(table, {"G", "B"})
        groups = {
            "low_flow": np.nonzero(ctx["decile"] <= 1)[0],
            "mid_flow": np.nonzero((ctx["decile"] >= 4) & (ctx["decile"] <= 5))[0],
            "high_flow": np.nonzero(ctx["decile"] >= 8)[0],
            "high_volatility": np.nonzero(ctx["spread"] >= np.quantile(ctx["spread"], 0.9))[0],
            "low_volatility": np.nonzero(ctx["spread"] <= np.quantile(ctx["spread"], 0.1))[0],
        }
        for name, roads in groups.items():
            add(f"local_{name}", iv.replace_selected_roads(table, roads, filler), family="local", road_count=int(roads.size))
            for seed in range(5):
                pick = np.random.default_rng(5000 + seed).choice(table.shape[1], size=roads.size, replace=False)
                add(f"local_random_like_{name}_seed_{seed}", iv.replace_selected_roads(table, pick, filler), family="local", road_count=int(pick.size), seed=seed)
        return jobs

    add("identity", table, family="identity")
    add("anova_reconstruct", iv.replace_parts(table, {"G", "A", "B", "C"}), family="identity")
    add("zero", iv.zero_like(table), family="ablation")
    add("static_S", iv.static_only(table), family="ablation")
    add("residual_R", iv.residual_only(table), family="ablation")
    add("global_G", iv.global_only(table), family="ablation")
    add("static_S_rms", iv.matched(iv.static_only(table), table), family="ablation")
    add("residual_R_rms", iv.matched(iv.residual_only(table), table), family="ablation")
    for keep, name in (
        ({"G", "A"}, "G_A"),
        ({"G", "B"}, "G_B"),
        ({"G", "C"}, "G_C"),
        ({"G", "A", "B"}, "G_A_B"),
        ({"G", "A", "C"}, "G_A_C"),
        ({"G", "B", "C"}, "G_B_C"),
    ):
        add(name, iv.replace_parts(table, keep), family="anova")
    for name in ("A", "B", "C", "G"):
        add(f"remove_{name}", iv.remove_part(table, name), family="anova")
    add("time_reverse", iv.reverse_time(table), family="time_permutation")
    for shift in (1, 3, 6):
        add(f"time_shift_{shift}", iv.roll_time(table, shift), family="time_permutation")
    parts = two_factor(table)
    reversed_c = dict(parts)
    reversed_c["C"] = parts["C"][::-1].copy()
    from decomposition import broadcast_parts

    broadcast = broadcast_parts(reversed_c, table.shape)
    add("time_reverse_C_only", broadcast["G"] + broadcast["A"] + broadcast["B"] + broadcast["C"], family="time_permutation")
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        order = rng.permutation(table.shape[0])
        add(f"time_global_perm_seed_{seed}", iv.permute_time_global(table, order), family="time_permutation", seed=seed, order=order.tolist())
        orders = np.stack([rng.permutation(table.shape[0]) for _ in range(table.shape[1])])
        add(f"time_per_road_perm_seed_{seed}", iv.permute_time_per_road(table, orders), family="time_permutation", seed=seed)
        assignment = rng.permutation(table.shape[1])
        add(
            f"road_global_perm_seed_{seed}",
            iv.permute_roads(table, assignment),
            family="road_permutation",
            seed=seed,
            moved_fraction=float(np.mean(assignment != np.arange(table.shape[1]))),
        )
        grouped = iv.grouped_road_permutation(ctx["decile"], np.random.default_rng(2000 + seed))
        add(
            f"road_within_decile_seed_{seed}",
            iv.permute_roads(table, grouped),
            family="road_permutation",
            seed=seed,
            moved_fraction=float(np.mean(grouped != np.arange(table.shape[1]))),
        )
        clustered = iv.grouped_road_permutation(ctx["cluster"], np.random.default_rng(3000 + seed))
        add(
            f"road_within_scale_cluster_seed_{seed}",
            iv.permute_roads(table, clustered),
            family="road_permutation",
            seed=seed,
            moved_fraction=float(np.mean(clustered != np.arange(table.shape[1]))),
        )
    paired = iv.extreme_flow_pairing(ctx["inflow"])
    add(
        "road_extreme_flow_pairs",
        iv.permute_roads(table, paired),
        family="road_permutation",
        moved_fraction=float(np.mean(paired != np.arange(table.shape[1]))),
    )
    for rank in (1, 2, 4, 8, 16, 32, 48, 64):
        add(f"feature_rank_{rank}", iv.feature_low_rank(table, rank, mode="top_variance"), family="low_rank", rank=rank)
    for rank in (8, 16):
        add(f"feature_low_variance_{rank}", iv.feature_low_rank(table, rank, mode="low_variance"), family="low_rank", rank=rank)
        for seed in range(5):
            add(
                f"feature_random_{rank}_seed_{seed}",
                iv.feature_low_rank(table, rank, mode="random", rng=np.random.default_rng(4000 + 10 * rank + seed)),
                family="low_rank",
                rank=rank,
                seed=seed,
            )
    if ctx["direction"] is not None:
        for rank in (1, 4, 8):
            add(f"feature_flow_{rank}", iv.feature_low_rank(table, rank, mode="flow", flow_direction=ctx["direction"]), family="low_rank", rank=rank)
    for rank in (1, 2, 3, 4, 6, 12):
        add(f"time_rank_{rank}", reconstruct_time_rank(table, rank), family="low_rank", rank=rank)
    for rank in (1, 4, 8, 16):
        add(f"compress_A_{rank}", iv.compress_component(table, "A", rank), family="low_rank", rank=rank)
        add(f"compress_C_{rank}", iv.compress_component(table, "C", rank), family="low_rank", rank=rank)
    for name, replacement in ctx["stats"].items():
        add(f"replace_A_{name}", iv.with_road_component(table, replacement), family="statistics")
        add(
            f"replace_A_residual_{name}",
            iv.with_road_component(table, two_factor(table)["A"] - replacement),
            family="statistics",
        )
    if suite == "both":
        jobs.extend(build_tables(table, ctx, "screen"))
    return jobs


def limited(loader, limit: int | None):
    if limit is None:
        return loader
    import itertools

    return itertools.islice(loader, int(limit))


def attention_probe(model, batch) -> dict[str, float]:
    from MSTT.data.dataset import time_features

    model.eval()
    moved = {key: value.to(next(model.parameters()).device) if torch.is_tensor(value) else value for key, value in batch.items()}
    tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
    with torch.no_grad():
        base = model.embedding(moved["x"], tod, dow)
        hidden = model.adaptive(base)
        block = model.blocks[0]
        normed = block.temporal_norm(hidden)
        temporal = block.temporal
        batch_size, steps, nodes, width = normed.shape
        sequence = normed.permute(0, 2, 1, 3).reshape(batch_size * nodes, steps, width)
        qkv = temporal.qkv(sequence).view(batch_size * nodes, steps, 3, temporal.num_heads, temporal.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if temporal.q_norm is not None:
            q = temporal.q_norm(q)
            k = temporal.k_norm(k)
        if temporal.rope is not None:
            q, k = temporal.rope(q, k)
        scale = temporal.head_dim ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        weights = torch.softmax(scores, dim=-1)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1).mean()
        spatial = block.spatial
        spatial_in = block.spatial_norm(hidden + block.dropout(block.temporal(normed)))
        query_roads = torch.arange(0, nodes, max(1, nodes // 32), device=spatial_in.device)[:32]
        flat = spatial.qkv(spatial_in).view(batch_size * steps, nodes, 3, spatial.num_heads, spatial.head_dim)
        q_s = flat[:, query_roads, 0].permute(0, 2, 1, 3)
        k_s = flat[:, :, 1].permute(0, 2, 1, 3)
        if spatial.q_norm is not None:
            q_s = spatial.q_norm(q_s)
            k_s = spatial.k_norm(k_s)
        spatial_scores = torch.matmul(q_s, k_s.transpose(-2, -1)) * (spatial.head_dim ** -0.5)
        spatial_weights = torch.softmax(spatial_scores, dim=-1)
        spatial_entropy = -(spatial_weights * spatial_weights.clamp_min(1e-12).log()).sum(dim=-1).mean()
        slices = {"value": (0, 32), "node": (32, 48), "tod": (48, 56), "dow": (56, 64), "adaptive": (64, 128)}
        weight = temporal.qkv.weight.detach()
        report = {
            "temporal_attention_entropy": float(entropy),
            "spatial_attention_entropy_sampled_queries": float(spatial_entropy),
            "qkv_output_rms": float(qkv.float().square().mean().sqrt()),
            "pre_norm_rms": float(hidden.float().square().mean().sqrt()),
        }
        total_weight = float(weight.float().square().sum())
        for name, (start, stop) in slices.items():
            report[f"pre_norm_{name}_rms"] = float(hidden[..., start:stop].float().square().mean().sqrt())
            report[f"qkv_weight_energy_share_{name}"] = float(weight[:, start:stop].float().square().sum() / total_weight)
        return report


def apply_road_mask(error: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """Keep roads on axis -2 of ``[B, 1, N, C]``. The last axis stays the four states.

    ``error[..., chosen]`` would index the channel axis and is rejected. The
    mask must be a length-N boolean tensor on the same device as ``error``.
    """
    if error.ndim != 4 or int(error.shape[-1]) != 4:
        raise RuntimeError(f"prediction error must be [B, 1, N, 4], got {tuple(error.shape)}")
    if chosen.ndim != 1 or int(chosen.numel()) != int(error.shape[-2]):
        raise RuntimeError(
            f"road mask length {tuple(chosen.shape)} does not match road axis {int(error.shape[-2])}"
        )
    if chosen.dtype != torch.bool:
        raise RuntimeError(f"road mask dtype must be bool, got {chosen.dtype}")
    if chosen.device != error.device:
        chosen = chosen.to(device=error.device)
    selected = error[..., chosen, :]
    if selected.ndim != 4 or int(selected.shape[-1]) != 4 or int(selected.shape[-2]) != int(chosen.sum()):
        raise RuntimeError(f"masked error shape {tuple(selected.shape)} lost the state axis")
    return selected


def gradient_rows(model, run, loader, decile: np.ndarray, spread: np.ndarray, n_batches: int = 4) -> list[dict]:
    from MSTT.utils.losses import conservation_objective

    before = adaptive_table(model)
    parameter = model.adaptive.adaptive_embedding
    for tensor in model.parameters():
        tensor.requires_grad_(False)
    parameter.requires_grad_(True)
    model.eval()
    high = decile >= 8
    low = decile <= 1
    mid = (decile >= 4) & (decile <= 5)
    volatile = spread >= np.quantile(spread, 0.9)
    quiet = spread <= np.quantile(spread, 0.1)
    rows = []
    device = run.device
    for step, batch in enumerate(loader):
        if step >= n_batches:
            break
        moved = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        outputs = predict_outputs(model, moved)
        target = moved["y_raw"]
        losses = {"training_objective": conservation_objective(run.criterion, outputs, target, run.config)[0]}
        physical = run.criterion.denormalize(outputs["final_pred"])
        error = (physical - target).abs()
        for index, name in enumerate(("inflow", "outflow", "accumulation_start", "accumulation_end")):
            losses[f"{name}_mae"] = error[..., index].mean()
        masks = {"all": None, "high_flow": high, "low_flow": low, "mid_flow": mid, "high_volatility": volatile, "low_volatility": quiet}
        for loss_name, loss in losses.items():
            if loss_name != "inflow_mae":
                model.zero_grad(set_to_none=True)
                loss.backward(retain_graph=True)
                grad = parameter.grad.detach()
                rows.append(gradient_record(step, loss_name, "all", grad, parameter.detach()))
                parameter.grad = None
                continue
            for mask_name, mask in masks.items():
                model.zero_grad(set_to_none=True)
                if mask is None:
                    term = error[..., 0].mean()
                else:
                    chosen = torch.as_tensor(np.asarray(mask, dtype=bool), device=error.device)
                    term = apply_road_mask(error, chosen)[..., 0].mean()
                term.backward(retain_graph=True)
                rows.append(gradient_record(step, "inflow_mae", mask_name, parameter.grad.detach(), parameter.detach()))
                parameter.grad = None
    parameter.requires_grad_(False)
    after = adaptive_table(model)
    if float(np.max(np.abs(after - before))) != 0.0:
        raise RuntimeError("gradient probing changed the adaptive table")
    return rows


def predict_outputs(model, batch):
    from MSTT.data.dataset import time_features
    from MSTT.trainer import predict_with_aux

    return predict_with_aux(model, batch, amp="none", device=next(model.parameters()).device)


def gradient_record(step: int, loss_name: str, mask_name: str, grad: torch.Tensor, weight: torch.Tensor) -> dict:
    grad64 = grad.double()
    weight64 = weight.double()
    product = grad64 * weight64
    def rms(values, axis):
        return values.square().mean(axis=axis).sqrt().cpu().numpy()
    return {
        "batch_index": step,
        "loss": loss_name,
        "mask": mask_name,
        "grad_rms": float(grad64.square().mean().sqrt()),
        "product_rms": float(product.square().mean().sqrt()),
        "time_grad_rms": [float(value) for value in rms(grad64, axis=(1, 2))],
        "dimension_grad_rms": [float(value) for value in rms(grad64, axis=(0, 1))],
        "component_cosine": component_cosine(grad64, weight64),
    }


def component_cosine(grad: torch.Tensor, weight: torch.Tensor) -> dict[str, float]:
    parts = two_factor(weight.detach().cpu().numpy())
    from decomposition import broadcast_parts

    broadcast = broadcast_parts(parts, tuple(weight.shape))
    out = {}
    # Both tensors are the full [T, N, D] adaptive table. This is not a
    # comparison between a road vector and a road-time error tensor.
    if tuple(grad.shape) != tuple(weight.shape):
        raise RuntimeError(f"gradient {tuple(grad.shape)} and parameter {tuple(weight.shape)} differ")
    flat_grad = grad.detach().cpu().numpy().ravel()
    for name, values in broadcast.items():
        if tuple(values.shape) != tuple(grad.shape):
            raise RuntimeError(f"{name} component {values.shape} is not aligned with the gradient")
        flat = values.ravel()
        denom = float(np.linalg.norm(flat_grad) * np.linalg.norm(flat))
        out[name] = float(np.dot(flat_grad, flat) / denom) if denom else float("nan")
    return out


def shared_gradient_cosine(model, run, batch, masks: dict[str, np.ndarray]) -> list[dict]:
    """Cosine of shared-module gradients. Adaptive road slices are not used as the conflict test."""
    from MSTT.utils.losses import conservation_objective

    device = run.device
    moved = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    modules = {
        "value_mlp": [tensor for name, tensor in model.named_parameters() if name.startswith("embedding.value_mlps")],
        "temporal": [tensor for name, tensor in model.named_parameters() if name.startswith("blocks.0.temporal")],
        "spatial": [tensor for name, tensor in model.named_parameters() if name.startswith("blocks.0.spatial")],
        "ffn": [tensor for name, tensor in model.named_parameters() if name.startswith("blocks.0.ffn")],
        "head": [tensor for name, tensor in model.named_parameters() if name.startswith("head.")],
    }
    for tensor in model.parameters():
        tensor.requires_grad_(False)
    for group in modules.values():
        for tensor in group:
            tensor.requires_grad_(True)
    stored = {}
    outputs = predict_outputs(model, moved)
    target = moved["y_raw"]
    physical = run.criterion.denormalize(outputs["final_pred"])
    error = (physical - target).abs()
    for mask_name, mask in masks.items():
        model.zero_grad(set_to_none=True)
        if mask is None:
            term = conservation_objective(run.criterion, outputs, target, run.config)[0]
        else:
            chosen = torch.as_tensor(np.asarray(mask, dtype=bool), device=error.device)
            term = apply_road_mask(error, chosen).mean()
        term.backward(retain_graph=True)
        stored[mask_name] = {
            name: torch.cat([tensor.grad.detach().reshape(-1) for tensor in group]).cpu()
            for name, group in modules.items()
        }
    for tensor in model.parameters():
        tensor.requires_grad_(False)
        tensor.grad = None
    rows = []
    names = [name for name in stored if name != "all"]
    for module_name in modules:
        reference = stored["all"][module_name]
        for other in names:
            left = reference.double()
            right = stored[other][module_name].double()
            denom = float(left.norm() * right.norm())
            cosine = float(torch.dot(left, right) / denom) if denom else float("nan")
            rows.append({"module": module_name, "mask": other, "cosine_with_all": cosine, "negative": cosine < 0})
    return rows


def completed_names(path: Path) -> set[str]:
    """Names already stored as complete JSON lines. A trailing partial line is ignored."""
    if not path.is_file():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            done.add(json.loads(line)["name"])
        except json.JSONDecodeError:
            continue
    return done


def main():
    args = parse_args()
    if args.report_only:
        from write_stage_report import main as write_report

        write_report()
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    run_dir = run_directory(args.period, RUNS[args.period])
    checkpoint_path = run_dir / "best_checkpoint.pt"
    fingerprint = checkpoint_fingerprint(checkpoint_path)
    ctx = load_context(args.period)
    run = build_run(run_dir, args.device, (args.split,))
    model, checkpoint = load_model(run, checkpoint_path)
    original = adaptive_table(model)
    signature = state_sha(model)
    if args.gradients_only:
        run_gradients(
            model, run, run_dir, args, ctx, original, signature, fingerprint, cache_loaders(run, args.split)
        )
        return
    loaders = cache_loaders(run, args.split)
    smoke = "" if args.limit_batches is None else "_smoke"
    output = CACHE / f"{args.period}_{args.split}_{args.suite}{smoke}.jsonl"
    # Existing lines are kept. A rerun, with or without --resume, skips names already written.
    done = completed_names(output)
    if done:
        print(f"resume {args.period}: {len(done)} completed interventions left in place", flush=True)
    jobs = [job for job in build_tables(original, ctx, args.suite) if job["name"] not in done and job["name"] != "identity"]
    full_seeds = args.seeds is None or tuple(args.seeds) == (42, 43, 44, 45, 46)
    if not jobs and "identity" in done:
        print(f"{args.period} core interventions already complete; not rerunning them", flush=True)
    else:
        baseline = score_split(
            model, run, loaders, ctx["profile"], ctx["decile"], args.seeds, keep_pred=True, limit=args.limit_batches
        )
        baseline_pred = {row["sampling_seed"]: row.pop("pred") for row in baseline}
        if "identity" not in done:
            append_result(output, result_record("identity", "identity", args, baseline, fingerprint, signature, {}))
            done.add("identity")
        stored = json.loads((run_dir / f"{args.split}_metrics.json").read_text(encoding="utf-8"))
        ours = float(np.mean([row["metrics"]["inflow_mae"] for row in baseline]))
        gap = abs(ours - float(stored["inflow_mae"]))
        print(f"{args.period} identity inflow {ours:.8f} stored {stored['inflow_mae']:.8f} gap {gap:.3e}", flush=True)
        if args.limit_batches is None and full_seeds and gap > 1e-3:
            raise SystemExit(f"identity replay gap {gap} exceeds 1e-3")
    for index, job in enumerate(jobs, start=1):
        install_table(model, job["table"])
        if state_sha(model) != signature:
            raise RuntimeError(f"{job['name']} changed a non-adaptive parameter")
        scored = score_split(
            model,
            run,
            loaders,
            ctx["profile"],
            ctx["decile"],
            args.seeds,
            baseline_pred=baseline_pred,
            limit=args.limit_batches,
        )
        meta = {key: value for key, value in job.items() if key not in {"table"}}
        append_result(output, result_record(job["name"], job["family"], args, scored, fingerprint, signature, meta))
        install_table(model, original)
        print(f"{args.period} {index}/{len(jobs)} {job['name']} inflow {scored[0]['metrics']['inflow_mae']:.5f}", flush=True)
    if checkpoint_fingerprint(checkpoint_path) != fingerprint:
        raise RuntimeError("checkpoint file changed during the audit")
    install_table(model, original)
    if args.limit_batches is None and args.suite == "core" and args.split == "test" and full_seeds:
        run_gradients(model, run, run_dir, args, ctx, original, signature, fingerprint, loaders)
    print(f"finished {args.period} {args.suite}", flush=True)


def run_gradients(model, run, run_dir, args, ctx, original, signature, fingerprint, loaders=None):
    install_table(model, original)
    if loaders is None:
        loaders = cache_loaders(run, "validation")
    probe_batch = next(iter(loaders[0][2]))
    attention = {"original": attention_probe(model, probe_batch)}
    install_table(model, np.zeros_like(original))
    attention["zero"] = attention_probe(model, probe_batch)
    install_table(model, original)
    (CACHE / f"{args.period}_attention.json").write_text(json.dumps(attention), encoding="utf-8")
    train_run = build_run(run_dir, args.device, ("train",))
    train_loader = train_run.loaders["train"]
    gradients = gradient_rows(model, train_run, train_loader, ctx["decile"], ctx["spread"], n_batches=2)
    masks = {
        "all": None,
        "high_flow": ctx["decile"] >= 8,
        "low_flow": ctx["decile"] <= 1,
        "high_volatility": ctx["spread"] >= np.quantile(ctx["spread"], 0.9),
        "low_volatility": ctx["spread"] <= np.quantile(ctx["spread"], 0.1),
    }
    conflict = shared_gradient_cosine(model, train_run, next(iter(train_loader)), masks)
    (CACHE / f"{args.period}_gradients.json").write_text(json.dumps({"rows": gradients, "conflict": conflict}), encoding="utf-8")
    install_table(model, original)
    if state_sha(model) != signature:
        raise RuntimeError("gradient section changed non-adaptive weights")
    if checkpoint_fingerprint(run_dir / "best_checkpoint.pt") != fingerprint:
        raise RuntimeError("checkpoint file changed during gradients")
    print(f"gradients finished {args.period}", flush=True)


def append_result(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def result_record(name, family, args, scored, fingerprint, signature, meta) -> dict:
    clean = []
    for row in scored:
        clean.append({"sampling_seed": row["sampling_seed"], "metrics": row["metrics"], "groups": row["groups"]})
    safe_meta = {}
    for key, value in meta.items():
        if isinstance(value, np.ndarray):
            continue
        safe_meta[key] = value
    return {
        "name": name,
        "family": family,
        "period": args.period,
        "split": args.split,
        "checkpoint_sha256": fingerprint,
        "non_adaptive_sha256": signature,
        "meta": safe_meta,
        "seeds": clean,
    }


if __name__ == "__main__":
    main()
