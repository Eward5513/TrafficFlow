"""One CPU shard of per-window task gradients for the shared Adaptive32 TSF.

The checkpoint is not updated. Each selected window is one sample (1406 roads).
Four channel losses and the conservation term are differentiated with autograd.grad
from one forward. Dots and squared norms are accumulated in float64; the parameter
vectors are discarded after the window, except the running sum used for the
fixed date-batch of each clock slot.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

from analysis.mstt_flow_stock_tsf_cpu_audit import common as C


def torch_setup():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if __import__("os").environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES must be empty")
    return torch


def open_trainable(freq: str, band: str, checkpoint: str):
    import torch

    from analysis.mstt_id_pretrain.intervene import _open

    run_dir = C.run_dir(freq, band)
    run, model = _open(run_dir, "cpu")
    if run.device.type != "cpu":
        raise SystemExit(f"device is {run.device}")
    if run.input_normalization.mode != "zscore":
        raise SystemExit(f"unexpected input normalization {run.input_normalization.mode}")
    from reimplementation.common.utils.checkpoint import load_checkpoint

    payload = load_checkpoint(run_dir / checkpoint, map_location="cpu")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return run, model, run_dir, payload


def param_hash(model) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def chosen_dates(freq: str, band: str, split: str, indexes: str) -> tuple[list[str], list[str]]:
    dates = list(C.split_dates(freq, band)[split])
    if indexes == "all":
        return dates, []
    picked = []
    missing = []
    for item in indexes.split(","):
        index = int(item)
        if index < 0 or index >= len(dates):
            missing.append(f"index {index} outside 0..{len(dates) - 1}")
        else:
            picked.append(dates[index])
    return picked, missing


def load_window(freq: str, band: str, seed: int, split: str, date: str, slot: int, input_type: str, target_type: str):
    """Read one window from the same NPZ pair the training dataset concatenates."""
    import numpy as np
    import torch

    directory = C.window_root(freq, band, seed) / band / split / date
    incoming_path = directory / f"{input_type}.npz"
    outgoing_path = directory / f"{target_type}.npz"
    if not incoming_path.is_file() or not outgoing_path.is_file():
        return None, f"missing {incoming_path.name} or {outgoing_path.name}"
    with np.load(incoming_path) as incoming, np.load(outgoing_path) as outgoing:
        targets = np.asarray(outgoing["target_slot"])
        hits = np.flatnonzero(targets == int(slot))
        if hits.size != 1:
            return None, f"{date} slot {slot} matches {hits.size}"
        index = int(hits[0])
        if int(incoming["target_slot"][index]) != int(slot):
            return None, f"{date} slot {slot} input/target index disagree"
        sample = {
            "x": torch.from_numpy(np.array(incoming["x"][index], copy=True)),
            "y": torch.from_numpy(np.array(outgoing["y"][index], copy=True)),
            "x_raw": torch.from_numpy(np.array(incoming["x_raw"][index], copy=True)),
            "y_raw": torch.from_numpy(np.array(outgoing["y_raw"][index], copy=True)),
            "day_index": torch.tensor(int(outgoing["day_index"][index])),
            "window_start_slot": torch.tensor(int(outgoing["window_start_slot"][index])),
            "target_slot": torch.tensor(int(targets[index])),
        }
    return {key: value.unsqueeze(0) for key, value in sample.items()}, ""


def _zeros_like(grads, torch):
    return [None if grad is None else torch.zeros_like(grad, dtype=torch.float64) for grad in grads]


def _accumulate(bucket, grads, scale, torch):
    if bucket is None:
        bucket = _zeros_like(grads, torch)
    for index, grad in enumerate(grads):
        if grad is None:
            continue
        if bucket[index] is None:
            bucket[index] = grad.detach().double() * scale
        else:
            bucket[index].add_(grad.detach().double(), alpha=scale)
    return bucket


def _max_abs(left, right) -> float:
    gap = 0.0
    for a, b in zip(left, right):
        if a is None and b is None:
            continue
        if a is None or b is None:
            present = b if a is None else a
            gap = max(gap, float(present.detach().abs().max()))
            continue
        gap = max(gap, float((a.detach() - b.detach()).abs().max()))
    return gap


def _group_stats(names, sizes, series, torch):
    """series is a list of 5 grad-lists: I, O, N0, N1, C. Counts are parameter coordinates."""
    import numpy as np

    groups = [group for group, _prefixes in C.GROUP_PREFIXES] + ["w_out", "other"]
    gram = {group: np.zeros((4, 4), dtype=np.float64) for group in groups}
    gc_dot = {group: np.zeros(4, dtype=np.float64) for group in groups}
    gc_sq = {group: 0.0 for group in groups}
    unused = {group: 0 for group in groups}
    valid = {group: 0 for group in groups}
    for name, size, grads in zip(names, sizes, zip(*series)):
        group = C.classify(name)
        targets = [group]
        if name.startswith(C.W_OUT_PREFIX):
            targets.append("w_out")
        channel = grads[:4]
        cons = grads[4]
        for target in targets:
            for i in range(4):
                gi = channel[i]
                if gi is None:
                    unused[target] += size
                    continue
                valid[target] += size
                flat_i = gi.detach().double().reshape(-1)
                gc_sq_i = float(torch.dot(flat_i, flat_i))
                gram[target][i, i] += gc_sq_i
                for j in range(i + 1, 4):
                    gj = channel[j]
                    if gj is None:
                        continue
                    dot = float(torch.dot(flat_i, gj.detach().double().reshape(-1)))
                    gram[target][i, j] += dot
                    gram[target][j, i] += dot
                if cons is not None:
                    gc_dot[target][i] += float(torch.dot(flat_i, cons.detach().double().reshape(-1)))
            if cons is None:
                unused[target] += size
            else:
                valid[target] += size
                flat_c = cons.detach().double().reshape(-1)
                gc_sq[target] += float(torch.dot(flat_c, flat_c))
    return {
        "gram": {key: value.tolist() for key, value in gram.items()},
        "gc_dot": {key: value.tolist() for key, value in gc_dot.items()},
        "gc_sq": gc_sq,
        "unused_tensors": unused,
        "valid_tensors": valid,
    }


def _mean_gram(bucket, names, sizes, n_dates, torch):
    """Gram of the mean of the per-window gradients. Cosine matches the sum."""
    if n_dates <= 0:
        return None
    scale = 1.0 / n_dates
    series = []
    for channel in range(5):
        scaled = []
        for grad in bucket[channel]:
            scaled.append(None if grad is None else grad * scale)
        series.append(scaled)
    return _group_stats(names, sizes, series, torch)


def losses_of(run, model, batch, torch):
    from MSTT.model.conservation import conservation_residual
    from MSTT.trainer import predict_with_aux
    from MSTT.utils.losses import conservation_objective

    outputs = predict_with_aux(model, batch, amp="none", device=run.device)
    total, parts = conservation_objective(run.criterion, outputs, batch["y_raw"], run.config)
    final = run.criterion.elementwise(outputs["final_pred"], batch["y_raw"])
    raw = run.criterion.elementwise(outputs["raw_pred"], batch["y_raw"])
    raw_weight = float(run.config.get("projection_raw_loss_weight", 0.5))
    cons_weight = float(run.config.get("projection_consistency_weight", 0.0))
    channel = []
    for index in range(4):
        channel.append(final[..., index].mean() + raw_weight * raw[..., index].mean())
    residual = conservation_residual(run.criterion.denormalize(outputs["raw_pred"])).abs().mean()
    conservation = cons_weight * residual
    manual = (channel[0] + channel[1] + channel[2] + channel[3]) / 4.0 + conservation
    gap = float((manual.detach() - total.detach()).abs())
    return channel, conservation, total, gap, parts


def historical_probe(run, model, freq, band, torch):
    """Recompute the logged w_out physical-MAE cosine on the saved train probe.

    This matches the monitor: forward_with_aux has no step axis, and the loss is
    per-channel physical MAE plus the raw-loss coefficient, not the /4 training split.
    """
    import json

    from MSTT.data.dataset import time_features

    manifest = C.read_json(C.run_dir(freq, band) / "monitoring" / "manifest.json")
    probe = manifest["probes"]["train"][0]
    batch, reason = load_window(
        freq, band, int(probe["sampling_seed"]), "train", probe["date"], int(probe["target_slot"]),
        run.task.input_type, run.task.target_type,
    )
    if batch is None:
        return {"ok": False, "reason": reason, "probe_id": probe.get("probe_id")}
    tod, dow = time_features(batch, model.config.input_window, steps_per_day=model.config.steps_per_day)
    outputs = model.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw"))
    final = run.criterion.denormalize(outputs["final_pred"])
    raw = run.criterion.denormalize(outputs["raw_pred"])
    truth = batch["y_raw"][:, -1].float()
    if tuple(final.shape) != tuple(truth.shape):
        return {"ok": False, "reason": f"shape {tuple(final.shape)} != {tuple(truth.shape)}", "probe_id": probe["probe_id"]}
    coefficient = float(run.config.get("projection_raw_loss_weight", 0.5))
    w_tensors = [parameter for name, parameter in model.named_parameters() if name == "blocks.0.ffn.w_out.weight"]
    if len(w_tensors) != 1:
        return {"ok": False, "reason": f"expected one w_out.weight, found {len(w_tensors)}", "probe_id": probe["probe_id"]}
    recomputed = []
    for channel in range(4):
        task = (final[..., channel] - truth[..., channel]).abs().mean() + coefficient * (
            raw[..., channel] - truth[..., channel]
        ).abs().mean()
        grads = torch.autograd.grad(task, w_tensors, retain_graph=channel < 3, allow_unused=True)
        pieces = [grad.detach().double().reshape(-1) for grad in grads if grad is not None]
        recomputed.append(torch.cat(pieces) if pieces else None)
    logged = None
    for line in (C.run_dir(freq, band) / "monitoring" / "mechanisms.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        gradient = record.get("task_gradient") or {}
        if record.get("phase") == "best" and gradient.get("applicable"):
            logged = gradient
    if logged is None:
        return {"ok": False, "reason": "no applicable best-phase task_gradient", "probe_id": probe["probe_id"]}
    gaps = []
    cosines = []
    for pair in logged["cosines"]:
        left, right = pair["states"]
        i, j = C.CHANNELS.index(left), C.CHANNELS.index(right)
        a, b = recomputed[i], recomputed[j]
        if a is None or b is None or float(a.norm()) == 0.0 or float(b.norm()) == 0.0:
            value = None
        else:
            value = float(torch.dot(a, b) / (a.norm() * b.norm()))
        logged_value = pair.get("cosine")
        if value is not None and logged_value is not None:
            gaps.append(abs(value - float(logged_value)))
        cosines.append({"states": pair["states"], "recomputed": value, "logged": logged_value})
    return {
        "ok": True,
        "probe_id": probe["probe_id"],
        "date": probe["date"],
        "target_slot": probe["target_slot"],
        "coefficient": coefficient,
        "parameter": "blocks.0.ffn.w_out.weight",
        "units": "physical MAE, not divided by 4",
        "cosine_max_abs_gap": max(gaps) if gaps else None,
        "cosines": cosines,
        "logged_norms": logged.get("grad_norms"),
        "recomputed_norms": {
            C.CHANNELS[i]: None if recomputed[i] is None else float(recomputed[i].norm()) for i in range(4)
        },
    }


def score(args) -> dict:  # noqa: F811
    started = time.time()
    torch = torch_setup()
    run, model, run_dir, payload = open_trainable(args.freq, args.band, args.checkpoint)
    before = param_hash(model)
    checkpoint_sha = C.sha256_file(run_dir / args.checkpoint)
    pairs = list(model.named_parameters())
    names = [name for name, _parameter in pairs]
    tensors = [parameter for _name, parameter in pairs]
    sizes = [int(parameter.numel()) for parameter in tensors]
    other = sorted({name for name in names if C.classify(name) == "other"})
    if other:
        raise SystemExit(f"unclassified parameters: {other[:8]}")
    numel = {}
    for name, parameter in pairs:
        group = C.classify(name)
        numel[group] = numel.get(group, 0) + int(parameter.numel())
        if name.startswith(C.W_OUT_PREFIX):
            numel["w_out"] = numel.get("w_out", 0) + int(parameter.numel())
    dates, missing = chosen_dates(args.freq, args.band, args.split, args.date_indexes)
    windows = []
    excluded = list(missing)
    buckets = {name: None for name, _slot in C.SLOTS}
    counts = {name: 0 for name, _slot in C.SLOTS}
    scalar_gap = 0.0
    grad_gap = 0.0
    above_clip = 0
    clip = float(run.config.get("clip_grad_norm", 0.0) or 0.0)

    def differentiated(batch):
        channel, conservation, total, gap, parts = losses_of(run, model, batch, torch)
        series = []
        for index, loss in enumerate(channel):
            series.append(torch.autograd.grad(loss, tensors, retain_graph=True, allow_unused=True))
        if conservation.requires_grad:
            series.append(torch.autograd.grad(conservation, tensors, retain_graph=True, allow_unused=True))
        else:
            series.append(tuple(None for _ in tensors))
        summed = None
        for index in range(4):
            summed = _accumulate(summed, series[index], 0.25, torch)
        summed = _accumulate(summed, series[4], 1.0, torch)
        total_grads = torch.autograd.grad(total, tensors, retain_graph=False, allow_unused=True)
        return series, gap, _max_abs(summed, total_grads), total_grads, float(total.detach()), {
            key: float(value.detach()) for key, value in parts.items() if hasattr(value, "detach")
        }

    slots = C.SLOTS[:1] if args.probe else C.SLOTS
    for date in dates:
        for slot_name, slot in slots:
            batch, reason = load_window(
                args.freq, args.band, args.seed, args.split, date, slot,
                run.task.input_type, run.task.target_type,
            )
            if batch is None:
                excluded.append(f"{date} {slot_name}: {reason}")
                continue
            series, s_gap, g_gap, total_grads, total_loss, parts = differentiated(batch)
            scalar_gap = max(scalar_gap, s_gap)
            grad_gap = max(grad_gap, g_gap)
            sq = 0.0
            for grad in total_grads:
                if grad is not None:
                    flat = grad.detach().double().reshape(-1)
                    sq += float(torch.dot(flat, flat))
            g_norm = float(sq) ** 0.5
            if clip > 0 and g_norm > clip:
                above_clip += 1
            if buckets[slot_name] is None:
                buckets[slot_name] = [[None for _ in tensors] for _ in range(5)]
            for channel in range(5):
                buckets[slot_name][channel] = _accumulate(buckets[slot_name][channel], series[channel], 1.0, torch)
            counts[slot_name] += 1
            stats = _group_stats(names, sizes, series, torch)
            windows.append({
                "date": date, "slot_name": slot_name, "target_slot": slot,
                "total_loss": total_loss, "parts": parts, "g_norm": g_norm,
                "scalar_gap": s_gap, "grad_gap": g_gap, **stats,
            })
            del batch, series, total_grads
    if not windows:
        raise SystemExit(f"no windows selected; excluded={excluded[:6]}")
    minibatch = []
    for slot_name, _slot in C.SLOTS:
        if not counts[slot_name]:
            continue
        minibatch.append({
            "slot_name": slot_name,
            "n_dates": counts[slot_name],
            "reduction": "mean of per-window gradients; each window loss is already a mean over roads",
            **_mean_gram(buckets[slot_name], names, sizes, counts[slot_name], torch),
        })
    del buckets
    probe = None
    if args.split == "train" and args.seed == int(run.config.get("train_sampling_seed", 42)) and args.checkpoint == "best_checkpoint.pt" and args.date_indexes == "all":
        probe = historical_probe(run, model, args.freq, args.band, torch)
    after = param_hash(model)
    after_sha = C.sha256_file(run_dir / args.checkpoint)
    ok = (
        scalar_gap <= C.SCALAR_ATOL
        and grad_gap <= C.GRAD_ATOL
        and before == after
        and checkpoint_sha == after_sha
    )
    block = sum(numel.get(group, 0) for group in C.TSF_GROUPS)
    gate = numel.get("io_gate", 0)
    projection = model.projection
    d_model = int(model.config.d_model)
    hidden = int(projection.mlp[0].out_features) if projection is not None else 0
    result = {
        "status": "complete", "code_version": C.CODE_VERSION, "ok": ok,
        "freq": args.freq, "band": args.band, "split": args.split, "seed": args.seed,
        "checkpoint": args.checkpoint,
        "epoch_index": payload.get("epoch", payload.get("epoch_index")),
        "checkpoint_sha256": checkpoint_sha,
        "param_hash_unchanged": before == after,
        "checkpoint_unchanged": checkpoint_sha == after_sha,
        "windows_n": len(windows),
        "dates": dates,
        "excluded": excluded,
        "slots": [{"name": name, "target_slot": slot} for name, slot in C.SLOTS],
        "loss": {
            "kind": run.criterion.kind,
            "channel_balance": run.criterion.channel_balance,
            "raw_weight": float(run.config.get("projection_raw_loss_weight", 0.5)),
            "consistency_weight": float(run.config.get("projection_consistency_weight", 0.0)),
            "conservation_mode": run.config.get("conservation_mode"),
            "joint_obs_lower_bound": bool(getattr(model.projection, "joint_obs_lower_bound", False)),
            "amp": run.config.get("amp"),
            "formula": "L_F=(l_I+l_O)/4, L_A=(l_N0+l_N1)/4, L_C=consistency_weight*mean(|raw residual|), L=L_F+L_A+L_C",
        },
        "scalar_gap_max": scalar_gap,
        "grad_sum_max_abs": grad_gap,
        "clip_grad_norm": clip,
        "windows_with_microbatch_norm_above_clip": above_clip,
        "clip_note": "A positive global scale leaves cosine and R unchanged. This norm is the microbatch-1 gradient, not the training batch of 16.",
        "group_numel": numel,
        "dual_tsf_extra_parameters": int(block + gate + hidden * d_model),
        "split_ffn_extra_parameters": int(numel.get("ffn", 0) + hidden * d_model),
        "head_out_features": int(model.head.proj.out_features),
        "d_model": d_model,
        "windows": windows,
        "minibatch": minibatch,
        "history_probe": probe,
        "seconds": time.time() - started,
        "rss_gb": C.rss_gb(),
        "threads": C.thread_snapshot(),
    }
    if args.probe:
        print("PROBE " + __import__("json").dumps({
            "rss_gb": result["rss_gb"], "seconds": result["seconds"],
            "threads": result["threads"].get("nlwp"), "windows": 1,
            "scalar_gap_max": scalar_gap, "grad_sum_max_abs": grad_gap, "ok": ok,
        }), flush=True)
        if not ok:
            raise SystemExit(f"probe identity failed scalar={scalar_gap} grad={grad_gap}")
        return result
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.write_json(out.with_suffix(".json"), result)
    if not ok:
        raise SystemExit(f"gradient identity failed scalar={scalar_gap} grad={grad_gap}")
    print(f"[grad] {args.band}/{args.freq} {args.split} seed={args.seed} windows={len(windows)} "
          f"scalar={scalar_gap:.2e} grad={grad_gap:.2e} sec={result['seconds']:.0f}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq", default="30min")
    parser.add_argument("--band", default="p5_p15")
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="best_checkpoint.pt")
    parser.add_argument("--date-indexes", default="all")
    parser.add_argument("--out", default="")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe:
        args.date_indexes = "0"
        args.split = "train"
        args.seed = 42
        args.checkpoint = "best_checkpoint.pt"
        args.freq = "30min"
        args.band = "p5_p15"
    score(args)


if __name__ == "__main__":
    main()
