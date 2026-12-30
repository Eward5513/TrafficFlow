"""Four-state diagnostics computed on the inference device before artifact transfer."""

from __future__ import annotations

import numpy as np
import torch

from MSTT.config import STATE_CHANNELS
from MSTT.model.conservation import conservation_residual
from MSTT.utils.losses import conservation_objective
from MSTT.utils.metrics import raw_metrics
from reimplementation.common.evaluation import save_predictions_npz, verify_prediction_npz
from reimplementation.common.utils.atomic_io import atomic_write_npz


@torch.no_grad()
def collect_conservation_predictions(loader, predict_fn, *, criterion, device):
    chunks = {}
    residuals = {}
    for incoming in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in incoming.items()}
        outputs = predict_fn(batch)
        final = outputs["final_pred"].float()
        if final.shape != batch["y"].shape:
            raise ValueError(f"prediction {final.shape} != target {batch['y'].shape}")
        physical = criterion.denormalize(final)
        payload = {
            "y_pred_normalized": final, "y_true_normalized": batch["y"],
            "pred_raw": physical, "y_raw": batch["y_raw"],
            **{k: batch[k] for k in ("day_index", "window_start_slot", "history_end_slot", "target_slot", "sample_index") if k in batch},
        }
        variants = {"": physical}
        if "correction_weights" in outputs:
            raw = criterion.denormalize(outputs["raw_pred"])
            payload.update({"raw_pred_normalized": outputs["raw_pred"].float(),
                            "raw_pred_physical": raw, "correction_weights": outputs["correction_weights"]})
            variants["raw_"] = raw
        for prefix, pred in variants.items():
            # Conservation is always evaluated with torch on the prediction device.
            r = conservation_residual(pred).abs()
            totals = residuals.setdefault(prefix, [torch.zeros((), dtype=torch.float64, device=device),
                                                   torch.zeros((), device=device), 0])
            totals[0] += r.double().sum()
            totals[1] = torch.maximum(totals[1], r.max())
            totals[2] += r.numel()
        for key, tensor in payload.items():
            chunks.setdefault(key, []).append(tensor.detach().cpu().numpy())
    if not chunks:
        raise ValueError("evaluation loader produced zero batches")
    packed = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    order = np.argsort(packed["sample_index"], kind="stable")
    packed = {k: v[order] for k, v in packed.items()}
    packed["y_pred_raw"] = packed["pred_raw"]
    packed["y_true_raw"] = packed["y_raw"]
    if any(not np.isfinite(v).all() for v in packed.values()):
        raise ValueError("non-finite conservation evaluation output")
    diagnostics = {}
    for prefix, (total, maximum, count) in residuals.items():
        diagnostics[prefix + "conservation_mae"] = float(total / count)
        diagnostics[prefix + "conservation_max_abs"] = float(maximum)
        pred = packed["raw_pred_physical" if prefix else "pred_raw"]
        diagnostics.update({prefix + k: v for k, v in negative_statistics(pred).items()})
    if "correction_weights" in packed:
        diagnostics["raw_metrics"] = raw_metrics(packed["raw_pred_physical"], packed["y_raw"], STATE_CHANNELS,
                                                   criterion.std.cpu().numpy())
        diagnostics["raw_mae"] = diagnostics["raw_metrics"]["mae"]
        correction = packed["pred_raw"] - packed["raw_pred_physical"]
        diagnostics["projection_correction_mae"] = float(np.abs(correction).mean())
        weights = packed["correction_weights"].reshape(-1, 4).astype(np.float64)
        diagnostics["correction_weights"] = {
            name: {"mean": float(w.mean()), "std": float(w.std()), "min": float(w.min()),
                   "max": float(w.max()), "p05": float(np.quantile(w, .05)),
                   "p50": float(np.quantile(w, .5)), "p95": float(np.quantile(w, .95))}
            for name, w in zip(STATE_CHANNELS, weights.T)
        }
    return packed, diagnostics


def negative_statistics(pred):
    negative = pred < 0
    magnitude = -pred[negative]
    return {"negative_fraction": float(negative.mean()),
            "negative_mean_abs": float(magnitude.mean()) if magnitude.size else 0.0,
            "negative_max_abs": float(magnitude.max()) if magnitude.size else 0.0,
            "negative_by_channel": {name: {
                "fraction": float((pred[..., i] < 0).mean()),
                "max_abs": float(np.maximum(-pred[..., i], 0).max()),
            } for i, name in enumerate(STATE_CHANNELS)}}


class _RunningMoments:
    """Same reductions as ``traffic_metrics`` without keeping the split."""

    def __init__(self) -> None:
        self.abs = 0.0
        self.square = 0.0
        self.count = 0
        self.abs_true = 0.0
        self.mape_sum = 0.0
        self.mape_count = 0
        self.zero_count = 0
        self.negative = 0
        self.minimum = None
        self.signed = 0.0

    def add(self, pred: np.ndarray, true: np.ndarray) -> None:
        error = pred - true
        self.abs += float(np.abs(error).sum())
        self.square += float(np.square(error).sum())
        self.signed += float(error.sum())
        self.count += int(error.size)
        self.abs_true += float(np.abs(true).sum())
        positive = true > 0.0
        self.mape_count += int(positive.sum())
        if positive.any():
            self.mape_sum += float((np.abs(error)[positive] / true[positive]).sum())
        self.zero_count += int((~positive).sum())
        self.negative += int((pred < 0.0).sum())
        minimum = float(pred.min()) if pred.size else None
        if minimum is not None:
            self.minimum = minimum if self.minimum is None else min(self.minimum, minimum)

    def as_metrics(self) -> dict[str, float]:
        if not self.count:
            raise ValueError("evaluation produced no elements")
        denom = self.abs_true
        return {
            "mae": self.abs / self.count,
            "rmse": float(np.sqrt(self.square / self.count)),
            "mape_nonzero": (self.mape_sum / self.mape_count * 100.0) if self.mape_count else float("nan"),
            "wape": (self.abs / denom * 100.0) if denom > 0.0 else float("nan"),
            "signed_bias": self.signed / self.count,
            "nonzero_target_count": float(self.mape_count),
            "zero_target_count": float(self.zero_count),
            "zero_target_fraction": self.zero_count / self.count,
            "negative_prediction_count": float(self.negative),
            "negative_prediction_fraction": self.negative / self.count,
            "minimum_prediction": float(self.minimum) if self.minimum is not None else float("nan"),
            "clipped_negative_predictions": 0.0,
        }


def _accumulate_traffic(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    overall = _RunningMoments()
    overall.add(pred, true)
    metrics = overall.as_metrics()
    names = ("inflow", "outflow", "accumulation_start", "accumulation_end")
    if pred.ndim >= 4 and int(pred.shape[-1]) == 4:
        for index, name in enumerate(names):
            channel = _RunningMoments()
            channel.add(pred[..., index], true[..., index])
            for key, value in channel.as_metrics().items():
                metrics[f"{name}_{key}"] = value
    return metrics


@torch.no_grad()
def stream_conservation_metrics(loader, predict_fn, *, criterion, device, config, capture_path=None,
                                loo_ffn=None, road_index=None):
    """Batch metrics with the same means as a concatenated evaluation.

    Prediction arrays are written for one seed only when ``capture_path`` is set.
    They are not concatenated on the GPU and are not returned to the caller.
    """
    names = ("inflow", "outflow", "accumulation_start", "accumulation_end")
    moments = _RunningMoments()
    channels = [_RunningMoments() for _ in names]
    raw_moments = None
    raw_inflow = None
    residual = {}
    negative_max = {}
    negative_sum = {}
    negative_count = {}
    loss_sum = 0.0
    raw_loss_sum = 0.0
    objective_sum = 0.0
    final_sum = 0.0
    elements = 0
    samples = 0
    captured = {name: [] for name in ("pred_raw", "y_raw", "y_pred_normalized", "sample_index", "day_index", "window_start_slot", "target_slot")}
    correction_abs = 0.0
    correction_count = 0
    saw = False
    candidate_sums = None
    full_inflow = full_objective = 0.
    for incoming in loader:
        batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in incoming.items()}
        outputs = predict_fn(batch)
        final = outputs["final_pred"].float()
        if final.shape != batch["y"].shape:
            raise ValueError(f"prediction {tuple(final.shape)} != target {tuple(batch['y'].shape)}")
        full = outputs
        target = batch["y_raw"].float()
        if config.get("reconstruction"):
            projected = (criterion.denormalize(final) - target).abs()
            before = (criterion.denormalize(full["raw_pred"]) - target).abs()
            full_inflow += float(projected[..., 0].double().sum())
            full_objective += float(projected.double().sum() + .5 * before.double().sum())
        if road_index is not None:
            outputs = {k: full[k].index_select(-2, road_index) for k in ("final_pred", "raw_pred")}
            final = outputs["final_pred"]
            target = target.index_select(-2, road_index)
        physical = criterion.denormalize(final)
        element = criterion.elementwise(final, target)
        loss_sum += float(element.double().sum())
        elements += int(element.numel())
        total, parts = conservation_objective(criterion, {"final_pred": final, "raw_pred": outputs.get("raw_pred", final)}, target, config)
        objective_sum += float(total.double()) * int(element.numel())
        supervised_key, raw_key = _objective_keys(criterion)
        final_sum += float(parts[supervised_key].double()) * int(element.numel())
        if raw_key in parts:
            raw_loss_sum += float(parts[raw_key].double()) * int(element.numel())
        variants = {"": physical}
        raw_physical = None
        if "raw_pred" in outputs:
            raw_physical = criterion.denormalize(outputs["raw_pred"].float())
            variants["raw_"] = raw_physical
        for prefix, pred in variants.items():
            residual_value = conservation_residual(pred).abs()
            slot = residual.setdefault(prefix, [0.0, 0.0, 0])
            slot[0] += float(residual_value.double().sum())
            slot[1] = max(slot[1], float(residual_value.max()))
            slot[2] += int(residual_value.numel())
            cpu_pred = pred.detach().float().cpu().numpy()
            negative = cpu_pred < 0
            negative_count[prefix] = negative_count.get(prefix, 0) + int(negative.sum())
            if negative.any():
                magnitude = -cpu_pred[negative]
                negative_sum[prefix] = negative_sum.get(prefix, 0.0) + float(magnitude.sum())
                negative_max[prefix] = max(negative_max.get(prefix, 0.0), float(magnitude.max()))
            cpu_true = target.detach().float().cpu().numpy()
            if prefix == "":
                moments.add(cpu_pred, cpu_true)
                if int(cpu_pred.shape[-1]) == 4:
                    for index, channel in enumerate(channels):
                        channel.add(cpu_pred[..., index], cpu_true[..., index])
            else:
                raw_moments = raw_moments or _RunningMoments()
                raw_moments.add(cpu_pred, cpu_true)
                raw_inflow = raw_inflow or _RunningMoments()
                raw_inflow.add(cpu_pred[..., 0], cpu_true[..., 0])
        if raw_physical is not None:
            correction = (physical - raw_physical).abs()
            correction_abs += float(correction.double().sum())
            correction_count += int(correction.numel())
        if config.get("loo_role") == "S1":
            from MSTT.loo_training import cells, errors
            sums = cells(loo_ffn, *errors(criterion, outputs, target))
            candidate_sums = sums if candidate_sums is None else candidate_sums + sums
        samples += int(final.shape[0])
        if capture_path is not None:
            if road_index is not None:
                # Screening only changes the reductions. Keep the original road axis on disk.
                outputs = full
                final, target = full["final_pred"], batch["y_raw"]
                physical = criterion.denormalize(final)
                raw_physical = criterion.denormalize(full["raw_pred"])
            if loo_ffn is not None:
                for k in ("candidate_final", "candidate_raw", "candidate_coefficients", "router_weights"):
                    if k in outputs and not (k == "candidate_raw" and config["loo_role"] == "R"):
                        values = outputs[k]
                        if k in ("candidate_final", "candidate_raw"):
                            values = criterion.denormalize(values)
                        captured.setdefault(k, []).append(values.cpu().numpy())
            captured["pred_raw"].append(physical.detach().float().cpu().numpy())
            captured["y_raw"].append(target.detach().float().cpu().numpy())
            captured["y_pred_normalized"].append(final.detach().float().cpu().numpy())
            if raw_physical is not None:
                captured.setdefault("raw_pred_physical", []).append(raw_physical.detach().float().cpu().numpy())
            if "correction_weights" in outputs:
                captured.setdefault("correction_weights", []).append(outputs["correction_weights"].detach().float().cpu().numpy())
            for key in ("sample_index", "day_index", "window_start_slot", "target_slot"):
                if key in batch:
                    captured[key].append(batch[key].detach().cpu().numpy())
        saw = True
        del batch, outputs, final, physical, target
    if not saw:
        raise ValueError("evaluation loader produced zero batches")
    metrics = moments.as_metrics()
    for name, channel in zip(names, channels):
        for key, value in channel.as_metrics().items():
            metrics[f"{name}_{key}"] = value
    std = np.atleast_1d(criterion.std.detach().float().cpu().numpy())
    metrics["scaled_mae"] = float(np.mean([metrics[f"{name}_mae"] / float(std[index]) for index, name in enumerate(names)]))
    metrics["mean_channel_wape"] = float(np.mean([metrics[f"{name}_wape"] for name in names]))
    metrics["sample_count"] = samples
    metrics["loss"] = loss_sum / elements
    metrics["objective_loss"] = objective_sum / elements
    metrics["objective_final"] = final_sum / elements
    metrics["objective_raw"] = raw_loss_sum / elements
    metrics["objective_raw_weight"] = (
        float(config.get("projection_raw_loss_weight", 0.5)) if config.get("conservation_mode", "none") == "projected" else 0.0
    )
    for prefix, (total_abs, maximum, count) in residual.items():
        metrics[prefix + "conservation_mae"] = total_abs / count
        metrics[prefix + "conservation_max_abs"] = maximum
        count_negative = negative_count.get(prefix, 0)
        base_count = moments.count if prefix == "" else (raw_moments.count if raw_moments is not None else 1)
        metrics[prefix + "negative_fraction"] = count_negative / max(base_count, 1)
        metrics[prefix + "negative_mean_abs"] = (negative_sum.get(prefix, 0.0) / count_negative) if count_negative else 0.0
        metrics[prefix + "negative_max_abs"] = negative_max.get(prefix, 0.0)
    if raw_moments is not None:
        metrics["raw_mae"] = raw_moments.as_metrics()["mae"]
        metrics["raw_inflow_mae"] = raw_inflow.as_metrics()["mae"]
    if correction_count:
        metrics["projection_correction_mae"] = correction_abs / correction_count
    if road_index is not None:
        tag = config.get("flow_specialist")
        width = tag["job"]["roads"] if tag else 703
        if road_index.numel() != width or elements != samples*width*4 or raw_moments.count != elements:
            raise ValueError("responsibility denominator")
        metrics.update(selection="I_G" if tag or config.get("reconstruction") else "I_H",
                       effective_count=samples*width, objective_elements=elements)
        if config.get("reconstruction"):
            metrics.update(full_inflow_mae=full_inflow/(samples*1406), full_objective=full_objective/(samples*1406*4))
    if loo_ffn is not None:
        metrics.update(prediction="fused", selection="val_inflow_mae", effective_count=samples*1406)
    if candidate_sums is not None:
        from MSTT.softmix_evidence import COUNTS
        total = candidate_sums.cpu().numpy()
        if not np.isfinite(total).all():
            raise ValueError("nonfinite independent predictions")
        for c in range(4):
            for j, e in enumerate(i for i in range(4) if i != c):
                prefix = f"branch_C{c}_F{e}_"
                i_sum, f_sum, r_sum = total[c,j]
                metrics.update({prefix+"n": int(samples*COUNTS[c]), prefix+"I_sum": i_sum,
                                prefix+"J_sum": f_sum+.5*r_sum})
        n = samples*4218
        inflow, post, pre = total.sum((0,1))/n
        for key in ("inflow_mae", "objective_loss", "objective_final", "objective_raw", "loss"):
            metrics["equal_reference_"+key] = metrics[key]
        metrics.update(prediction="equal_reference", selection="I_S1", effective_count=n,
                       inflow_mae=inflow, candidate_inflow_mae=inflow, objective_final=post,
                       objective_raw=pre, loss=post, objective_loss=post+.5*pre)
    prediction_file = None
    if capture_path is not None:
        payload = {key: np.concatenate(chunks, axis=0) for key, chunks in captured.items() if chunks}
        order = np.argsort(payload["sample_index"], kind="stable")
        payload = {key: value[order] for key, value in payload.items()}
        capture_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_npz(capture_path, **payload)
        prediction_file = capture_path.as_posix()
        del payload
    return metrics, {"sample_count": samples, "prediction_file": prediction_file}


def _objective_keys(criterion):
    from MSTT.utils.losses import _objective_part_keys

    return _objective_part_keys(criterion)


def _moments_to_traffic(moments: _RunningMoments) -> dict[str, float]:
    metrics = moments.as_metrics()
    return metrics


def save_mstt_predictions(path, packed):
    """Keep common names as FINAL predictions and persist C's pre-projection values too."""
    if "raw_pred_physical" not in packed:
        save_predictions_npz(path, packed)
    else:
        atomic_write_npz(path, **{k: v for k, v in packed.items() if isinstance(v, np.ndarray)})
        verify_prediction_npz(path, expected_count=len(packed["pred_raw"]))
