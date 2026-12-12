"""Read-only SwiGLU summaries for the monitor probes.

The training forward is not wrapped. These stats replay the same linear maps
under ``no_grad`` on a probe activation the monitor already computed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

NEAR_ZERO = 1e-3
TOKEN_CAP = 8192
QUANTILE_CAP = 200_000
LOW_ENERGY_FRACTION = 0.01


def _finite(values: torch.Tensor) -> torch.Tensor:
    flat = values.detach().float().reshape(-1)
    return flat[torch.isfinite(flat)]


def _distribution(values: torch.Tensor) -> dict:
    finite = _finite(values)
    if int(finite.numel()) == 0:
        return {"missing": True, "count": 0}
    sample = finite
    if int(finite.numel()) > QUANTILE_CAP:
        stride = int(finite.numel()) // QUANTILE_CAP
        sample = finite[:: max(stride, 1)][:QUANTILE_CAP]
    quantiles = torch.quantile(sample.cpu(), torch.tensor([0.95, 0.99], dtype=torch.float32))
    return {
        "missing": False,
        "count": int(finite.numel()),
        "mean": float(finite.mean()),
        "std": float(finite.std(unbiased=False)),
        "rms": float(finite.square().mean().sqrt()),
        "mean_abs": float(finite.abs().mean()),
        "p95": float(quantiles[0]),
        "p99": float(quantiles[1]),
        "max_abs": float(finite.abs().max()),
        "near_zero_fraction": float((finite.abs() < NEAR_ZERO).float().mean()),
        "near_zero_threshold": NEAR_ZERO,
    }


def _subsample_tokens(values: torch.Tensor) -> torch.Tensor:
    flat = values.detach().float().reshape(-1, int(values.shape[-1]))
    finite_rows = torch.isfinite(flat).all(dim=1)
    flat = flat[finite_rows]
    count = int(flat.shape[0])
    if count > TOKEN_CAP:
        stride = count // TOKEN_CAP
        flat = flat[:: max(stride, 1)][:TOKEN_CAP]
    return flat


def _effective_rank(tokens: torch.Tensor) -> float | None:
    if int(tokens.shape[0]) < 2 or int(tokens.shape[1]) < 1:
        return None
    centered = tokens - tokens.mean(dim=0, keepdim=True)
    covariance = (centered.transpose(0, 1) @ centered) / float(tokens.shape[0])
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    denominator = float(eigenvalues.square().sum())
    if denominator <= 0.0:
        return 0.0
    return float(eigenvalues.sum().square() / denominator)


def _unit_summary(product: torch.Tensor) -> dict:
    tokens = _subsample_tokens(product)
    width = int(product.shape[-1])
    if int(tokens.shape[0]) < 2:
        return {"count": width, "missing": True, "token_count": int(tokens.shape[0])}
    energy = tokens.square().mean(dim=0)
    variance = tokens.var(dim=0, unbiased=False)
    median_energy = float(energy.median())
    low = energy < (LOW_ENERGY_FRACTION * median_energy if median_energy > 0 else NEAR_ZERO)
    centered = tokens - tokens.mean(dim=0, keepdim=True)
    scale = centered.square().mean(dim=0).sqrt().clamp_min(1e-12)
    normalized = centered / scale
    correlation = (normalized.transpose(0, 1) @ normalized) / float(tokens.shape[0])
    off = correlation.abs()
    off.fill_diagonal_(0)
    pairs = width * (width - 1)
    return {
        "missing": False,
        "count": width,
        "token_count": int(product.detach().reshape(-1, width).shape[0]),
        "token_sample_count": int(tokens.shape[0]),
        "energy_mean": float(energy.mean()),
        "energy_max_share": float(energy.max() / energy.sum().clamp_min(1e-12)),
        "low_energy_fraction": float(low.float().mean()),
        "low_energy_threshold": "below 1% of the median unit energy",
        "variance_mean": float(variance.mean()),
        "variance_near_zero_fraction": float((variance < NEAR_ZERO).float().mean()),
        "mean_abs_offdiag_correlation": float(off.sum() / pairs) if pairs else None,
        "effective_rank": _effective_rank(tokens),
    }


def _rms(values: torch.Tensor) -> float:
    finite = _finite(values)
    if int(finite.numel()) == 0:
        return float("nan")
    return float(finite.square().mean().sqrt())


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left_flat = left.detach().float().reshape(-1)
    right_flat = right.detach().float().reshape(-1)
    if int(left_flat.numel()) != int(right_flat.numel()) or int(left_flat.numel()) == 0:
        return None
    keep = torch.isfinite(left_flat) & torch.isfinite(right_flat)
    left_flat, right_flat = left_flat[keep], right_flat[keep]
    denom = float(left_flat.norm() * right_flat.norm())
    if denom <= 0.0:
        return None
    return float(torch.dot(left_flat, right_flat) / denom)


def summarize_ffn_capacity(ffn, ffn_in: torch.Tensor, ffn_out: torch.Tensor, hidden_before: torch.Tensor, residual_sum: torch.Tensor) -> dict:
    """Summarize one probe. SiLU is not a probability gate."""
    if hasattr(ffn, "shared") and hasattr(ffn, "experts"):
        with torch.no_grad():
            return {"applicable": False, "status": "not_applicable", "reason": "split SwiGLU has no single gate",
                    "actual_output_rms": _rms(ffn_out), "shared_rms": _rms(ffn.shared(ffn_in)),
                    "dense_expert_rms": [_rms(m(ffn_in)) for m in ffn.experts],
                    "actual_residual_max_error": float((hidden_before + ffn_out - residual_sum).abs().max())}
    if not hasattr(ffn, "w_gate") or not hasattr(ffn, "w_value") or not hasattr(ffn, "w_out"):
        return {"applicable": False, "reason": "this FFN is not one shared SwiGLU"}
    with torch.no_grad():
        gate_pre = ffn.w_gate(ffn_in)
        gate_silu = F.silu(gate_pre)
        value = ffn.w_value(ffn_in)
        product = gate_silu * value
        replay = ffn.w_out(product)
        replay_gap = float((replay - ffn_out.detach()).abs().max()) if torch.is_tensor(ffn_out) else None
        summed_gap = None
        if torch.is_tensor(residual_sum) and torch.is_tensor(hidden_before):
            summed_gap = float((hidden_before.detach() + ffn_out.detach() - residual_sum.detach()).abs().max())
        output_rms = _rms(ffn_out)
        input_rms = _rms(hidden_before)
        units = _unit_summary(product)
        residual_rank = _effective_rank(_subsample_tokens(residual_sum))
    return {
        "applicable": True,
        "hidden_dim": int(ffn.w_gate.out_features),
        "d_model": int(ffn.w_gate.in_features),
        "formula": "W_out(SiLU(W_gate(x)) * W_value(x))",
        "silu_note": "SiLU is not a sigmoid probability and is not bounded to [0, 1]",
        "replay_max_abs": replay_gap,
        "tensors": {
            "gate_pre": _distribution(gate_pre),
            "gate_silu": _distribution(gate_silu),
            "value": _distribution(value),
            "hidden_product": _distribution(product),
            "ffn_out": _distribution(ffn_out),
        },
        "hidden_units": units,
        "residual": {
            "input_rms": input_rms,
            "norm_input_rms": _rms(ffn_in),
            "output_rms": output_rms,
            "output_over_input_rms": None if not (input_rms > 0.0) else output_rms / input_rms,
            "cosine_output_input": _cosine(ffn_out, hidden_before),
            "residual_sum_rms": _rms(residual_sum),
            "residual_sum_effective_rank": residual_rank,
            "residual_sum_matches_block_max_abs": summed_gap,
        },
    }
