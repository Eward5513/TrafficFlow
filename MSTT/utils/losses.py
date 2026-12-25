"""Training objectives on the raw count scale.

Default ``mae_raw`` is the unmasked raw-scale MAE that STID, Graph WaveNet,
DCRNN, and Seq2seq GCN-LSTM train and select on: predictions are inverted
with the per-channel target scaler and compared with ``y_raw``, zeros
included (they are real counts).

``channel_balance="target_std"`` divides each channel's error by its target
std before averaging. For All2All this stops inflow/outflow (std ~17) from
outweighing accumulation (std ~4); for MAE it equals MAE in target z-space.
It changes the objective, so it is off by default.

Projected training reuses this module for ``mse_raw``: both the projected
output and the pre-projection output are mean squared errors on the raw
count scale. The conservation residual stays an absolute mean.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from MSTT.model.conservation import conservation_residual


class RawScaleLoss(nn.Module):
    def __init__(
        self,
        mean: Any,
        std: Any,
        *,
        kind: str = "mae_raw",
        huber_delta: float = 1.0,
        channel_balance: str = "none",
    ) -> None:
        super().__init__()
        if kind not in ("mae_raw", "huber_raw", "mse_raw"):
            raise ValueError(f"unknown loss {kind!r}")
        if channel_balance not in ("none", "target_std"):
            raise ValueError(f"unknown channel_balance {channel_balance!r}")
        mean_t = torch.as_tensor(np.atleast_1d(np.asarray(mean, dtype=np.float64)), dtype=torch.float32)
        std_t = torch.as_tensor(np.atleast_1d(np.asarray(std, dtype=np.float64)), dtype=torch.float32)
        if mean_t.shape != std_t.shape or bool((std_t <= 0).any()):
            raise ValueError("target scaler mean/std must match and std must be positive")
        self.register_buffer("mean", mean_t, persistent=False)
        self.register_buffer("std", std_t, persistent=False)
        self.register_buffer("supervised_nodes", None, persistent=False)
        self.kind = kind
        self.huber_delta = float(huber_delta)
        self.channel_balance = channel_balance

    def denormalize(self, normalized: torch.Tensor) -> torch.Tensor:
        return normalized.float() * self.std + self.mean

    def final_counts(self, outputs):
        if "final_physical" in outputs:
            return outputs["final_physical"]
        return self.denormalize(outputs["final_pred"])

    def elementwise(self, prediction_normalized: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
        if prediction_normalized.shape != target_raw.shape:
            raise ValueError(f"prediction {tuple(prediction_normalized.shape)} != target {tuple(target_raw.shape)}")
        if int(target_raw.shape[-1]) != int(self.mean.numel()):
            raise ValueError("channel axis does not match the target scaler")
        error = self.denormalize(prediction_normalized) - target_raw.float()
        if self.channel_balance == "target_std":
            error = error / self.std
        if self.kind == "mae_raw":
            return error.abs()
        if self.kind == "mse_raw":
            return error.square()
        delta = self.huber_delta
        magnitude = error.abs()
        return torch.where(magnitude <= delta, 0.5 * magnitude.square(), delta * magnitude - 0.5 * delta * delta)

    def select(self, elements):
        if self.supervised_nodes is None:
            return elements
        return elements.index_select(-2, self.supervised_nodes)

    def forward(self, prediction_normalized: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
        return self.select(self.elementwise(prediction_normalized, target_raw)).mean()

    def describe(self) -> str:
        name = self.kind if self.kind != "huber_raw" else f"huber_raw_delta_{self.huber_delta:g}"
        return name if self.channel_balance == "none" else f"{name}__balance_{self.channel_balance}"


def _objective_part_keys(criterion: RawScaleLoss) -> tuple[str, str]:
    """Log names for the final and pre-projection supervised terms.

    MAE runs keep ``supervised_mae`` / ``raw_mae``. MSE runs use
    ``supervised_mse`` / ``raw_mse`` so those training terms are not read as
    the absolute-error diagnostics.
    """
    if criterion.kind == "mae_raw":
        return "supervised_mae", "raw_mae"
    if criterion.kind == "mse_raw":
        return "supervised_mse", "raw_mse"
    return "supervised_loss", "raw_loss"


def conservation_objective(criterion: RawScaleLoss, outputs, target_raw, config):
    """All components remain tensors on the training device until after backward."""
    mode = config.get("conservation_mode", "none")
    supervision = str(config.get("projection_supervision", "all"))
    if supervision != "all":
        raise ValueError(f"projection_supervision must be 'all', got {supervision!r}")
    if config.get("count_projection", "E") != "E":
        # Exact integer hits must have zero MAE subgradient even when z-score
        # round trips introduce a one-ulp error.
        supervised = (outputs["final_physical"] - target_raw.float()).abs().mean()
    else:
        supervised = criterion(outputs["final_pred"], target_raw)
    total = supervised
    supervised_key, raw_key = _objective_part_keys(criterion)
    parts = {supervised_key: supervised}
    if mode != "none":
        raw_cons = conservation_residual(criterion.denormalize(outputs["raw_pred"])).abs().mean()
        parts["conservation_loss"] = raw_cons
        if mode == "soft":
            total = supervised + float(config.get("conservation_lambda", 0.1)) * raw_cons
        elif mode == "projected":
            raw_term = criterion(outputs["raw_pred"], target_raw)
            parts[raw_key] = raw_term
            total = (
                supervised
                + float(config.get("projection_raw_loss_weight", 0.5)) * raw_term
                + float(config.get("projection_consistency_weight", 0.0)) * raw_cons
            )
        else:
            raise ValueError(f"unknown conservation_mode {mode}")
    parts["total_loss"] = total
    return total, parts


def objective_description(criterion: RawScaleLoss, config) -> str:
    mode = config.get("conservation_mode", "none")
    if mode == "soft":
        return f"mae_raw + {float(config.get('conservation_lambda', .1)):g} * conservation_mae"
    if mode == "projected":
        kind = criterion.kind
        return (
            f"final_{kind} + {float(config.get('projection_raw_loss_weight', .5)):g} * raw_{kind}"
            f" + {float(config.get('projection_consistency_weight', 0.)):g} * raw_conservation_mae"
        )
    return criterion.describe()
