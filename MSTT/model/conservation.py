"""Differentiable four-state conservation in vehicle counts, ordered I/O/N0/N1."""

from __future__ import annotations

import torch
from torch import nn

CONSERVATION_A = (-1.0, 1.0, -1.0, 1.0)
JOINT_FEASIBILITY_ATOL = 1e-6
JOINT_RECOMPUTE_ATOL = 1e-4
JOINT_WEIGHT_FLOOR = 1e-12
JOINT_TIE_ATOL = 1e-8
STATE_ORDER = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def conservation_residual(physical: torch.Tensor) -> torch.Tensor:
    if physical.shape[-1] != 4:
        raise ValueError("conservation requires four channels [I, O, N_start, N_end]")
    return physical[..., 3] - physical[..., 2] - physical[..., 0] + physical[..., 1]


def project_conservation(physical: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """y' = y - (a^T y) (a * w). Equality requires unit sum, including signed weights."""
    if weights.shape != physical.shape:
        raise ValueError("correction weights must have the same shape as predictions")
    a = physical.new_tensor(CONSERVATION_A)
    return physical - conservation_residual(physical).unsqueeze(-1) * (a * weights)


def slice_observed_states(observed_raw: torch.Tensor) -> torch.Tensor:
    """Last-step physical states in ``[inflow, outflow, accumulation_start, accumulation_end]``.

    Accepts ``[B, T, N, C]`` or ``[B, N, C]``. Only the first four channels are
    states; speed and the observation count are not bounds.
    """
    if observed_raw.ndim == 4:
        states = observed_raw[:, -1, :, :4]
    elif observed_raw.ndim == 3:
        states = observed_raw[..., :4]
    else:
        raise ValueError(
            "observed_raw must be [B, T, N, C] or [B, N, C] in state order "
            f"{STATE_ORDER}, got {tuple(observed_raw.shape)}"
        )
    if int(states.shape[-1]) != 4:
        raise ValueError(
            "observed lower bound needs four state channels "
            f"{STATE_ORDER}, got {tuple(observed_raw.shape)}"
        )
    return states


def _active_masks(device: torch.device) -> torch.Tensor:
    bits = torch.arange(16, device=device)
    shifts = torch.arange(4, device=device)
    return ((bits.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).bool()


def _select_active_set(
    physical: torch.Tensor,
    weights: torch.Tensor,
    lower: torch.Tensor,
    *,
    atol: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Pick one feasible active set per road. Inputs are detached fp64 ``[..., 4]``."""
    masks = _active_masks(physical.device)
    active = masks
    free = ~active
    vector = physical.new_tensor(CONSERVATION_A)
    expanded_weights = weights.unsqueeze(-2)
    denominator = (expanded_weights * free.to(physical.dtype)).sum(dim=-1)
    numerator = (vector * lower).unsqueeze(-2) * active.to(physical.dtype)
    numerator = numerator.sum(dim=-1)
    numerator = numerator + ((vector * physical).unsqueeze(-2) * free.to(physical.dtype)).sum(dim=-1)
    denominator_ok = denominator > JOINT_WEIGHT_FLOOR
    lam = numerator / denominator.clamp_min(JOINT_WEIGHT_FLOOR)
    free_value = physical.unsqueeze(-2) - lam.unsqueeze(-1) * expanded_weights * vector
    candidate = torch.where(active, lower.unsqueeze(-2), free_value)
    all_active = active.all(dim=-1)
    candidate = torch.where(all_active.view(*([1] * (candidate.ndim - 2)), 16, 1), lower.unsqueeze(-2), candidate)
    free_above = ((free_value + atol) >= lower.unsqueeze(-2)) | active
    equality = (candidate * vector).sum(dim=-1).abs() <= atol
    lower_conserved = (lower * vector).sum(dim=-1).abs() <= atol
    feasible = denominator_ok & free_above.all(dim=-1) & equality
    feasible = torch.where(all_active, lower_conserved.unsqueeze(-1).expand_as(feasible), feasible)
    difference = candidate - physical.unsqueeze(-2)
    tiny_weight = expanded_weights < JOINT_WEIGHT_FLOOR
    protected = tiny_weight & difference.square().gt(atol * atol) & active.logical_not()
    objective = 0.5 * (difference.square() / expanded_weights.clamp_min(JOINT_WEIGHT_FLOOR)).sum(dim=-1)
    objective = torch.where(protected.any(dim=-1), torch.inf, objective)
    objective = torch.where(feasible, objective, torch.inf)
    best = objective.min(dim=-1).values
    close = feasible & (objective <= (best.unsqueeze(-1) + JOINT_TIE_ATOL))
    rank = active.sum(dim=-1).to(physical.dtype) * 32 + torch.arange(16, device=physical.device, dtype=physical.dtype)
    rank = torch.where(close, rank, torch.full_like(objective, torch.inf))
    choice = rank.argmin(dim=-1)
    any_feasible = torch.isfinite(best)
    protection_hits = int(protected.sum().item())
    protected_roads = int(protected.any(dim=-1).any(dim=-1).sum().item())
    return choice, any_feasible, {
        "weight_floor_candidate_hits": protection_hits,
        "weight_floor_roads": protected_roads,
    }


def _apply_active_set(
    physical: torch.Tensor,
    weights: torch.Tensor,
    lower: torch.Tensor,
    choice: torch.Tensor,
) -> torch.Tensor:
    """Closed form for ``choice``. Gradients flow into ``physical`` and ``weights``."""
    masks = _active_masks(physical.device)
    active = masks[choice]
    vector = physical.new_tensor(CONSERVATION_A)
    free = ~active
    denominator = (weights * free.to(physical.dtype)).sum(dim=-1)
    numerator = (vector * lower * active.to(physical.dtype)).sum(dim=-1)
    numerator = numerator + (vector * physical * free.to(physical.dtype)).sum(dim=-1)
    lam = numerator / denominator.clamp_min(JOINT_WEIGHT_FLOOR)
    free_value = physical - lam.unsqueeze(-1) * weights * vector
    projected = torch.where(active, lower, free_value)
    all_active = active.all(dim=-1)
    return torch.where(all_active.unsqueeze(-1), lower, projected)


def project_joint_lower_bound(
    physical: torch.Tensor,
    weights: torch.Tensor,
    observed_raw: torch.Tensor,
    *,
    caller: str,
) -> tuple[torch.Tensor, dict[str, int | float]]:
    """Exact active-set solution of the weighted projection onto ``a·y=0``, ``y>=L``.

    ``L = max(0, observed_raw)``. Screening uses ``JOINT_FEASIBILITY_ATOL``.
    A failed screen is repeated at ``JOINT_RECOMPUTE_ATOL``; a second failure
    raises instead of falling back to the equality projection.
    """
    if physical.shape != weights.shape or physical.shape[:-1] != observed_raw.shape[:-1]:
        raise ValueError(
            f"{caller} joint projection shapes physical={tuple(physical.shape)} "
            f"weights={tuple(weights.shape)} observed={tuple(observed_raw.shape)}"
        )
    if int(physical.shape[-1]) != 4 or int(observed_raw.shape[-1]) != 4:
        raise ValueError(f"{caller} joint projection requires four state channels")
    physical64 = physical.double()
    weights64 = weights.double()
    observed64 = observed_raw.double()
    lower64 = observed64.clamp_min(0)
    choice, feasible, info = _select_active_set(
        physical64.detach(), weights64.detach(), lower64.detach(), atol=JOINT_FEASIBILITY_ATOL,
    )
    recomputed = int((~feasible).sum().item())
    if recomputed:
        wide_choice, wide_feasible, wide_info = _select_active_set(
            physical64.detach(), weights64.detach(), lower64.detach(), atol=JOINT_RECOMPUTE_ATOL,
        )
        choice = torch.where(feasible, choice, wide_choice)
        info["weight_floor_candidate_hits"] += wide_info["weight_floor_candidate_hits"]
        info["weight_floor_roads"] += wide_info["weight_floor_roads"]
        still = ~feasible & ~wide_feasible
        if bool(still.any()):
            index = still.reshape(-1).nonzero()[0]
            flat_z = physical64.detach().reshape(-1, 4)[index]
            flat_w = weights64.detach().reshape(-1, 4)[index]
            flat_l = lower64.detach().reshape(-1, 4)[index]
            flat_o = observed64.detach().reshape(-1, 4)[index]
            raise RuntimeError(
                f"{caller} joint projection has no feasible active set after fp64 recompute "
                f"at atol={JOINT_RECOMPUTE_ATOL}. road_index={int(index)} "
                f"z={flat_z.tolist()} w={flat_w.tolist()} L={flat_l.tolist()} obs={flat_o.tolist()}"
            )
    projected = _apply_active_set(physical64, weights64, lower64, choice)
    info["recomputed_roads"] = recomputed
    info["screening_atol"] = JOINT_FEASIBILITY_ATOL
    info["recompute_atol"] = JOINT_RECOMPUTE_ATOL
    info["weight_floor"] = JOINT_WEIGHT_FLOOR
    info["tie_atol"] = JOINT_TIE_ATOL
    info["tie_break"] = "smallest active-set size, then smallest mask index"
    return projected.to(dtype=physical.dtype), info


class ConservationProjection(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, mean, std, *, joint_obs_lower_bound: bool = False,
                 count_projection: str = "E", weight_mode: str = "dynamic") -> None:
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).clone()
        std = torch.as_tensor(std, dtype=torch.float32).clone()
        if mean.shape != (4,) or std.shape != (4,):
            raise ValueError("projection needs four independent target mean/std values")
        if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError("projection target scaler must be finite with positive std")
        self.joint_obs_lower_bound = bool(joint_obs_lower_bound)
        self.count_projection = count_projection
        if count_projection != "E" and (joint_obs_lower_bound or count_projection not in ("N", "J2", "J4")):
            raise ValueError("invalid count projection or conflicting observation bound")
        self.register_buffer("target_mean", mean)
        self.register_buffer("target_std", std)
        self.weight_mode = weight_mode
        self.d_model = d_model
        if weight_mode == "signed" and (count_projection != "E" or joint_obs_lower_bound):
            raise ValueError("signed weights require continuous equality projection")
        if weight_mode in ("dynamic", "signed"):
            self.mlp = nn.Sequential(nn.Linear(d_model + 4, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 4))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        elif count_projection != "E" or joint_obs_lower_bound:
            raise ValueError("simple weights only support continuous equality projection")
        elif weight_mode == "global":
            self.logits = nn.Parameter(torch.zeros(4))
        elif weight_mode != "uniform":
            raise ValueError(f"unknown projection weights: {weight_mode}")
        self.last_joint_info: dict[str, int | float] = {
            "weight_floor_candidate_hits": 0,
            "weight_floor_roads": 0,
            "recomputed_roads": 0,
        }

    def project_aligned(
        self,
        features: torch.Tensor,
        raw_normalized: torch.Tensor,
        observed_raw: torch.Tensor | None = None,
        *,
        caller: str = "ConservationProjection.project_aligned",
    ) -> dict[str, torch.Tensor]:
        """Project with shared weights or dynamic weights from ``cat(features, raw)``.

        Leading dimensions of ``features[..., D]`` and ``raw_normalized[..., 4]``
        must already match. The last-step caller slices time before this method.
        A vectorized ``[B, T, N]`` call is the same map as one call per step.
        """
        if features.ndim < 1 or raw_normalized.ndim < 1:
            raise ValueError("projection features and raw predictions need a channel axis")
        if int(features.shape[-1]) != self.d_model:
            raise ValueError(f"projection features width {features.shape[-1]} does not match {self.d_model}")
        if int(raw_normalized.shape[-1]) != 4:
            raise ValueError(f"projection raw predictions must end in 4 channels, got {tuple(raw_normalized.shape)}")
        if features.shape[:-1] != raw_normalized.shape[:-1]:
            raise ValueError(
                f"projection features {tuple(features.shape)} are not aligned with raw {tuple(raw_normalized.shape)}"
            )
        # FP32 even inside AMP: independent channel scales must not be rounded to bf16/fp16.
        with torch.autocast(device_type=raw_normalized.device.type, enabled=False):
            raw_fp32 = raw_normalized.float()
            extra = {}
            if self.weight_mode == "uniform":
                weights = raw_fp32.new_full((4,), 0.25).expand_as(raw_fp32)
            elif self.weight_mode == "global":
                weights = self.logits.softmax(dim=-1).expand_as(raw_fp32)
            else:
                logits = self.mlp(torch.cat((features.float(), raw_fp32), dim=-1))
                if self.weight_mode == "signed":
                    # Fixed alpha_proj = 1. Keep the exact ancestor for the training VJP probes.
                    weights = 0.25 + (logits - logits.mean(dim=-1, keepdim=True))
                    if self.training and torch.is_grad_enabled():
                        extra["signed_logits"] = logits
                else:
                    weights = logits.softmax(dim=-1)
            raw_physical = raw_fp32 * self.target_std + self.target_mean
            if self.count_projection != "E":
                from .count_projection import project

                hard, stats = project(raw_physical, weights, self.count_projection,
                                      ste=self.training and torch.is_grad_enabled())
                final_physical = hard.float()
                extra.update(final_physical=final_physical, projection_details=stats)
            elif self.joint_obs_lower_bound:
                if observed_raw is None:
                    raise RuntimeError(
                        f"{caller} requires batch['x_raw'][:, -1, :, :4] from the same sample. "
                        "The four channels are inflow, outflow, accumulation_start, accumulation_end."
                    )
                states = slice_observed_states(observed_raw).float()
                if states.shape[:-1] != raw_physical.shape[:-1]:
                    raise ValueError(
                        f"{caller} observed states {tuple(states.shape)} do not match predictions {tuple(raw_physical.shape)}"
                    )
                final_physical, info = project_joint_lower_bound(
                    raw_physical, weights, states, caller=caller,
                )
                self.last_joint_info = info
            else:
                final_physical = project_conservation(raw_physical, weights)
            final_normalized = (final_physical - self.target_mean) / self.target_std
        return {
            "raw_pred": raw_normalized,
            "final_pred": final_normalized,
            "correction_weights": weights,
            "raw_conservation_residual": conservation_residual(raw_physical),
            **extra,
        }

    def forward(
        self,
        hidden: torch.Tensor,
        raw_normalized: torch.Tensor,
        observed_raw: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if hidden.ndim < 2:
            raise ValueError(f"projection hidden must include a time axis, got {tuple(hidden.shape)}")
        return self.project_aligned(
            hidden[:, -1],
            raw_normalized,
            observed_raw,
            caller="ConservationProjection.forward",
        )
