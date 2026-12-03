"""Read-only temporal-attention diagnostics and exact variance identities."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from common import GROUPS, HEAD_DIM, HEADS


def manual_temporal(module, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
    """Replay ``TemporalSelfAttention`` and rebuild attention weights.

    ``hidden`` is ``[B, T, N, D]`` after temporal RMSNorm. Dropout is zero
    because the module is in eval. The rebuilt attention-times-V must match
    scaled-dot-product attention before the output projection.
    """
    batch, steps, nodes, _width = hidden.shape
    seq = hidden.permute(0, 2, 1, 3).reshape(batch * nodes, steps, hidden.shape[-1])
    mixed = module.qkv(seq).view(batch * nodes, steps, 3, module.num_heads, module.head_dim)
    q, k, v = mixed.permute(2, 0, 3, 1, 4)
    q_norm = module.q_norm(q)
    k_norm = module.k_norm(k)
    q_rope, k_rope = module.rope(q_norm, k_norm)
    scale = module.head_dim ** -0.5
    scores = torch.matmul(q_rope, k_rope.transpose(-2, -1)) * scale
    weights = torch.softmax(scores, dim=-1)
    mixed_heads = torch.matmul(weights, v)
    sdpa = F.scaled_dot_product_attention(q_rope, k_rope, v, dropout_p=0.0, is_causal=False)
    concat = mixed_heads.transpose(1, 2).reshape(batch * nodes, steps, module.inner_dim)
    sdpa_concat = sdpa.transpose(1, 2).reshape(batch * nodes, steps, module.inner_dim)
    projected = module.out_proj(concat)
    restored = projected.view(batch, nodes, steps, module.d_model).permute(0, 2, 1, 3)
    return {
        "q": q,
        "k": k,
        "v": v,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "q_rope": q_rope,
        "k_rope": k_rope,
        "weights": weights,
        "attn_v": mixed_heads,
        "concat": concat.view(batch, nodes, steps, module.inner_dim).permute(0, 2, 1, 3),
        "sdpa_concat": sdpa_concat,
        "out_proj": restored,
        "sdpa_abs": (concat - sdpa_concat).abs().max(),
    }


def uniform_and_identity(module, hidden: torch.Tensor, weights: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep V and Wo, replace attention with uniform weights or the identity."""
    batch, steps, nodes, _width = hidden.shape
    uniform = torch.full_like(weights, 1.0 / float(steps))
    eye = torch.eye(steps, device=weights.device, dtype=weights.dtype).view(1, 1, steps, steps)
    eye = eye.expand_as(weights)

    def project(attn: torch.Tensor) -> torch.Tensor:
        mixed = torch.matmul(attn, values)
        concat = mixed.transpose(1, 2).reshape(batch * nodes, steps, module.inner_dim)
        out = module.out_proj(concat)
        return out.view(batch, nodes, steps, module.d_model).permute(0, 2, 1, 3)

    return project(uniform), project(eye)


def output_projection_parts(module, concat: torch.Tensor) -> torch.Tensor:
    """Per-head contribution after Wo. ``concat`` is ``[B, T, N, 128]``."""
    weight = module.out_proj.weight
    parts = []
    for head in range(HEADS):
        start = head * HEAD_DIM
        stop = start + HEAD_DIM
        piece = concat[..., start:stop]
        # y_d = piece @ W[d, start:stop]
        contribution = torch.einsum("btnc,dc->btnd", piece, weight[:, start:stop])
        parts.append(contribution)
    return torch.stack(parts, dim=0)


def group_value_contributions(module, hidden: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Fixed attention weights, value path only, one tensor per embedding group.

    Returns ``[G, B, T, N, D]``. Q and K stay on the full hidden state, so this
    does not include the effect of a group on the attention weights.
    """
    batch, steps, nodes, width = hidden.shape
    seq = hidden.permute(0, 2, 1, 3).reshape(batch * nodes, steps, width)
    weight = module.qkv.weight
    value_weight = weight[2 * module.inner_dim: 3 * module.inner_dim]
    outputs = []
    for _name, start, stop in GROUPS:
        mask = seq.new_zeros(width)
        mask[start:stop] = 1.0
        seq_g = seq * mask
        values = torch.nn.functional.linear(seq_g, value_weight)
        values = values.view(batch * nodes, steps, module.num_heads, module.head_dim).permute(0, 2, 1, 3)
        mixed = torch.matmul(weights, values)
        concat = mixed.transpose(1, 2).reshape(batch * nodes, steps, module.inner_dim)
        out = module.out_proj(concat).view(batch, nodes, steps, module.d_model).permute(0, 2, 1, 3)
        outputs.append(out)
    return torch.stack(outputs, dim=0)


def variance_identity(weight_row: torch.Tensor, centered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``w^T Sigma w`` and ``||w||^2 * u^T Sigma u`` for rows of ``centered`` tokens."""
    gram = centered.transpose(0, 1) @ centered / float(centered.shape[0])
    predicted = torch.einsum("d,dc,c->", weight_row, gram, weight_row) if False else (weight_row @ gram @ weight_row)
    norm_sq = torch.dot(weight_row, weight_row)
    direction = weight_row / torch.linalg.vector_norm(weight_row).clamp_min(1e-12)
    aligned = direction @ gram @ direction
    return predicted, norm_sq * aligned
