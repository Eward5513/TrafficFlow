"""Replay one Adaptive32 block without changing the training code.

The replay follows ``MSTT._encode``: embedding, adaptive concatenation, the
T-S-FFN residual block, then the input-output gate. Dropout is left on the
modules, which are identity while the model is in eval mode. A split temporal
call can take query/key and value from different tensors; the ordinary call
uses one tensor and is checked against ``TemporalSelfAttention.forward``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def channel_slices(model) -> dict[str, slice]:
    cursor = 0
    slices = {}
    for name in ("value", "node", "tod", "dow"):
        width = int(model.embedding.widths[name])
        slices[name] = slice(cursor, cursor + width)
        cursor += width
    if model.adaptive is not None:
        width = int(model.adaptive.d_model)
        slices["adaptive"] = slice(cursor, cursor + width)
        cursor += width
    if cursor != int(model.config.d_model):
        raise RuntimeError(f"embedding widths sum to {cursor}, d_model is {model.config.d_model}")
    return slices


def _temporal_from_qkv(module, q, k, v, seq, batch: int, steps: int, nodes: int) -> torch.Tensor:
    if module.q_norm is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    if module.rope is not None:
        q, k = module.rope(q, k)
    attention = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    attention = attention.transpose(1, 2).reshape(batch * nodes, steps, module.inner_dim)
    if module.gate is not None:
        attention = module.gate(seq, attention)
    out = module.out_proj(attention)
    return out.view(batch, nodes, steps, module.d_model).permute(0, 2, 1, 3)


def project_qkv(module, x: torch.Tensor):
    batch, steps, nodes, _width = x.shape
    seq = x.permute(0, 2, 1, 3).reshape(batch * nodes, steps, x.shape[-1])
    qkv = module.qkv(seq).view(batch * nodes, steps, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
    return qkv, seq, batch, steps, nodes


def temporal_output(module, x_qk: torch.Tensor, x_v: torch.Tensor | None = None) -> torch.Tensor:
    """Temporal branch output. ``x_v`` defaults to ``x_qk``."""
    qkv, seq, batch, steps, nodes = project_qkv(module, x_qk)
    if x_v is None:
        value = qkv[2]
    else:
        value = project_qkv(module, x_v)[0][2]
    return _temporal_from_qkv(module, qkv[0], qkv[1], value, seq, batch, steps, nodes)


def temporal_weights(module, x: torch.Tensor) -> torch.Tensor:
    """Attention probabilities ``[B, N, H, T, T]`` after QK-norm and RoPE."""
    qkv, _seq, batch, steps, nodes = project_qkv(module, x)
    q, k, _v = qkv[0], qkv[1], qkv[2]
    if module.q_norm is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    if module.rope is not None:
        q, k = module.rope(q, k)
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    weights = torch.softmax(scores, dim=-1)
    return weights.view(batch, nodes, module.num_heads, steps, steps)


def spatial_query_weights(module, x: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Softmax rows for ``queries``. Returns ``[B, T, H, Q, N]``."""
    batch, steps, nodes, _width = x.shape
    qkv = module.qkv(x).view(batch, steps, nodes, 3, module.num_heads, module.head_dim)
    q = qkv[:, :, :, 0].permute(0, 1, 3, 2, 4)
    k = qkv[:, :, :, 1].permute(0, 1, 3, 2, 4)
    if module.q_norm is not None:
        q = module.q_norm(q)
        k = module.k_norm(k)
    q = q.index_select(3, queries)
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    return torch.softmax(scores, dim=-1)


def run_block(
    block,
    hidden: torch.Tensor,
    *,
    temporal_qk: torch.Tensor | None = None,
    temporal_v: torch.Tensor | None = None,
    temporal_hidden: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return residual states. Inputs are raw hidden, norms are applied here."""
    h0 = hidden
    if temporal_hidden is None:
        qk_source = h0 if temporal_qk is None else temporal_qk
        v_source = h0 if temporal_v is None else temporal_v
        delta_t = block.dropout(temporal_output(block.temporal, block.temporal_norm(qk_source), None if temporal_v is None else block.temporal_norm(v_source)))
    else:
        delta_t = block.dropout(block.temporal(block.temporal_norm(temporal_hidden)))
    ht = h0 + delta_t
    delta_s = block.dropout(block.spatial(block.spatial_norm(ht)))
    hs = ht + delta_s
    delta_f = block.dropout(block.ffn(block.ffn_norm(hs)))
    hf = hs + delta_f
    return {"h0": h0, "delta_t": delta_t, "ht": ht, "delta_s": delta_s, "hs": hs, "delta_f": delta_f, "hf": hf}


def encode_hidden(model, x, tod, dow, *, adaptive_delta: torch.Tensor | None = None, **temporal_kwargs):
    hidden = model._embed_shared(x, tod, dow)
    if adaptive_delta is not None:
        hidden = hidden.clone()
        hidden[..., -adaptive_delta.shape[-1]:] = hidden[..., -adaptive_delta.shape[-1]:] - adaptive_delta
    states = run_block(model.blocks[0], hidden, **temporal_kwargs)
    if model.io_gate is None:
        fused, gate = states["hf"], None
    else:
        fused, gate = model.io_gate(states["h0"], states["hf"])
    states["h_gate"] = fused
    states["gate"] = gate
    states["h_norm"] = model.head.norm(fused)
    return states


def predict_from_hidden(model, states, observed_raw):
    raw = model.head(states["h_gate"])
    if model.projection is None:
        return raw, raw
    projected = model.projection(states["h_gate"], raw, observed_raw=observed_raw)
    return projected["raw_pred"], projected["final_pred"]
