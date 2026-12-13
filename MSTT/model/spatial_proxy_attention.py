"""Last-step road readout and two independent rectangular attention stages."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class ProxyStage(nn.Module):
    def __init__(self, width: int, heads: int, eps: float, dropout: float):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.dropout = dropout
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        self.q_norm = nn.RMSNorm(self.dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.dim, eps=eps)

    def split(self, x):
        return x.unflatten(-1, (self.heads, self.dim)).transpose(-3, -2)

    def project(self, query, source):
        q = self.q_norm(self.split(self.q_proj(query)))
        k = self.k_norm(self.split(self.k_proj(source)))
        return q, k, self.split(self.v_proj(source))

    def finish(self, mixed):
        return self.out_proj(mixed.transpose(-3, -2).flatten(-2))

    def forward(self, query, source):
        q, k, v = self.project(query, source)
        mixed = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.finish(mixed)

    def probabilities(self, q, k):
        """Eval-only expansion of SDPA for diagnostics and frozen interventions."""
        if self.training:
            raise RuntimeError("proxy probabilities require eval mode")
        return ((q @ k.transpose(-2, -1)) * (self.dim ** -0.5)).softmax(-1)


class SpatialProxyAttention(nn.Module):
    def __init__(self, d_model, num_heads, *, graph, proxy_num, attention_dropout=0.0,
                 use_qk_norm=True, use_gated_attention=False, use_edge_type_bias=False,
                 chunk_size=64, use_checkpoint=True, norm_eps=1e-6, head_dim=None):
        super().__init__()
        if use_gated_attention or use_edge_type_bias or not use_qk_norm:
            raise ValueError("SPA requires QK-Norm, no gate or edge bias")
        if type(proxy_num) is not int or proxy_num != 8:
            raise ValueError("expected eight proxies")
        if d_model % num_heads or head_dim not in (None, d_model // num_heads):
            raise ValueError("SPA projections preserve model width")
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("chunk_size must be positive or None")
        self.chunk_size = chunk_size
        self.use_checkpoint = use_checkpoint
        self.num_nodes = int(graph.num_nodes)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.inner_dim = self.d_model = d_model
        self.readout = nn.Linear(self.num_nodes, proxy_num)
        self.node2proxy = ProxyStage(d_model, num_heads, norm_eps, attention_dropout)
        self.proxy2node = ProxyStage(d_model, num_heads, norm_eps, attention_dropout)

    def queries(self, hidden):
        return self.readout(hidden.transpose(-2, -1)).transpose(-2, -1)

    def _chunk(self, roads, proxies):
        z = self.node2proxy(proxies, roads)
        return self.proxy2node(roads, z)

    def forward(self, x):
        batch, steps, nodes, width = x.shape
        if nodes != self.num_nodes:
            raise ValueError(f"{nodes} roads for a {self.num_nodes}-road readout")
        p = self.queries(x[:, -1])
        queries = p[:, None].expand(-1, steps, -1, -1).flatten(0, 1)
        roads = x.flatten(0, 1)
        size = self.chunk_size or len(roads)
        pieces = []
        for h, q in zip(roads.split(size), queries.split(size)):
            if self.use_checkpoint and torch.is_grad_enabled():
                pieces.append(checkpoint(self._chunk, h, q, use_reentrant=False))
            else:
                pieces.append(self._chunk(h, q))
        return torch.cat(pieces).reshape(batch, steps, nodes, width)
