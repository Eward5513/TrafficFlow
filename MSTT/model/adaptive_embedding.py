"""Relative history position by road. Preserve the original Xavier draw."""
from __future__ import annotations

import torch
from torch import nn


class AdaptiveEmbedding(nn.Module):
    def __init__(
        self,
        *,
        input_window: int,
        num_nodes: int,
        d_model: int,
        fusion: str = "add",
        index_mode: str = "relative_position",
        steps_per_day: int = 288,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        if fusion not in ("add", "concat"):
            raise ValueError(f"unknown adaptive fusion {fusion!r}")
        if index_mode != "relative_position":
            raise ValueError(f"unknown adaptive index mode {index_mode!r}")
        self.fusion = fusion
        self.index_mode = index_mode
        self.input_window = int(input_window)
        self.num_nodes = int(num_nodes)
        self.d_model = int(d_model)
        self.init_info = {}
        self.adaptive_embedding = nn.Parameter(torch.empty(self.input_window, self.num_nodes, self.d_model))
        nn.init.xavier_uniform_(self.adaptive_embedding)

    def forward(
        self,
        hidden: torch.Tensor,
        time_of_day: torch.Tensor | None = None,
        day_of_week: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``hidden`` [B, T, N, D] + table -> [B, T, N, D (+ table width)]."""
        expected = (self.input_window, self.num_nodes, self.d_model)
        if hidden.ndim != 4 or tuple(hidden.shape[1:3]) != expected[:2] or (self.fusion == "add" and hidden.shape[-1] != self.d_model):
            raise ValueError(f"expected [B, {expected[0]}, {expected[1]}, {expected[2]}], got {tuple(hidden.shape)}")
        table = self.adaptive_embedding.unsqueeze(0)
        if self.fusion == "concat":
            return torch.cat((hidden, table.expand(hidden.shape[0], -1, -1, -1)), dim=-1)
        return hidden + table
