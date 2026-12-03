"""Shared gate between the tensor that enters the TSF block and the block output.

``G = sigmoid(Linear(32, D)(SiLU(Linear(2D, 32)([H0, H1]))))``.
The last linear layer starts at zero, so ``G`` starts at 0.5.
``Hout = H0 + G * (H1 - H0)``: ``G = 0`` keeps the block input and ``G = 1``
returns the block output. One module is shared across batch, time, and roads.
"""

from __future__ import annotations

import torch
from torch import nn

TSF_IO_GATE_INIT = "zero_last_sigmoid_half"
TSF_IO_GATE_DIRECTION = "retain_update"


class TSFInputOutputGate(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int = 32) -> None:
        super().__init__()
        width = int(d_model)
        hidden = int(hidden_dim)
        if width < 1 or hidden < 1:
            raise ValueError(f"TSF IO gate widths must be positive, got d_model={width} hidden={hidden}")
        self.d_model = width
        self.hidden_dim = hidden
        self.init = TSF_IO_GATE_INIT
        self.direction = TSF_IO_GATE_DIRECTION
        self.first = nn.Linear(2 * width, hidden, bias=True)
        self.activation = nn.SiLU()
        self.last = nn.Linear(hidden, width, bias=True)
        if self.last.bias is None:
            raise RuntimeError("TSF IO gate output bias is required for the 0.5 initialization")
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def logits(self, h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        if h0.shape != h1.shape or int(h0.shape[-1]) != self.d_model:
            raise ValueError(f"TSF IO gate expected matching [..., {self.d_model}] tensors, got {tuple(h0.shape)} and {tuple(h1.shape)}")
        return self.last(self.activation(self.first(torch.cat((h0, h1), dim=-1))))

    def forward(self, h0: torch.Tensor, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``Hout`` and ``G``, both ``[B, T, N, D]``."""
        gate = torch.sigmoid(self.logits(h0, h1))
        return h0 + gate * (h1 - h0), gate

    def summary(self) -> dict[str, object]:
        return {
            "enabled": True,
            "hidden_dim": self.hidden_dim,
            "init": self.init,
            "direction": self.direction,
            "formula": "Hout = H0 + sigmoid(MLP([H0, H1])) * (H1 - H0)",
            "parameters": int(sum(param.numel() for param in self.parameters())),
        }
