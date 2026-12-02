"""Gate the four state embeddings with speed and the observation count.

``AuxiliaryStateGate`` is
``g = 2 * sigmoid(Linear(32, 32)(SiLU(Linear(2, 32)(aux))))``.
The last linear layer, weight and bias, is zero-initialized, so the logits
start at 0 and ``g`` starts at 1 for every finite input.
"""

from __future__ import annotations

import torch
from torch import nn

AUX_CHANNELS = 2
GATE_HIDDEN_DIM = 32
GATE_OUTPUT_DIM = 32
GATE_FORMULA = "2*sigmoid"


class AuxiliaryStateGate(nn.Module):
    """One shared map from the two auxiliary channels to 32 gate coefficients."""

    aux_channels = AUX_CHANNELS
    hidden_dim = GATE_HIDDEN_DIM
    output_dim = GATE_OUTPUT_DIM
    formula = GATE_FORMULA

    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(AUX_CHANNELS, GATE_HIDDEN_DIM, bias=True)
        self.activation = nn.SiLU()
        self.last = nn.Linear(GATE_HIDDEN_DIM, GATE_OUTPUT_DIM, bias=True)
        if self.last.bias is None:
            raise RuntimeError("auxiliary gate output bias is required for identity initialization")
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def compute_logits(self, aux: torch.Tensor) -> torch.Tensor:
        """``aux`` [..., 2] -> logits [..., 32]. Shared Linear(2, 32) then SiLU."""
        if aux.shape[-1] != AUX_CHANNELS:
            raise ValueError(f"auxiliary gate expects {AUX_CHANNELS} channels, got {tuple(aux.shape)}")
        return self.last(self.activation(self.first(aux)))

    def forward(self, aux: torch.Tensor) -> torch.Tensor:
        """``aux`` [..., 2] -> ``g`` [..., 32] in ``(0, 2)``."""
        return 2 * torch.sigmoid(self.compute_logits(aux))


class IndependentAuxiliaryStateGate(nn.Module):
    """Separate MLPs for speed and count, then one linear map to 32 gates.

    ``Speed -> Linear(1, 8) -> SiLU -> Linear(8, 8)`` and the same for count,
    with distinct parameters. The 16-d concatenation goes through ``Linear(16, 32)``
    only. That projection is zero-initialized, so ``g`` starts at 1.
    """

    aux_channels = AUX_CHANNELS
    hidden_dim = 8
    output_dim = GATE_OUTPUT_DIM
    formula = GATE_FORMULA

    def __init__(self) -> None:
        super().__init__()
        self.speed_mlp = nn.Sequential(
            nn.Linear(1, 8, bias=True),
            nn.SiLU(),
            nn.Linear(8, 8, bias=True),
        )
        self.count_mlp = nn.Sequential(
            nn.Linear(1, 8, bias=True),
            nn.SiLU(),
            nn.Linear(8, 8, bias=True),
        )
        self.gate_projection = nn.Linear(16, GATE_OUTPUT_DIM, bias=True)
        if self.gate_projection.bias is None:
            raise RuntimeError("independent auxiliary gate projection bias is required")
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.zeros_(self.gate_projection.bias)

    def compute_logits(self, aux: torch.Tensor) -> torch.Tensor:
        """``aux`` [..., 2] -> logits [..., 32]. No nonlinearity after the concat."""
        if aux.shape[-1] != AUX_CHANNELS:
            raise ValueError(f"independent auxiliary gate expects {AUX_CHANNELS} channels, got {tuple(aux.shape)}")
        speed = self.speed_mlp(aux[..., 0:1])
        count = self.count_mlp(aux[..., 1:2])
        return self.gate_projection(torch.cat((speed, count), dim=-1))

    def forward(self, aux: torch.Tensor) -> torch.Tensor:
        """``aux`` [..., 2] -> ``g`` [..., 32] in ``(0, 2)``."""
        return 2.0 * torch.sigmoid(self.compute_logits(aux))
