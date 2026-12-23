"""Replacement for the TOD8+DOW8 pair. The default layout is the historical pair and is not this module.

The Stage 2 tod_only layout emits 8 channels and the other replacement layouts emit 16, broadcast over roads, from the real slot ``s`` and the official day type
``d`` (0 work, 1 rest). Tables are ordinary parameters. They are initialised from an isolated CPU generator so they
do not move the global RNG; the caller still burns the same global draws the old TOD and DOW constructors used, which
keeps the shared modules on the same initialisation as Adaptive32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

LAYOUTS = ("tod_dow", "tod_daytype", "hour_daytype", "joint_slot", "joint_hour", "tod_jointhour", "tod_only")
NEW_LAYOUTS = LAYOUTS[1:]
WIDTH = 16


def time_width(layout: str) -> int:
    return 0 if layout == "tod_dow" else sum(width for _, width in shapes(layout).values())


def shapes(layout: str) -> dict[str, tuple[int, int]]:
    if layout == "tod_only":
        return {"tod": (288, 8)}
    if layout == "tod_daytype":
        return {"tod": (288, 8), "daytype": (2, 8)}
    if layout == "hour_daytype":
        return {"hour": (24, 8), "daytype": (2, 8)}
    if layout == "joint_slot":
        return {"joint": (576, 16)}
    if layout == "joint_hour":
        return {"joint": (48, 16)}
    if layout == "tod_jointhour":
        return {"tod": (288, 8), "jointhour": (48, 8)}
    raise ValueError(f"unknown time layout {layout!r}")


def joint_hour_index(slot: torch.Tensor, day_type: torch.Tensor) -> torch.Tensor:
    return 24 * day_type + slot // 12


class TimeTables(nn.Module):
    def __init__(self, layout: str, *, seed: int = 42) -> None:
        super().__init__()
        if layout not in NEW_LAYOUTS:
            raise ValueError(f"time layout {layout!r} is not a replacement table")
        self.layout = layout
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        for name, shape in shapes(layout).items():
            weight = nn.Parameter(torch.empty(*shape))
            nn.init.trunc_normal_(weight, std=0.02, generator=generator)
            self.register_parameter(name, weight)

    def _row(self, name: str, index: torch.Tensor) -> torch.Tensor:
        weight = getattr(self, name)
        if getattr(self, "center", False):
            from MSTT.model.representation import effective
            weight = effective(name, weight, "center_all")
        values = F.embedding(index, weight)
        if name == "tod" and hasattr(self, "observe_tod"):
            self.observe_tod(values, index)
        return values

    def forward(self, time_of_day: torch.Tensor, day_type: torch.Tensor) -> torch.Tensor:
        """``time_of_day`` and ``day_type`` are ``[B, T]`` long. Returns ``[B, T, time_width(layout)]``."""
        slot = time_of_day.long()
        if self.layout == "tod_only":
            return self._row("tod", slot)
        kind = day_type.long()
        if self.layout == "tod_daytype":
            return torch.cat((self._row("tod", slot), self._row("daytype", kind)), dim=-1)
        if self.layout == "hour_daytype":
            return torch.cat((self._row("hour", slot // 12), self._row("daytype", kind)), dim=-1)
        if self.layout == "joint_slot":
            return self._row("joint", kind * 288 + slot)
        if self.layout == "joint_hour":
            return self._row("joint", joint_hour_index(slot, kind))
        return torch.cat((self._row("tod", slot), self._row("jointhour", joint_hour_index(slot, kind))), dim=-1)
