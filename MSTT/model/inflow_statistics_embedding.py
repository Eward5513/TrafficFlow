"""Explicit daily and hourly inflow statistics embeddings.

The normalized history tables are buffers, not parameters. Two unshared MLPs
map them to the widths requested by the config. Daily features do not depend
on the token, so that MLP runs once per forward. Hour features are selected
by each token's own time-of-day slot.
"""

from __future__ import annotations

import torch
from torch import nn

from MSTT.data.inflow_statistics import HOURS_PER_DAY, STEPS_PER_DAY, STEPS_PER_HOUR


class InflowStatisticsEmbedding(nn.Module):
    def __init__(
        self,
        daily_stats: torch.Tensor,
        hourly_stats: torch.Tensor,
        *,
        daily_dim: int = 16,
        hourly_dim: int = 16,
        steps_per_hour: int = STEPS_PER_HOUR,
        steps_per_day: int = STEPS_PER_DAY,
    ) -> None:
        super().__init__()
        daily = torch.as_tensor(daily_stats, dtype=torch.float32).contiguous()
        hourly = torch.as_tensor(hourly_stats, dtype=torch.float32).contiguous()
        if daily.ndim != 2 or int(daily.shape[-1]) != 2:
            raise ValueError(f"daily statistics must be [N, 2], got {tuple(daily.shape)}")
        if hourly.ndim != 3 or int(hourly.shape[1]) != HOURS_PER_DAY or int(hourly.shape[-1]) != 2:
            raise ValueError(f"hourly statistics must be [N, 24, 2], got {tuple(hourly.shape)}")
        if int(daily.shape[0]) != int(hourly.shape[0]):
            raise ValueError("daily and hourly statistics name different road counts")
        if int(daily_dim) < 1 or int(hourly_dim) < 1:
            raise ValueError("statistics embedding widths must be positive")
        if not bool(torch.isfinite(daily).all() and torch.isfinite(hourly).all()):
            raise ValueError("statistics embeddings received a non-finite table")
        self.daily_dim = int(daily_dim)
        self.hourly_dim = int(hourly_dim)
        self.steps_per_hour = int(steps_per_hour)
        self.steps_per_day = int(steps_per_day)
        self.num_nodes = int(daily.shape[0])
        self.daily_mlp = nn.Sequential(
            nn.Linear(2, self.daily_dim),
            nn.SiLU(),
            nn.Linear(self.daily_dim, self.daily_dim),
        )
        self.hourly_mlp = nn.Sequential(
            nn.Linear(2, self.hourly_dim),
            nn.SiLU(),
            nn.Linear(self.hourly_dim, self.hourly_dim),
        )
        self.register_buffer("daily_stats", daily, persistent=True)
        self.register_buffer("hourly_stats", hourly, persistent=True)

    def forward(self, time_of_day: torch.Tensor, *, batch: int, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``daily [B, T, N, Dd]`` and ``hourly [B, T, N, Dh]``."""
        hour_index = self.hour_index(time_of_day, batch=batch, steps=steps)
        daily = self.daily_mlp(self.daily_stats)
        if daily.shape != (self.num_nodes, self.daily_dim):
            raise RuntimeError(f"daily statistics embedding shape {tuple(daily.shape)}")
        daily = daily.view(1, 1, self.num_nodes, self.daily_dim).expand(int(batch), int(steps), -1, -1)
        hourly_table = self.hourly_mlp(self.hourly_stats)
        if hourly_table.shape != (self.num_nodes, HOURS_PER_DAY, self.hourly_dim):
            raise RuntimeError(f"hourly statistics embedding shape {tuple(hourly_table.shape)}")
        hourly_table = hourly_table.permute(1, 0, 2)
        hourly = hourly_table[hour_index]
        if hourly.shape != (int(batch), int(steps), self.num_nodes, self.hourly_dim):
            raise RuntimeError(f"indexed hourly embedding shape {tuple(hourly.shape)}")
        return daily, hourly

    def hour_index(self, time_of_day: torch.Tensor, *, batch: int, steps: int) -> torch.Tensor:
        if time_of_day is None or time_of_day.ndim != 2 or tuple(time_of_day.shape) != (int(batch), int(steps)):
            raise ValueError(f"time_of_day must be [B, T]=({batch}, {steps})")
        if time_of_day.dtype not in (torch.int32, torch.int64):
            raise ValueError("time_of_day must be an integer slot index")
        if bool((time_of_day < 0).any()) or bool((time_of_day >= self.steps_per_day).any()):
            raise ValueError(f"time_of_day outside [0, {self.steps_per_day})")
        hour_index = time_of_day.long() // self.steps_per_hour
        if bool((hour_index < 0).any()) or bool((hour_index >= HOURS_PER_DAY).any()):
            raise ValueError("hour index outside 0..23")
        return hour_index

    def parameter_count(self) -> dict[str, int]:
        daily = int(sum(param.numel() for param in self.daily_mlp.parameters()))
        hourly = int(sum(param.numel() for param in self.hourly_mlp.parameters()))
        return {"daily_mlp": daily, "hourly_mlp": hourly, "total": daily + hourly, "buffers": 0}

    def summary(self) -> dict[str, object]:
        counts = self.parameter_count()
        return {
            "enabled": True,
            "status": "enabled",
            "daily_input_dim": 2,
            "daily_output_dim": self.daily_dim,
            "hourly_input_dim": 2,
            "hourly_output_dim": self.hourly_dim,
            "hours": HOURS_PER_DAY,
            "steps_per_hour": self.steps_per_hour,
            "daily_mlp": f"Linear(2,{self.daily_dim}) -> SiLU -> Linear({self.daily_dim},{self.daily_dim})",
            "hourly_mlp": f"Linear(2,{self.hourly_dim}) -> SiLU -> Linear({self.hourly_dim},{self.hourly_dim})",
            "daily_parameters": counts["daily_mlp"],
            "hourly_parameters": counts["hourly_mlp"],
            "statistics_buffer_parameters": 0,
            "shared_across": "roads, time, and batch; the two MLPs do not share weights",
            "daily_broadcast": "one MLP evaluation per forward, then expand over batch and time",
            "hourly_index": "time_of_day // 12 for each token",
            "concat_after": "adaptive embedding",
        }
