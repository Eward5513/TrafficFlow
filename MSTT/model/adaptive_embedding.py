"""Spatio-temporal adaptive embedding (STAEformer ``adaptive_embedding``).

``index_mode="relative_position"`` (default, every older checkpoint): one
learnable ``[T, N, D]`` table shared by every sample. ``T`` is the relative
history position 0 .. input_window-1, ``N`` the road in R-graph order, ``D`` the
hidden width. It does not depend on the input values or on the calendar, so it
is neither the TOD/DOW nor the node embedding.

``index_mode="road_dow_tod"``: one free ``[7 * steps_per_day, N, D]`` table
(``W = 2016`` week slots, road, width). History step ``t`` of a window reads row
``day_of_week * steps_per_day + time_of_day`` of its own calendar, so the same
absolute week slot hits the same row whatever its position inside the window.
The parameter keeps the name ``adaptive_embedding`` and is stored with the week
slot first and the road second; a forward gathers only the hit rows.

``index_mode="road_tod"``: one free ``[steps_per_day, N, D]`` table (``W = 288`` five-minute slots, road,
width, 12,957,696 parameters at N=1406, D=32). History step ``t`` of a window reads row ``time_of_day`` of its own
calendar. Different dates, weekdays and window positions that meet the same road at the same slot ``s`` share one
vector; there is no day-of-week axis. Same parameter name, same independent per-element initialization and isolated
CPU generator as ``road_dow_tod``.

MSTT supports addition (legacy default) or independent concatenation.
``base`` and ``value_only`` drop before this module. ``full`` concatenates
first and drops the joined tensor in ``MSTT._embed_shared``. Initialization
follows STAEformer (``xavier_uniform_``); the week-slot table draws every
element independently from the bound Xavier-uniform would use on the original
``[T, N, D]`` tensor.
"""

from __future__ import annotations

import math

import torch
from torch import nn

INDEX_MODES = ("relative_position", "road_dow_tod", "road_tod")


def relative_xavier_bound(input_window: int, num_nodes: int, d_model: int) -> float:
    """Xavier-uniform bound of the original ``[T, N, D]`` tensor (fans from that shape)."""
    fan_in, fan_out = nn.init._calculate_fan_in_and_fan_out(torch.empty(int(input_window), int(num_nodes), int(d_model)))
    return math.sqrt(6.0 / float(fan_in + fan_out))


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
        if index_mode not in INDEX_MODES:
            raise ValueError(f"unknown adaptive index mode {index_mode!r}")
        self.fusion = fusion
        self.index_mode = index_mode
        self.input_window = int(input_window)
        self.num_nodes = int(num_nodes)
        self.d_model = int(d_model)
        self.steps_per_day = int(steps_per_day)
        self.week_slots = 7 * self.steps_per_day
        # Rows of the slot-indexed table: 2016 week slots, or 288 day slots for road_tod.
        self.num_slots = self.steps_per_day if index_mode == "road_tod" else self.week_slots
        self.init_info: dict = {}
        # Row-hit bookkeeping for the week-slot table (plain attributes, never in the state dict).
        self.count_lookups = False
        self.last_slots: torch.Tensor | None = None
        self._history_hits: torch.Tensor | None = None
        self._target_hits: torch.Tensor | None = None
        self._unique_per_batch: list[int] = []
        if index_mode == "relative_position":
            self.adaptive_embedding = nn.Parameter(torch.empty(self.input_window, self.num_nodes, self.d_model))
            nn.init.xavier_uniform_(self.adaptive_embedding)
            return
        if fusion != "concat":
            raise ValueError(f"{index_mode} adaptive embedding is concatenated, not added")
        # Consume the global generator exactly like the original [T, N, D] Xavier draw, so every module built
        # after this one (projection, ...) starts from the same weights as the relative-position model.
        scratch = torch.empty(self.input_window, self.num_nodes, self.d_model)
        nn.init.xavier_uniform_(scratch)
        del scratch
        bound = relative_xavier_bound(self.input_window, self.num_nodes, self.d_model)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(init_seed))
        table = torch.empty(self.num_slots, self.num_nodes, self.d_model)
        table.uniform_(-bound, bound, generator=generator)
        self.adaptive_embedding = nn.Parameter(table)
        self.init_info = {
            "distribution": "independent_uniform_per_element",
            "bound": bound,
            "bound_source": f"xavier_uniform of the original [{self.input_window},{self.num_nodes},{self.d_model}] tensor",
            "rng": "torch.Generator(cpu) seeded with identity_init_seed",
            "seed": int(init_seed),
            "global_rng_advanced_like_original_table": True,
        }

    # ------------------------------------------------------------------ lookup bookkeeping
    def begin_epoch_counts(self) -> None:
        device = self.adaptive_embedding.device
        self._history_hits = torch.zeros(self.num_slots, dtype=torch.int64, device=device)
        self._target_hits = torch.zeros(self.num_slots, dtype=torch.int64, device=device)
        self._unique_per_batch = []

    def pull_epoch_counts(self) -> dict | None:
        if self._history_hits is None:
            return None
        pulled = {
            "history": self._history_hits.cpu(),
            "target": self._target_hits.cpu(),
            "unique_slots_per_batch": list(self._unique_per_batch),
        }
        self._history_hits = None
        self._target_hits = None
        self._unique_per_batch = []
        return pulled

    def week_slot_index(self, time_of_day: torch.Tensor | None, day_of_week: torch.Tensor | None, batch: int, steps: int) -> torch.Tensor:
        from MSTT.model.embedding import _check_index

        tod = _check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day)
        dow = _check_index(day_of_week, "day_of_week", batch, steps, 7)
        return dow * self.steps_per_day + tod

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
        if self.index_mode in ("road_dow_tod", "road_tod"):
            batch, steps = int(hidden.shape[0]), int(hidden.shape[1])
            if self.index_mode == "road_tod":
                from MSTT.model.embedding import _check_index

                slots = _check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day)
            else:
                slots = self.week_slot_index(time_of_day, day_of_week, batch, steps)
            self.last_slots = slots.detach()
            if self.count_lookups and self.training and torch.is_grad_enabled():
                if self._history_hits is None:
                    self.begin_epoch_counts()
                flat = slots.detach().reshape(-1)
                self._history_hits += torch.bincount(flat, minlength=self.num_slots)
                self._target_hits += torch.bincount(slots[:, -1].detach(), minlength=self.num_slots)
                self._unique_per_batch.append(int(torch.unique(flat).numel()))
            joint = self.adaptive_embedding.index_select(0, slots.reshape(-1)).reshape(
                batch, steps, self.num_nodes, self.d_model
            )
            return torch.cat((hidden, joint), dim=-1)
        table = self.adaptive_embedding.unsqueeze(0)
        if self.fusion == "concat":
            return torch.cat((hidden, table.expand(hidden.shape[0], -1, -1, -1)), dim=-1)
        return hidden + table
