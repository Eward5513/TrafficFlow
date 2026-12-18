"""Static road classes crossed with arranged-rest hours, plus window position."""

from __future__ import annotations

import torch
from torch import nn

from MSTT.model.adaptive_embedding import relative_xavier_bound
from MSTT.model.embedding import replacement_time_indices
from MSTT.model.representation import effective, observe
from MSTT.time_tables import joint_hour_index


class ClassTimeEmbedding(nn.Module):
    def __init__(self, config, class_ids: torch.Tensor) -> None:
        super().__init__()
        k = config.class_time_class_count
        self.base_dim = config.base_embedding_dim
        self.mode = (getattr(config, "representation", None) or {}).get("layout")
        if (
            not isinstance(class_ids, torch.Tensor) or class_ids.dtype != torch.int64
            or class_ids.shape != (config.num_nodes,)
            or class_ids.unique().cpu().tolist() != list(range(k))
        ):
            raise ValueError("ST requires a verified int64 road mapping with exactly K nonempty classes")
        self.register_buffer("class_ids", class_ids.detach().clone())
        # Match the global RNG advance of E before constructing the projection.
        nn.init.xavier_uniform_(torch.empty(12, 1406, 32))
        bound = relative_xavier_bound(12, 1406, 32)
        self.init_info = {
            "distribution": "uniform", "bound": bound, "bound_source": "xavier_uniform of [12,1406,32]",
            "ST_seed": config.class_time_init_seed, "PE_seed": config.window_position_init_seed,
            "generator": "independent CPU generators",
        }
        self.st_table = nn.Parameter(torch.empty(k, 48, config.class_time_dim))
        self.pe_table = nn.Parameter(torch.empty(12, 8))
        with torch.no_grad():
            for table, seed in (
                (self.st_table, config.class_time_init_seed), (self.pe_table, config.window_position_init_seed),
            ):
                table.uniform_(-bound, bound, generator=torch.Generator(device="cpu").manual_seed(seed))

    def forward(self, base, time_of_day, day_type):
        batch, steps, roads, width = base.shape
        if (steps, roads, width) != (12, 1406, self.base_dim):
            raise ValueError(f"ST + PE8 expected base [B,12,1406,{self.base_dim}], got {tuple(base.shape)}")
        slot, kind = replacement_time_indices(time_of_day, day_type, batch, steps, 288)
        rows = joint_hour_index(slot, kind)
        table = effective("st", self.st_table, self.mode)
        st = table[self.class_ids[None, None, :], rows[:, :, None]]
        observe(self, st, table)
        pe = effective("pe", self.pe_table, self.mode)[None, :, None, :].expand(batch, steps, roads, -1)
        return torch.cat((base, st, pe), dim=-1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # This also protects callers outside the formal train/evaluate entry points.
        key = prefix + "class_ids"
        saved = state_dict.get(key)
        if saved is None or saved.dtype != torch.int64 or not torch.equal(saved.cpu(), self.class_ids.cpu()):
            raise ValueError(f"checkpoint {key} differs from the verified external road mapping")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def summary(self):
        return {
            "enabled": True,
            "index": {"ST": "class_ids[n], 24 * day_type[b,t] + time_of_day[b,t] // 12", "PE": "t"},
            "ST_shape": list(self.st_table.shape), "PE_shape": list(self.pe_table.shape),
            "ST_parameters": self.st_table.numel(), "PE_parameters": self.pe_table.numel(),
            "parameters": self.st_table.numel() + self.pe_table.numel(),
            "class_sizes": torch.bincount(self.class_ids).cpu().tolist(),
            "initialization": self.init_info,
        }
