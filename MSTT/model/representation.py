"""Versioned tensor layouts. The caller supplies immutable indices, never a file name."""
from collections import Counter

import torch
from torch import nn


def slot_check(ids):
    if (not isinstance(ids, list) or len(ids) != 1406 or any(type(i) is not int for i in ids)
            or Counter(ids) != Counter({i: 1 if i < 422 else 328 for i in range(425)})):
        raise ValueError("expected exactly 422 singletons and three shared slots of 328")


def layout_fields(layout):
    if layout in ("interaction", "center_all"):
        return dict(use_class_time_embedding=True, use_adaptive_embedding=False, adaptive_embedding_dim=None,
                    use_node_embedding=True, node_embedding_dim=16, base_embedding_dim=64,
                    adaptive_embedding_index_mode="relative_position", time_layout="tod_jointhour")
    width = {"slots": 32, "absorb_node": 48, "position_node_hour": 56}[layout]
    return dict(use_class_time_embedding=False, use_adaptive_embedding=True, adaptive_embedding_dim=width,
                use_node_embedding=width == 32, node_embedding_dim=16 if width == 32 else 0,
                base_embedding_dim=96-width, time_layout="tod_only" if width == 56 else "tod_jointhour",
                adaptive_embedding_index_mode=layout)


def validate(config):
    rep = config.get("representation")
    if rep is None:
        if config.get("adaptive_embedding_index_mode") in ("slots", "absorb_node", "position_node_hour"):
            raise ValueError("missing versioned representation")
        return
    required = dict(num_nodes=1406, input_window=12, steps_per_day=288, d_model=96,
                    value_embedding_mode="state_aux_gate", value_embedding_dim=32,
                    use_tod=False, use_dow=False, tod_embedding_dim=0, dow_embedding_dim=0,
                    embedding_fusion="concat", adaptive_embedding_fusion="concat", embedding_dropout_scope="base",
                    pretrain_id_axis="none", fixed_zero_tail_dim=0, use_inflow_statistics_embedding=False,
                    **layout_fields(rep["layout"]))
    if rep["version"] != 1 or any(config.get(k) != v for k, v in required.items()):
        raise ValueError(f"invalid representation geometry for {rep['layout']}")
    if rep["layout"] == "slots":
        slot_check(rep["slots"])
    elif "slots" in rep:
        raise ValueError("unexpected slot mapping")


def effective(name, table, mode):
    if name == "st" and mode in ("interaction", "center_all"):
        return table - table.mean(1, True) - table.mean(0, True) + table.mean((0, 1), True)
    if mode == "center_all":
        if name == "jointhour":
            pair = table.reshape(2, 24, 8)
            return (pair - pair.mean(0, True)).reshape_as(table)
        if name in ("nid", "tod", "pe"):
            return table - table.mean(0, True)
    return table


def observe(module, used, table):
    # Instrument the actual [B,R,I,D] use, downstream of every gather and expand.
    observer = getattr(module, "observe_use", None)
    if observer is not None:
        observer(used, table)


class PositionTable(nn.Module):
    """Convert fresh E draws once. Remove absorbed tables before creating AdamW."""

    def __init__(self, config, embedding):
        super().__init__()
        self.index_mode = config.adaptive_embedding_index_mode
        self.d_model = config.adaptive_embedding_dim
        original = nn.init.xavier_uniform_(torch.empty(12, 1406, 32))
        self.init_info = dict(source="fresh E", shape=[12, 1406, 32], layout=self.index_mode)
        if self.index_mode == "slots":
            self.register_buffer("slot_ids", torch.tensor(config.representation["slots"], dtype=torch.long))
            weight = original[:, :425].clone()
        else:
            nodes = embedding.node_embedding.weight.detach().expand(12, -1, -1)
            embedding.node_embedding = None
            embedding.widths["node"] = 0
            embedding.d_model = config.base_embedding_dim
            embedding.defer_dropout = True
            weight = torch.cat([nodes, original], -1)
            if self.index_mode == "position_node_hour":
                hours = embedding.time_tables.jointhour.detach()
                del embedding.time_tables.jointhour
                embedding.time_tables.layout = embedding.time_layout = "tod_only"
                embedding.widths["time"] = 8
                joint = torch.empty(12, 1406, 48, 56)
                joint[..., :48].copy_(weight.unsqueeze(2))
                joint[..., 48:].copy_(hours)
                weight = joint
        self.adaptive_embedding = nn.Parameter(weight)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if hasattr(self, "slot_ids"):
            saved = state_dict.get(prefix + "slot_ids")
            if saved is None or saved.dtype != torch.long or not torch.equal(saved.cpu(), self.slot_ids.cpu()):
                raise ValueError("checkpoint slot mapping mismatch")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, hidden, time_of_day, day_type, dropout):
        table = self.adaptive_embedding
        b = hidden.size(0)
        if self.index_mode == "slots":
            used = table.index_select(1, self.slot_ids).unsqueeze(0).expand(b, -1, -1, -1)
            observe(self, used, table)
            return torch.cat((hidden, used), -1)
        if self.index_mode == "position_node_hour":
            from MSTT.model.embedding import replacement_time_indices
            from MSTT.time_tables import joint_hour_index
            q = joint_hour_index(*replacement_time_indices(time_of_day, day_type, b, 12, 288))
            r = torch.arange(12, device=q.device)
            i = torch.arange(1406, device=q.device)
            used = table[r[None, :, None], i, q[:, :, None]]
            calendar = torch.cat((hidden[..., 32:], used[..., 48:]), -1)
        else:
            used = table.unsqueeze(0).expand(b, -1, -1, -1)
            calendar = hidden[..., 32:]
        observe(self, used, table)
        base = torch.cat((hidden[..., :32], used[..., :16], calendar), -1)
        return torch.cat((dropout(base), used[..., 16:48]), -1)
