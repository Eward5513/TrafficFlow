"""Versioned tensor layouts. The caller supplies immutable indices, never a file name."""
from collections import Counter
import hashlib

import torch
from torch import nn

ALIGNED_INIT = "original_node_shared_prefix"


def slot_check(ids, singletons=422):
    if singletons not in (422, 750, 1078):
        raise ValueError("invalid singleton count")
    size = singletons + (1406-singletons)//328
    if (not isinstance(ids, list) or len(ids) != 1406 or any(type(i) is not int for i in ids)
            or Counter(ids) != Counter({i: 1 if i < singletons else 328 for i in range(size)})):
        raise ValueError(f"expected {singletons} singletons and {size-singletons} shared slots of 328")
    return size


def layout_fields(layout):
    if layout in ("interaction", "center_all"):
        return dict(use_class_time_embedding=True, use_adaptive_embedding=False, adaptive_embedding_dim=None,
                    use_node_embedding=True, node_embedding_dim=16, base_embedding_dim=64,
                    adaptive_embedding_index_mode="relative_position", time_layout="tod_jointhour")
    width = {"slots": 32, "absorb_node": 48, "position_node_hour": 56, "nid_generated": 32,
             "rank_slots": 32, "position_generated": 32}[layout]
    return dict(use_class_time_embedding=False, use_adaptive_embedding=True, adaptive_embedding_dim=width,
                use_node_embedding=width == 32, node_embedding_dim=16 if width == 32 else 0,
                base_embedding_dim=96-width, time_layout="tod_only" if width == 56 else "tod_jointhour",
                adaptive_embedding_index_mode=layout)


def validate(config):
    rep = config.get("representation")
    if rep is None:
        if config.get("adaptive_embedding_index_mode") in ("slots", "absorb_node", "position_node_hour",
                                                         "nid_generated", "rank_slots", "position_generated"):
            raise ValueError("missing versioned representation")
        return
    required = dict(num_nodes=1406, input_window=12, steps_per_day=288, d_model=96,
                    value_embedding_mode="state_aux_gate", value_embedding_dim=32,
                    use_tod=False, use_dow=False, tod_embedding_dim=0, dow_embedding_dim=0,
                    embedding_fusion="concat", adaptive_embedding_fusion="concat", embedding_dropout_scope="base",
                    pretrain_id_axis="none", fixed_zero_tail_dim=0, use_inflow_statistics_embedding=False,
                    **layout_fields(rep["layout"]))
    aligned = rep["layout"] == "rank_slots" and rep.get("initialization") == ALIGNED_INIT
    if rep["version"] != (2 if aligned else 1) or any(config.get(k) != v for k, v in required.items()):
        raise ValueError(f"invalid representation geometry for {rep['layout']}")
    if rep["layout"] == "slots":
        slot_check(rep["slots"])
    elif rep["layout"] == "rank_slots":
        if rep["singletons"] not in (750, 1078):
            raise ValueError("unsupported rank partition")
        slot_check(rep["slots"], rep["singletons"])
        if aligned:
            if rep["singletons"] != 1078 or [i for i in rep["slots"] if i != 1078] != list(range(1078)):
                raise ValueError("aligned slots must be numbered in original node order")
        elif "initialization" in rep:
            raise ValueError("unknown rank-slot initialization")
    elif "slots" in rep:
        raise ValueError("unexpected slot mapping")
    if rep["layout"] == "position_generated" and (
        type(rep["condition_tod"]) is not bool or config["window_position_init_seed"] != 43
    ):
        raise ValueError("invalid per-position generator")
    if rep["layout"] == "nid_generated" and (
        rep["hidden"] not in (0, 64) or rep["activation"] != ("gelu" if rep["hidden"] else None)
        or rep["bias"] is not True or type(rep["independent_mean"]) is not bool
    ):
        raise ValueError("unsupported position generator")


class PerPosition(nn.Module):
    """A shared 32-output function of raw embedding rows and relative position."""
    index_mode = "position_generated"
    d_model = 32

    def __init__(self, config):
        super().__init__()
        from MSTT.model.adaptive_embedding import relative_xavier_bound
        nn.init.xavier_uniform_(torch.empty(12, 1406, 32))
        self.condition_tod = config.representation["condition_tod"]
        bound = relative_xavier_bound(12, 1406, 32)
        rng = torch.Generator(device="cpu").manual_seed(config.window_position_init_seed)
        self.pe_table = nn.Parameter(torch.empty(12, 8).uniform_(-bound, bound, generator=rng))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.generator = nn.Sequential(nn.Linear(32 if self.condition_tod else 24, 64),
                                           nn.GELU(), nn.Linear(64, 32))
        self.init_info = dict(PE_seed=config.window_position_init_seed, bound=bound, mlp_cpu_seed=42)

    def generate(self, z, tod, slots):
        # For NR this builds just one table. NTR uses the actual [batch, step] indices.
        batch = slots.size(0) if self.condition_tod else 1
        shape = (batch, 12, 1406, -1)
        parts = [z[None, None].expand(shape)]
        if self.condition_tod:
            hits = nn.functional.embedding(slots.long(), tod)
            if hasattr(self, "observe_tod"):
                self.observe_tod(hits, slots)
            parts.append(hits[:, :, None].expand(shape))
        parts.append(self.pe_table[None, :, None].expand(shape))
        return self.generator(torch.cat(parts, -1))

    def forward(self, hidden, z, tod, slots):
        branch = z.view_as(z)
        tail = self.generate(branch, tod, slots).expand(hidden.size(0), -1, -1, -1)
        observe(self, branch, tail)
        return torch.cat((hidden, tail), -1)

    def summary(self):
        return dict(condition_tod=self.condition_tod, persistent_table=False, position_shape=[12, 8],
                    generator={n: list(p.shape) for n, p in self.generator.named_parameters()},
                    generated_shape=["batch" if self.condition_tod else 1, 12, 1406, 32])


class GeneratedPositions(nn.Module):
    """Only the caller owns the road embedding. No saved or cached effective table."""
    index_mode = "nid_generated"
    d_model = 32

    def __init__(self, rep):
        super().__init__()
        # Keep all later modules and the training RNG on the original initialization stream.
        nn.init.xavier_uniform_(torch.empty(12, 1406, 32))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.generator = (nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 384))
                              if rep["hidden"] else nn.Linear(16, 384))
        # Fresh training sets the mean once on the training device before AdamW is built.
        self.road_mean = nn.Parameter(torch.zeros(1406, 32)) if rep["independent_mean"] else None
        self.init_info = dict(protocol=rep["initialization"], seed=42, hidden=rep["hidden"])

    def tables(self, z):
        h = self.generator(z).reshape(1406, 12, 32)
        if self.road_mean is None:
            return h, h
        return h, self.road_mean[:, None] + (h - h.mean(1, keepdim=True))

    def forward(self, hidden, z):
        branch = z.view_as(z)
        h, effective_table = self.tables(branch)
        observe(self, branch, h)
        tail = effective_table.transpose(0, 1).unsqueeze(0).expand(hidden.size(0), -1, -1, -1)
        return torch.cat((hidden, tail), -1)

    def summary(self):
        return dict(generated_shape=[1406, 12, 32], persistent_table=False,
                    generator={name: list(p.shape) for name, p in self.generator.named_parameters()},
                    generator_parameters=sum(p.numel() for p in self.generator.parameters()),
                    road_mean=None if self.road_mean is None else list(self.road_mean.shape),
                    mean_parameters=0 if self.road_mean is None else self.road_mean.numel(),
                    input_parameter="embedding.node_embedding.weight")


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
        if self.index_mode in ("slots", "rank_slots"):
            self.register_buffer("slot_ids", torch.tensor(config.representation["slots"], dtype=torch.long))
            size = slot_check(config.representation["slots"], config.representation.get("singletons", 422))
            if config.representation.get("initialization") == ALIGNED_INIT:
                # Singleton slots follow node order. The last slot keeps its old source,
                # even if that column was also selected for an independent road.
                nodes = torch.where(self.slot_ids < size - 1)[0]
                columns = torch.cat((nodes, nodes.new_tensor([size - 1])))
                weight = original.index_select(1, columns)
                self.init_info.update(protocol=ALIGNED_INIT,
                                      full_sha256=hashlib.sha256(original.numpy().tobytes()).hexdigest())
            else:
                weight = original[:, :size].clone()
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
        if self.index_mode in ("slots", "rank_slots"):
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
