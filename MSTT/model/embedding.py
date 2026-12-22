"""Input embedding: value projection plus road, time-of-day, and day-of-week embeddings.

``value_embedding_mode="joint_linear"`` (default) maps every input channel with
one ``Linear(C_in, value_dim)`` stored as ``value_projection``.
``value_embedding_mode="separate_mlp"`` requires concat fusion. Each input
channel keeps its own ``Linear(1, width) -> SiLU -> Linear(width, width)``,
``width = value_dim / C_in``, and the outputs are concatenated back to
``value_dim``. There is no projection back to a shorter vector. Four state
channels use width 8 and stay 32-d. The six-channel ``all_sp_c`` input uses
width 8 and is 48-d. Slice order is the dataset channel axis. The MLPs share
no parameters. ``dropout_scope="base"`` drops the finished base embedding
once. ``dropout_scope="value_only"`` drops only the value part, then
concatenates node, TOD, and DOW with no second dropout.
``dropout_scope="full"`` returns that same fused tensor with no dropout;
``MSTT._embed_shared`` applies this module's dropout once after the adaptive
embedding. The MLPs themselves have none. ``value_only`` requires concat.
``full`` accepts ``add`` and ``concat``.

``value_embedding_mode="state_aux_gate"`` keeps ``in_channels=6`` and uses
four of those MLPs on the traffic states (width 8, concatenated to 32). The
standardized speed and observation-count channels are not extra value
features. ``AuxiliaryStateGate`` maps them to 32 coefficients,
``g = 2 * sigmoid(.)``, and the state embedding is multiplied by ``g`` before
the road, TOD, and DOW parts are concatenated. The gate's last linear layer
is zero-initialized, so ``g`` starts at 1. Forward does not store the gate.

``pretrain_id_axis="staged_nid_tid"`` is the 80-d staged layout: Value32 |
NID16 (``node_embedding``) | TID16 (``week_embedding``, row ``dow * 288 + tod``)
| STID16 (always zero, no parameter). Both tables exist in both stages with
identical state_dict keys. Stage ``nid`` trains the road table and feeds an
explicit zero TID slice; stage ``tid`` freezes road and trains week. Overrides
and lookup counts are addressed by table name (``"road"`` or ``"week"``).

``pretrain_id_axis="road_week"`` is the free joint layout: Value32 | NID16
(``node_embedding``, one row per road) | TOW16 (``week_embedding``, row
``dow * 288 + tod`` of each history step). Both tables are trained together from
the start, there is no stage, no frozen table, and no zero slice. The embedding
width is the base width (value + NID + TOW); a later adaptive table is appended
by ``MSTT`` and does not change this module. Lookups, overrides, and counts are
addressed by table name (``"road"`` or ``"week"``) exactly as in the staged
layout. ``override_identities(road=None, week=None)`` replaces either or both.

``fusion="add"`` (v0.1): every part maps to ``d_model`` and the parts are
summed. ``fusion="concat"`` (v0.2 default): each part has its own width,
is broadcast to ``[B, T, N, d_i]``, and the parts are concatenated in the
order value, node, TOD, DOW; the widths must sum to ``d_model``. A disabled
part contributes zeros of its width so the backbone input stays ``d_model``.
Parameter names are the same in both modes. TOD/DOW are known calendar
features passed as integer indexes; they are not traffic channels and do not
count toward ``in_channels``.

``identity_axis="week"`` or ``"road"`` is the single-axis pretraining path.
It keeps the four state MLPs and the speed/count gate, then concatenates only
that Value32 with one 16-d table: week slot ``dow * steps_per_day + tod``, or
the node table. Disabled TOD, DOW, and the other identity are not allocated
and are not zero-filled. ``identity_axis="none"`` is the legacy four-part
concat, including zero fill for a disabled part.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from MSTT.model.auxiliary_gate import (
    AUX_CHANNELS,
    AuxiliaryStateGate,
    IndependentAuxiliaryStateGate,
)

FUSION_MODES = ("add", "concat")
EMBEDDING_DROPOUT_SCOPES = ("base", "value_only", "full")
AUX_GATE_MODES = ("state_aux_gate", "state_aux_gate_independent_mlp")
VALUE_EMBEDDING_MODES = ("joint_linear", "separate_mlp", *AUX_GATE_MODES)
STATE_AUX_BRANCHES = 4
STATE_AUX_VALUE_DIM = 32
ZERO_WIDTH_PARTS = ("node", "tod", "dow")
STAGED_AXIS = "staged_nid_tid"
JOINT_AXIS = "road_week"
IDENTITY_AXES = ("none", "week", "road", STAGED_AXIS, JOINT_AXIS)
TWO_TABLE_AXES = (STAGED_AXIS, JOINT_AXIS)
JOINT_SEGMENTS = (("value", 0, 32), ("nid", 32, 48), ("tow", 48, 64))
STAGED_STAGES = ("nid", "tid")
STAGED_ID_DIM = 16
STAGED_SEGMENTS = (("value", 0, 32), ("nid", 32, 48), ("tid", 48, 64), ("stid", 64, 80))
IDENTITY_INIT = "trunc_normal_std_0.02_isolated_cpu_generator"


def resolve_embedding_dims(
    d_model,
    base_dim=None,
    adaptive_dim=None,
    *,
    adaptive=False,
    fusion="add",
    extra_concat_dim=0,
    zero_tail_dim=0,
    independent_concat_dim=0,
):
    """Resolve base/table/backbone widths without changing legacy additive models.

    ``extra_concat_dim`` is appended after an active concatenated adaptive
    table. Omitting it, or passing 0, keeps the previous widths. A disabled
    adaptive table still needs a positive inactive width so the old check
    holds; that width is not instantiated.
    """
    if fusion not in FUSION_MODES:
        raise ValueError(f"unknown adaptive fusion {fusion!r}")
    extra = int(extra_concat_dim)
    if extra < 0:
        raise ValueError(f"extra concat width must be non-negative, got {extra}")
    base = int(d_model if base_dim is None else base_dim)
    table = int(base if adaptive_dim is None else adaptive_dim)
    active_table = table if adaptive and fusion == "concat" else 0
    if extra and active_table == 0:
        raise ValueError("extra concat width requires an active concatenated adaptive embedding")
    tail = int(zero_tail_dim)
    if tail < 0:
        raise ValueError(f"fixed zero tail width must be non-negative, got {tail}")
    if tail and (adaptive or extra or fusion != "concat"):
        raise ValueError("a fixed zero tail is only defined for concat fusion with no adaptive or statistics table")
    independent = int(independent_concat_dim)
    if independent < 0 or (independent and (adaptive or extra or tail or fusion != "concat")):
        raise ValueError("independent trainable tail requires concat without adaptive, statistics or a fixed tail")
    output = base + active_table + extra + tail + independent
    if base < 1 or table < 1 or output != int(d_model):
        raise ValueError(
            f"embedding base={base}, adaptive={table}, extra={extra}, zero_tail={tail}, fusion={fusion}, "
            f"enabled={adaptive} != backbone={d_model}"
        )
    if adaptive and fusion == "add" and base != table:
        raise ValueError("add adaptive embedding requires equal base and table widths")
    return base, table


class InputEmbedding(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        d_model: int,
        num_nodes: int,
        steps_per_day: int = 288,
        use_node_embedding: bool = True,
        use_tod: bool = True,
        use_dow: bool = True,
        dropout: float = 0.0,
        fusion: str = "add",
        value_embedding_mode: str = "joint_linear",
        value_dim: int | None = None,
        node_dim: int | None = None,
        tod_dim: int | None = None,
        dow_dim: int | None = None,
        dropout_scope: str = "base",
        identity_axis: str = "none",
        identity_dim: int | None = None,
        identity_init_seed: int = 42,
        staged_stage: str = "none",
        time_layout: str = "tod_dow",
    ) -> None:
        super().__init__()
        if fusion not in FUSION_MODES:
            raise ValueError(f"embedding fusion {fusion!r} not in {FUSION_MODES}")
        if dropout_scope not in EMBEDDING_DROPOUT_SCOPES:
            raise ValueError(f"embedding dropout scope {dropout_scope!r} not in {EMBEDDING_DROPOUT_SCOPES}")
        if dropout_scope == "value_only" and fusion != "concat":
            raise ValueError("embedding_dropout_scope=value_only requires fusion='concat'")
        self.fusion = fusion
        self.dropout_scope = dropout_scope
        self.in_channels = int(in_channels)
        self.num_nodes = int(num_nodes)
        self.steps_per_day = int(steps_per_day)
        self.d_model = int(d_model)
        self.identity_axis = str(identity_axis)
        if self.identity_axis not in IDENTITY_AXES:
            raise ValueError(f"identity_axis {identity_axis!r} not in {IDENTITY_AXES}")
        self.identity_init_seed = int(identity_init_seed)
        self.week_embedding = None
        self._identity_override = None
        self.last_hit_mask = None
        self.last_slots = None
        self.last_output_shape = None
        self._lookup_history = None
        self._lookup_target = None
        self.staged_stage = str(staged_stage)
        self.time_layout = str(time_layout)
        self.time_tables = None
        self.last_hit_masks = None
        self._staged_counts = None
        if self.identity_axis != STAGED_AXIS and self.staged_stage != "none":
            raise ValueError(f"staged_stage={self.staged_stage!r} requires identity_axis={STAGED_AXIS!r}")
        if self.identity_axis == "none":
            from MSTT.time_tables import time_width

            time_dim = time_width(self.time_layout)
            self.widths = embedding_widths(
                fusion, d_model, value_dim, node_dim, tod_dim, dow_dim, time_dim=time_dim,
            )
        elif self.identity_axis == STAGED_AXIS:
            if self.staged_stage not in STAGED_STAGES:
                raise ValueError(f"staged_stage {self.staged_stage!r} not in {STAGED_STAGES}")
            if dropout_scope != "base":
                raise ValueError("staged identity requires embedding_dropout_scope=base")
            if use_tod or use_dow or not use_node_embedding:
                raise ValueError("staged identity keeps only the road table and disables TOD and DOW")
            self.widths = embedding_widths(
                fusion, d_model, value_dim, node_dim, tod_dim, dow_dim,
                identity_axis=self.identity_axis, identity_dim=node_dim if identity_dim is None else identity_dim,
            )
        elif self.identity_axis == JOINT_AXIS:
            if dropout_scope != "base":
                raise ValueError("joint identity requires embedding_dropout_scope=base")
            if use_tod or use_dow or not use_node_embedding:
                raise ValueError("joint identity keeps the road and week tables and disables separate TOD and DOW")
            self.widths = embedding_widths(
                fusion, d_model, value_dim, node_dim, tod_dim, dow_dim,
                identity_axis=self.identity_axis, identity_dim=node_dim if identity_dim is None else identity_dim,
            )
        else:
            if dropout_scope != "base":
                raise ValueError("single-axis identity pretraining requires embedding_dropout_scope=base")
            if self.identity_axis == "week" and (use_node_embedding or use_tod or use_dow):
                raise ValueError("week identity pretraining disables the node, TOD, and DOW tables")
            if self.identity_axis == "road" and (not use_node_embedding or use_tod or use_dow):
                raise ValueError("road identity pretraining keeps only the node table")
            width = node_dim if identity_dim is None else identity_dim
            self.widths = embedding_widths(
                fusion, d_model, value_dim, node_dim, tod_dim, dow_dim,
                identity_axis=self.identity_axis, identity_dim=width,
            )
        if value_embedding_mode not in VALUE_EMBEDDING_MODES:
            raise ValueError(f"value_embedding_mode {value_embedding_mode!r} not in {VALUE_EMBEDDING_MODES}")
        self.value_embedding_mode = value_embedding_mode
        self.value_branch_dim: int | None = None
        if value_embedding_mode == "separate_mlp":
            self.value_mlps = self._separate_value_mlps(self.in_channels)
        elif value_embedding_mode in AUX_GATE_MODES:
            self._require_state_aux_gate()
            self.value_mlps = self._separate_value_mlps(STATE_AUX_BRANCHES)
            if value_embedding_mode == "state_aux_gate_independent_mlp":
                self.auxiliary_gate = IndependentAuxiliaryStateGate()
            else:
                self.auxiliary_gate = AuxiliaryStateGate()
        else:
            self.value_projection = nn.Linear(self.in_channels, self.widths["value"])
        if self.identity_axis == STAGED_AXIS:
            if self.value_embedding_mode != "state_aux_gate":
                raise ValueError("staged identity requires value_embedding_mode=state_aux_gate")
            self.tod_embedding = None
            self.dow_embedding = None
            # Both tables exist in both stages, so A and B share one state_dict layout.
            self.node_embedding = _isolated_identity_table(
                self.num_nodes, self.widths["road"], seed=self.identity_init_seed,
            )
            self.week_embedding = _isolated_identity_table(
                7 * self.steps_per_day, self.widths["week"], seed=self.identity_init_seed,
            )
            with torch.no_grad():
                self.week_embedding.weight.zero_()
            self.week_embedding._init_cpu = self.week_embedding.weight.detach().cpu().clone()
            self.apply_stage_freeze()
            self.dropout = nn.Dropout(dropout)
        elif self.identity_axis == JOINT_AXIS:
            if self.value_embedding_mode != "state_aux_gate":
                raise ValueError("joint identity requires value_embedding_mode=state_aux_gate")
            self.tod_embedding = None
            self.dow_embedding = None
            # Two separate Parameters, each from its own CPU generator (seed = identity_init_seed).
            self.node_embedding = _isolated_identity_table(
                self.num_nodes, self.widths["road"], seed=self.identity_init_seed,
            )
            self.week_embedding = _isolated_identity_table(
                7 * self.steps_per_day, self.widths["week"], seed=self.identity_init_seed,
            )
            if self.node_embedding.weight.data_ptr() == self.week_embedding.weight.data_ptr():
                raise RuntimeError("the road and week tables must not share storage")
            self.dropout = nn.Dropout(dropout)
        elif self.identity_axis == "week":
            if self.value_embedding_mode != "state_aux_gate":
                raise ValueError("week identity pretraining requires value_embedding_mode=state_aux_gate")
            self.node_embedding = None
            self.tod_embedding = None
            self.dow_embedding = None
            self.week_embedding = _isolated_identity_table(
                7 * self.steps_per_day, self.widths["week"], seed=self.identity_init_seed,
            )
            self.dropout = nn.Dropout(dropout)
        elif self.identity_axis == "road":
            if self.value_embedding_mode != "state_aux_gate":
                raise ValueError("road identity pretraining requires value_embedding_mode=state_aux_gate")
            self.tod_embedding = None
            self.dow_embedding = None
            self.node_embedding = _isolated_identity_table(
                self.num_nodes, self.widths["road"], seed=self.identity_init_seed,
            )
            self.dropout = nn.Dropout(dropout)
        else:
            for enabled, part in ((use_node_embedding, "node"), (use_tod, "tod"), (use_dow, "dow")):
                if enabled and fusion == "concat" and int(self.widths[part]) < 1:
                    raise ValueError(f"the {part} table is enabled but its concat width is {self.widths[part]}")
            self.node_embedding = nn.Embedding(self.num_nodes, self.widths["node"]) if use_node_embedding else None
            if self.time_layout == "tod_dow":
                self.tod_embedding = nn.Embedding(self.steps_per_day, self.widths["tod"]) if use_tod else None
                self.dow_embedding = nn.Embedding(7, self.widths["dow"]) if use_dow else None
            else:
                # Burn the same global draws the TOD and DOW constructors and their trunc_normal used to, so the
                # modules created after the embedding (the block, the head, the adaptive table) start where they
                # start for Adaptive32. The replacement tables themselves use an isolated generator.
                self.tod_embedding = None
                self.dow_embedding = None
                burned_tod = nn.Embedding(self.steps_per_day, 8)
                burned_dow = nn.Embedding(7, 8)
                nn.init.trunc_normal_(burned_tod.weight, std=0.02)
                nn.init.trunc_normal_(burned_dow.weight, std=0.02)
                del burned_tod, burned_dow
                from MSTT.time_tables import TimeTables

                self.time_tables = TimeTables(self.time_layout, seed=self.identity_init_seed)
            self.dropout = nn.Dropout(dropout)
            for table in (self.node_embedding, self.tod_embedding, self.dow_embedding):
                if table is not None:
                    nn.init.trunc_normal_(table.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        time_of_day: torch.Tensor | None = None,
        day_of_week: torch.Tensor | None = None,
        day_type: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` [B, T, N, C_in]; ``time_of_day``/``day_of_week`` [B, T] long -> [B, T, N, D]."""
        if x.ndim != 4 or int(x.shape[-1]) != self.in_channels:
            raise ValueError(f"expected [B, T, N, {self.in_channels}], got {tuple(x.shape)}")
        batch, steps, nodes = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if self.value_embedding_mode == "joint_linear":
            value = self.value_projection(x)
        elif self.value_embedding_mode == "separate_mlp":
            # One MLP per input channel, in dataset channel order.
            value = torch.cat(
                [mlp(x[..., channel:channel + 1]) for channel, mlp in enumerate(self.value_mlps)],
                dim=-1,
            )
        elif self.value_embedding_mode in AUX_GATE_MODES:
            # Gate after the four state MLPs, before node / TOD / DOW. Not stored.
            # Road-class experts, when installed, replace only those four MLPs.
            states = x[..., :STATE_AUX_BRANCHES]
            aux = x[..., STATE_AUX_BRANCHES:]
            value_experts = getattr(self, "value_experts", None)
            if value_experts is not None:
                embedded = value_experts(states)
            else:
                embedded = torch.cat(
                    [mlp(states[..., channel:channel + 1]) for channel, mlp in enumerate(self.value_mlps)],
                    dim=-1,
                )
            value = embedded * self.auxiliary_gate(aux)
        else:
            raise ValueError(f"unknown value_embedding_mode {self.value_embedding_mode!r}")
        if self.identity_axis == STAGED_AXIS:
            return self._forward_staged(value, batch, steps, nodes, time_of_day, day_of_week)
        if self.identity_axis == JOINT_AXIS:
            return self._forward_joint(value, batch, steps, nodes, time_of_day, day_of_week)
        if self.identity_axis != "none":
            return self._forward_single_identity(value, batch, steps, nodes, time_of_day, day_of_week)
        node = tod = dow = None
        if self.node_embedding is not None:
            if nodes != self.num_nodes:
                raise ValueError(f"node axis {nodes} != embedding table {self.num_nodes}")
            weight = self.node_embedding.weight
            if hasattr(self, "observe_direct"):
                weight = weight.view_as(weight)
                self.observe_direct(weight)
            if getattr(self, "center_nodes", False):
                weight = weight - weight.mean(0, keepdim=True)
            node = weight[None, None, :, :]
        if self.tod_embedding is not None:
            tod = self.tod_embedding(_check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day))[:, :, None, :]
        if self.dow_embedding is not None:
            dow = self.dow_embedding(_check_index(day_of_week, "day_of_week", batch, steps, 7))[:, :, None, :]
        time = None
        if self.time_tables is not None:
            indices = replacement_time_indices(time_of_day, day_type, batch, steps, self.steps_per_day)
            time = self.time_tables(*indices)[:, :, None, :]
        if self.fusion == "add":
            hidden = value
            for part in (node, tod, dow):
                if part is not None:
                    hidden = hidden + part
            if self.dropout_scope == "full":
                return hidden
            return self.dropout(hidden)
        shape = (batch, steps, nodes)
        # value_only drops the value once, then concatenates context unchanged.
        # base drops the finished concatenation once. full leaves it untouched
        # so the caller can drop the tensor after the adaptive embedding.
        dropped_value = self.dropout_scope == "value_only"
        parts = [self.dropout(value) if dropped_value else value]
        for name, part in (("node", node), ("time", time), ("tod", tod), ("dow", dow)):
            if name not in self.widths or int(self.widths[name]) == 0:
                continue  # explicitly absent: no placeholder channel
            if part is None:
                parts.append(value.new_zeros(*shape, self.widths[name]))
            else:
                parts.append(part.expand(*shape, self.widths[name]))
        hidden = torch.cat(parts, dim=-1)
        if dropped_value or self.dropout_scope == "full" or getattr(self, "defer_dropout", False):
            return hidden
        return self.dropout(hidden)

    def _staged_table(self, which: str | None) -> nn.Embedding:
        if which not in ("road", "week"):
            raise RuntimeError("a two-table embedding (staged or joint) is addressed as 'road' or 'week'")
        return self.node_embedding if which == "road" else self.week_embedding

    def apply_stage_freeze(self) -> None:
        """Stage A trains road and keeps week at zero; stage B freezes road and trains week."""
        if self.identity_axis != STAGED_AXIS:
            raise RuntimeError("stage freezing applies to the staged embedding only")
        train_road = self.staged_stage == "nid"
        self.node_embedding.weight.requires_grad_(train_road)
        self.week_embedding.weight.requires_grad_(not train_road)

    def identity_parameter(self, which: str | None = None) -> nn.Parameter:
        if self.identity_axis in TWO_TABLE_AXES:
            return self._staged_table(which).weight
        table = self.week_embedding if self.identity_axis == "week" else self.node_embedding
        if self.identity_axis == "none" or table is None:
            raise RuntimeError("this embedding has no single-axis identity table")
        return table.weight

    def identity_module_name(self, which: str | None = None) -> str:
        if self.identity_axis in TWO_TABLE_AXES:
            self._staged_table(which)
            return "embedding.node_embedding" if which == "road" else "embedding.week_embedding"
        if self.identity_axis == "week":
            return "embedding.week_embedding"
        if self.identity_axis == "road":
            return "embedding.node_embedding"
        raise RuntimeError("legacy embedding has no single identity module")

    def identity_report(self) -> dict[str, object]:
        if self.identity_axis == "none":
            return {"enabled": False, "axis": "none"}
        if self.identity_axis == JOINT_AXIS:
            road = self.node_embedding.weight
            week = self.week_embedding.weight
            return {
                "enabled": True,
                "axis": JOINT_AXIS,
                "tables": {
                    "road": {
                        "module": "embedding.node_embedding", "shape": [int(road.shape[0]), int(road.shape[1])],
                        "slice": [32, 48], "requires_grad": bool(road.requires_grad), "state": "trainable",
                        "lookup": "authoritative R-graph node order, shared by batch and the 12 history steps",
                    },
                    "week": {
                        "module": "embedding.week_embedding", "shape": [int(week.shape[0]), int(week.shape[1])],
                        "slice": [48, 64], "requires_grad": bool(week.requires_grad), "state": "trainable",
                        "lookup": "day_of_week * steps_per_day + time_of_day per history step, broadcast over roads",
                        "init": IDENTITY_INIT,
                    },
                },
                "concat_order": ["value", "nid", "tow"],
                "concat_widths": {name: int(stop - start) for name, start, stop in JOINT_SEGMENTS},
                "init": IDENTITY_INIT,
                "init_seed": int(self.identity_init_seed),
                "dropout_scope": self.dropout_scope,
            }
        if self.identity_axis == STAGED_AXIS:
            road = self.node_embedding.weight
            week = self.week_embedding.weight
            return {
                "enabled": True,
                "axis": STAGED_AXIS,
                "stage": self.staged_stage,
                "tables": {
                    "road": {
                        "module": "embedding.node_embedding", "shape": [int(road.shape[0]), int(road.shape[1])],
                        "slice": [32, 48], "requires_grad": bool(road.requires_grad),
                        "state": "trainable" if road.requires_grad else "frozen",
                        "lookup": "authoritative R-graph node order, shared by batch and the 12 history steps",
                    },
                    "week": {
                        "module": "embedding.week_embedding", "shape": [int(week.shape[0]), int(week.shape[1])],
                        "slice": [48, 64], "requires_grad": bool(week.requires_grad),
                        "state": "trainable" if week.requires_grad else "not_enabled_zero",
                        "lookup": "day_of_week * steps_per_day + time_of_day per history step, broadcast over roads"
                        if self.staged_stage == "tid" else "not looked up; the 48:64 slice is an explicit zero",
                        "init": "all zero, both stages",
                    },
                    "stid": {"slice": [64, 80], "state": "reserved_zero", "parameters": 0},
                },
                "concat_order": ["value", "nid", "tid", "stid"],
                "concat_widths": {name: int(stop - start) for name, start, stop in STAGED_SEGMENTS},
                "init": IDENTITY_INIT,
                "init_seed": int(self.identity_init_seed),
                "dropout_scope": self.dropout_scope,
            }
        table = self.week_embedding if self.identity_axis == "week" else self.node_embedding
        weight = table.weight
        return {
            "enabled": True,
            "axis": self.identity_axis,
            "module": self.identity_module_name(),
            "shape": [int(weight.shape[0]), int(weight.shape[1])],
            "concat_order": ["value", self.identity_axis],
            "concat_widths": {name: int(self.widths[name]) for name in ("value", self.identity_axis)},
            "init": IDENTITY_INIT,
            "init_seed": int(self.identity_init_seed),
            "dropout_scope": self.dropout_scope,
            "week_slot": "day_of_week * steps_per_day + time_of_day" if self.identity_axis == "week" else None,
        }

    @contextmanager
    def override_identity(self, table: torch.Tensor | None, which: str | None = None):
        """Use a non-persistent lookup table. The checkpoint parameters stay put.

        The staged embedding holds two tables, so ``which`` is required there and
        only that table is replaced; the other keeps its parameter.
        """
        if self.identity_axis == "none":
            raise RuntimeError("identity override requires week or road pretraining")
        if self.identity_axis in TWO_TABLE_AXES:
            self._staged_table(which)
            previous = self._identity_override
            merged = dict(previous or {})
            if table is None:
                merged.pop(which, None)
            else:
                merged[which] = table.detach()
            self._identity_override = merged or None
            try:
                yield
            finally:
                self._identity_override = previous
            return
        previous = self._identity_override
        self._identity_override = None if table is None else table.detach()
        try:
            yield
        finally:
            self._identity_override = previous

    @contextmanager
    def override_identities(self, road: torch.Tensor | None = None, week: torch.Tensor | None = None):
        """Frozen replacement of the road table, the week table, or both for the duration of the block.

        ``None`` means that table is read from its own parameter, including inside a nested block that
        sits in an outer override. The parameters are never written; nothing here touches ``.grad`` or
        the training lookup counters (an active override suppresses counting). The previous state is
        restored in ``finally``, so an exception inside the block cannot leak an override.
        """
        if self.identity_axis != JOINT_AXIS:
            raise RuntimeError("override_identities applies to the joint road_week embedding")
        merged: dict[str, torch.Tensor] = {}
        for name, table in (("road", road), ("week", week)):
            if table is None:
                continue
            reference = self._staged_table(name).weight
            if tuple(table.shape) != tuple(reference.shape):
                raise RuntimeError(f"{name} override {tuple(table.shape)} != table {tuple(reference.shape)}")
            merged[name] = table.detach()
        previous = self._identity_override
        self._identity_override = merged or None
        try:
            yield
        finally:
            self._identity_override = previous

    def pull_lookup_counts(self) -> dict[str, torch.Tensor] | None:
        """Return this epoch's training lookups and zero the device counters."""
        if self.identity_axis in TWO_TABLE_AXES:
            if self._staged_counts is None:
                return None
            pulled = {key: value.detach().cpu().clone() for key, value in self._staged_counts.items()}
            for value in self._staged_counts.values():
                value.zero_()
            return pulled
        if self.identity_axis == "none" or self._lookup_history is None:
            return None
        history = self._lookup_history.detach().cpu().clone()
        target = None if self._lookup_target is None else self._lookup_target.detach().cpu().clone()
        self._lookup_history.zero_()
        if self._lookup_target is not None:
            self._lookup_target.zero_()
        return {"history": history, "target": target}

    def _identity_weight(self, table: nn.Embedding, which: str | None = None) -> torch.Tensor:
        if self._identity_override is None:
            return table.weight
        override = self._identity_override
        if self.identity_axis in TWO_TABLE_AXES:
            override = override.get(which)
            if override is None:
                return table.weight
        if tuple(override.shape) != tuple(table.weight.shape):
            raise RuntimeError(
                f"identity override {tuple(override.shape)} != table {tuple(table.weight.shape)}"
            )
        return override.to(dtype=table.weight.dtype, device=table.weight.device)

    def _forward_single_identity(self, value, batch, steps, nodes, time_of_day, day_of_week):
        if self.identity_axis == "week":
            tod = _check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day)
            dow = _check_index(day_of_week, "day_of_week", batch, steps, 7)
            slots = dow * self.steps_per_day + tod
            table = self.week_embedding
            weight = self._identity_weight(table)
            if int(weight.shape[0]) != 7 * self.steps_per_day:
                raise RuntimeError(
                    f"week table has {int(weight.shape[0])} rows, expected {7 * self.steps_per_day}"
                )
            ident = weight[slots].to(dtype=value.dtype)[:, :, None, :].expand(batch, steps, nodes, int(weight.shape[-1]))
            self._remember_week_hits(slots)
        elif self.identity_axis == "road":
            table = self.node_embedding
            weight = self._identity_weight(table)
            if nodes != int(weight.shape[0]):
                raise ValueError(f"node axis {nodes} != road table {int(weight.shape[0])}")
            ident = weight.to(dtype=value.dtype).view(1, 1, nodes, -1).expand(batch, steps, nodes, int(weight.shape[-1]))
            self._remember_road_hits(batch, steps, nodes, weight.device)
        else:
            raise RuntimeError(f"unknown identity axis {self.identity_axis}")
        hidden = torch.cat((value, ident), dim=-1)
        expected = sum(int(self.widths[name]) for name in ("value", self.identity_axis))
        if int(hidden.shape[-1]) != expected:
            raise RuntimeError(f"identity concat width {int(hidden.shape[-1])} != {expected}")
        self.last_output_shape = tuple(int(item) for item in hidden.shape)
        return self.dropout(hidden)

    def _forward_staged(self, value, batch, steps, nodes, time_of_day, day_of_week):
        """value 32 | NID 16 | TID 16 | STID 16, then one base dropout on the 80-d concat."""
        if nodes != self.num_nodes:
            raise ValueError(f"node axis {nodes} != road table {self.num_nodes}")
        width = int(self.widths["road"])
        road_weight = self._identity_weight(self.node_embedding, "road")
        nid = road_weight.to(dtype=value.dtype).view(1, 1, nodes, width).expand(batch, steps, nodes, width)
        slots = None
        if self.staged_stage == "tid":
            tod = _check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day)
            dow = _check_index(day_of_week, "day_of_week", batch, steps, 7)
            slots = dow * self.steps_per_day + tod
            week_weight = self._identity_weight(self.week_embedding, "week")
            if int(week_weight.shape[0]) != 7 * self.steps_per_day:
                raise RuntimeError(f"week table has {int(week_weight.shape[0])} rows, expected {7 * self.steps_per_day}")
            tid = week_weight[slots].to(dtype=value.dtype)[:, :, None, :].expand(batch, steps, nodes, int(week_weight.shape[-1]))
        else:
            # Stage A: week is not enabled. The slice is an explicit zero, not a lookup of the zero table.
            tid = value.new_zeros(batch, steps, nodes, int(self.widths["week"]))
        stid = value.new_zeros(batch, steps, nodes, int(self.widths["stid"]))
        hidden = torch.cat((value, nid, tid, stid), dim=-1)
        if int(hidden.shape[-1]) != self.d_model:
            raise RuntimeError(f"staged concat width {int(hidden.shape[-1])} != d_model {self.d_model}")
        self._remember_staged(batch, steps, nodes, slots, road_weight.device)
        self.last_output_shape = tuple(int(item) for item in hidden.shape)
        return self.dropout(hidden)

    def _forward_joint(self, value, batch, steps, nodes, time_of_day, day_of_week):
        """value | NID | TOW, then one base dropout on the whole concatenation.

        The week row is ``day_of_week * steps_per_day + time_of_day`` of each history step (real calendar
        time, not the position 0..11 inside the window) and is broadcast over roads.
        """
        if nodes != self.num_nodes:
            raise ValueError(f"node axis {nodes} != road table {self.num_nodes}")
        width = int(self.widths["road"])
        road_weight = self._identity_weight(self.node_embedding, "road")
        nid = road_weight.to(dtype=value.dtype).view(1, 1, nodes, width).expand(batch, steps, nodes, width)
        tod = _check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day)
        dow = _check_index(day_of_week, "day_of_week", batch, steps, 7)
        slots = dow * self.steps_per_day + tod
        week_weight = self._identity_weight(self.week_embedding, "week")
        if int(week_weight.shape[0]) != 7 * self.steps_per_day:
            raise RuntimeError(f"week table has {int(week_weight.shape[0])} rows, expected {7 * self.steps_per_day}")
        tow = week_weight[slots].to(dtype=value.dtype)[:, :, None, :].expand(batch, steps, nodes, int(week_weight.shape[-1]))
        hidden = torch.cat((value, nid, tow), dim=-1)
        if int(hidden.shape[-1]) != self.d_model:
            raise RuntimeError(f"joint concat width {int(hidden.shape[-1])} != embedding width {self.d_model}")
        self._remember_staged(batch, steps, nodes, slots, road_weight.device)
        self.last_output_shape = tuple(int(item) for item in hidden.shape)
        return self.dropout(hidden)

    def _remember_staged(self, batch: int, steps: int, nodes: int, slots, device) -> None:
        self.last_hit_masks = {"road": torch.ones(nodes, dtype=torch.bool, device=device)}
        self.last_slots = None if slots is None else slots.detach()
        if slots is not None:
            mask = torch.zeros(7 * self.steps_per_day, dtype=torch.bool, device=device)
            mask[slots.reshape(-1).unique()] = True
            self.last_hit_masks["week"] = mask
        if not self.training or self._identity_override is not None:
            return
        rows = 7 * self.steps_per_day
        if self._staged_counts is None or self._staged_counts["road_history"].device != device:
            self._staged_counts = {
                "road_history": torch.zeros(nodes, dtype=torch.int64, device=device),
                "week_history": torch.zeros(rows, dtype=torch.int64, device=device),
                "week_target": torch.zeros(rows, dtype=torch.int64, device=device),
            }
        # Road: each window contributes `steps` history lookups to every road row.
        self._staged_counts["road_history"] += int(batch) * int(steps)
        if slots is not None:
            # Week: one lookup per history step and window, broadcast over roads (not multiplied by N).
            flat = slots.reshape(-1)
            self._staged_counts["week_history"] += torch.bincount(flat, minlength=rows)
            self._staged_counts["week_target"] += torch.bincount(slots[:, -1].reshape(-1), minlength=rows)

    def _remember_week_hits(self, slots: torch.Tensor) -> None:
        rows = int(self.week_embedding.num_embeddings)
        flat = slots.reshape(-1)
        mask = torch.zeros(rows, dtype=torch.bool, device=slots.device)
        mask[flat.unique()] = True
        self.last_hit_mask = mask
        self.last_slots = slots.detach()
        if not self.training or self._identity_override is not None:
            return
        if self._lookup_history is None or self._lookup_history.device != slots.device:
            self._lookup_history = torch.zeros(rows, dtype=torch.int64, device=slots.device)
            self._lookup_target = torch.zeros(rows, dtype=torch.int64, device=slots.device)
        self._lookup_history += torch.bincount(flat, minlength=rows)
        self._lookup_target += torch.bincount(slots[:, -1].reshape(-1), minlength=rows)

    def _remember_road_hits(self, batch: int, steps: int, nodes: int, device: torch.device) -> None:
        self.last_hit_mask = torch.ones(nodes, dtype=torch.bool, device=device)
        self.last_slots = None
        if not self.training or self._identity_override is not None:
            return
        if self._lookup_history is None or self._lookup_history.device != device:
            self._lookup_history = torch.zeros(nodes, dtype=torch.int64, device=device)
            self._lookup_target = None
        self._lookup_history += int(batch) * int(steps)

    def _require_state_aux_gate(self) -> None:
        """Six real inputs, four state branches, and a 32-d value. ``in_channels`` stays 6."""
        mode = self.value_embedding_mode
        if int(self.in_channels) != STATE_AUX_BRANCHES + AUX_CHANNELS:
            raise ValueError(
                f"{mode} requires "
                f"in_channels={STATE_AUX_BRANCHES + AUX_CHANNELS}, got {self.in_channels}"
            )
        if self.fusion != "concat":
            raise ValueError(f"{mode} value embedding requires fusion='concat', got {self.fusion!r}")
        value_dim = int(self.widths["value"])
        if value_dim != STATE_AUX_VALUE_DIM:
            raise ValueError(f"{mode} requires value_dim={STATE_AUX_VALUE_DIM}, got {value_dim}")

    def _separate_value_mlps(self, branch_count: int) -> nn.ModuleList:
        count = int(branch_count)
        if self.value_embedding_mode == "separate_mlp" and count != int(self.in_channels):
            raise ValueError(
                "separate_mlp builds one branch per input channel, "
                f"got branch_count={count} in_channels={self.in_channels}"
            )
        if count < 1:
            if self.value_embedding_mode == "separate_mlp":
                raise ValueError("separate_mlp value embedding requires at least one input channel")
            raise ValueError(f"{self.value_embedding_mode} value embedding requires at least one branch")
        if self.fusion != "concat":
            if self.value_embedding_mode == "separate_mlp":
                raise ValueError(f"separate_mlp value embedding requires fusion='concat', got {self.fusion!r}")
            raise ValueError(
                f"{self.value_embedding_mode} value embedding requires fusion='concat', got {self.fusion!r}"
            )
        value_dim = int(self.widths["value"])
        if value_dim % count != 0 or value_dim // count < 1:
            if self.value_embedding_mode == "separate_mlp":
                raise ValueError(
                    "separate_mlp value width must be a positive multiple of "
                    f"in_channels={count}, got {value_dim}"
                )
            raise ValueError(
                f"{self.value_embedding_mode} value width must be a positive multiple of "
                f"branch_count={count}, got {value_dim}"
            )
        branch_dim = value_dim // count
        self.value_branch_dim = branch_dim
        # A new Sequential on every iteration. Reusing one module would tie the channels together.
        mlps = [_separate_value_mlp(branch_dim) for _ in range(count)]
        if len({id(mlp) for mlp in mlps}) != count:
            raise RuntimeError("separate value MLPs must be distinct module objects")
        return nn.ModuleList(mlps)

    def value_embedding_summary(self) -> dict[str, object]:
        """Mode, total value width, and the separate-MLP layout when that mode is built."""
        summary: dict[str, object] = {
            "mode": self.value_embedding_mode,
            "output_dim": int(self.widths["value"]),
        }
        if self.value_embedding_mode == "joint_linear":
            projection = self.value_projection
            summary.update(
                module="value_projection",
                in_features=int(projection.in_features),
                out_features=int(projection.out_features),
                bias=projection.bias is not None,
            )
            return summary
        if self.value_embedding_mode in AUX_GATE_MODES:
            gate = self.auxiliary_gate
            value_experts = getattr(self, "value_experts", None)
            if value_experts is not None:
                mlps = list(value_experts.experts[0])
                summary.update(
                    input_channels=int(self.in_channels),
                    state_branch_count=len(mlps),
                    expert_count=len(value_experts.experts),
                    parameter_scope="one four-state MLP set per road class; speed/count gate stays shared",
                    branch_width=int(mlps[0][-1].out_features),
                    value_width=int(self.widths["value"]),
                    aux_channels=int(gate.aux_channels),
                    gate_output_dim=int(gate.output_dim),
                    formula=str(gate.formula),
                    gate_module=type(gate).__name__,
                    init="copied_from_shared_then_independent",
                )
                return summary
            mlps = list(self.value_mlps)
            branch_widths = [int(mlp[-1].out_features) for mlp in mlps]
            summary.update(
                input_channels=int(self.in_channels),
                state_branch_count=len(mlps),
                expert_count=1,
                branch_width=branch_widths[0] if len(set(branch_widths)) == 1 else branch_widths,
                value_width=int(self.widths["value"]),
                aux_channels=int(gate.aux_channels),
                gate_output_dim=int(gate.output_dim),
                formula=str(gate.formula),
                gate_module=type(gate).__name__,
                init="identity",
            )
            return summary
        mlps = list(self.value_mlps)
        descriptions = [_mlp_spec(mlp) for mlp in mlps]
        branch_widths = [int(mlp[-1].out_features) for mlp in mlps]
        hidden_widths = [int(mlp[0].out_features) for mlp in mlps]
        parameter_ptrs = [int(param.data_ptr()) for mlp in mlps for param in mlp.parameters()]
        summary.update(
            branch_count=len(mlps),
            independent_parameters=(
                len(mlps) == int(self.in_channels)
                and len({id(mlp) for mlp in mlps}) == len(mlps)
                and len(parameter_ptrs) == len(set(parameter_ptrs))
            ),
            branch_width=branch_widths[0] if len(set(branch_widths)) == 1 else branch_widths,
            hidden_width=hidden_widths[0] if len(set(hidden_widths)) == 1 else hidden_widths,
            mlp=descriptions[0] if len(set(descriptions)) == 1 else descriptions,
            parameter_scope="one MLP per input channel, shared across batch, time, and roads",
            bias=all(layer.bias is not None for mlp in mlps for layer in mlp if isinstance(layer, nn.Linear)),
        )
        return summary


def _separate_value_mlp(branch_dim: int) -> nn.Sequential:
    width = int(branch_dim)
    return nn.Sequential(
        nn.Linear(1, width),
        nn.SiLU(),
        nn.Linear(width, width),
    )


def _mlp_spec(module: nn.Sequential) -> str:
    parts: list[str] = []
    for layer in module:
        if isinstance(layer, nn.Linear):
            parts.append(f"Linear({int(layer.in_features)},{int(layer.out_features)})")
        elif isinstance(layer, nn.SiLU):
            parts.append("SiLU")
        else:
            parts.append(type(layer).__name__)
    return " -> ".join(parts)


def _isolated_identity_table(rows: int, dim: int, *, seed: int) -> nn.Embedding:
    """Build one identity table without shifting the global RNG used by shared layers.

    ``nn.Embedding`` draws its default normal fill from the global generator.
    That draw is discarded and the generator is restored. The kept values come
    from ``trunc_normal_(std=0.02)`` on a CPU generator seeded with ``seed``.
    Week and road models therefore give every shared layer the same initial
    tensor when the surrounding seed and module order match.
    """
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    table = nn.Embedding(int(rows), int(dim))
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if table.weight.device.type != "cpu":
        raise RuntimeError("identity tables are initialized on CPU before the model is moved")
    nn.init.trunc_normal_(table.weight, std=0.02, generator=generator)
    table._init_cpu = table.weight.detach().cpu().clone()
    return table


def embedding_widths(
    fusion: str,
    d_model: int,
    value_dim: int | None,
    node_dim: int | None,
    tod_dim: int | None,
    dow_dim: int | None,
    *,
    identity_axis: str = "none",
    identity_dim: int | None = None,
    time_dim: int = 0,
) -> dict[str, int]:
    """Per-part output width; ``add`` ignores the configured dims and uses ``d_model`` for all."""
    d_model = int(d_model)
    axis = str(identity_axis)
    if axis not in IDENTITY_AXES:
        raise ValueError(f"identity_axis {identity_axis!r} not in {IDENTITY_AXES}")
    if axis == JOINT_AXIS:
        if fusion != "concat":
            raise ValueError("joint identity embedding requires fusion='concat'")
        if value_dim is None or identity_dim is None:
            raise ValueError("joint identity embedding needs value_dim and identity_dim")
        widths = {"value": int(value_dim), "road": int(identity_dim), "week": int(identity_dim)}
        bad = {name: width for name, width in widths.items() if width < 1}
        if bad:
            raise ValueError(f"identity embedding widths must be positive, got {bad}")
        total = sum(widths.values())
        if total != d_model:
            raise ValueError(f"joint concat {widths} sums to {total} != embedding width {d_model}")
        return widths
    if axis == STAGED_AXIS:
        if fusion != "concat":
            raise ValueError("staged identity embedding requires fusion='concat'")
        if value_dim is None or identity_dim is None:
            raise ValueError("staged identity embedding needs value_dim and identity_dim")
        widths = {
            "value": int(value_dim), "road": int(identity_dim), "week": int(identity_dim), "stid": int(identity_dim),
        }
        bad = {name: width for name, width in widths.items() if width < 1}
        if bad:
            raise ValueError(f"identity embedding widths must be positive, got {bad}")
        total = sum(widths.values())
        if total != d_model:
            raise ValueError(f"staged concat {widths} sums to {total} != d_model={d_model}")
        return widths
    if axis != "none":
        if fusion != "concat":
            raise ValueError("single-axis identity embedding requires fusion='concat'")
        if value_dim is None or identity_dim is None:
            raise ValueError("single-axis identity embedding needs value_dim and identity_dim")
        widths = {"value": int(value_dim), axis: int(identity_dim)}
        bad = {name: width for name, width in widths.items() if width < 1}
        if bad:
            raise ValueError(f"identity embedding widths must be positive, got {bad}")
        total = sum(widths.values())
        if total != d_model:
            raise ValueError(f"identity concat {widths} sums to {total} != d_model={d_model}")
        return widths
    if fusion == "add":
        return {"value": d_model, "node": d_model, "tod": d_model, "dow": d_model}
    widths = {"value": value_dim, "node": node_dim, "tod": tod_dim, "dow": dow_dim}
    missing = [name for name, width in widths.items() if width is None]
    if missing:
        raise ValueError(f"concat embedding needs explicit widths for {missing}")
    widths = {name: int(width) for name, width in widths.items()}
    # A calendar or road part may have width 0 (explicitly absent, no placeholder channel); a value part may not.
    bad = {name: width for name, width in widths.items() if width < (0 if name in ZERO_WIDTH_PARTS else 1)}
    if bad:
        raise ValueError(f"concat embedding widths must be positive (node/tod/dow may be 0), got {bad}")
    extra = int(time_dim)
    if extra:
        if widths["tod"] or widths["dow"]:
            raise ValueError("a replacement time layout replaces the TOD and DOW channels")
        if extra not in (8, 16):
            raise ValueError(f"the replacement time block must be 8 or 16 wide, got {extra}")
        widths["time"] = extra
    total = sum(widths.values())
    if total != d_model:
        raise ValueError(
            f"concat embedding widths value={widths['value']} + node={widths['node']} + "
            f"tod={widths['tod']} + dow={widths['dow']} + time={widths.get('time', 0)} = {total} != d_model={d_model}"
        )
    return widths


def _check_index(index: torch.Tensor | None, name: str, batch: int, steps: int, size: int) -> torch.Tensor:
    if index is None:
        raise ValueError(f"{name} is required when its embedding is enabled")
    if tuple(index.shape) != (batch, steps):
        raise ValueError(f"{name} must be [B, T]=({batch}, {steps}), got {tuple(index.shape)}")
    if index.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be an integer tensor")
    if bool((index < 0).any()) or bool((index >= size).any()):
        raise ValueError(f"{name} outside [0, {size})")
    return index.long()


def replacement_time_indices(time_of_day, day_type, batch, steps, steps_per_day):
    if day_type is not None and day_type.ndim == 1 and day_type.shape[0] == batch:
        day_type = day_type[:, None].expand(batch, steps)
    return (
        _check_index(time_of_day, "time_of_day", batch, steps, steps_per_day),
        _check_index(day_type, "day_type", batch, steps, 2),
    )
