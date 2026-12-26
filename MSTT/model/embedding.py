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

``fusion="add"`` (v0.1): every part maps to ``d_model`` and the parts are
summed. ``fusion="concat"`` (v0.2 default): each part has its own width,
is broadcast to ``[B, T, N, d_i]``, and the parts are concatenated in the
order value, node, TOD, DOW; the widths must sum to ``d_model``. A disabled
part contributes zeros of its width so the backbone input stays ``d_model``.
Parameter names are the same in both modes. TOD/DOW are known calendar
features passed as integer indexes; they are not traffic channels and do not
count toward ``in_channels``.

"""

from __future__ import annotations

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


def resolve_embedding_dims(
    d_model,
    base_dim=None,
    adaptive_dim=None,
    *,
    adaptive=False,
    fusion="add",
    extra_concat_dim=0,
    zero_tail_dim=0,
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
    if tail:
        raise ValueError("fixed zero tails were retired")
    output = base + active_table + extra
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
        identity_init_seed: int = 42,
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
        self.identity_init_seed = int(identity_init_seed)
        self.time_layout = str(time_layout)
        self.time_tables = None
        time_dim = 16 if self.time_layout != "tod_dow" else 0
        self.widths = embedding_widths(
            fusion, d_model, value_dim, node_dim, tod_dim, dow_dim, time_dim=time_dim,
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
            # A history prior never evaluates a biased value or gate on the current slice.
            mask = getattr(self, "mask_last_value", None)
            if mask is not None:
                x = x[:, :-1]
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
            if mask is not None:
                value = torch.cat((value, mask.to(value).expand(batch, 1, nodes, -1)), dim=1)
        else:
            raise ValueError(f"unknown value_embedding_mode {self.value_embedding_mode!r}")
        node = tod = dow = None
        if self.node_embedding is not None:
            if nodes != self.num_nodes:
                raise ValueError(f"node axis {nodes} != embedding table {self.num_nodes}")
            node = self.node_embedding.weight[None, None, :, :]
        if self.tod_embedding is not None:
            tod = self.tod_embedding(_check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day))[:, :, None, :]
        if self.dow_embedding is not None:
            dow = self.dow_embedding(_check_index(day_of_week, "day_of_week", batch, steps, 7))[:, :, None, :]
        time = None
        if self.time_tables is not None:
            if day_type is None:
                raise ValueError(f"time_layout={self.time_layout} requires day_type")
            kind = day_type if day_type.ndim == 2 else day_type[:, None].expand(batch, steps)
            time = self.time_tables(
                _check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day),
                _check_index(kind, "day_type", batch, steps, 2),
            )[:, :, None, :]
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
        if dropped_value or self.dropout_scope == "full":
            return hidden
        return self.dropout(hidden)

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


def embedding_widths(
    fusion: str,
    d_model: int,
    value_dim: int | None,
    node_dim: int | None,
    tod_dim: int | None,
    dow_dim: int | None,
    *,
    time_dim: int = 0,
) -> dict[str, int]:
    """Per-part output width; ``add`` ignores the configured dims and uses ``d_model`` for all."""
    d_model = int(d_model)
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
        if extra != 16:
            raise ValueError(f"the replacement time block is 16 wide, got {extra}")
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
