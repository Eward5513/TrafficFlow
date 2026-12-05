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
IDENTITY_AXES = ("none", "week", "road")
IDENTITY_INIT = "trunc_normal_std_0.02_isolated_cpu_generator"


def resolve_embedding_dims(
    d_model,
    base_dim=None,
    adaptive_dim=None,
    *,
    adaptive=False,
    fusion="add",
    extra_concat_dim=0,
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
    output = base + active_table + extra
    if base < 1 or table < 1 or output != int(d_model):
        raise ValueError(
            f"embedding base={base}, adaptive={table}, extra={extra}, fusion={fusion}, "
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
        if self.identity_axis == "none":
            self.widths = embedding_widths(fusion, d_model, value_dim, node_dim, tod_dim, dow_dim)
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
        if self.identity_axis == "week":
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
            self.node_embedding = nn.Embedding(self.num_nodes, self.widths["node"]) if use_node_embedding else None
            self.tod_embedding = nn.Embedding(self.steps_per_day, self.widths["tod"]) if use_tod else None
            self.dow_embedding = nn.Embedding(7, self.widths["dow"]) if use_dow else None
            self.dropout = nn.Dropout(dropout)
            for table in (self.node_embedding, self.tod_embedding, self.dow_embedding):
                if table is not None:
                    nn.init.trunc_normal_(table.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        time_of_day: torch.Tensor | None = None,
        day_of_week: torch.Tensor | None = None,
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
        if self.identity_axis != "none":
            return self._forward_single_identity(value, batch, steps, nodes, time_of_day, day_of_week)
        node = tod = dow = None
        if self.node_embedding is not None:
            if nodes != self.num_nodes:
                raise ValueError(f"node axis {nodes} != embedding table {self.num_nodes}")
            node = self.node_embedding.weight[None, None, :, :]
        if self.tod_embedding is not None:
            tod = self.tod_embedding(_check_index(time_of_day, "time_of_day", batch, steps, self.steps_per_day))[:, :, None, :]
        if self.dow_embedding is not None:
            dow = self.dow_embedding(_check_index(day_of_week, "day_of_week", batch, steps, 7))[:, :, None, :]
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
        for name, part in (("node", node), ("tod", tod), ("dow", dow)):
            if part is None:
                parts.append(value.new_zeros(*shape, self.widths[name]))
            else:
                parts.append(part.expand(*shape, self.widths[name]))
        hidden = torch.cat(parts, dim=-1)
        if dropped_value or self.dropout_scope == "full":
            return hidden
        return self.dropout(hidden)

    def identity_parameter(self) -> nn.Parameter:
        table = self.week_embedding if self.identity_axis == "week" else self.node_embedding
        if self.identity_axis == "none" or table is None:
            raise RuntimeError("this embedding has no single-axis identity table")
        return table.weight

    def identity_module_name(self) -> str:
        if self.identity_axis == "week":
            return "embedding.week_embedding"
        if self.identity_axis == "road":
            return "embedding.node_embedding"
        raise RuntimeError("legacy embedding has no single identity module")

    def identity_report(self) -> dict[str, object]:
        if self.identity_axis == "none":
            return {"enabled": False, "axis": "none"}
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
    def override_identity(self, table: torch.Tensor | None):
        """Use a non-persistent lookup table. The checkpoint parameters stay put."""
        if self.identity_axis == "none":
            raise RuntimeError("identity override requires week or road pretraining")
        previous = self._identity_override
        self._identity_override = None if table is None else table.detach()
        try:
            yield
        finally:
            self._identity_override = previous

    def pull_lookup_counts(self) -> dict[str, torch.Tensor] | None:
        """Return this epoch's training lookups and zero the device counters."""
        if self.identity_axis == "none" or self._lookup_history is None:
            return None
        history = self._lookup_history.detach().cpu().clone()
        target = None if self._lookup_target is None else self._lookup_target.detach().cpu().clone()
        self._lookup_history.zero_()
        if self._lookup_target is not None:
            self._lookup_target.zero_()
        return {"history": history, "target": target}

    def _identity_weight(self, table: nn.Embedding) -> torch.Tensor:
        if self._identity_override is None:
            return table.weight
        override = self._identity_override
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
) -> dict[str, int]:
    """Per-part output width; ``add`` ignores the configured dims and uses ``d_model`` for all."""
    d_model = int(d_model)
    axis = str(identity_axis)
    if axis not in IDENTITY_AXES:
        raise ValueError(f"identity_axis {identity_axis!r} not in {IDENTITY_AXES}")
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
    bad = {name: width for name, width in widths.items() if width < 1}
    if bad:
        raise ValueError(f"concat embedding widths must be positive, got {bad}")
    total = sum(widths.values())
    if total != d_model:
        raise ValueError(
            f"concat embedding widths value={widths['value']} + node={widths['node']} + "
            f"tod={widths['tod']} + dow={widths['dow']} = {total} != d_model={d_model}"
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
