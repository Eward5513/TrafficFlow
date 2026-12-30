"""MSTT v0.4: encoder-only Modern Spatio-Temporal Transformer.

``forward(x [B, T, N, C_in], time_of_day [B, T], day_of_week [B, T]) -> [B, N, C_out]``.
The model reads no files or tasks; graph and optional target scaler are injected.
``tsf_mode="shared"`` keeps one TSF after the value embedding. ``flow_stock_parallel``
runs two T→S→FFN blocks on that same embedding: ``blocks.0`` predicts inflow and
outflow, ``blocks.1`` predicts the two accumulation states, and the conservation
projection reads the flow block's last step plus the concatenated raw prediction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import torch
from torch import nn

from MSTT.model.adaptive_embedding import AdaptiveEmbedding
from MSTT.model.embedding import InputEmbedding, resolve_embedding_dims
from MSTT.model.inflow_statistics_embedding import InflowStatisticsEmbedding
from MSTT.model.graph import SpatialGraph
from MSTT.model.ffn import SwiGLU
from MSTT.model.head import PredictionHead
from MSTT.model.conservation import ConservationProjection
from MSTT.model.io_gate import TSFInputOutputGate
from MSTT.model.transformer_block import build_factorized_block


@dataclass
class MSTTConfig:
    num_nodes: int
    in_channels: int
    out_channels: int
    input_window: int = 12
    d_model: int = 128
    num_heads: int = 4
    temporal_num_heads: int | None = None
    spatial_num_heads: int | None = None
    attention_head_dim: int | None = None
    num_layers: int = 1
    ffn_hidden_dim: int = 176
    dropout: float = 0.1
    attention_dropout: float = 0.1
    embedding_dropout: float = 0.1
    embedding_dropout_scope: str = "base"
    use_qk_norm: bool = True
    use_rope: bool = True
    rope_base: float = 10000.0
    use_gated_attention: bool = False
    spatial_attention: str = "global"
    use_edge_type_bias: bool = False
    spatial_chunk_size: int | None = 64
    spatial_checkpoint: bool = True
    use_tod: bool = True
    use_dow: bool = True
    use_node_embedding: bool = True
    embedding_fusion: str = "concat"
    value_embedding_mode: str = "joint_linear"
    value_embedding_dim: int = 32
    node_embedding_dim: int = 16
    tod_embedding_dim: int = 8
    dow_embedding_dim: int = 8
    use_adaptive_embedding: bool = True
    base_embedding_dim: int | None = 64
    adaptive_embedding_dim: int | None = 64
    adaptive_embedding_fusion: str = "concat"
    adaptive_embedding_index_mode: str = "relative_position"
    use_inflow_statistics_embedding: bool = False
    daily_statistics_embedding_dim: int = 0
    hourly_statistics_embedding_dim: int = 0
    ffn_placement: str = "after_spatial"
    attention_order: str = "TS"
    attention_layout: str = "factorized_ts"
    steps_per_day: int = 288
    norm_eps: float = 1e-6
    head_type: str = "flatten"
    conservation_mode: str = "none"
    projection_mlp_hidden_dim: int = 32
    tsf_io_gate: bool = False
    tsf_io_gate_hidden_dim: int = 32
    tsf_io_gate_init: str = "zero_last_sigmoid_half"
    joint_obs_lower_bound: bool = False
    road_class_routing_enabled: bool = False
    road_class_count: int = 4
    road_class_definition: str = ""
    road_class_sha256: str = ""
    road_class_expert_value: bool = False
    road_class_expert_ffn: bool = False
    road_class_expert_head: bool = False
    pretrain_id_axis: str = "none"
    identity_init_seed: int = 42
    staged_id_stage: str = "none"
    fixed_zero_tail_dim: int = 0
    time_layout: str = "tod_dow"
    tsf_mode: str = "shared"
    observation_mode: str = "full"
    functional_routing: str = "none"
    road_class_ffn_fusion: str = "none"

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], **overrides: Any) -> "MSTTConfig":
        names = {item.name for item in fields(cls)}
        values = {key: payload[key] for key in names if key in payload}
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MSTT(nn.Module):
    def __init__(
        self,
        config: MSTTConfig,
        graph: SpatialGraph | None,
        *,
        target_mean=None,
        target_std=None,
        inflow_statistics: Mapping[str, Any] | None = None,
        road_class_ids=None,
        isolate_aux_rng: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.softmix = config.road_class_ffn_fusion != "none"
        if self.softmix:
            if config.road_class_ffn_fusion == "loo_softmax_v1":
                from .road_softmix import validate_layout
            else:
                from .road_independent import validate_layout

            validate_layout(config.to_dict())
            if (config.in_channels, config.out_channels) != (6, 4):
                raise ValueError("road FFN fusion needs six inputs and four targets")
        if config.conservation_mode not in ("none", "soft", "projected"):
            raise ValueError(f"unknown conservation_mode {config.conservation_mode!r}")
        if config.conservation_mode != "none" and (
            config.out_channels != 4 or config.in_channels not in (4, 6)
        ):
            raise ValueError(
                "soft/projected conservation requires four output states and four or six input channels, "
                f"got in={config.in_channels} out={config.out_channels}"
            )
        if config.projection_mlp_hidden_dim < 1:
            raise ValueError("projection_mlp_hidden_dim must be positive")
        self.graph_direction = None if graph is None else str(graph.direction)
        self.graph_edges = None if graph is None else int(graph.num_edges)
        if graph is None:
            raise ValueError("MSTT needs a SpatialGraph to check the node count")
        if int(graph.num_nodes) != int(config.num_nodes):
            raise ValueError(f"graph has {graph.num_nodes} nodes, config {config.num_nodes}")
        statistics_dim = 0
        if config.use_inflow_statistics_embedding:
            statistics_dim = int(config.daily_statistics_embedding_dim) + int(config.hourly_statistics_embedding_dim)
        base_dim, adaptive_dim = resolve_embedding_dims(
            config.d_model, config.base_embedding_dim, config.adaptive_embedding_dim,
            adaptive=config.use_adaptive_embedding, fusion=config.adaptive_embedding_fusion,
            extra_concat_dim=statistics_dim, zero_tail_dim=config.fixed_zero_tail_dim,
        )
        if config.num_layers != 1:
            raise ValueError("MSTT has exactly one block")
        layout = str(config.attention_layout)
        if layout != "factorized_ts":
            raise ValueError(
                "attention_layout must be factorized_ts; joint_st was removed, "
                f"got {layout!r}"
            )
        if config.attention_order != "TS" or config.ffn_placement != "after_spatial":
            raise ValueError("factorized_ts requires one T→S→FFN block")
        if config.head_type != "flatten":
            raise ValueError(
                "head_type must be flatten; flatten_mlp, last, and state_token_transformer were removed, "
                f"got {config.head_type!r}"
            )
        self._reject_unsupported_parallel(config)
        self.embedding = InputEmbedding(
            in_channels=config.in_channels,
            isolate_aux_rng=isolate_aux_rng,
            d_model=base_dim,
            num_nodes=config.num_nodes,
            steps_per_day=config.steps_per_day,
            use_node_embedding=config.use_node_embedding,
            use_tod=config.use_tod,
            use_dow=config.use_dow,
            dropout=config.embedding_dropout,
            fusion=config.embedding_fusion,
            value_embedding_mode=config.value_embedding_mode,
            value_dim=config.value_embedding_dim,
            node_dim=config.node_embedding_dim,
            tod_dim=config.tod_embedding_dim,
            dow_dim=config.dow_embedding_dim,
            dropout_scope=config.embedding_dropout_scope,
            identity_axis=config.pretrain_id_axis,
            identity_dim=config.node_embedding_dim,
            identity_init_seed=config.identity_init_seed,
            staged_stage=config.staged_id_stage,
            time_layout=config.time_layout,
        )
        if self.parallel_tsf:
            # Flow block first, then stock, so blocks.0 stays the traffic-flow path.
            self.blocks = nn.ModuleList([
                build_factorized_block(config, graph),
                build_factorized_block(config, graph),
            ])
            self.head = PredictionHead(
                config.d_model, config.input_window, 2,
                head_type=config.head_type, norm_eps=config.norm_eps,
            )
            self.stock_head = PredictionHead(
                config.d_model, config.input_window, 2,
                head_type=config.head_type, norm_eps=config.norm_eps,
            )
        else:
            self.blocks = nn.ModuleList([build_factorized_block(config, graph)])
            self.head = PredictionHead(
                config.d_model,
                config.input_window,
                config.out_channels,
                head_type=config.head_type,
                norm_eps=config.norm_eps,
            )
            self.stock_head = None
        # After the head so a run keeps embedding → block → head → adaptive.
        self.adaptive = (
            AdaptiveEmbedding(input_window=config.input_window, num_nodes=config.num_nodes,
                              d_model=adaptive_dim, fusion=config.adaptive_embedding_fusion,
                              index_mode=config.adaptive_embedding_index_mode,
                              steps_per_day=config.steps_per_day, init_seed=config.identity_init_seed)
            if config.use_adaptive_embedding
            else None
        )
        self.inflow_statistics = self._build_inflow_statistics(config, inflow_statistics)
        if config.observation_mode not in ("prior", "full"):
            raise ValueError("invalid observation mode")
        if config.observation_mode == "prior" and (
                config.functional_routing != "none" or self.softmix or config.tsf_mode != "shared"):
            raise ValueError("prior requires the shared TimeE encoder")
        if config.observation_mode == "prior":
            if (config.value_embedding_mode != "state_aux_gate" or config.time_layout != "tod_jointhour"
                    or config.conservation_mode != "projected" or config.joint_obs_lower_bound):
                raise ValueError("history prior requires projected TimeE without an observation bypass")
            self.embedding.register_buffer("mask_last_value", torch.zeros(1, 1, 1, 32))
        self.projection = None
        if config.conservation_mode == "projected":
            if target_mean is None or target_std is None:
                raise ValueError("projected mode requires the training-only target scaler at initialization")
            self.projection = ConservationProjection(
                config.d_model, config.projection_mlp_hidden_dim, target_mean, target_std,
                joint_obs_lower_bound=bool(config.joint_obs_lower_bound),
            )
        # After every baseline module so its initialization does not consume
        # random numbers that belong to the shared D-group weights.
        self.io_gate = None
        if config.tsf_io_gate:
            from MSTT.model.io_gate import TSF_IO_GATE_INIT

            if str(config.tsf_io_gate_init) != TSF_IO_GATE_INIT:
                raise ValueError(
                    f"tsf_io_gate_init must be {TSF_IO_GATE_INIT!r}, got {config.tsf_io_gate_init!r}"
                )
            self.io_gate = TSFInputOutputGate(config.d_model, int(config.tsf_io_gate_hidden_dim))
        self.road_expert_init = {"enabled": False}
        if self.softmix:
            from .road_softmix import install_softmix

            if road_class_ids is None:
                raise ValueError("road FFN fusion requires aligned class ids")
            if config.road_class_ffn_fusion == "loo_softmax_v1":
                install_softmix(self, road_class_ids)
            else:
                from .road_independent import install
                install(self, road_class_ids)
        elif config.road_class_routing_enabled or config.road_class_expert_value or config.road_class_expert_ffn or config.road_class_expert_head:
            if road_class_ids is None:
                raise ValueError("road-class experts require the train-only class id vector")
            from MSTT.model.road_experts import apply_road_class_experts

            apply_road_class_experts(self, road_class_ids)
        self.routed = config.functional_routing not in ("none", "shared152")
        if config.functional_routing != "none":
            from .functional_routing import install

            install(self)

    def train(self, mode=True):
        if getattr(self, "router_only", False):
            super().train(False)
            self.blocks[0].ffn.router.train(mode)
            return self
        return super().train(mode)

    def candidates(self, x, time_of_day=None, day_of_week=None, *, day_type=None, fixed_route_ids=None):
        from .functional_routing import branches

        if not self.routed or x.ndim != 4 or x.shape[1] != 12:
            raise ValueError("dual candidates require an AFR expert model and 12 history steps")
        embedded = self._embed_shared(x, time_of_day, day_of_week, day_type=day_type)
        return branches(self, self.blocks[0].spatial_residual(embedded), fixed_route_ids)

    @property
    def parallel_tsf(self) -> bool:
        return str(self.config.tsf_mode) == "flow_stock_parallel"

    def _reject_unsupported_parallel(self, config: MSTTConfig) -> None:
        """Conditions ``MSTTConfig`` can decide. Task name and forecast live in ``validate_tsf_mode``."""
        mode = str(config.tsf_mode)
        if mode not in {"shared", "flow_stock_parallel"}:
            raise ValueError(f"tsf_mode must be 'shared' or 'flow_stock_parallel', got {mode!r}")
        if mode == "shared":
            return
        reasons = []
        if int(config.out_channels) != 4:
            reasons.append(f"out_channels={config.out_channels}, need 4")
        if int(config.input_window) != 12:
            reasons.append(f"input_window={config.input_window}, need 12")
        if str(config.conservation_mode) != "projected":
            reasons.append(f"conservation_mode={config.conservation_mode!r}, need 'projected'")
        if config.joint_obs_lower_bound:
            reasons.append("joint_obs_lower_bound")
        if config.tsf_io_gate:
            reasons.append("tsf_io_gate")
        if config.road_class_routing_enabled or config.road_class_expert_value or config.road_class_expert_ffn or config.road_class_expert_head:
            reasons.append("road-class experts")
        if str(config.pretrain_id_axis) != "none" or str(config.staged_id_stage) != "none":
            reasons.append("identity pretraining or staged training")
        if reasons:
            raise ValueError(
                "flow_stock_parallel only supports a 12-step four-state projected reconstruction; "
                "refusing " + ", ".join(reasons)
            )

    def _build_inflow_statistics(self, config: MSTTConfig, payload: Mapping[str, Any] | None):
        enabled = bool(config.use_inflow_statistics_embedding)
        if not enabled:
            if payload is not None:
                raise ValueError("inflow statistics were passed while the module is disabled")
            return None
        if payload is None:
            raise ValueError("inflow statistics embedding requires the normalized train tables")
        if int(config.daily_statistics_embedding_dim) < 1 or int(config.hourly_statistics_embedding_dim) < 1:
            raise ValueError("enabled inflow statistics embeddings need positive widths")
        if not config.use_adaptive_embedding or config.adaptive_embedding_fusion != "concat":
            raise ValueError("inflow statistics embedding requires a concatenated adaptive embedding")
        if config.embedding_fusion != "concat" or not config.use_tod:
            raise ValueError("inflow statistics embedding requires concat fusion and time of day")
        module = InflowStatisticsEmbedding(
            payload["daily_normalized"],
            payload["hourly_normalized"],
            daily_dim=int(config.daily_statistics_embedding_dim),
            hourly_dim=int(config.hourly_statistics_embedding_dim),
            steps_per_day=int(config.steps_per_day),
        )
        if int(module.num_nodes) != int(config.num_nodes):
            raise ValueError(
                f"inflow statistics cover {module.num_nodes} roads, config has {config.num_nodes}"
            )
        return module

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.config.observation_mode == "prior":
            mask = state_dict.get(prefix + "embedding.mask_last_value")
            if (mask is None or mask.shape != (1, 1, 1, 32) or mask.dtype != torch.float32
                    or bool(torch.count_nonzero(mask))):
                raise ValueError("invalid prior mask_last_value")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        time_of_day: torch.Tensor | None = None,
        day_of_week: torch.Tensor | None = None,
        observed_raw: torch.Tensor | None = None,
        day_type: torch.Tensor | None = None,
        fixed_route_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.projection is not None:
            return self.forward_with_aux(x, time_of_day, day_of_week, observed_raw=observed_raw, day_type=day_type, fixed_route_ids=fixed_route_ids)["final_pred"]
        return self.head(self._encode(x, time_of_day, day_of_week, day_type=day_type))

    def forward_with_aux(
        self,
        x,
        time_of_day=None,
        day_of_week=None,
        observed_raw: torch.Tensor | None = None,
        day_type: torch.Tensor | None = None,
        fixed_route_ids: torch.Tensor | None = None,
        weight_sink=None,
    ) -> dict[str, torch.Tensor]:
        """Last-step head, then the conservation projection when it is enabled.

        ``final_pred`` is the tensor ``forward`` returns. ``raw_pred`` is that
        head output before projection. Both are ``[B, N, C_out]``.
        """
        if self.softmix:
            from .road_softmix import softmix_forward

            embedded = self._embed_shared(x, time_of_day, day_of_week, day_type=day_type)
            if self.config.road_class_expert_head:
                from .road_independent import independent_forward
                return independent_forward(self, embedded, observed_raw, weight_sink=weight_sink)
            if getattr(self, "router_only", False) and weight_sink is not None:
                trace = {}
                out = softmix_forward(self, embedded, observed_raw, probe=trace, weight_sink=weight_sink)
                with torch.no_grad():
                    preds = embedded.new_empty(len(x), 1406, 3, 4)
                    for e, (idx, _, _, p) in enumerate(trace["branches"]):
                        slot = e - (self.blocks[0].ffn.class_ids[idx] < e).long()
                        preds[:, idx, slot] = p
                    out["candidate_raw"] = preds
                return out
            return softmix_forward(self, embedded, observed_raw, weight_sink=weight_sink)
        if self.routed:
            return self.candidates(x, time_of_day, day_of_week, day_type=day_type,
                                   fixed_route_ids=fixed_route_ids).selected()
        if self.parallel_tsf:
            return self.parallel_branch_forward(
                x, time_of_day, day_of_week, observed_raw=observed_raw, day_type=day_type,
            )["outputs"]
        hidden = self._encode(x, time_of_day, day_of_week, day_type=day_type)
        raw = self.head(hidden)
        if self.projection is None:
            return {"raw_pred": raw, "final_pred": raw}
        if self.config.observation_mode == "prior":
            return dict(self.projection(hidden, raw), hidden=hidden[:, -1])
        if self.config.joint_obs_lower_bound and observed_raw is None:
            raise RuntimeError(
                "MSTT.forward_with_aux requires batch['x_raw'][:, -1, :, :4] when joint_obs_lower_bound is enabled"
            )
        return self.projection(hidden, raw, observed_raw=observed_raw)

    def parallel_branch_forward(
        self,
        x,
        time_of_day=None,
        day_of_week=None,
        observed_raw: torch.Tensor | None = None,
        day_type: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """One shared embedding, two TSF paths, one projection.

        Returned hiddens stay out of ``forward_with_aux``. ``outputs`` is the
        projection dict training and probes both read.
        """
        if not self.parallel_tsf:
            raise RuntimeError("parallel_branch_forward requires tsf_mode=flow_stock_parallel")
        if self.projection is None or self.stock_head is None:
            raise RuntimeError("flow_stock_parallel requires stock_head and the conservation projection")
        embedded = self._embed_shared(x, time_of_day, day_of_week, day_type=day_type)
        flow_hidden = self.blocks[0](embedded)
        stock_hidden = self.blocks[1](embedded)
        flow_raw = self.head(flow_hidden)
        stock_raw = self.stock_head(stock_hidden)
        raw = torch.cat((flow_raw, stock_raw), dim=-1)
        features = flow_hidden[:, -1]
        outputs = self.projection.project_aligned(features, raw, observed_raw)
        return {
            "embedded": embedded,
            "flow_hidden": flow_hidden,
            "stock_hidden": stock_hidden,
            "flow_raw": flow_raw,
            "stock_raw": stock_raw,
            "raw": raw,
            "projection_features": features,
            "outputs": outputs,
        }

    def _embed_shared(self, values, time_of_day=None, day_of_week=None, day_type=None) -> torch.Tensor:
        """One embedding call: value MLP, road, TOD, DOW, then adaptive.

        ``embedding_dropout_scope="full"`` skips dropout inside the base
        embedding and applies that same module once here, after adaptive
        concatenation, on the tensor that enters temporal attention.
        """
        hidden = self.embedding(values, time_of_day, day_of_week, day_type=day_type)
        if self.adaptive is not None:
            hidden = self.adaptive(hidden, time_of_day, day_of_week)
        if self.inflow_statistics is not None:
            if time_of_day is None:
                raise ValueError("inflow statistics embedding requires time_of_day")
            daily, hourly = self.inflow_statistics(
                time_of_day, batch=int(hidden.shape[0]), steps=int(hidden.shape[1]),
            )
            hidden = torch.cat((hidden, daily, hourly), dim=-1)
        if self.embedding.dropout_scope == "full":
            hidden = self.embedding.dropout(hidden)
        tail = int(self.config.fixed_zero_tail_dim)
        if tail:
            # Constant zeros appended after the base dropout; no parameter, no optimizer state. Entry to the
            # first T block only: attention, residuals, FFN and the head then see the full d_model width.
            hidden = torch.cat((hidden, torch.zeros_like(hidden[..., :tail])), dim=-1)
        if int(hidden.shape[-1]) != int(self.config.d_model):
            raise RuntimeError(
                f"backbone input width {int(hidden.shape[-1])} != d_model {int(self.config.d_model)}"
            )
        return hidden

    def _encode(self, x, time_of_day=None, day_of_week=None, day_type=None) -> torch.Tensor:
        if self.softmix:
            raise RuntimeError("road FFN fusion has no single encoded history, use forward_with_aux")
        if self.parallel_tsf:
            raise RuntimeError(
                "flow_stock_parallel has two TSF hiddens; use forward_with_aux or parallel_branch_forward"
            )
        if x.ndim != 4:
            raise ValueError(f"x must be [B, T, N, C_in], got {tuple(x.shape)}")
        if int(x.shape[1]) != self.config.input_window:
            raise ValueError(f"x has T={x.shape[1]}, model input_window={self.config.input_window}")
        hidden = self._embed_shared(x, time_of_day, day_of_week, day_type=day_type)
        if self.io_gate is None:
            for block in self.blocks:
                hidden = block(hidden)
            return hidden
        if len(self.blocks) != 1:
            raise RuntimeError("the TSF input-output gate wraps the single T→S→FFN block")
        updated = self.blocks[0](hidden)
        fused, _gate = self.io_gate(hidden, updated)
        return fused

    def apply_io_gate(self, embedded: torch.Tensor, block_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fuse a manually replayed block with the same gate ``_encode`` uses."""
        if self.io_gate is None:
            return block_output, None
        return self.io_gate(embedded, block_output)

    def parameter_count(self) -> int:
        return int(sum(param.numel() for param in self.parameters() if param.requires_grad))

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = self.parameter_count()
        return dict(total=total, frozen=total-trainable, trainable=trainable)

    def architecture_summary(self) -> dict[str, Any]:
        backbone_ffns = [module for module in self.modules() if isinstance(module, SwiGLU)]
        summary = {
            "backbone_mode": "shared",
            "tsf_mode": str(self.config.tsf_mode),
            "embedding": self.embedding_summary(),
            "head": self.head.describe(),
            "stock_head": None if self.stock_head is None else self.stock_head.describe(),
            "attention_layout": str(self.config.attention_layout),
            "d_model": int(self.config.d_model),
            "temporal_causal_mask": False,
            "independent_ffn_count": len(backbone_ffns),
            "backbone_ffn_count": len(backbone_ffns),
            "ffn_hidden_dims": [int(ffn.w_gate.out_features) for ffn in backbone_ffns],
        }
        if hasattr(self, "router_only"):
            counts = self.parameter_counts()
            summary.update(total_parameters=counts["total"], parameter_counts=counts)
        else:
            summary["total_parameters"] = self.parameter_count()
        if self.projection is not None:
            first, last = self.projection.mlp[0], self.projection.mlp[-1]
            summary["projection_mlp"] = {
                "input_dim": int(first.in_features),
                "hidden_dim": int(first.out_features),
                "output_dim": int(last.out_features),
                "joint_obs_lower_bound": bool(self.projection.joint_obs_lower_bound),
            }
        gate_parameters = 0 if self.io_gate is None else int(sum(param.numel() for param in self.io_gate.parameters()))
        summary["tsf_io_gate"] = (
            {"enabled": False, "parameters": 0, "parameter_increment": 0}
            if self.io_gate is None
            else {**self.io_gate.summary(), "parameter_increment": gate_parameters}
        )
        summary["joint_obs_lower_bound"] = {
            "enabled": bool(self.config.joint_obs_lower_bound),
            "parameters": 0,
            "lower_bound": "max(0, x_raw[-1, :4])",
            "state_order": ["inflow", "outflow", "accumulation_start", "accumulation_end"],
        }
        summary["parameter_count_without_tsf_io_gate"] = int(summary["total_parameters"]) - gate_parameters
        summary["tsf_block_count"] = 1
        summary["road_class_experts"] = {
            "enabled": bool(self.config.road_class_routing_enabled),
            "definition": str(self.config.road_class_definition),
            "sha256": str(self.config.road_class_sha256),
            "value": bool(self.config.road_class_expert_value),
            "ffn": bool(self.config.road_class_expert_ffn),
            "head": bool(self.config.road_class_expert_head),
            "initialization": self.road_expert_init,
        }
        ffn = self.blocks[0].ffn
        if hasattr(self, "routing_init"):
            summary["functional_routing"] = self.routing_init
            summary["router"] = str(getattr(self, "router", None))
            summary["ffn_modules"] = [name for name, m in self.named_modules() if isinstance(m, SwiGLU)]
            ffn = getattr(ffn, "shared", ffn)
        if self.config.road_class_expert_ffn:
            ffn = ffn.experts[0]
        if self.softmix and self.config.road_class_expert_head:
            head_proj = self.head[0].proj
        elif self.config.road_class_expert_head:
            head_proj = self.head.expert_proj.experts[0]
        else:
            head_proj = self.head.linears[0] if hasattr(self.head, "linears") else self.head.proj
        summary.update(
            branch_count=1,
            joint_attention_count=0,
            temporal_attention_count=1,
            spatial_attention_count=1,
            temporal_num_heads=int(self.blocks[0].temporal.num_heads),
            spatial_num_heads=int(self.blocks[0].spatial.num_heads),
            temporal_head_dim=int(self.blocks[0].temporal.head_dim),
            spatial_head_dim=int(self.blocks[0].spatial.head_dim),
            attention_inner_dim=int(self.blocks[0].temporal.inner_dim),
            block_order=["T", "S", "FFN"],
            ffn_projections={
                "gate": [int(ffn.w_gate.in_features), int(ffn.w_gate.out_features)],
                "value": [int(ffn.w_value.in_features), int(ffn.w_value.out_features)],
                "output": [int(ffn.w_out.in_features), int(ffn.w_out.out_features)],
            },
            head_projection=[int(head_proj.in_features), int(head_proj.out_features)],
            projection_feature_source="encoded last step",
            raw_channel_order=["inflow", "outflow", "accumulation_start", "accumulation_end"],
            trainable_parameters=self.trainable_parameter_report(),
        )
        if self.softmix and self.config.road_class_expert_head:
            summary.update(road_class_ffn_fusion=self.config.road_class_ffn_fusion,
                           shared_head=False, router=self.road_expert_init["router"],
                           projection_feature_source="per-expert last step before mixture")
        elif self.softmix:
            summary.update(road_class_ffn_fusion=self.config.road_class_ffn_fusion,
                           shared_head=True, router=self.road_expert_init["router"],
                           projection_feature_source="weighted last steps using pre-projection prediction weights")
        if self.parallel_tsf:
            stock_proj = self.stock_head.proj
            summary.update(
                tsf_block_count=2,
                branch_count=2,
                temporal_attention_count=2,
                spatial_attention_count=2,
                block_order=["flow:T,S,FFN", "stock:T,S,FFN"],
                branches={
                    "flow": {
                        "block": "blocks.0",
                        "head": "head",
                        "outputs": ["inflow", "outflow"],
                        "head_projection": [int(head_proj.in_features), int(head_proj.out_features)],
                    },
                    "stock": {
                        "block": "blocks.1",
                        "head": "stock_head",
                        "outputs": ["accumulation_start", "accumulation_end"],
                        "head_projection": [int(stock_proj.in_features), int(stock_proj.out_features)],
                    },
                },
                projection_feature_source="blocks.0 last hidden step",
                hidden_fusion="none",
            )
        if getattr(self.embedding, "identity_axis", "none") == "staged_nid_tid":
            summary["staged_parameters"] = self.staged_parameter_report()
        if getattr(self.embedding, "identity_axis", "none") == "road_week":
            summary["joint_parameters"] = self.joint_parameter_report()
        return summary

    JOINT_PARAMETER_GROUPS = (
        ("road", ("embedding.node_embedding.",)),
        ("week", ("embedding.week_embedding.",)),
        ("value", ("embedding.value_mlps.", "embedding.auxiliary_gate.", "embedding.value_experts.")),
        ("temporal_attention", ("blocks.0.temporal_norm.", "blocks.0.temporal.")),
        ("spatial_attention", ("blocks.0.spatial_norm.", "blocks.0.spatial.")),
        ("ffn", ("blocks.0.ffn_norm.", "blocks.0.ffn.")),
        ("head", ("head.",)),
        ("projection", ("projection.",)),
    )

    def joint_parameter_group(self, name: str) -> str:
        for group, prefixes in self.JOINT_PARAMETER_GROUPS:
            if any(name.startswith(prefix) for prefix in prefixes):
                return group
        return "other"

    def joint_parameter_report(self) -> dict[str, Any]:
        """Total and trainable parameters per functional group of the joint road_week model."""
        groups: dict[str, dict[str, int]] = {
            name: {"total": 0, "trainable": 0} for name, _ in self.JOINT_PARAMETER_GROUPS
        }
        groups["other"] = {"total": 0, "trainable": 0}
        for name, param in self.named_parameters():
            entry = groups[self.joint_parameter_group(name)]
            entry["total"] += int(param.numel())
            entry["trainable"] += int(param.numel()) if param.requires_grad else 0
        groups["all"] = {
            "total": sum(item["total"] for key, item in groups.items() if key != "all"),
            "trainable": sum(item["trainable"] for key, item in groups.items() if key != "all"),
        }
        identity = groups["road"]["total"] + groups["week"]["total"]
        groups["identity_fraction_of_total"] = identity / max(groups["all"]["total"], 1)
        return groups

    def staged_parameter_report(self) -> dict[str, Any]:
        """Total and trainable parameters for the shared layers, the road table, and the week table."""
        road_name = "embedding.node_embedding.weight"
        week_name = "embedding.week_embedding.weight"
        groups: dict[str, dict[str, int]] = {
            "shared": {"total": 0, "trainable": 0},
            "road": {"total": 0, "trainable": 0},
            "week": {"total": 0, "trainable": 0},
        }
        for name, param in self.named_parameters():
            group = "road" if name == road_name else "week" if name == week_name else "shared"
            groups[group]["total"] += int(param.numel())
            groups[group]["trainable"] += int(param.numel()) if param.requires_grad else 0
        groups["all"] = {
            "total": sum(item["total"] for item in groups.values() if item is not groups.get("all")),
            "trainable": sum(item["trainable"] for item in groups.values() if item is not groups.get("all")),
        }
        return {"stage": str(self.config.staged_id_stage), **groups}

    def spatial_summary(self) -> dict[str, Any]:
        """Which attention mixes roads, and what restricts its keys."""
        name = self.config.spatial_attention
        if name == "global":
            return {
                "type": "global",
                "branch_count": 1,
                "keys_per_query": int(self.config.num_nodes),
                "graph_mask": False,
                "edge_type_bias": "not_applicable",
                "spatial_direction": "not_applicable",
                "chunk_size": self.config.spatial_chunk_size,
                "checkpoint": bool(self.config.spatial_checkpoint),
            }
        return {
            "type": name,
            "branch_count": 1,
            "graph_mask": True,
            "graph_edges": self.graph_edges,
            "edge_type_bias": bool(self.config.use_edge_type_bias),
            "spatial_direction": self.graph_direction,
            "chunk_size": self.config.spatial_chunk_size,
            "checkpoint": bool(self.config.spatial_checkpoint),
        }

    def trainable_parameter_report(self) -> list[dict[str, Any]]:
        rows = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            rows.append({"name": name, "shape": [int(item) for item in param.shape], "numel": int(param.numel())})
        return rows

    def embedding_summary(self) -> dict[str, Any]:
        """Fusion mode and the widths actually built (``add`` uses ``d_model`` for every part)."""
        embedding = self.embedding
        adaptive_on = self.adaptive is not None
        statistics = self.inflow_statistics
        axis = str(getattr(embedding, "identity_axis", "none"))
        if axis == "road_week":
            order = ["value", "nid", "tow"]
            widths = {"value": int(embedding.widths["value"]), "nid": int(embedding.widths["road"]),
                      "tow": int(embedding.widths["week"])}
        elif axis == "staged_nid_tid":
            order = ["value", "nid", "tid", "stid"]
            widths = {"value": int(embedding.widths["value"]), "nid": int(embedding.widths["road"]),
                      "tid": int(embedding.widths["week"]), "stid": int(embedding.widths["stid"])}
        elif axis == "none":
            widths = {
                "value": int(embedding.widths["value"]),
                "node": int(embedding.widths["node"]),
                "tod": int(embedding.widths["tod"]),
                "dow": int(embedding.widths["dow"]),
            }
            # An explicitly absent part (width 0) has no channel; a legacy disabled part keeps its zero-filled width.
            if int(embedding.widths.get("time", 0)) > 0:
                widths["time"] = int(embedding.widths["time"])
            order = [name for name in ("value", "node", "time", "tod", "dow") if widths.get(name, 0) > 0]
            widths = {name: widths[name] for name in order}
        else:
            order = ["value", axis]
            widths = {name: int(embedding.widths[name]) for name in order}
        if adaptive_on:
            order.append("adaptive")
            widths["adaptive"] = int(self.adaptive.d_model)
        if int(self.config.fixed_zero_tail_dim):
            order.append("zero_tail")
            widths["zero_tail"] = int(self.config.fixed_zero_tail_dim)
        if statistics is not None:
            order.extend(("daily_inflow_statistics", "hourly_inflow_statistics"))
            widths["daily_inflow_statistics"] = int(statistics.daily_dim)
            widths["hourly_inflow_statistics"] = int(statistics.hourly_dim)
        return {
            "backbone_mode": "shared",
            "fusion": embedding.fusion,
            "widths": dict(embedding.widths),
            "value_embedding": embedding.value_embedding_summary(),
            "enabled": {
                "value": True,
                "node": embedding.node_embedding is not None,
                "tod": embedding.tod_embedding is not None,
                "dow": embedding.dow_embedding is not None,
                "week": embedding.week_embedding is not None,
            },
            "identity_pretrain": embedding.identity_report(),
            "output_dim": int(self.config.d_model),
            "base_output_dim": embedding.d_model,
            "concat_order": order,
            "concat_widths": widths,
            "adaptive": {
                "enabled": adaptive_on,
                "status": "enabled" if adaptive_on else "disabled",
                "fusion": (
                    None if not adaptive_on else (
                        f"{self.config.adaptive_embedding_fusion}_before_embedding_dropout"
                        if embedding.dropout_scope == "full"
                        else f"{self.config.adaptive_embedding_fusion}_after_embedding_dropout"
                    )
                ),
                "index_mode": None if not adaptive_on else str(self.adaptive.index_mode),
                "logical_axes": None if not adaptive_on else {
                    "road_dow_tod": ["week_slot(day_of_week*steps_per_day+time_of_day)", "road", "width"],
                    "road_tod": ["time_of_day_slot(0..287)", "road", "width"],
                }.get(self.adaptive.index_mode, ["relative_history_position", "road", "width"]),
                "physical_layout": None if not adaptive_on else {
                    "road_dow_tod": (
                        "[week_slot, road, width] contiguous, week slots stored consecutively (Monday 00:00 first); "
                        "forward gathers rows with index_select over dim 0"
                    ),
                    "road_tod": (
                        "[time_of_day_slot, road, width] contiguous, slot 0 = 00:00, 287 = 23:55, shared by every "
                        "date and weekday; forward gathers rows with index_select over dim 0"
                    ),
                }.get(self.adaptive.index_mode, "[relative_position, road, width]"),
                "initialization": None if not adaptive_on else dict(self.adaptive.init_info),
                "shape": None if not adaptive_on else list(self.adaptive.adaptive_embedding.shape),
                "parameters": 0 if not adaptive_on else int(self.adaptive.adaptive_embedding.numel()),
            },
            "inflow_statistics": (
                {"enabled": False, "status": "disabled", "daily_parameters": 0, "hourly_parameters": 0}
                if statistics is None
                else statistics.summary()
            ),
        }
