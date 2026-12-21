"""Leave out the matching road class, then mix predictions before conservation."""

from __future__ import annotations

import torch
from torch import nn

from .road_experts import (
    NUM_CLASSES, RoadClassRoutingError, _assert_independent_storage, _class_indices,
    _clone_swiglu, _expert_report, _parameter_sha, preserved_rng,
)


def _requirements():
    required = dict(
        road_class_ffn_fusion="loo_softmax_v1", road_class_routing_enabled=True,
        road_class_definition="road_inflow_decile4_v1", road_class_count=NUM_CLASSES,
        road_class_expert_ffn=True, road_class_expert_value=False, road_class_expert_head=False,
        time_layout="tod_jointhour", num_nodes=1406, input_window=12, steps_per_day=288,
        d_model=96, embedding_fusion="concat", embedding_dropout_scope="base",
        value_embedding_mode="state_aux_gate", value_embedding_dim=32, base_embedding_dim=64,
        use_node_embedding=True, node_embedding_dim=16, use_tod=False, use_dow=False,
        tod_embedding_dim=0, dow_embedding_dim=0, fixed_zero_tail_dim=0,
        use_adaptive_embedding=True, adaptive_embedding_dim=32, adaptive_embedding_index_mode="relative_position",
        adaptive_embedding_fusion="concat", tsf_mode="shared", functional_routing="none",
        tsf_io_gate=False, joint_obs_lower_bound=False, use_inflow_statistics_embedding=False,
        pretrain_id_axis="none", staged_id_stage="none", spatial_attention="global",
        num_heads=4, attention_head_dim=None, temporal_num_heads=None, spatial_num_heads=None,
        use_qk_norm=True, use_rope=True, use_gated_attention=False, use_edge_type_bias=False,
        ffn_hidden_dim=176, conservation_mode="projected", projection_mlp_hidden_dim=32,
        dropout=0.1, attention_dropout=0.1, embedding_dropout=0.1, rope_base=10000.0, norm_eps=1e-6,
    )
    return required


def validate_layout(config):
    required = _requirements()
    wrong = {k: (config.get(k), v) for k, v in required.items() if config.get(k) != v}
    if wrong:
        raise ValueError(f"invalid road FFN layout (actual, required): {wrong}")


class SoftmixFFN(nn.Module):
    def __init__(self, source, class_ids, steps):
        super().__init__()
        ids, _ = _class_indices(class_ids)
        allowed = ids[:, None] != torch.arange(NUM_CLASSES)
        self.register_buffer("class_ids", ids.clone())
        self.register_buffer("allowed", allowed, persistent=False)
        for e in range(NUM_CLASSES):
            self.register_buffer(f"index_{e}", torch.where(allowed[:, e])[0], persistent=False)
        self.last_batch_size = 0
        self.last_token_counts = [0] * NUM_CLASSES
        with preserved_rng():
            self.experts = nn.ModuleList(_clone_swiglu(source) for _ in range(NUM_CLASSES))
            self.router = nn.Linear(steps * source.w_gate.in_features, NUM_CLASSES)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        ids = state_dict.get(prefix + "class_ids")
        if ids is None or ids.dtype != self.class_ids.dtype or not torch.equal(ids.cpu(), self.class_ids.cpu()):
            raise RoadClassRoutingError("checkpoint would change the road classes")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, z, spatial, dropout, head, *, probe=None, weight_sink=None):
        batch, steps, nodes, width = z.shape
        if nodes != self.class_ids.numel() or steps * width != self.router.in_features:
            raise RoadClassRoutingError("road FFN fusion needs one complete ordered history per road")
        logits = self.router(z.permute(0, 2, 1, 3).reshape(batch, nodes, steps * width))
        weights = logits.float().masked_fill(~self.allowed[None], -torch.inf).softmax(-1)
        if weight_sink is not None:
            weight_sink(weights.detach())
        noise = dropout(torch.ones_like(spatial))
        raw = weights.new_zeros(batch, nodes, 4)
        features = weights.new_zeros(batch, nodes, width)
        if probe is not None:
            probe.update(spatial=spatial, z=z, logits=logits, weights=weights, branches=[])
        for e, expert in enumerate(self.experts):
            index = getattr(self, f"index_{e}")
            delta = expert(z.index_select(2, index))
            hidden = spatial.index_select(2, index) + noise.index_select(2, index) * delta
            prediction = head(hidden)
            alpha = weights[:, :, e:e + 1].index_select(1, index)
            raw = raw.index_add(1, index, alpha * prediction)
            features = features.index_add(1, index, alpha * hidden[:, -1])
            self.last_token_counts[e] = batch * steps * index.numel()
            if probe is not None:
                probe["branches"].append((index, delta, hidden, prediction))
        self.last_batch_size = batch
        return features, raw


def install_softmix(model, class_ids):
    block = model.blocks[0]
    source = block.ffn
    ffn = SoftmixFFN(source, class_ids, model.config.input_window)
    counts = torch.bincount(ffn.class_ids).tolist()
    if counts != [421, 282, 281, 422]:
        raise RoadClassRoutingError(f"unexpected road class counts {counts}")
    block.ffn = ffn
    _assert_independent_storage(model)

    def size(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    model.road_expert_init = dict(
        enabled=True, initialization="independent copies of initialized parent SwiGLU",
        rng_restored=True, parameter_storage_independent=True,
        experts={"ffn": _expert_report(ffn.experts, _parameter_sha(source))},
        mask="class_ids[n] != e", class_counts=counts, allowed_counts=ffn.allowed.sum(0).tolist(),
        router=dict(in_features=ffn.router.in_features, out_features=ffn.router.out_features,
                    initialization="zero weights and bias", parameters=size(ffn.router)),
        added_trainable_parameters=size(ffn) - size(source),
    )


def softmix_forward(model, embedded, observed_raw=None, *, probe=None, weight_sink=None):
    """Optional probe storage belongs to one caller and never lives on the model."""
    block = model.blocks[0]
    spatial = block.spatial_residual(embedded, probe=probe)
    features, raw = block.ffn(block.ffn_norm(spatial), spatial, block.dropout, model.head,
                              probe=probe, weight_sink=weight_sink)
    return model.projection.project_aligned(features, raw, observed_raw=observed_raw)
