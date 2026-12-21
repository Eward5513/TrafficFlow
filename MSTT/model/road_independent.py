"""Leave-one-class-out regression with four private heads and one shared projection."""
from copy import deepcopy

import torch
from torch import nn

from .road_experts import (_assert_independent_storage, _class_indices, _expert_report,
                           _parameter_sha, preserved_rng)
from .road_softmix import _requirements

INDEPENDENT = "loo_independent_v1"
POST = "loo_post_projection_v1"


def validate_layout(config):
    required = _requirements()
    layout = config["road_class_ffn_fusion"]
    if layout not in (INDEPENDENT, POST):
        raise ValueError(layout)
    required.update(road_class_ffn_fusion=layout, road_class_expert_head=True,
                    num_layers=1, attention_layout="factorized_ts", attention_order="TS",
                    ffn_placement="after_spatial", head_type="flatten")
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"{layout} needs {key}={expected}")


class Heads(nn.ModuleList):
    def describe(self):
        return dict(self[0].describe(), expert_count=len(self), shared_norm=False)


class Branches(nn.Module):
    def __init__(self, source, ids):
        super().__init__()
        ids, _ = _class_indices(ids)
        allowed = ids[:, None] != torch.arange(4)
        if torch.bincount(ids).tolist() != [421, 282, 281, 422]:
            raise ValueError("unexpected road classes")
        self.register_buffer("class_ids", ids.clone())
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("eligible", torch.where(allowed)[1].reshape(1406, 3), persistent=False)
        # Concatenate the four compact branch outputs, then permute into road/slot order.
        keys = []
        for e in range(4):
            idx = torch.where(allowed[:, e])[0]
            self.register_buffer(f"index_{e}", idx, persistent=False)
            keys.append(3*idx + e - (ids[idx] < e).long())
        sorted_keys, perm = torch.cat(keys).sort()
        if not torch.equal(sorted_keys, torch.arange(4218)):
            raise ValueError("each eligible slot must be written exactly once")
        self.register_buffer("perm", perm, persistent=False)
        self.experts = nn.ModuleList(deepcopy(source) for _ in range(4))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        ids = state_dict[prefix + "class_ids"]
        if ids.dtype != self.class_ids.dtype or not torch.equal(ids.cpu(), self.class_ids.cpu()):
            raise ValueError("checkpoint changes the road order or allowed experts")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def attach_router(model):
    ffn = model.blocks[0].ffn
    with preserved_rng():
        ffn.router = nn.Linear(1152, 4, device=ffn.class_ids.device)
        nn.init.zeros_(ffn.router.weight)
        nn.init.zeros_(ffn.router.bias)
    model.road_expert_init["router"] = dict(parameters=4612, initialization="zero")


def install(model, ids):
    block = model.blocks[0]
    source, head = block.ffn, model.head
    with preserved_rng():
        block.ffn = ffn = Branches(source, ids)
        model.head = Heads(deepcopy(head) for _ in range(4))
    _assert_independent_storage(model)
    reports = dict(ffn=_expert_report(ffn.experts, _parameter_sha(source)),
                   head=_expert_report(model.head, _parameter_sha(head)))
    if not all(r["identical_to_shared_source"] and r["storage_ids_unique"] for r in reports.values()):
        raise ValueError("invalid branch clone")
    model.road_expert_init = dict(enabled=True, experts=reports, rng_restored=True, router=None,
                                  allowed_counts=ffn.allowed.sum(0).tolist(), parameter_storage_independent=True)
    if model.config.road_class_ffn_fusion == POST:
        attach_router(model)


def independent_forward(model, embedded, observed_raw, *, probe=None, weight_sink=None):
    block = model.blocks[0]
    ffn = block.ffn
    s = block.spatial_residual(embedded, probe=probe)
    z = block.ffn_norm(s)
    noise = block.dropout(torch.ones_like(s))
    if probe is not None:
        probe.update(z=z, spatial=s, branches=[])
    branches = []
    ffn.last_token_counts = []
    for e, expert in enumerate(ffn.experts):
        idx = getattr(ffn, f"index_{e}")
        ffn.last_token_counts.append(len(s)*s.shape[1]*len(idx))
        delta = expert(z.index_select(2, idx))
        h = s.index_select(2, idx) + noise.index_select(2, idx) * delta
        p = model.head[e](h)
        obs = None if observed_raw is None else observed_raw[:, -1, :, :4].index_select(1, idx)
        branches.append(model.projection.project_aligned(h[:, -1], p, observed_raw=obs))
        if probe is not None:
            probe["branches"].append((idx, delta, h, p))

    def slots(key):
        joined = torch.cat([item[key] for item in branches], dim=1)
        return joined.index_select(1, ffn.perm).reshape(len(s), 1406, 3, 4)

    out = dict(candidate_raw=slots("raw_pred"), candidate_final=slots("final_pred"),
               candidate_coefficients=slots("correction_weights"))
    if hasattr(ffn, "router"):
        x = z.transpose(1, 2).reshape(len(s), 1406, 1152)
        logits = ffn.router(x.detach())
        w = logits.float().masked_fill(~ffn.allowed, -torch.inf).softmax(-1)
        if weight_sink is not None:
            weight_sink(w.detach())
        if probe is not None:
            probe.update(logits=logits, weights=w)
        out["slot_weights"] = w.gather(2, ffn.eligible.expand(len(s), -1, -1))
    for stage in ("raw", "final"):
        values = out["candidate_" + stage]
        # The single S1 prediction is only an equal-weight reference.
        out[stage + "_pred"] = ((out["slot_weights"][..., None]*values).sum(2)
                                if "slot_weights" in out else values.mean(2))
    return out
