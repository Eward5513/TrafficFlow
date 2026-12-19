"""Hard-routed road-class experts for value MLPs, SwiGLU, and the flatten head.

Class ids are fixed buffers. Each expert sees only its own roads, and the
output is written back to the original road order before spatial attention or
any later shared module. Experts are cloned from the already initialized
shared module so they start equal, and the CPU/CUDA RNG is restored so the
clone allocation does not move the training stream.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import nn

from MSTT.model.ffn import SwiGLU

NUM_CLASSES = 4
STATE_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")


class RoadClassRoutingError(RuntimeError):
    """A road was dropped, duplicated, or sent to the wrong expert."""


@contextmanager
def preserved_rng() -> Iterator[None]:
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _clone_linear(source: nn.Linear) -> nn.Linear:
    clone = nn.Linear(
        int(source.in_features),
        int(source.out_features),
        bias=source.bias is not None,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        clone.weight.copy_(source.weight)
        if source.bias is not None and clone.bias is not None:
            clone.bias.copy_(source.bias)
    return clone


def _clone_mlp(source: nn.Sequential) -> nn.Sequential:
    layers: list[nn.Module] = []
    for layer in source:
        if isinstance(layer, nn.Linear):
            layers.append(_clone_linear(layer))
        elif isinstance(layer, nn.SiLU):
            layers.append(nn.SiLU())
        else:
            raise RoadClassRoutingError(f"value MLP layer {type(layer).__name__} cannot be cloned")
    return nn.Sequential(*layers)


def _clone_swiglu(source: SwiGLU) -> SwiGLU:
    clone = SwiGLU(int(source.w_gate.in_features), int(source.w_gate.out_features))
    with torch.no_grad():
        clone.load_state_dict(source.state_dict())
    return clone


def _class_indices(class_ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    ids = torch.as_tensor(class_ids, dtype=torch.long).view(-1).cpu()
    if ids.numel() < 1:
        raise RoadClassRoutingError("road class ids are empty")
    if int(ids.min()) < 0 or int(ids.max()) >= NUM_CLASSES:
        raise RoadClassRoutingError(f"road class ids must be in 0..{NUM_CLASSES - 1}")
    counts = torch.bincount(ids, minlength=NUM_CLASSES)
    if int(counts.sum()) != int(ids.numel()) or bool((counts == 0).any()):
        raise RoadClassRoutingError(f"every class needs at least one road, counts={counts.tolist()}")
    indices = [torch.where(ids == class_id)[0].to(dtype=torch.long) for class_id in range(NUM_CLASSES)]
    stacked = torch.cat(indices)
    if int(stacked.numel()) != int(ids.numel()) or int(torch.unique(stacked).numel()) != int(ids.numel()):
        raise RoadClassRoutingError("class indices do not partition the roads")
    probe = torch.arange(int(ids.numel()), dtype=torch.long)
    restored = torch.empty_like(probe)
    for class_id, index in enumerate(indices):
        restored.index_copy_(0, index, probe.index_select(0, index))
    if not torch.equal(restored, probe):
        raise RoadClassRoutingError("class index_copy does not restore road order")
    return ids, indices


def _register_indices(module: nn.Module, class_ids: torch.Tensor, indices: list[torch.Tensor]) -> None:
    module.register_buffer("class_ids", class_ids.clone())
    for class_id, index in enumerate(indices):
        module.register_buffer(f"index_{class_id}", index.clone())
    module.route_override = None
    module.index_override = None
    module.last_batch_size = 0
    module.last_token_counts = [0] * NUM_CLASSES


def _index_for(module: nn.Module, class_id: int) -> torch.Tensor:
    override = getattr(module, "index_override", None)
    if override is not None:
        index = override[int(class_id)]
    else:
        index = getattr(module, f"index_{int(class_id)}")
    if index.device != module.class_ids.device:
        raise RoadClassRoutingError("road class index is not on the module device")
    return index


def _expert_for(module: nn.Module, class_id: int) -> int:
    override = getattr(module, "route_override", None)
    if override is None:
        return int(class_id)
    try:
        expert_id = int(override[int(class_id)])
    except (KeyError, TypeError) as exc:
        raise RoadClassRoutingError(f"route override is missing class {class_id}") from exc
    if expert_id < 0 or expert_id >= NUM_CLASSES:
        raise RoadClassRoutingError(f"route override expert {expert_id} is outside 0..{NUM_CLASSES - 1}")
    return expert_id


def _scatter_classes(module: nn.Module, values: torch.Tensor, experts: nn.ModuleList, *, dim: int, steps: int) -> torch.Tensor:
    if int(values.shape[dim]) != int(module.class_ids.numel()):
        raise RoadClassRoutingError(
            f"road axis {int(values.shape[dim])} != class buffer {int(module.class_ids.numel())}"
        )
    batch = int(values.shape[0])
    written = 0
    pieces: list[tuple[torch.Tensor, torch.Tensor]] = []
    width = None
    for class_id in range(NUM_CLASSES):
        index = _index_for(module, class_id)
        expert = experts[_expert_for(module, class_id)]
        chosen = values.index_select(dim, index)
        updated = expert(chosen)
        if updated.shape[:-1] != chosen.shape[:-1]:
            raise RoadClassRoutingError(
                f"expert {class_id} changed the road layout from {tuple(chosen.shape)} to {tuple(updated.shape)}"
            )
        if width is None:
            width = int(updated.shape[-1])
        elif int(updated.shape[-1]) != width:
            raise RoadClassRoutingError("experts returned different output widths")
        pieces.append((index, updated))
        written += int(index.numel())
        module.last_token_counts[class_id] = batch * int(steps) * int(index.numel())
    if written != int(module.class_ids.numel()):
        raise RoadClassRoutingError(f"experts wrote {written} roads, expected {int(module.class_ids.numel())}")
    shape = list(values.shape)
    shape[-1] = int(width)
    # Out-of-place index_copy keeps the expert outputs in the autograd graph.
    output = values.new_zeros(shape)
    for index, updated in pieces:
        output = output.index_copy(dim, index, updated)
    module.last_batch_size = batch
    return output


class RoadClassExpertFFN(nn.Module):
    """Four SwiGLU experts. Roads stay in graph order on both sides."""

    def __init__(self, source: SwiGLU, class_ids: torch.Tensor) -> None:
        super().__init__()
        ids, indices = _class_indices(class_ids)
        with preserved_rng():
            self.experts = nn.ModuleList([_clone_swiglu(source) for _ in range(NUM_CLASSES)])
        _register_indices(self, ids, indices)
        self.d_model = int(source.w_gate.in_features)
        self.hidden_dim = int(source.w_gate.out_features)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 4:
            raise RoadClassRoutingError(f"FFN expert input must be [B, T, N, D], got {tuple(hidden.shape)}")
        steps = int(hidden.shape[1])
        return _scatter_classes(self, hidden, self.experts, dim=2, steps=steps)

    def activation_stats(self, hidden: torch.Tensor) -> list[dict[str, float]]:
        rows = []
        with torch.no_grad():
            for class_id, expert in enumerate(self.experts):
                index = _index_for(self, class_id)
                chosen = hidden.index_select(2, index)
                gate = torch.nn.functional.silu(expert.w_gate(chosen))
                value = expert.w_value(chosen)
                product = gate * value
                output = expert.w_out(product)
                rows.append(
                    {
                        "class_id": class_id,
                        "input_rms": _rms(chosen),
                        "gate_rms": _rms(gate),
                        "value_rms": _rms(value),
                        "product_rms": _rms(product),
                        "output_rms": _rms(output),
                        "output_over_input_rms": _rms(output) / max(_rms(chosen), 1e-12),
                        "input_output_cosine": _cosine(chosen, output),
                    }
                )
        return rows


class RoadClassExpertLinear(nn.Module):
    """Four ``Linear(T * D, C_out)`` heads, one per road class."""

    def __init__(self, source: nn.Linear, class_ids: torch.Tensor) -> None:
        super().__init__()
        ids, indices = _class_indices(class_ids)
        with preserved_rng():
            self.experts = nn.ModuleList([_clone_linear(source) for _ in range(NUM_CLASSES)])
        _register_indices(self, ids, indices)

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        if flat.ndim != 3:
            raise RoadClassRoutingError(f"head expert input must be [B, N, TD], got {tuple(flat.shape)}")
        return _scatter_classes(self, flat, self.experts, dim=1, steps=1)


class RoadClassValueExperts(nn.Module):
    """Four copies of the four state MLPs. The speed/count gate stays outside."""

    def __init__(self, shared: nn.ModuleList, class_ids: torch.Tensor) -> None:
        super().__init__()
        if len(shared) != 4:
            raise RoadClassRoutingError(f"value experts expect 4 state MLPs, got {len(shared)}")
        ids, indices = _class_indices(class_ids)
        with preserved_rng():
            self.experts = nn.ModuleList(
                [nn.ModuleList([_clone_mlp(mlp) for mlp in shared]) for _ in range(NUM_CLASSES)]
            )
        _register_indices(self, ids, indices)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if states.ndim != 4 or int(states.shape[-1]) != 4:
            raise RoadClassRoutingError(f"value expert input must be [B, T, N, 4], got {tuple(states.shape)}")
        batch, steps, _nodes, _channels = states.shape
        output = states.new_zeros(batch, steps, int(self.class_ids.numel()), 32)
        written = 0
        for class_id in range(NUM_CLASSES):
            index = _index_for(self, class_id)
            expert_id = _expert_for(self, class_id)
            chosen = states.index_select(2, index)
            parts = [mlp(chosen[..., channel:channel + 1]) for channel, mlp in enumerate(self.experts[expert_id])]
            embedded = torch.cat(parts, dim=-1)
            if int(embedded.shape[-1]) != 32:
                raise RoadClassRoutingError(f"value expert {expert_id} returned width {int(embedded.shape[-1])}")
            output = output.index_copy(2, index, embedded)
            written += int(index.numel())
            self.last_token_counts[class_id] = int(batch) * int(steps) * int(index.numel())
        if written != int(self.class_ids.numel()):
            raise RoadClassRoutingError(f"value experts wrote {written} roads, expected {int(self.class_ids.numel())}")
        self.last_batch_size = int(batch)
        return output


def _rms(values: torch.Tensor) -> float:
    return float(values.detach().float().square().mean().sqrt())


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 0.0
    return float(torch.dot(a, b) / denom)


def _parameter_sha(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in module.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _storage_ids(module: nn.Module) -> list[int]:
    return [int(parameter.data_ptr()) for parameter in module.parameters()]


def apply_road_class_experts(model: nn.Module, class_ids: torch.Tensor) -> dict[str, Any]:
    """Clone the requested shared modules into four independent experts.

    Call this only after the baseline modules exist. The RNG snapshot is taken
    around the clone constructors and restored before the method returns.
    """
    config = model.config
    enabled = bool(config.road_class_routing_enabled)
    want_value = bool(config.road_class_expert_value)
    want_ffn = bool(config.road_class_expert_ffn)
    want_head = bool(config.road_class_expert_head)
    if not enabled and not (want_value or want_ffn or want_head):
        return {"enabled": False}
    if not enabled or not (want_value or want_ffn or want_head):
        raise RoadClassRoutingError("road-class experts require the routing flag and one expert switch")
    if int(config.road_class_count) != NUM_CLASSES:
        raise RoadClassRoutingError("road_class_count must be 4")
    ids = torch.as_tensor(class_ids, dtype=torch.long).view(-1)
    if int(ids.numel()) != int(config.num_nodes):
        raise RoadClassRoutingError(f"class ids cover {int(ids.numel())} roads, model has {int(config.num_nodes)}")
    report: dict[str, Any] = {
        "enabled": True,
        "initialization": (
            "Baseline modules, including the shared value MLP, FFN, and head, are constructed first. "
            "Each expert is then a separate Parameter copy of that shared module. "
            "torch RNG state is restored after the expert constructors so later training noise matches "
            "a same-seed model that never allocated the extra expert tensors."
        ),
        "rng_restored": True,
        "shared_initialization_compared_to_historical_checkpoint": False,
        "experts": {},
    }
    if want_value:
        embedding = model.embedding
        if not hasattr(embedding, "value_mlps"):
            raise RoadClassRoutingError("value experts require the four shared state MLPs")
        shared_sha = _parameter_sha(embedding.value_mlps)
        experts = RoadClassValueExperts(embedding.value_mlps, ids)
        del embedding.value_mlps
        embedding.value_experts = experts
        report["experts"]["value"] = _expert_report(experts.experts, shared_sha)
    if want_ffn:
        block = model.blocks[0]
        if not isinstance(block.ffn, SwiGLU):
            raise RoadClassRoutingError("FFN experts replace the single shared SwiGLU")
        shared_sha = _parameter_sha(block.ffn)
        experts = RoadClassExpertFFN(block.ffn, ids)
        block.ffn = experts
        report["experts"]["ffn"] = _expert_report(experts.experts, shared_sha)
    if want_head:
        head = model.head
        if not hasattr(head, "proj"):
            raise RoadClassRoutingError("head experts replace the shared flatten projection")
        shared_sha = _parameter_sha(head.proj)
        experts = RoadClassExpertLinear(head.proj, ids)
        del head.proj
        head.expert_proj = experts
        report["experts"]["head"] = _expert_report(experts.experts, shared_sha)
    _assert_independent_storage(model)
    report["parameter_storage_independent"] = True
    report["temporal_attention_modules"] = 1
    report["spatial_attention_modules"] = 1
    report["auxiliary_gate_shared"] = hasattr(model.embedding, "auxiliary_gate")
    report["projection_shared"] = model.projection is not None
    model.road_expert_init = report
    return report


def _expert_report(experts: nn.ModuleList, shared_sha: str) -> dict[str, Any]:
    shas = [_parameter_sha(expert) for expert in experts]
    pointers = [pointer for expert in experts for pointer in _storage_ids(expert)]
    return {
        "count": len(experts),
        "shared_source_sha256": shared_sha,
        "expert_sha256": shas,
        "identical_to_shared_source": all(item == shared_sha for item in shas),
        "identical_to_each_other": len(set(shas)) == 1,
        "storage_ids_unique": len(pointers) == len(set(pointers)),
        "parameter_count_each": [int(sum(parameter.numel() for parameter in expert.parameters())) for expert in experts],
    }


def _assert_independent_storage(model: nn.Module) -> None:
    pointers = [int(parameter.data_ptr()) for parameter in model.parameters()]
    if len(pointers) != len(set(pointers)):
        raise RoadClassRoutingError("two parameters share the same storage")


def assert_expert_training_ready(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Raise before the first epoch if an expert is missing from AdamW or tied to another."""
    report = getattr(model, "road_expert_init", None)
    if not isinstance(report, dict) or not report.get("enabled"):
        return
    _assert_independent_storage(model)
    if getattr(model, "softmix", False):
        optimized_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        expected = {id(p) for p in model.parameters()}
        if len(optimized_ids) != len(expected) or set(optimized_ids) != expected:
            raise RoadClassRoutingError("AdamW must include every softmix model parameter exactly once")
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    missing = []
    for name, parameter in model.named_parameters():
        if ".experts." in name and id(parameter) not in optimized:
            missing.append(name)
    if missing:
        raise RoadClassRoutingError("expert parameters missing from the optimizer: " + ", ".join(missing[:8]))
    for kind, payload in report.get("experts", {}).items():
        if not payload.get("storage_ids_unique") or not payload.get("identical_to_each_other"):
            raise RoadClassRoutingError(f"{kind} experts are not independent copies of one initialization")


def expert_parameter_names(model: nn.Module) -> list[str]:
    return [name for name, _parameter in model.named_parameters() if ".experts." in name]


def iter_expert_tensors(model: nn.Module) -> Iterator[tuple[str, str, int, str, torch.Tensor]]:
    """Yield ``kind, class_id, parameter_name, tensor`` for expert weights only."""
    for name, parameter in model.named_parameters():
        if ".experts." not in name:
            continue
        if name.startswith("embedding.value_experts.experts."):
            kind = "value"
            prefix = "embedding.value_experts.experts."
        elif name.startswith("blocks.0.ffn.experts."):
            kind = "ffn"
            prefix = "blocks.0.ffn.experts."
        elif name.startswith("head.expert_proj.experts."):
            kind = "head"
            prefix = "head.expert_proj.experts."
        else:
            continue
        suffix = name[len(prefix):]
        class_text, _, parameter_name = suffix.partition(".")
        if not class_text.isdigit():
            continue
        yield kind, int(class_text), parameter_name, parameter
