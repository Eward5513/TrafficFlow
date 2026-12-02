"""Checks for the independent speed/count auxiliary gate. Does not train."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from MSTT.config import load_config, reject_retired_config, task_spec, validate_config, validate_value_embedding_task
from MSTT.model.auxiliary_gate import AuxiliaryStateGate, IndependentAuxiliaryStateGate
from MSTT.model.embedding import InputEmbedding
from MSTT.model.graph import build_spatial_graph
from MSTT.model.mstt import MSTT
from MSTT.trainer import model_config


def _count(module: torch.nn.Module) -> int:
    return sum(int(parameter.numel()) for parameter in module.parameters())


def _build(mode: str) -> MSTT:
    config = load_config(PROJECT / "MSTT/configs/all_sp_c_state_aux_gate_independent_mlp_d128_projected_all.json")
    config["value_embedding_mode"] = mode
    validate_config(config)
    validate_value_embedding_task(config, task_spec("AllSpC2All"))
    graph = build_spatial_graph(np.eye(int(config["num_nodes"]), dtype=np.float32))
    model_cfg = model_config(config, task_spec("AllSpC2All"))
    mean = torch.zeros(4)
    std = torch.ones(4)
    return MSTT(model_cfg, graph, target_mean=mean, target_std=std)


def main() -> None:
    old = AuxiliaryStateGate()
    new = IndependentAuxiliaryStateGate()
    assert _count(old) == 1152, _count(old)
    assert _count(new) == 720, _count(new)
    assert new.speed_mlp is not new.count_mlp
    speed_ptrs = {int(parameter.data_ptr()) for parameter in new.speed_mlp.parameters()}
    count_ptrs = {int(parameter.data_ptr()) for parameter in new.count_mlp.parameters()}
    assert speed_ptrs.isdisjoint(count_ptrs)
    count_before = new.count_mlp[0].weight.detach().clone()
    new.speed_mlp[0].weight.data.add_(1)
    assert torch.equal(new.count_mlp[0].weight, count_before)

    aux = torch.randn(2, 12, 5, 2)
    speed_only = aux.clone()
    speed_only[..., 1] = 0
    count_only = aux.clone()
    count_only[..., 0] = 0
    with torch.no_grad():
        speed_embed = new.speed_mlp(speed_only[..., 0:1])
        count_from_speed = new.count_mlp(speed_only[..., 1:2])
        count_embed = new.count_mlp(count_only[..., 1:2])
        speed_from_count = new.speed_mlp(count_only[..., 0:1])
    assert speed_embed.shape[-1] == 8 and count_embed.shape[-1] == 8
    assert not torch.allclose(speed_embed, count_from_speed)
    assert not torch.allclose(count_embed, speed_from_count)

    gate = new(aux)
    logits = new.compute_logits(aux)
    assert gate.shape == (2, 12, 5, 32)
    assert logits.shape == gate.shape
    assert torch.allclose(gate, torch.ones_like(gate))
    assert torch.allclose(old(aux), torch.ones_like(old(aux)))

    # Nonzero projection: both inputs can move every gate dimension.
    probe = IndependentAuxiliaryStateGate()
    torch.nn.init.constant_(probe.gate_projection.weight, 0.1)
    base = torch.zeros(1, 1, 1, 2)
    changed_speed = base.clone()
    changed_speed[..., 0] = 3
    changed_count = base.clone()
    changed_count[..., 1] = 4
    delta_speed = (probe(changed_speed) - probe(base)).abs()
    delta_count = (probe(changed_count) - probe(base)).abs()
    assert int((delta_speed > 0).sum()) == 32
    assert int((delta_count > 0).sum()) == 32

    # First backward reaches the projection. MLP gradients stay zero until that
    # projection weight is nonzero.
    sample = torch.randn(2, 3, 4, 2)
    gate_out = new(sample)
    gate_out.square().mean().backward()
    assert new.gate_projection.weight.grad is not None
    assert torch.isfinite(new.gate_projection.weight.grad).all()
    assert float(new.gate_projection.weight.grad.abs().sum()) > 0
    assert float(new.speed_mlp[0].weight.grad.abs().sum()) == 0
    assert float(new.count_mlp[0].weight.grad.abs().sum()) == 0
    new.zero_grad(set_to_none=True)
    with torch.no_grad():
        new.gate_projection.weight.add_(0.05)
    new(sample).square().mean().backward()
    assert float(new.speed_mlp[0].weight.grad.abs().sum()) > 0
    assert float(new.count_mlp[0].weight.grad.abs().sum()) > 0
    assert torch.isfinite(new.speed_mlp[0].weight.grad).all()

    shared = _build("state_aux_gate")
    independent = _build("state_aux_gate_independent_mlp")
    shared_count = _count(shared)
    independent_count = _count(independent)
    assert shared_count == 1_316_000, shared_count
    assert independent_count == 1_315_568, independent_count
    batch = torch.randn(2, 12, 8, 6)
    tod = torch.zeros(2, 12, dtype=torch.long)
    dow = torch.zeros(2, 12, dtype=torch.long)
    # Embedding shapes use the real node table, so check the gate and a small embedding.
    small = InputEmbedding(
        in_channels=6,
        d_model=64,
        num_nodes=8,
        steps_per_day=288,
        fusion="concat",
        value_embedding_mode="state_aux_gate_independent_mlp",
        value_dim=32,
        node_dim=16,
        tod_dim=8,
        dow_dim=8,
        dropout_scope="base",
    )
    hidden = small(batch, tod, dow)
    assert hidden.shape == (2, 12, 8, 64)
    state = torch.cat([mlp(batch[..., channel:channel + 1]) for channel, mlp in enumerate(small.value_mlps)], dim=-1)
    gated = state * small.auxiliary_gate(batch[..., 4:6])
    assert gated.shape == (2, 12, 8, 32)
    assert torch.allclose(gated, state)

    try:
        reject_retired_config({"value_embedding_mode": "state_aux_gate_split_mlp"})
    except ValueError:
        pass
    else:
        raise AssertionError("split_mlp was accepted")

    old_state = shared.state_dict()
    shared.load_state_dict(old_state, strict=True)
    new_state = independent.state_dict()
    independent.load_state_dict(new_state, strict=True)
    try:
        independent.load_state_dict(old_state, strict=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError("old shared-gate weights loaded into the independent gate")

    logits = independent.embedding.auxiliary_gate.compute_logits(torch.zeros(1, 1, 1, 2))
    assert logits.shape[-1] == 32
    print(f"shared={shared_count} independent={independent_count} gate={_count(new)}")


if __name__ == "__main__":
    main()
