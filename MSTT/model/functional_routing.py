"""Road-window routing. The only choice in inference is a supplied bit or a detached input router."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass

import torch
from torch import nn

from .ffn import SwiGLU


def digest(parameters):
    h = hashlib.sha256()
    for name, p in parameters:
        h.update(f"{name}|{p.dtype}|{tuple(p.shape)}|".encode())
        h.update(p.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def count(module):
    return sum(p.numel() for p in module.parameters())


def group(name):
    for i in range(2):
        if name.startswith((f"blocks.0.ffn.experts.{i}.", f"head.linears.{i}.")):
            return f"expert{i}"
    return "router" if name.startswith("router.") else "shared"


def sliced(source, lo, hi):
    target = SwiGLU(96, hi - lo)
    target.w_gate.weight.copy_(source.w_gate.weight[lo:hi])
    target.w_value.weight.copy_(source.w_value.weight[lo:hi])
    target.w_out.weight.copy_(source.w_out.weight[:, lo:hi])
    return target


class SplitFFN(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.shared = sliced(source, 0, 128)
        self.experts = nn.ModuleList([sliced(source, 128, 152), sliced(source, 152, 176)])

    def forward(self, z):
        shared = self.shared(z)
        return shared, tuple(shared + expert(z) for expert in self.experts)


@torch.no_grad()
def install(model):
    c = model.config
    mode = c.functional_routing
    if (mode not in ("shared152", "ffn_random", "ffn_competition", "head_random", "head_competition")
            or c.tsf_mode != "shared" or len(model.blocks) != 1 or c.attention_order != "TS"
            or c.ffn_placement != "after_spatial" or c.head_type != "flatten" or c.tsf_io_gate
            or c.joint_obs_lower_bound or c.road_class_routing_enabled or model.projection is None
            or c.time_layout != "tod_jointhour" or (c.input_window, c.d_model, c.in_channels, c.out_channels)
            != (12, 96, 6, 4)):
        raise ValueError("AFR requires the single shared TimeE TSF with roadwise projection")
    block, head = model.blocks[0], model.head
    original = count(model)
    if count(block.ffn) != 50688 or count(head.proj) != 4612:
        raise ValueError("expected FFN176 and 1152 -> 4")
    info = {"mode": mode, "source_sha": digest(model.named_parameters()), "source_parameters": original}
    # Only CPU constructors run here. Keep CUDA and the caller's CPU stream untouched.
    with torch.random.fork_rng(devices=[]):
        if mode == "shared152":
            block.ffn = sliced(block.ffn, 0, 152)
        elif mode.startswith("ffn"):
            block.ffn = SplitFFN(block.ffn)
            if [count(block.ffn.shared), *map(count, block.ffn.experts)] != [36864, 6912, 6912]:
                raise ValueError("incorrect split")
        else:
            w = head.proj.weight
            noise = torch.randn(w.shape, generator=torch.Generator().manual_seed(20261212))
            noise.mul_(w.square().mean().sqrt() * 0.01)
            info["epsilon_rms"] = float(noise.square().mean().sqrt())
            if not info["epsilon_rms"] > 0:
                raise ValueError("zero initial head")
            head.linears = nn.ModuleList([copy.deepcopy(head.proj) for _ in range(2)])
            head.linears[0].weight.add_(noise)
            head.linears[1].weight.sub_(noise)
            del head.proj
        if mode.endswith("competition"):
            torch.default_generator.manual_seed(20261213)
            model.router = nn.Sequential(nn.Linear(96, 16), nn.SiLU(), nn.Linear(16, 2))
            if count(model.router) != 1586:
                raise ValueError("router size")
    delta = {"shared152": -6912, "ffn_random": 0, "ffn_competition": 1586,
             "head_random": 4612, "head_competition": 6198}
    if count(model) != original + delta[mode]:
        raise ValueError("AFR parameter count")
    named = list(model.named_parameters())
    if len({p.untyped_storage().data_ptr() for _, p in named}) != len(named):
        raise ValueError("AFR parameters must have independent storage")
    info.update(total=count(model), selected_width=152 if not mode.startswith("head") else 176,
                execution="dense_both_then_select" if model.routed else "single",
                paired_sha=digest((n, p) for n, p in named if group(n) != "router"),
                common_sha=digest((n, p) for n, p in named
                                  if not n.startswith(("blocks.0.ffn.", "head.proj.", "head.linears.", "router."))),
                inventory=[dict(name=n, group=group(n), shape=list(p.shape), count=p.numel()) for n, p in named])
    model.routing_init = info


def choose(pair, ids):
    a, b = pair
    if a.shape != b.shape or a.shape[:2] != ids.shape:
        raise ValueError("expected [B,N,...] and one bit per road-window")
    return torch.where(ids.bool().reshape(*ids.shape, *([1] * (a.ndim - 2))), b, a)


@dataclass
class Candidates:
    outputs: tuple
    route: torch.Tensor
    logits: torch.Tensor | None
    hidden: tuple
    residuals: tuple
    shared_hidden: torch.Tensor | None

    def selected(self):
        return {k: choose((a, self.outputs[1][k]), self.route) for k, a in self.outputs[0].items()}

    def history(self, pair):
        return torch.where(self.route[:, None, :, None].bool(), pair[1], pair[0])


def branches(model, s, fixed_route_ids):
    """Continue from the single spatial residual. Both paths share the residual dropout mask."""
    block = model.blocks[0]
    z = block.ffn_norm(s)
    shared_hidden = None
    if isinstance(block.ffn, SplitFFN):
        shared, residuals = block.ffn(z)
        mask = block.dropout(torch.ones_like(s))
        hidden = tuple(s + mask * out for out in residuals)
        shared_hidden = s + mask * shared
        inputs = z
        raw = tuple(model.head(h) for h in hidden)
    else:
        out = block.ffn(z)
        h = s + block.dropout(out)
        hidden, residuals = (h, h), (out, out)
        inputs = model.head.norm(h)
        flat = inputs.transpose(1, 2).flatten(2)
        raw = tuple(linear(flat) for linear in model.head.linears)
    logits = None
    if hasattr(model, "router"):
        logits = model.router(inputs.mean(1).detach())
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite router")
        route = logits.argmax(-1)
    else:
        route = fixed_route_ids
        if (route is None or route.shape != (s.size(0), s.size(2)) or route.device != s.device
                or not ((route == 0) | (route == 1)).all()):
            raise ValueError("fixed_route_ids must supply one binary route per road-window")
    outputs = tuple(model.projection(h, r) for h, r in zip(hidden, raw))
    return Candidates(outputs, route.long(), logits, hidden, residuals, shared_hidden)
