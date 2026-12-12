"""Paired E-template conversion. Matrix notation is input × output per head."""

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256

import torch
from torch import nn


PATHS = {"Q": ("q",), "K": ("k",), "QK": ("q", "k"), "VO": ("vo",), "QKVO": ("q", "k", "vo")}
COUNTS = {("QK", 16): (33792, 36496), ("VO", 16): (30720, 32072),
          ("QK", 24): (41472, 44752), ("VO", 24): (36864, 38504),
          ("QK", 8): (26112, 28240), ("VO", 8): (24576, 25640),
          ("Q", 16): (35328, 36680), ("K", 16): (35328, 36680), ("QKVO", 16): (27648, 31704)}
SEEDS = {"q": 1042, "k": 1043, "vo": 1044}
VERSION = "shared_sender_balanced_svd_v1"
ACTIVE = ContextVar("spatial_audit", default=None)


def recipe(scope, rank, mode):
    if (scope, rank) not in COUNTS or mode not in ("S", "D"):
        raise ValueError(f"unsupported spatial mechanism: {scope}/{rank}/{mode}")
    return dict(enabled=True, scope=scope, rank=rank, mode=mode, router_hidden=8, gate_amplitude=0.5,
                gate_init="identity", per_head=True, sender_side_vo=True, mechanism_version=VERSION)


def validate(spec):
    if spec is not None and (not isinstance(spec, dict) or spec != recipe(spec.get('scope'), spec.get('rank'), spec.get('mode'))):
        raise ValueError(f"inconsistent spatial_lowrank identity: {spec}")


def digest(items):
    result = sha256()
    for name, tensor in sorted(items, key=lambda pair: pair[0]):
        array = tensor.detach().contiguous().cpu().numpy()
        result.update(f"{name}:{array.shape}:{array.dtype}:".encode())
        result.update(array.tobytes())
    return result.hexdigest()


@contextmanager
def observe(module, overrides=None, ambient=None):
    if module.training:
        raise ValueError("spatial capture and interventions require eval mode")
    capture = {}
    token = ACTIVE.set((module, overrides or {}, ambient or {}, capture))
    try:
        yield capture
    finally:
        ACTIVE.reset(token)


class PathFactors(nn.Module):
    def __init__(self, weights, rank, path, dynamic):
        super().__init__()
        left, singular, right = torch.linalg.svd(weights.detach().cpu().double(), full_matrices=False)
        sign = left.gather(1, left.abs().argmax(1, keepdim=True)).sign()
        root = singular[:, :rank].sqrt().unsqueeze(1)
        self.left = nn.Parameter(((left * sign)[:, :, :rank] * root).to(weights))
        self.right = nn.Parameter(((right * sign.transpose(1, 2))[:, :rank] * root.transpose(1, 2)).to(weights))
        self.router = None
        if dynamic:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(SEEDS[path])
                self.router = nn.Sequential(nn.Linear(96, 8), nn.SiLU(), nn.Linear(8, 4 * rank))
                nn.init.zeros_(self.router[-1].weight)
                nn.init.zeros_(self.router[-1].bias)

    def encode(self, hidden, override):
        latent = torch.einsum('...d,hdr->...hr', hidden, self.left)
        gate = None
        if self.router is not None:
            gate = 1 + 0.5 * self.router(hidden).reshape_as(latent).tanh()
            if override is not None:
                gate = override.expand_as(gate)
            latent = latent * gate
        return latent, gate


def convert(model, spec):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _convert_template(model, spec)
    finally:
        torch.set_num_threads(threads)


def _convert_template(model, spec):
    validate(spec)
    spatial = model.blocks[0].spatial
    if (len(model.blocks), type(spatial).__name__, spatial.d_model, spatial.num_heads, spatial.head_dim,
            spatial.gate) != (1, 'GlobalSpatialAttention', 96, 4, 24, None):
        raise ValueError("low-rank conversion requires the global 4×24 E template")
    paths = PATHS[spec['scope']]
    dense_hash = digest(model.named_parameters())
    original = spatial.qkv.weight.detach().reshape(3, 4, 24, 96).transpose(-1, -2)
    writer = spatial.out_proj.weight.detach().T.reshape(4, 24, 96)
    sources = dict(zip(('q', 'k', 'v'), original.unbind()))
    sources.update(o=writer, vo=sources['v'].double() @ writer.double())
    keep = lambda: [(name, param) for name, param in model.named_parameters()
                    if not name.startswith('blocks.0.spatial.') or 'norm.' in name]
    unchanged = digest(keep())
    spatial.factors = nn.ModuleDict({path: PathFactors(sources[path], spec['rank'], path, spec['mode'] == 'D').float()
                                     for path in paths})
    spatial.dense = nn.ParameterDict({path: nn.Parameter(sources[path].transpose(1, 2).reshape(96, 96).clone())
                                      for path in ('q', 'k', 'v') if path not in paths and not (path == 'v' and 'vo' in paths)})
    del spatial.qkv
    if 'vo' in paths:
        del spatial.out_proj
    count = sum(param.numel() for name, param in spatial.named_parameters() if 'norm.' not in name)
    untouched_slices = {}
    for path, weight in spatial.dense.items():
        actual = weight.detach().reshape(4, 24, 96).transpose(1, 2)
        if not torch.equal(actual, sources[path]):
            raise ValueError(f'untouched {path} projection differs')
        untouched_slices[path] = digest([(path, actual)])
    if hasattr(spatial, 'out_proj'):
        untouched_slices['o'] = digest([('o', spatial.out_proj.weight.T.reshape(4, 24, 96))])
    if count != COUNTS[spec['scope'], spec['rank']][spec['mode'] == 'D'] or unchanged != digest(keep()):
        raise ValueError('converted parameter inventory differs from the paired template')
    return dict(canonical_dense_hash=dense_hash, untouched_parameters_hash=unchanged, untouched_projection_hashes=untouched_slices,
                shapes={name: list(param.shape) for name, param in spatial.named_parameters()},
                model_seed=42, factor_dtype='float32', projection_count=count,
                source_projection_hashes={path: digest([('matrix', weight)]) for path, weight in sources.items()},
                factor_hashes={path: digest([('left', part.left), ('right', part.right)]) for path, part in spatial.factors.items()},
                router_init_hashes={path: digest(part.router.named_parameters()) for path, part in spatial.factors.items()
                                    if part.router is not None}, router_seeds=SEEDS, svd='torch.linalg.svd CPU float64', **spec)
