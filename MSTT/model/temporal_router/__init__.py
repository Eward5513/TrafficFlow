"""TimeE prefix copies and road-wise hard routing on frozen physical candidates."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from ..functional_routing import choose, count, digest
from ..mstt import MSTT


def flatten(sequence):
    if sequence.ndim != 4 or sequence.shape[1:] != (12, 1406, 96):
        raise ValueError("expected [B,12,1406,96]")
    return sequence.transpose(1, 2).flatten(2)


def tensors(module):
    return dict([*module.named_parameters(), *module.named_buffers()])


class Prefix(nn.Module):
    """Copy only the modules reached before the original time reduction."""

    def __init__(self, source):
        super().__init__()
        self.config = deepcopy(source.config)
        self.embedding = deepcopy(source.embedding)
        self.adaptive = deepcopy(source.adaptive)
        self.inflow_statistics = None
        original = source.blocks[0]
        competition = self.config.functional_routing
        if source.inflow_statistics is not None or competition not in ("ffn_competition", "head_competition"):
            raise ValueError("unsupported backbone")
        # Omit the SplitFFN entirely for FFN competition.
        block = deepcopy(original, {id(original.ffn): None} if competition == "ffn_competition" else {})
        self.blocks = nn.ModuleList([block])
        if competition == "head_competition":
            self.head = nn.Module()
            self.head.norm = deepcopy(source.head.norm)
        self.requires_grad_(True)
        src, dst = tensors(source), tensors(self)
        expected = {n: t for n, t in src.items() if n.startswith(("embedding.", "adaptive.", "blocks.0."))
                    and not (competition == "ffn_competition" and n.startswith("blocks.0.ffn."))}
        if competition == "head_competition":
            expected.update({n: t for n, t in src.items() if n.startswith("head.norm.")})
        if dst.keys() != expected.keys() or any(t.shape != src[n].shape for n, t in dst.items()):
            raise ValueError("prefix inventory mismatch")
        pointers = {t.untyped_storage().data_ptr() for t in src.values() if t.numel()}
        if any(t.numel() and t.untyped_storage().data_ptr() in pointers for t in dst.values()):
            raise ValueError("shared storage")
        self.copy_sha = digest(sorted(dst.items()))
        if self.copy_sha != digest(sorted(expected.items())):
            raise ValueError("copied prefix digest mismatch")

    def forward(self, x, tod, dow, day_type):
        h = MSTT._embed_shared(self, x, tod, dow, day_type=day_type)
        block = self.blocks[0]
        s = block.spatial_residual(h)
        z = block.ffn_norm(s)
        if block.ffn is None:
            return z
        return self.head.norm(s + block.dropout(block.ffn(z)))


class TemporalRouter(nn.Module):
    def __init__(self, method, source=None):
        super().__init__()
        self.encoder = Prefix(source) if method.startswith("T-") else None
        width = 16 if method.endswith("16") else 64
        features = 96 if method.startswith("M") else 1152
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.mlp = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, 2))
        if count(self.mlp) != {(96, 16): 1586, (96, 64): 6338, (1152, 16): 18482, (1152, 64): 73922}[features, width]:
            raise ValueError("unexpected MLP size")

    def forward(self, x, *calendar):
        features = flatten(self.encoder(x, *calendar)) if self.encoder is not None else x
        return self.mlp(features)


def hard_st(logits, candidates, verify=False):
    """Exact hard value with a zero-valued probability surrogate for the backward pass."""
    p = logits.softmax(-1)
    ids = logits.argmax(-1)
    weights = F.one_hot(ids, 2).to(p.dtype) + (p - p.detach())
    values = candidates.detach()
    selected = (weights.unsqueeze(-1) * values).sum(-2)
    if verify:
        reference = choose(values.reshape(-1, 1, 2, 4).unbind(2), ids.reshape(-1, 1))
        if not torch.equal(selected, reference.reshape_as(selected)):
            raise ValueError("ST changed hard predictions")
    return selected


def objective(logits, raw, final, y_raw, verify=False):
    # The cache has already applied RawScaleLoss.denormalize once.
    return (F.l1_loss(hard_st(logits, final, verify), y_raw)
            + .5 * F.l1_loss(hard_st(logits, raw, verify), y_raw))
