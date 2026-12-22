"""A frozen shared prefix, disjoint private residuals and a scalar gate."""
from copy import deepcopy

import torch
from torch import nn


class Specialist(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.ffn = deepcopy(teacher.blocks[0].ffn)
        self.head = deepcopy(teacher.head)
        self.dropout = nn.Dropout(teacher.blocks[0].dropout.p)
        self.requires_grad_(True)

    def forward(self, s, z):
        h = s + self.dropout(self.ffn(z))
        return h[:, -1], self.head(h)


def physical(projection, outputs):
    """Stack [final, raw] in vehicle units, retaining both gradient paths."""
    pair = torch.stack([outputs["final_pred"], outputs["raw_pred"]], -2)
    return pair * projection.target_std + projection.target_mean


def blend(e, f, weight):
    return e + weight[..., None, None] * (f - e)


class FrozenSpecialists(nn.Module):
    def __init__(self, teacher, classes, count):
        super().__init__()
        if (len(teacher.blocks) != 1 or teacher.io_gate is not None or teacher.softmix or
                teacher.routed or teacher.parallel_tsf or teacher.projection.joint_obs_lower_bound):
            raise ValueError("expected ordinary single-block projected teacher")
        self.teacher = teacher.requires_grad_(False).eval()
        cls = torch.as_tensor(classes, dtype=torch.long)
        if count not in (1, 2, 4) or torch.bincount(cls).tolist() != [421, 282, 281, 422]:
            raise ValueError("invalid partition")
        owner = cls // (4 // count)
        self.register_buffer("owner", owner, persistent=False)
        indices = [torch.where(owner == i)[0] for i in range(count)]
        for i, idx in enumerate(indices):
            self.register_buffer(f"roads_{i}", idx, persistent=False)
        keys, perm = torch.cat(indices).sort()
        if not torch.equal(keys, torch.arange(1406)):
            raise ValueError("duplicated or missing road")
        self.register_buffer("restore", perm, persistent=False)
        self.private = nn.ModuleList(Specialist(teacher) for _ in indices)
        self.gate = None

    def attach_gate(self):
        if self.gate is not None:
            raise RuntimeError("gate already attached")
        self.private.zero_grad(set_to_none=True)
        self.private.requires_grad_(False).eval()
        self.gate = nn.Linear(12 * 96, 1, device=self.owner.device)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        if self.gate is not None:
            self.private.eval()
        return self

    def prefix(self, x, tod, dow, day_type):
        h = self.teacher._embed_shared(x, tod, dow, day_type=day_type)
        s = self.teacher.blocks[0].spatial_residual(h)
        return s, self.teacher.blocks[0].ffn_norm(s)

    def project(self, last, raw):
        p = self.teacher.projection
        out = p.project_aligned(last, raw)
        return physical(p, out), out["correction_weights"]

    def original(self, s, z):
        block = self.teacher.blocks[0]
        h = s + block.dropout(block.ffn(z))
        return self.project(h[:, -1], self.teacher.head(h))

    def assigned(self, s, z, probe=None):
        # One projection call on aligned compact outputs. The MLP acts pointwise.
        last, raw = [], []
        for i, branch in enumerate(self.private):
            idx = getattr(self, f"roads_{i}")
            a, b = (s, z) if len(self.private) == 1 else (s.index_select(2, idx), z.index_select(2, idx))
            features, pred = branch(a, b)
            last.append(features)
            raw.append(pred)

        def restore(parts):
            if len(parts) == 1:
                return parts[0]
            return torch.cat(parts, dim=1).index_select(1, self.restore)

        features, pred = restore(last), restore(raw)
        if probe is not None:
            probe.update(features=features, pred=pred)
        return self.project(features, pred)

    def weight(self, z):
        return self.weight_by_road(z.transpose(1, 2))

    def weight_by_road(self, by_road):
        return self.gate(by_road.reshape(len(by_road), 1406, 1152)).squeeze(-1).sigmoid()

    def forward(self, x, tod, dow, day_type, fixed=None):
        s, z = self.prefix(x, tod, dow, day_type)
        e, ec = self.original(s, z)
        f, fc = self.assigned(s, z)
        w = self.weight(z) if fixed is None else fixed
        return dict(E=e, F=f, Ec=ec, Fc=fc, w=w, P=blend(e, f, w))
