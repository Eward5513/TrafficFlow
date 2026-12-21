"""Shared road-local MLP. All arguments describe the current target slot."""
import torch
from torch import nn


class LocalCalibration(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.head = spec["head"]
        self.width = spec["input_dim"]
        sizes = {"nid": 1406, "tod": 288, "rest": 2, "joint": 576}
        self.tables = nn.ModuleDict({k: nn.Embedding(sizes[k], spec["tables"][k])
                                     for k in sizes if k in spec["tables"]})
        p = spec["dropout"]
        self.numeric = nn.Sequential(nn.Linear(self.width, 32), nn.SiLU(), nn.Dropout(p))
        self.identity_dropout = nn.Dropout(p)
        self.hidden = nn.Sequential(nn.Linear(32 + sum(spec["tables"].values()), 64),
                                    nn.SiLU(), nn.Dropout(p), nn.Linear(64, 32), nn.SiLU(), nn.Dropout(p))
        self.output = nn.Linear(32, spec["outputs"])
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, physical, slot, rest):
        value = self.numeric(features)
        ids = []
        for key, table in self.tables.items():
            if key == "nid":
                ids.append(table.weight.unsqueeze(0).expand(len(value), -1, -1))
            else:
                index = slot if key == "tod" else rest if key == "rest" else rest * 288 + slot
                ids.append(table(index)[:, None, :].expand(-1, value.shape[1], -1))
        if ids:
            value = torch.cat((value, self.identity_dropout(torch.cat(ids, -1))), -1)
        z = self.output(self.hidden(value))
        a, t, c = physical.unbind(-1)
        if self.head == "R3":
            return t + z[..., 0], z
        gain = (1 / 3 + z).clamp(0, 1)
        if self.head == "R1":
            return t + gain[..., 0] * (c - t), gain
        alpha, beta = gain.unbind(-1)
        return t + (alpha * (c - a) - beta * (t - a)), gain
