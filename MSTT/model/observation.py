"""Pointwise current observation and single-step innovation models."""
import torch
from torch import nn

from .conservation import ConservationProjection
from .mstt import MSTT


class Current(nn.Module):
    embedding = adaptive = io_gate = None
    routed = False
    gradient_parameter = "readout.weight"

    def __init__(self, config, mean, std):
        super().__init__()
        self.config = config
        layers = []
        for a, b in ((6, 64), (64, 128), (128, 64)):
            layers.extend([nn.Linear(a, b), nn.SiLU(), nn.Dropout(config.dropout)])
        self.local = nn.Sequential(*layers)
        self.readout = nn.Linear(64, 4)
        self.projection = ConservationProjection(64, 32, mean, std)

    def forward_with_aux(self, x, *args, **kwargs):
        h = self.local(x[:, -1])
        return self.projection.project_aligned(h, self.readout(h))

    def forward(self, *args, **kwargs):
        return self.forward_with_aux(*args, **kwargs)["final_pred"]

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def embedding_summary(self):
        return dict(concat_widths={}, applicable=False)

    def spatial_summary(self):
        return dict(applicable=False)

    def architecture_summary(self):
        return dict(local=[6, 64, 128, 64, 4], projection=[68, 32, 4], tsf=False)


class Innovation(MSTT):
    gradient_parameter = "gain.2.weight"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requires_grad_(False)
        self.expected = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 6))
        self.gain = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 24))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)
        self.train()

    def train(self, mode=True):
        super().train(False)
        self.training = mode
        self.expected.train(mode)
        self.gain.train(mode)
        return self

    def prior_items(self):
        return ((k, v) for k, v in self.state_dict().items() if not k.startswith(("expected.", "gain.")))

    def correct(self, prior, current):
        h = prior["hidden"]
        expected = self.expected(h)
        gain = self.gain(h).unflatten(-1, (4, 6))
        innovation = current - expected.detach()
        delta = (gain * innovation.unsqueeze(-2)).sum(-1)
        post = self.projection.project_aligned(h, prior["raw_pred"] + delta)
        return dict(**post, hidden=h, expected=expected, gain=gain, innovation=innovation,
                    prior_raw=prior["raw_pred"], prior_final=prior["final_pred"],
                    delta_raw=delta * self.projection.target_std,
                    delta_final=(post["final_pred"] - prior["final_pred"]) * self.projection.target_std)
