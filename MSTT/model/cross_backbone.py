"""Native Xuancheng encoders, gated values and an aligned projection."""
import torch
from torch import nn

from reimplementation.staeformer.model import STAEformer
from reimplementation.stid.model.stid import STID
from reimplementation.graph_wavenet.model import GraphWaveNet
from .auxiliary_gate import AuxiliaryStateGate
from .conservation import ConservationProjection


class FourStateBackbone(nn.Module):
    def __init__(self, cfg, supports=None):
        super().__init__()
        self.role = cfg["role"]
        self.value = nn.ModuleList(nn.Sequential(nn.Linear(1, 8), nn.SiLU(), nn.Linear(8, 8))
                                   for _ in range(4))
        self.gate = AuxiliaryStateGate()
        self.name = cfg["model_name"]
        if self.name == "staeformer":
            self.core = STAEformer.from_config(cfg)
            # Native exact global FP32 SDPA, 38 real features per head.
            for layer in self.core.attn_layers_s:
                layer.attn.efficient_global = True
            width = self.core.model_dim
            assert width == 152 and self.core.use_mixed_proj and self.core.input_dim == 34
        elif self.name == "stid":
            self.core = STID.from_config(cfg)
            width = self.core.hidden_dim
            assert width == 128 and self.core.time_series_emb_layer.in_channels == 12 * 34
        elif self.name == "graph_wavenet":
            fields = ("num_nodes", "dropout", "gcn_bool", "addaptadj", "residual_channels",
                      "dilation_channels", "skip_channels", "end_channels", "kernel_size",
                      "blocks", "layers", "gcn_order", "engine_left_pad")
            self.core = GraphWaveNet(**{k: cfg[k] for k in fields}, in_dim=32, out_dim=4, supports=supports)
            width = self.core.end_conv_1.out_channels
            assert width == 512 and self.core.receptive_field == 13 and self.core.num_static_supports == 2
        else:
            raise ValueError(self.name)
        self.projection = ConservationProjection(width, 32, *cfg["target_scaler"])

    def forward(self, x, slot, weekday, *, trace=None):
        if x.shape[1:] != (12, 1406, 6):
            raise ValueError("six dynamic channels in published order required")
        # No value MLP, speed gate, or native processing of current observations for R.
        observed = x[:, :11] if self.role == "R" else x
        values = torch.cat([layer(observed[..., i:i+1]) for i, layer in enumerate(self.value)], -1)
        gate = self.gate(observed[..., 4:])
        gated = values * gate
        if self.role == "R":
            gated = torch.cat((gated, torch.zeros_like(gated[:, :1])), dim=1)

        # Capture the exact native head input without detaching the projection gradient.
        features = []
        def capture(module, args):
            features.append(args[0])

        if self.name == "staeformer":
            # Native _append_time_channels appends slot / 288 and integer DOW exactly once.
            with self.core.output_proj.register_forward_pre_hook(capture):
                raw = self.core(gated, time_of_day_index=slot, day_of_week_index=weekday)
            aligned = features[0].reshape(len(x), 1406, 12, 152)[:, :, -1]
        elif self.name == "stid":
            clock = torch.stack((slot.float() / 288, weekday.float() / 7), -1)
            history = torch.cat((gated, clock[:, :, None].expand(-1, -1, 1406, -1)), dim=-1)
            with self.core.regression_layer.register_forward_pre_hook(capture):
                raw = self.core(history, time_of_day_index=slot[:, -1], day_of_week_index=weekday[:, -1])
            aligned = features[0].squeeze(-1).transpose(1, 2)
        else:
            with self.core.end_conv_2.register_forward_pre_hook(capture):
                raw = self.core(gated)
            aligned = features[0].squeeze(-1).transpose(1, 2)
        if raw.shape != (len(x), 1, 1406, 4) or aligned.shape[:2] != (len(x), 1406):
            raise ValueError("readout/feature axes")
        projected = self.projection.project_aligned(aligned, raw[:, 0])
        if trace is not None:
            trace.update(core=type(self.core).__name__, dynamic=list(observed.shape), gate=list(gate.shape),
                         gate_one=bool((gate == 1).all()), value=list(gated.shape),
                         target_zero=bool((gated[:, -1] == 0).all()), head_in=list(features[0].shape),
                         readout=list(raw.shape), aligned=list(aligned.shape),
                         weights=list(projected["correction_weights"].shape))
        def physical(key):
            return projected[key] * self.projection.target_std + self.projection.target_mean
        return physical("raw_pred"), physical("final_pred"), projected["correction_weights"]
