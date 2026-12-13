"""Jointly trainable classifier for individual road windows."""
import torch
from torch import nn

from .adaptive_embedding import AdaptiveEmbedding
from .embedding import InputEmbedding


class InputRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = InputEmbedding(
            in_channels=6, num_nodes=1406, d_model=64, fusion="concat",
            value_embedding_mode="state_aux_gate", value_dim=32, node_dim=16,
            use_tod=False, use_dow=False, tod_dim=0, dow_dim=0,
            time_layout="tod_jointhour", dropout_scope="base", dropout=.1,
        )
        self.adaptive = AdaptiveEmbedding(input_window=12, num_nodes=1406, d_model=32,
                                          fusion="concat", index_mode="relative_position")
        self.head = nn.Sequential(nn.Linear(12 * 96, 16), nn.SiLU(), nn.Linear(16, 2))

    def encode(self, x, node_index, tod, day_type):
        """Gather global road IDs without materializing a full network per sample."""
        if (x.shape != (len(x), 12, 6) or node_index.shape != (len(x),)
                or tod.shape != x.shape[:2] or day_type.shape != tod.shape):
            raise ValueError("expected road rows, 12 observed slots and matching calendar")
        b = self.base
        value = torch.cat([mlp(x[..., i:i+1]) for i, mlp in enumerate(b.value_mlps)], -1)
        gate = b.auxiliary_gate(x[..., 4:])
        road = b.node_embedding(node_index)[:, None].expand(-1, 12, -1)
        time = b.time_tables(tod, day_type)
        base = b.dropout(torch.cat((value * gate, road, time), -1))
        adaptive = self.adaptive.adaptive_embedding.index_select(1, node_index).transpose(0, 1)
        return torch.cat((base, adaptive), -1), gate

    def forward(self, x, node_index, tod, day_type):
        sequence, _ = self.encode(x, node_index, tod, day_type)
        return self.head(sequence.flatten(1))
