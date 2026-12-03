"""CPU checks for attention reconstruction and the output-variance identity."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from MSTT.model.attention import TemporalSelfAttention
from temporal_math import manual_temporal, variance_identity


class TemporalMathTest(unittest.TestCase):
    def test_rebuilt_attention_matches_sdpa(self) -> None:
        torch.manual_seed(0)
        module = TemporalSelfAttention(16, 4, attention_dropout=0.0, head_dim=4).eval()
        hidden = torch.randn(2, 12, 5, 16)
        with torch.inference_mode():
            parts = manual_temporal(module, hidden)
            official = module(hidden)
        self.assertLess(float(parts["sdpa_abs"]), 1e-5)
        self.assertLess(float((official - parts["out_proj"]).abs().max()), 1e-5)

    def test_output_variance_identity(self) -> None:
        torch.manual_seed(1)
        tokens = torch.randn(400, 8)
        centered = tokens - tokens.mean(dim=0)
        weight = torch.randn(8)
        theory, parts = variance_identity(weight, centered)
        measured = torch.var(tokens @ weight, unbiased=False)
        self.assertLess(float((theory - measured).abs()), 1e-5)
        self.assertLess(float((parts - measured).abs()), 1e-5)


if __name__ == "__main__":
    unittest.main()
