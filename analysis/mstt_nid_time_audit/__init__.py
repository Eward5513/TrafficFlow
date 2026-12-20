"""Offline diagnostics of the four road-only NID16 checkpoints."""

from pathlib import Path

from analysis.mstt_temporal_mix_e_stage2_audit.common import SEEDS, read

HERE = Path(__file__).resolve().parent
SPEC = read(HERE / "protocol.json")
BATCH = SPEC["batch"]
FREQUENCIES = tuple(SPEC["sources"])
REPORT = HERE / "report" / BATCH
D, T, N, H = 20, 277, 1406, 16
EPS = SPEC["epsilon"]
SIGNALS = ("delta", "I_unit", "I_self", "I_net", "I_cross", "J_self", "J_net", "J_cross", "j", "residual")
STAGES = ("bind", "extract", "describe", "classify", "panel", "validation",
          "freeze", "test_inputs", "test", "finish")
GPU_STAGES = {"extract", "panel", "validation", "test"}
