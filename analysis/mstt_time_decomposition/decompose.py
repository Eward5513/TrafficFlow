"""CPU decomposition of the learned time table. No gradient and no data loader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.mstt_time_decomposition.common import already, done, tensor_sha, write_json
from analysis.mstt_time_decomposition.components import (
    EXPECTED_TIME_PARAMETERS,
    grid_diagnostics,
    grid_from_state,
    time_parameter_count,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops, run_dir = Path(args.ops), Path(args.run_dir)
    if already(ops, "decompose", args.group, args.frequency):
        return 0
    import torch

    config = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    layout = str(config.get("time_layout") or "tod_dow")
    checkpoint = torch.load(run_dir / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    vector = grid_from_state(checkpoint["model_state_dict"], layout)
    payload = decompose_payload(args.group, args.frequency, layout, checkpoint["model_state_dict"], vector)
    commit_decompose(ops, args.group, args.frequency, payload)
    return 0


def decompose_payload(group: str, frequency: str, layout: str, state: dict, vector: np.ndarray) -> dict:
    """One finished checkpoint's time-table decomposition. The caller loaded the weights."""
    from analysis.mstt_time_decomposition.components import decompose

    parts = decompose(vector)
    reported = grid_diagnostics(vector)
    counted = time_parameter_count(state, layout)
    return {
        "group": group, "frequency": frequency, "layout": layout,
        "formula_version": "time-decomp-v2",
        "shape": list(vector.shape),
        "energy": reported["energy"],
        "energy_sum": reported["energy_sum"],
        "zero_total_energy": reported["zero_total_energy"],
        "hour_reconstructs_slot_max_abs": reported["hour_reconstructs_slot_max_abs"],
        "interaction_max_abs": float(np.max(np.abs(parts["interaction"]))),
        "within_hour_max_abs": float(np.max(np.abs(parts["within"]))),
        "diagnostics": reported,
        "time_parameter_count": counted,
        "expected_time_parameter_count": EXPECTED_TIME_PARAMETERS[layout],
        "node_sha256": _one(state, "node_embedding.weight"),
        "ffn_sha256": _one(state, "ffn.w_gate.weight"),
        "adaptive_sha256": _one(state, "adaptive_embedding"),
        "head_sha256": _one(state, "head.proj.weight"),
    }


def commit_decompose(ops: Path, group: str, frequency: str, payload: dict) -> None:
    if payload.get("formula_version") != "time-decomp-v2":
        raise SystemExit(f"decompose {group} {frequency} formula is not time-decomp-v2")
    for key in ("energy", "interaction_max_abs", "within_hour_max_abs"):
        if key not in payload:
            raise SystemExit(f"decompose {group} {frequency} is missing {key}")
    write_json(Path(ops) / "audit" / "decompose" / f"{group}_{frequency}.json", payload)
    done(ops, "decompose", group, frequency, {"interaction_max_abs": payload["interaction_max_abs"]})


def _one(state, suffix: str) -> str:
    matches = [(key, value) for key, value in state.items() if key.endswith(suffix) or suffix in key]
    if not matches:
        return ""
    return tensor_sha(matches[0][1])


if __name__ == "__main__":
    raise SystemExit(main())
