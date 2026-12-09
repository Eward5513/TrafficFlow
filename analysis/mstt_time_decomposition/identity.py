"""Fresh CPU initialisation hashes for Control and A–E.

The running A/B jobs already used the checked-in RNG order: placeholder TOD/DOW
draws happen before the NID ``trunc_normal_``. This script does not change that
order. It records which modules match Control and which do not.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from analysis.mstt_time_decomposition.common import mark_named, tensor_sha, write_json


LAYOUTS = {
    "Control": "tod_dow",
    "A": "tod_daytype",
    "B": "hour_daytype",
    "C": "joint_slot",
    "D": "joint_hour",
    "E": "tod_jointhour",
}


def _validate_identity(payload: dict) -> None:
    rows = payload.get("rows")
    if not isinstance(rows, dict) or "Control" not in rows:
        raise SystemExit("identity summary has no Control row")
    for group in ("A", "B", "C", "D", "E"):
        if group not in rows:
            raise SystemExit(f"identity summary is missing {group}")
    if not isinstance(payload.get("matches_control"), dict):
        raise SystemExit("identity summary has no matches_control")


def commit_identity(ops: Path, payload: dict) -> None:
    """Write the summary and the marker publish reads. An existing summary is rechecked, not skipped."""
    _validate_identity(payload)
    write_json(Path(ops) / "audit" / "init_identity.json", payload)
    mark_named(ops, "identity", {
        "seed": payload.get("seed"),
        "groups": sorted(payload["rows"]),
        "artifact": "audit/init_identity.json",
    })


def identity_ready(ops: Path) -> bool:
    summary = Path(ops) / "audit" / "init_identity.json"
    marker = Path(ops) / "audit" / "markers" / "identity.json"
    if not summary.is_file() or not marker.is_file():
        return False
    try:
        payload = json.loads(summary.read_text(encoding="utf-8"))
        body = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not isinstance(body, dict) or body.get("status") != "completed":
        return False
    try:
        _validate_identity(payload)
    except SystemExit:
        return False
    return True


def write_fresh_identity(ops: Path, *, rebuild: bool = False) -> None:
    """Record a fresh CPU initialisation. An existing valid summary is rechecked, not rebuilt."""
    ops = Path(ops)
    target = ops / "audit" / "init_identity.json"
    if target.is_file() and not rebuild:
        commit_identity(ops, json.loads(target.read_text(encoding="utf-8")))
        return
    from MSTT.config import load_config, task_spec
    from MSTT.data.graph import load_r_graph
    from MSTT.model import MSTT
    from MSTT.trainer import model_config
    from reimplementation.common.utils.reproducibility import seed_everything

    base = load_config(Path("MSTT/configs/time_decomposition/tod_daytype.json"))
    graph, _info = load_r_graph(
        Path(base["graph_path"]), r_nodes_path=Path(base["r_nodes"]),
        window_node_mapping=Path(base["data_root"]) / "node_mapping.csv",
        expected_nodes=int(base["num_nodes"]), direction=str(base["spatial_direction"]),
    )
    rows = {}
    for group, layout in LAYOUTS.items():
        config = copy.deepcopy(base)
        config["time_layout"] = layout
        if layout == "tod_dow":
            config["use_tod"] = True
            config["use_dow"] = True
            config["tod_embedding_dim"] = 8
            config["dow_embedding_dim"] = 8
        seed_everything(42)
        model = MSTT(
            model_config(config, task_spec("AllSpC2All")), graph,
            target_mean=[0.0, 0.0, 0.0, 0.0], target_std=[1.0, 1.0, 1.0, 1.0],
        )
        rows[group] = {
            "layout": layout,
            "node": _maybe(model, "embedding.node_embedding.weight"),
            "ffn": _maybe(model, "blocks.0.ffn.w_gate.weight"),
            "adaptive": _maybe(model, "adaptive.adaptive_embedding"),
            "head": _maybe(model, "head.proj.weight"),
            "time": _time_hash(model),
        }
        del model
    control = rows["Control"]
    agreement = {
        group: {name: rows[group][name] == control[name] for name in ("node", "ffn", "adaptive", "head")}
        for group in rows if group != "Control"
    }
    commit_identity(ops, {
        "seed": 42,
        "note": "NID is initialised after the placeholder TOD/DOW burn, so it is not claimed to match Control. Modules created after that burn are compared by hash.",
        "rows": rows,
        "matches_control": agreement,
        "evidence": "fresh_cpu_init",
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    write_fresh_identity(Path(args.ops))
    return 0


def _maybe(model, name: str) -> str:
    module = model
    for part in name.split("."):
        module = getattr(module, part)
    return tensor_sha(module)


def _time_hash(model) -> str:
    tables = getattr(model.embedding, "time_tables", None)
    if tables is None:
        pieces = []
        for name in ("tod_embedding", "dow_embedding"):
            table = getattr(model.embedding, name)
            if table is not None:
                pieces.append(table.weight.detach().float().cpu().numpy().tobytes())
        return hashlib.sha256(b"".join(pieces)).hexdigest()
    blob = b"".join(parameter.detach().float().cpu().numpy().tobytes() for _name, parameter in tables.named_parameters())
    return hashlib.sha256(blob).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
