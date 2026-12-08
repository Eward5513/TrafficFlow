"""Fresh CPU initialisation hashes for Control and A–E.

The running A/B jobs already used the checked-in RNG order: placeholder TOD/DOW
draws happen before the NID ``trunc_normal_``. This script does not change that
order. It records which modules match Control and which do not.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path

from analysis.mstt_time_decomposition.common import tensor_sha, write_json


LAYOUTS = {
    "Control": "tod_dow",
    "A": "tod_daytype",
    "B": "hour_daytype",
    "C": "joint_slot",
    "D": "joint_hour",
    "E": "tod_jointhour",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    target = ops / "audit" / "init_identity.json"
    if target.is_file():
        return 0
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
    write_json(target, {
        "seed": 42,
        "note": "NID is initialised after the placeholder TOD/DOW burn, so it is not claimed to match Control. Modules created after that burn are compared by hash.",
        "rows": rows,
        "matches_control": agreement,
    })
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
