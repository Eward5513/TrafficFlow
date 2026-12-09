"""Pick two layouts by the unrounded four-frequency validation inflow MAE.

Test metrics are not read. Ties break in group order A to E.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.mstt_time_decomposition.common import FREQS, GROUPS, write_json


def choose(ops: Path) -> dict:
    """Rank A–E by the unrounded four-frequency validation inflow MAE. Test is not read."""
    ops = Path(ops)
    scores = []
    for index, group in enumerate(GROUPS):
        values = []
        sources = []
        for frequency in FREQS:
            path = ops / "audit" / "light" / f"{group}_{frequency}.json"
            body = json.loads(path.read_text(encoding="utf-8"))
            value = float(body["metrics"]["validation"]["inflow_mae"])
            values.append(value)
            sources.append({"frequency": frequency, "inflow_mae": value, "checkpoint_sha256": body["checkpoint_sha256"]})
        scores.append({"group": group, "mean": sum(values) / len(values), "order": index, "frequencies": sources})
    scores.sort(key=lambda row: (row["mean"], row["order"]))
    return {
        "rule": "mean of four frequencies of the five-seed mean validation projected inflow MAE; ties A to E",
        "ranking": scores,
        "groups": [scores[0]["group"], scores[1]["group"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", required=True)
    args = parser.parse_args()
    ops = Path(args.ops)
    target = ops / "audit" / "selection.json"
    if target.is_file():
        return 0
    write_json(target, choose(ops))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
