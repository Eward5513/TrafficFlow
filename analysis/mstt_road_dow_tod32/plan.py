"""Audit work items for one finished RoadDowTod32 run (read by ``MSTT/run_road_dow_tod32.py``).

Key = frequency | checkpoint sha256 prefix | stage | intervention | split. ``static`` and ``semantic`` run on the CPU and are
independent; ``replay`` items need a GPU. The original-table replay on validation reconciles with the saved metrics first;
every other validation item waits for it, and variants built from the ANOVA components also wait for ``static``. A test item
waits for the validation item of the same variant; only the three variants fixed in advance are replayed on test.
"""

from __future__ import annotations

from analysis.mstt_road_dow_tod32 import common as C
from analysis.mstt_road_dow_tod32.replay import NEEDS_STATIC, TEST_VARIANTS, VARIANTS

MODULE = "analysis.mstt_road_dow_tod32"


def _item(prefix, stage, name, split, kind, needs, out_root, python, extra):
    key = f"{prefix}|{stage}|{name}|{split}"
    argv = [python, "-m", f"{MODULE}.{extra['module']}", "--frequency", extra["freq"], "--out-root", out_root, "--key", key]
    argv += extra.get("args", [])
    return {"key": key, "stage": stage, "kind": kind, "needs_tasks": needs, "argv": argv,
            "marker": C.marker_path(out_root, key).as_posix(), "intervention": name, "split": split}


def plan(freq: str, run_dir: str, ckpt_sha: str, out_root: str, python: str) -> list[dict]:
    prefix = f"{freq}|{ckpt_sha[:12]}"
    items = []
    static = _item(prefix, "static", "anova", "-", "cpu", [], out_root, python, {"module": "static", "freq": freq})
    semantic = _item(prefix, "semantic", "probes", "-", "cpu", [], out_root, python, {"module": "semantic", "freq": freq})
    items += [static, semantic]
    anchor_key = None
    for variant in VARIANTS:
        needs = [] if variant == "original" else [f"{prefix}|replay|original|validation"]
        if variant in NEEDS_STATIC:
            needs.append(static["key"])
        item = _item(prefix, "replay", variant, "validation", "gpu", needs, out_root, python,
                     {"module": "replay", "freq": freq,
                      "args": ["--variant", variant, "--split", "validation", "--device", "cuda:0"]})
        items.append(item)
    for variant in TEST_VARIANTS:
        needs = [f"{prefix}|replay|{variant}|validation"]
        items.append(_item(prefix, "replay", variant, "test", "gpu", needs, out_root, python,
                           {"module": "replay", "freq": freq,
                            "args": ["--variant", variant, "--split", "test", "--device", "cuda:0"]}))
    return items


def report_command(out_root: str, python: str) -> list[str]:
    return [python, "-m", f"{MODULE}.report", "--out-root", out_root]
