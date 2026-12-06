"""Audit work items for the RoadTOD32 / NID32 run (read by ``MSTT/run_road_tod32_nid32.py``, re-imported on change).

Called once per finished training job. Key = ``frequency|group|checkpoint sha prefix|stage|...``. The scheduler keeps the
item when the key is already known, so an item reached from several jobs is created once.

* static (CPU, one item per frequency): ``static_a`` for A, ``static_b`` spectra for B, ``static_b`` NID16 comparability for B.
* replay (GPU, one item per group x split x sampling seed 42..46): A and B variants of ``replay.py``. The validation shard
  of a seed reconciles its original replay with the saved metrics; the test shard of the same seed waits for it.
* reference replay: when the A (or B) job of a frequency finishes, ``original`` replays of the finished D (adaptive32
  monitor) and RoadDowTod32 runs are planned on both splits for the paired A tables and per-date comparisons. They need no
  training of this queue. A missing reference run is skipped; ``report.py`` states which one was missing.
Shards are disjoint by sampling seed and split; ``report.py`` checks coverage, denominators and unique keys before merging.
"""

from __future__ import annotations

import functools

from analysis.mstt_road_tod32_nid32 import common as C

MODULE = "analysis.mstt_road_tod32_nid32"
SPLITS = ("validation", "test")


def _item(key, stage, kind, module, needs, out_root, python, args, **extra):
    argv = [python, "-m", f"{MODULE}.{module}", "--out-root", out_root, "--key", key] + args
    return {"key": key, "stage": stage, "kind": kind, "needs_tasks": needs, "argv": argv,
            "marker": C.marker_path(out_root, key).as_posix(),
            "mem_gib": 24 if module in ("replay", "static_a") else 8, **extra}


def _replay_items(freq: str, group: str, sha12: str, out_root: str, python: str) -> list[dict]:
    items = []
    for seed in C.SEEDS:
        validation_key = f"{freq}|{group}|{sha12}|replay|validation|seed{seed}"
        for split in SPLITS:
            key = f"{freq}|{group}|{sha12}|replay|{split}|seed{seed}"
            needs = [] if split == "validation" else [validation_key]
            items.append(_item(key, "replay", "gpu", "replay", needs, out_root, python,
                               ["--frequency", freq, "--group", group, "--split", split, "--seed", str(seed),
                                "--device", "cuda:0"], split=split, seed=seed))
    return items


@functools.lru_cache(maxsize=None)
def _reference_sha(freq: str, group: str) -> str | None:
    run = C.maybe_run(freq, group)
    return None if run is None else C.sha256_file(C.checkpoint_path(run))[:12]


def plan(job: dict, out_root: str, python: str) -> list[dict]:
    freq, group = job["frequency"], job["group"]
    sha12 = str(job.get("selected_checkpoint_sha256") or "unknown")[:12]
    items: list[dict] = []
    if group == "A":
        key = f"{freq}|A|{sha12}|static|anova"
        items.append(_item(key, "static", "cpu", "static_a", [], out_root, python, ["--frequency", freq]))
    else:
        key = f"{freq}|B|{sha12}|static|spectra"
        items.append(_item(key, "static", "cpu", "static_b", [], out_root, python, ["--mode", "spectra", "--frequency", freq]))
        key = f"{freq}|B|{sha12}|static|nid16_comparability"
        items.append(_item(key, "static", "cpu", "static_b", [], out_root, python, ["--mode", "compare", "--frequency", freq]))
    items += _replay_items(freq, group, sha12, out_root, python)
    if group == "A":
        for reference in ("D", "RDT"):
            reference_sha = _reference_sha(freq, reference)
            if reference_sha is None:
                continue
            items += _replay_items(freq, reference, reference_sha, out_root, python)
    return items


def report_command(out_root: str, python: str) -> list[str]:
    return [python, "-m", f"{MODULE}.report", "--out-root", out_root]
