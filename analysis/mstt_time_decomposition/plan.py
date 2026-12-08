"""Recoverable audit DAG for the time-decomposition queue.

Training stays ahead of audits. A task is complete only when its output file
exists and records the expected denominator. ``finished`` is true only after
publish or a permanent block.
"""

from __future__ import annotations

import json
from pathlib import Path

GROUPS = ("A", "B", "C", "D", "E")
FREQS = ("30min", "1h", "2h", "day")
CONTROLS = {
    "30min": "20261203T051221_6051f452",
    "1h": "20261203T051221_2afe5701",
    "2h": "20261203T051221_2e04b5d5",
    "day": "20261203T051221_8b7a9dc1",
}
CONTROL_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"


def _task(key, kind, command, depends, *, gpu=False, reserve=2 * 1024 ** 3):
    return {
        "key": key, "kind": kind, "command": command, "depends": depends, "needs_gpu": gpu,
        "reserve_bytes": reserve, "status": "queued", "pid": None, "attempts": 0,
    }


def _control_dir(frequency: str) -> str:
    dataset = f"variable_{frequency}_p5_p15"
    return (
        "/data5/tzhang174/TrafficFlow/xuancheng26/training_results_3s/datasets/"
        f"{dataset}/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/"
        f"{CONTROL_EXPERIMENT}/seed_42/{CONTROLS[frequency]}"
    )


def schedule(state, ops, python, gate) -> None:
    ops = Path(ops)
    audit = ops / "audit"
    existing = {task["key"]: task for task in state.setdefault("tasks", [])}
    wanted = []
    wanted.append(_task(
        "identity", "identity",
        [python, "-m", "analysis.mstt_time_decomposition.identity", "--ops", str(ops)],
        [], gpu=False, reserve=2 * 1024 ** 3,
    ))
    for frequency in FREQS:
        wanted.append(_task(
            f"light|Control|{frequency}", "light",
            [python, "-m", "analysis.mstt_time_decomposition.light", "--group", "Control",
             "--frequency", frequency, "--run-dir", _control_dir(frequency), "--ops", str(ops)],
            [], gpu=True,
        ))
    for job in state.get("jobs", []):
        if job["status"] != "completed" or not job.get("run_dir"):
            continue
        wanted.append(_task(
            f"light|{job['group']}|{job['frequency']}", "light",
            [python, "-m", "analysis.mstt_time_decomposition.light", "--group", job["group"],
             "--frequency", job["frequency"], "--run-dir", job["run_dir"], "--ops", str(ops)],
            [], gpu=True,
        ))
        wanted.append(_task(
            f"decompose|{job['group']}|{job['frequency']}", "decompose",
            [python, "-m", "analysis.mstt_time_decomposition.decompose", "--group", job["group"],
             "--frequency", job["frequency"], "--run-dir", job["run_dir"], "--ops", str(ops)],
            [], gpu=False, reserve=512 * 1024 ** 2,
        ))
    for frequency in FREQS:
        wanted.append(_task(
            f"decompose|Control|{frequency}", "decompose",
            [python, "-m", "analysis.mstt_time_decomposition.decompose", "--group", "Control",
             "--frequency", frequency, "--run-dir", _control_dir(frequency), "--ops", str(ops)],
            [], gpu=False, reserve=512 * 1024 ** 2,
        ))
    light_keys = [f"light|{group}|{frequency}" for group in ("Control", *GROUPS) for frequency in FREQS]
    wanted.append(_task(
        "select", "select",
        [python, "-m", "analysis.mstt_time_decomposition.select", "--ops", str(ops)],
        light_keys, gpu=False, reserve=256 * 1024 ** 2,
    ))
    selection = audit / "selection.json"
    chosen = []
    if selection.is_file():
        chosen = list(json.loads(selection.read_text(encoding="utf-8")).get("groups") or [])
    for group in chosen:
        for frequency in FREQS:
            wanted.append(_task(
                f"deep|{group}|{frequency}", "deep",
                [python, "-m", "analysis.mstt_time_decomposition.intervene", "--group", group,
                 "--frequency", frequency, "--ops", str(ops)],
                ["select", f"light|{group}|{frequency}"], gpu=True,
            ))
    deep_keys = [f"deep|{group}|{frequency}" for group in chosen for frequency in FREQS]
    report_depends = (
        ["identity"]
        + light_keys
        + [f"decompose|{group}|{frequency}" for group in ("Control", *GROUPS) for frequency in FREQS]
        + ["select"]
        + deep_keys
    )
    wanted.append(_task(
        "report", "report",
        [python, "-m", "analysis.mstt_time_decomposition.report", "--ops", str(ops)],
        report_depends, gpu=False, reserve=256 * 1024 ** 2,
    ))
    wanted.append(_task(
        "publish", "publish",
        [python, "-m", "analysis.mstt_time_decomposition.publish", "--ops", str(ops)],
        ["report"], gpu=False, reserve=256 * 1024 ** 2,
    ))
    merged = []
    for task in wanted:
        previous = existing.get(task["key"])
        if previous and previous.get("status") == "completed" and not _contract_holds(ops, previous):
            task["attempts"] = previous.get("attempts", 0)
            task["error"] = "completed record does not match the audit contract"
            merged.append(task)
        elif previous and previous.get("status") in {"completed", "running", "launching", "blocked"}:
            merged.append(previous)
        elif previous:
            task["attempts"] = previous.get("attempts", 0)
            task["error"] = previous.get("error")
            merged.append(task)
        else:
            merged.append(task)
    from MSTT.queue_logic import propagate_blocked

    state["tasks"] = propagate_blocked(merged, state.get("jobs", []))
    if gate.get("headroom", 0) < 0 or int(gate.get("cpu_room", 0)) < 2:
        return
    if any(job["status"] in {"queued", "launching"} for job in state.get("jobs", [])):
        for task in state["tasks"]:
            if task.get("needs_gpu") and task["status"] == "queued":
                task["wait_reason"] = "training_has_priority"


def _contract_holds(ops: Path, task: dict) -> bool:
    """A completed task stays completed only when the artifact publish will accept still exists."""
    kind = task.get("kind")
    if kind == "identity":
        from analysis.mstt_time_decomposition.identity import identity_ready

        return identity_ready(ops)
    if kind == "report":
        from analysis.mstt_time_decomposition.report import report_ready

        return report_ready(ops)
    if kind == "light":
        from analysis.mstt_time_decomposition.light import light_ready

        _kind, group, frequency = str(task["key"]).split("|", 2)
        return light_ready(ops, group, frequency)
    if kind == "deep":
        _kind, group, frequency = str(task["key"]).split("|", 2)
        path = Path(ops) / "audit" / "markers" / f"deep_{group}_{frequency}.json"
        if not path.is_file():
            return False
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        return body.get("status") == "completed" and body.get("formula_version") == "time-decomp-v2"
    return True


def finished(state) -> bool:
    return bool(state.get("published")) or state.get("terminal") in {"published", "blocked"}
