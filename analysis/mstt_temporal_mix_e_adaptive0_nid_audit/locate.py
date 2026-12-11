"""Find finished runs from scheduler records, with a unique-closed-run fallback.

A directory is accepted only when ``MSTT.run_contract.assess_run`` reports
``complete``. Several complete directories and no scheduler record stay
unresolved. Nothing is chosen by modification time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    DATASETS,
    E_EXPERIMENT,
    E_QUEUE,
    NID_FFN64_EXPERIMENT,
    NID_FFN64_QUEUE,
    NID_FFN96_EXPERIMENT,
    NID_FFN96_QUEUE,
    PRIMARY_EXPERIMENT,
    PRIMARY_QUEUE,
    read_json,
)
from MSTT.run_contract import assess_run


def locate_sources(
    frequencies: Iterable[str],
    *,
    primary_overrides: dict[str, Path] | None = None,
    reference_overrides: dict[tuple[str, str], Path] | None = None,
) -> dict[str, Any]:
    primary_overrides = primary_overrides or {}
    reference_overrides = reference_overrides or {}
    sources: dict[str, Any] = {}
    blockers = []
    notes = []
    for frequency in frequencies:
        primary = _primary(frequency, primary_overrides.get(frequency))
        sources[f"adaptive0:{frequency}"] = primary
        if primary["status"] != "ready":
            blockers.append(f"adaptive0 {frequency}: {primary['reason']}")
        for name, experiment, queue, axis in (
            ("e", E_EXPERIMENT, E_QUEUE, None),
            ("nid_ffn96", NID_FFN96_EXPERIMENT, NID_FFN96_QUEUE, "road"),
            ("nid_ffn64", NID_FFN64_EXPERIMENT, NID_FFN64_QUEUE, "road"),
        ):
            override = reference_overrides.get((name, frequency))
            found = _reference(frequency, name, experiment, queue, axis, override)
            sources[f"{name}:{frequency}"] = found
            if found["status"] != "ready":
                notes.append(f"{name} {frequency}: {found['reason']}")
    return {"sources": sources, "blockers": blockers, "notes": notes}


def _primary(frequency: str, override: Path | None) -> dict[str, Any]:
    if override is not None:
        return _accept(override, frequency, PRIMARY_EXPERIMENT, discovery="cli")
    recorded = _scheduler_primary(frequency)
    if recorded.get("conflict"):
        return _missing(frequency, PRIMARY_EXPERIMENT, recorded["reason"], discovery="scheduler_conflict")
    if recorded.get("run_dir"):
        accepted = _accept(Path(recorded["run_dir"]), frequency, PRIMARY_EXPERIMENT, discovery="scheduler")
        if accepted["status"] != "ready":
            return accepted
        if recorded.get("run_id") and accepted.get("run_id") and recorded["run_id"] != accepted["run_id"]:
            return _missing(
                frequency, PRIMARY_EXPERIMENT,
                f"scheduler run id {recorded['run_id']} != directory run id {accepted['run_id']}",
                discovery="scheduler_conflict",
            )
        return accepted
    unique = _unique_complete(frequency, PRIMARY_EXPERIMENT)
    if unique["status"] == "ready":
        unique["discovery"] = "unique_closed_run"
    return unique


def _reference(
    frequency: str,
    name: str,
    experiment: str,
    queue: str,
    axis: str | None,
    override: Path | None,
) -> dict[str, Any]:
    if override is not None:
        accepted = _accept(override, frequency, experiment, discovery="cli")
        accepted["source"] = name
        return accepted
    recorded = _scheduler_reference(queue, frequency, experiment, axis)
    if recorded.get("conflict"):
        missing = _missing(frequency, experiment, recorded["reason"], discovery="scheduler_conflict")
        missing["source"] = name
        return missing
    if recorded.get("run_dir"):
        accepted = _accept(Path(recorded["run_dir"]), frequency, experiment, discovery="scheduler")
        accepted["source"] = name
        return accepted
    if recorded.get("run_id"):
        matched = _run_id_match(frequency, experiment, str(recorded["run_id"]))
        matched["source"] = name
        matched["discovery"] = "scheduler_run_id"
        return matched
    unique = _unique_complete(frequency, experiment)
    unique["source"] = name
    if unique["status"] == "ready":
        unique["discovery"] = "unique_closed_run"
    return unique


def _accept(path: Path, frequency: str, experiment: str, *, discovery: str) -> dict[str, Any]:
    directory = Path(path)
    verdict = assess_run(directory)
    config = read_json(directory / "resolved_config.json", {})
    if verdict.get("phase") != "complete":
        return _missing(
            frequency, experiment,
            f"phase={verdict.get('phase')}: {verdict.get('reason')}",
            discovery=discovery, run_dir=directory,
        )
    if int(verdict.get("epochs") or 0) != 100:
        return _missing(frequency, experiment, f"epochs={verdict.get('epochs')}, expected 100", discovery=discovery, run_dir=directory)
    saved_experiment = str(config.get("experiment_id") or "")
    if saved_experiment != experiment:
        return _missing(
            frequency, experiment,
            f"experiment_id={saved_experiment}",
            discovery=discovery, run_dir=directory,
        )
    dataset = str(config.get("dataset_id") or "")
    if dataset and dataset != DATASETS[frequency]:
        return _missing(frequency, experiment, f"dataset_id={dataset}", discovery=discovery, run_dir=directory)
    if int(config.get("train_sampling_seed") or 0) != 42 or int(config.get("model_seed") or config.get("seed") or 0) != 42:
        return _missing(frequency, experiment, "train or model seed is not 42", discovery=discovery, run_dir=directory)
    return {
        "status": "ready",
        "reason": None,
        "frequency": frequency,
        "experiment_id": experiment,
        "dataset_id": DATASETS[frequency],
        "run_dir": directory.as_posix(),
        "run_id": str(verdict.get("run_id") or config.get("run_id") or directory.name),
        "discovery": discovery,
        "epochs": 100,
    }


def _missing(frequency: str, experiment: str, reason: str, *, discovery: str, run_dir: Path | None = None) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": reason,
        "frequency": frequency,
        "experiment_id": experiment,
        "dataset_id": DATASETS[frequency],
        "run_dir": None if run_dir is None else Path(run_dir).as_posix(),
        "run_id": None,
        "discovery": discovery,
        "epochs": None,
    }


def _scheduler_primary(frequency: str) -> dict[str, Any]:
    rows = []
    for path in _queue_files(PRIMARY_QUEUE, ("status.json", "state.json")):
        payload = read_json(path, {})
        for job in payload.get("jobs") or []:
            if not isinstance(job, dict):
                continue
            if str(job.get("frequency") or "") != frequency:
                continue
            if str(job.get("experiment_id") or PRIMARY_EXPERIMENT) != PRIMARY_EXPERIMENT:
                continue
            rows.append(job)
    return _agree(rows)


def _scheduler_reference(queue: str, frequency: str, experiment: str, axis: str | None) -> dict[str, Any]:
    rows = []
    for path in _queue_files(queue, ("state.json", "status.json")):
        payload = read_json(path, {})
        for job in payload.get("jobs") or []:
            if not isinstance(job, dict):
                continue
            if str(job.get("frequency") or "") != frequency:
                continue
            if str(job.get("experiment_id") or "") != experiment:
                continue
            if axis is not None and str(job.get("axis") or "road") != axis:
                continue
            status = str(job.get("train_status") or job.get("status") or "")
            if status not in {"completed", "complete"}:
                continue
            rows.append(job)
    return _agree(rows)


def _agree(rows: list[dict]) -> dict[str, Any]:
    if not rows:
        return {}
    run_dirs = {str(row.get("run_directory") or "") for row in rows if row.get("run_directory")}
    run_ids = {str(row.get("run_id") or "") for row in rows if row.get("run_id")}
    if len(run_dirs) > 1 or len(run_ids) > 1:
        return {"conflict": True, "reason": f"scheduler records disagree: dirs={sorted(run_dirs)} ids={sorted(run_ids)}"}
    return {
        "run_dir": next(iter(run_dirs), "") or None,
        "run_id": next(iter(run_ids), "") or None,
    }


def _queue_files(queue: str, names: tuple[str, ...]) -> list[Path]:
    from data_root import data_root, output_root
    from task_runtime import scheduler_dir

    found = []
    candidates = [scheduler_dir(queue)]
    for root in (output_root(), data_root()):
        candidates.append(root / "xuancheng26" / "training_results_3s" / "operations" / queue)
    seen = set()
    for directory in candidates:
        for name in names:
            path = Path(directory) / name
            key = path.as_posix()
            if key in seen or not path.is_file():
                continue
            seen.add(key)
            found.append(path)
    return found


def _search_roots(frequency: str, experiment: str) -> list[Path]:
    from data_root import data_root, output_root

    found = []
    seen = set()
    dataset = DATASETS[frequency]
    for root in (output_root(), data_root()):
        base = root / "xuancheng26" / "training_results_3s" / "datasets" / dataset
        if not base.is_dir():
            continue
        for path in base.glob(f"physical_*/MSTT/*/*/{experiment}/seed_42/*"):
            if not path.is_dir() or "_smoke" in path.parts:
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            found.append(resolved)
    return found


def _unique_complete(frequency: str, experiment: str) -> dict[str, Any]:
    complete = []
    for path in _search_roots(frequency, experiment):
        verdict = assess_run(path)
        if verdict.get("phase") == "complete" and int(verdict.get("epochs") or 0) == 100:
            complete.append(path)
    if len(complete) == 1:
        return _accept(complete[0], frequency, experiment, discovery="unique_closed_run")
    if not complete:
        return _missing(frequency, experiment, "no complete 100-epoch run in the scheduler record or on the result roots", discovery="absent")
    listed = ", ".join(path.name for path in complete)
    return _missing(frequency, experiment, f"multiple complete runs and no scheduler record: {listed}", discovery="ambiguous")


def _run_id_match(frequency: str, experiment: str, run_id: str) -> dict[str, Any]:
    matched = [path for path in _search_roots(frequency, experiment) if path.name == run_id]
    if len(matched) == 1:
        return _accept(matched[0], frequency, experiment, discovery="scheduler_run_id")
    if not matched:
        return _missing(frequency, experiment, f"scheduler run id {run_id} is not on the result roots", discovery="scheduler_run_id")
    return _missing(frequency, experiment, f"run id {run_id} matches more than one directory", discovery="ambiguous")
