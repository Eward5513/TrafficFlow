"""Pure decisions for the time-decomposition queue. Nothing here starts a process."""

from __future__ import annotations

MAX_ATTEMPTS = 3
# Live time-decomposition trainings reserve about 6830 MB and show about 7332 MiB in nvidia-smi.
GPU_TRAIN_MIB = 7500
GPU_FREE_MARGIN_MIB = 2048


def gpu_has_room(memory_free_mib: float, job_mib: float = GPU_TRAIN_MIB, margin_mib: float = GPU_FREE_MARGIN_MIB) -> bool:
    """Free memory must cover one of our jobs and still leave a margin.

    Another user's process on the card does not reject it. The caller places at most
    one of this queue's jobs on each card.
    """
    return float(memory_free_mib) >= float(job_mib) + float(margin_mib)


def tightest_remaining(host_available: int, ancestors: list[tuple[str, int | None]]) -> tuple[int, str]:
    """Smallest of host MemAvailable and every finite ancestor remainder."""
    available = int(host_available)
    source = "MemAvailable"
    for name, remaining in ancestors:
        if remaining is None:
            continue
        if int(remaining) < available:
            available = int(remaining)
            source = name
    return available, source


def unrealized_reserve(status: str, reserve: int, rss: int = 0) -> int:
    """Hold the peak that is not already visible in MemAvailable.

    A running worker's RSS is already absent from MemAvailable, so only the
    unused part of its reserve stays deducted. Launching workers have no RSS yet.
    """
    if status == "launching":
        return int(reserve)
    if status == "running":
        return max(0, int(reserve) - max(0, int(rss)))
    return 0


def admit(headroom: int, reserve: int) -> bool:
    return int(headroom) >= int(reserve)


def open_attempt(job: dict) -> int:
    """Number the next real start. Missing and zero both mean nothing has started."""
    job["attempt"] = int(job.get("attempt") or 0) + 1
    job["status"] = "launching"
    return int(job["attempt"])


def record_failure(job: dict, signature: str, checkpoint_id: str) -> str:
    """Same checkpoint and same error consume the attempt budget. Resource waits do not."""
    if str(job.get("wait_reason") or "").startswith("waiting"):
        return str(job.get("status") or "queued")
    job["failure_count"] = int(job.get("failure_count") or 0) + 1
    job["last_error"] = signature
    job["last_checkpoint"] = checkpoint_id
    if job["failure_count"] >= MAX_ATTEMPTS and job.get("last_error") == signature and job.get("last_checkpoint") == checkpoint_id:
        job["status"] = "blocked"
        job["error"] = signature
        return "blocked"
    job["status"] = "queued"
    job["error"] = signature
    return "queued"


def _same_worker(record: dict, live: dict | None) -> bool:
    if not live:
        return False
    if record.get("start_ticks") is not None and int(live.get("start_ticks", -1)) != int(record["start_ticks"]):
        return False
    text = str(live.get("cmdline") or "")
    key = str(record.get("key") or "")
    run_id = str(record.get("run_id") or "")
    return bool(key and key in text) or bool(run_id and run_id in text)


def reconcile_worker(record: dict, *, live: dict | None, receipt: dict | None, artifacts_ok: bool) -> dict:
    """Idempotent view of one worker after the in-memory process handles were lost."""
    updated = dict(record)
    updated["dispatch"] = False
    if artifacts_ok:
        updated["status"] = "completed"
        updated["wait_reason"] = None
        return updated
    if _same_worker(record, live):
        updated["status"] = "running"
        updated["pid"] = int(live["pid"])
        updated["start_ticks"] = int(live["start_ticks"])
        updated["wait_reason"] = None
        return updated
    if record.get("status") == "launching" and not record.get("pid") and not live:
        updated["status"] = "queued"
        updated["wait_reason"] = "launch_interrupted"
        return updated
    if receipt and receipt.get("state") == "exited":
        if receipt.get("exit_code") is None:
            updated["status"] = "queued"
            updated["wait_reason"] = "exit_unobserved"
            return updated
        updated["exit_code"] = receipt.get("exit_code")
        updated["status"] = "exited"
        updated["wait_reason"] = None
        return updated
    if record.get("status") in {"running", "launching"} and not live:
        updated["status"] = "queued"
        updated["wait_reason"] = "exit_unobserved"
        return updated
    return updated


def propagate_blocked(tasks: list[dict], jobs: list[dict]) -> list[dict]:
    """A blocked training key blocks the audits that can never be produced."""
    reasons = {job["key"]: job.get("error") or "training blocked" for job in jobs if job.get("status") == "blocked"}
    by_key = {task["key"]: dict(task) for task in tasks}
    for job in jobs:
        if job.get("status") != "blocked":
            continue
        for kind in ("light", "decompose"):
            key = f"{kind}|{job['group']}|{job['frequency']}"
            current = by_key.get(key, {"key": key, "kind": kind, "depends": [], "status": "queued"})
            if current.get("status") != "completed":
                current["status"] = "blocked"
                current["blocked_by"] = job["key"]
                current["error"] = reasons[job["key"]]
                by_key[key] = current
    changed = True
    while changed:
        changed = False
        for task in by_key.values():
            if task.get("status") in {"completed", "blocked"}:
                continue
            for dep in task.get("depends") or []:
                upstream = by_key.get(dep)
                if upstream and upstream.get("status") == "blocked":
                    task["status"] = "blocked"
                    task["blocked_by"] = dep
                    task["error"] = upstream.get("error") or "upstream blocked"
                    changed = True
    return list(by_key.values())


def publish_resume(pending: dict | None, commit_ok: bool, commit_message: str) -> str:
    """After a commit exists, a retry pushes that SHA instead of committing again."""
    if pending and pending.get("sha"):
        return "reuse"
    if not commit_ok and (
        "nothing to commit" in commit_message or "no changes added to commit" in commit_message
    ):
        return "reuse"
    if not commit_ok:
        return "error"
    return "new"


def publish_evidence_ok(markers: dict[str, dict], selection: dict | None) -> tuple[bool, str]:
    """Required evidence for publication. Empty files and old markers do not count."""
    if not selection or len(selection.get("groups") or []) != 2:
        return False, "selection is missing or does not name two groups"
    required = ["identity"]
    for group in ("Control", "A", "B", "C", "D", "E"):
        for frequency in ("30min", "1h", "2h", "day"):
            required.append(f"light|{group}|{frequency}")
            required.append(f"decompose|{group}|{frequency}")
    for group in selection["groups"]:
        for frequency in ("30min", "1h", "2h", "day"):
            required.append(f"deep|{group}|{frequency}")
    required.append("report")
    for key in required:
        body = markers.get(key)
        if not isinstance(body, dict) or body.get("status") != "completed":
            return False, f"{key} is missing or not completed"
        if key.startswith("light|") and int(body.get("files") or 0) != 10:
            return False, f"{key} does not cover 10 captures"
        if key.startswith("deep|") and body.get("formula_version") != "time-decomp-v2":
            return False, f"{key} uses an old scoring formula"
        if key == "report" and int(body.get("deep") or 0) != 8:
            return False, "report was marked before the eight deep outputs"
    return True, "ok"


def apply_run_recovery(job: dict, evidence: dict) -> str:
    """Apply one stopped run's disk evidence to the queue job.

    A best checkpoint does not skip remaining epochs. Finish-only is queued
    only after the epoch record says training itself is done. ``count_failure``
    spends the existing attempt budget; reclassifying ``finish_planned`` does not.
    """
    action = str(evidence.get("action") or "blocked")
    # Structured stage record. ``accepted`` is true only when the whole contract passed, and the planner
    # reads it before any light or decompose task may consume this run.
    job["accepted"] = action == "accept"
    job["stages"] = dict(evidence.get("stages") or {})
    job["missing"] = dict(evidence.get("missing") or {})
    job["next_epoch"] = evidence.get("next_epoch")
    job["zero_extra_epochs"] = bool(evidence.get("zero_extra_epochs"))
    job["finish_steps"] = evidence.get("finish_steps")
    job["decision_reason"] = str(evidence.get("reason") or "")
    if action == "accept":
        job["status"] = "completed"
        job["wait_reason"] = None
        job["error"] = None
        job["mode"] = None
        job["resume"] = False
        job["finish_gpu"] = False
        return "completed"
    if action == "resume":
        if evidence.get("count_failure"):
            outcome = record_failure(
                job, str(evidence.get("signature") or "exit"), str(evidence.get("checkpoint_id") or job.get("run_id") or ""),
            )
            if outcome == "blocked":
                job["mode"] = None
                job["resume"] = False
                job["upstream"] = job.get("key")
                return "blocked"
        job["status"] = "queued"
        job["mode"] = "resume"
        job["resume"] = True
        job["finish_gpu"] = False
        job["wait_reason"] = "waiting_for_gpu"
        return "resume"
    if action == "finish":
        if evidence.get("count_failure") and evidence.get("exit_code") not in (0, None):
            outcome = record_failure(
                job, str(evidence.get("signature") or "exit"), str(evidence.get("checkpoint_id") or job.get("run_id") or ""),
            )
            if outcome == "blocked":
                job["mode"] = None
                job["resume"] = False
                job["upstream"] = job.get("key")
                return "blocked"
        job["status"] = "queued"
        job["mode"] = "finish"
        job["resume"] = False
        job["finish_gpu"] = bool(evidence.get("finish_gpu"))
        job["finish_plan"] = evidence.get("finish_plan")
        job["wait_reason"] = "waiting_for_gpu" if job["finish_gpu"] else "waiting_for_cpu"
        return "finish"
    if action == "wait":
        if job.get("status") not in {"queued", "launching"}:
            job["status"] = "queued"
        job["wait_reason"] = str(evidence.get("reason") or job.get("wait_reason") or "waiting_for_gpu")
        return "wait"
    job["status"] = "blocked"
    job["mode"] = None
    job["resume"] = False
    job["upstream"] = job.get("key")
    job["error"] = str(evidence.get("reason") or "cannot continue")
    job["wait_reason"] = None
    return "blocked"
