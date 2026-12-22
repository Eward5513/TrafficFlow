"""Unattended queue for the five time layouts.

One controller, one flock. It adopts live trainings. A valid last checkpoint from
an unfinished run resumes that same run id. A finished run missing the ten seed
archives is dispatched to ``MSTT.finish_run`` and is not trained again. CPU room is a core count from one
``/proc/stat`` window with this process tree removed. GPU leases stay held until the
worker appears on that UUID. Each card takes one job from this queue. A card that
already has another process is still eligible when free memory covers the 7500 MiB
training footprint and leaves 2048 MiB. The controller is started with ``--supervise`` outside
a user service so systemd-oomd's user-service kill policy is not the parent.

A host reboot does not restart this process. Logout does not kill it while
``KillUserProcesses`` stays at its default off. ``STOP`` pauses new launches only.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_root import new_run_id  # noqa: E402
from task_runtime import LazyPath, gpu_lock_dir, scheduler_dir  # noqa: E402

PYTHON = sys.executable
OPS = LazyPath(lambda: scheduler_dir("mstt_time_decomposition"))
LOCK_DIR = LazyPath(gpu_lock_dir)
AUDIT = PROJECT / "analysis/mstt_time_decomposition"
BUDGET = 100
TRAIN_CORES = 4
MARGIN_BYTES = 64 * (1024 ** 3)
MAPPED_RESERVE = 12 * (1024 ** 3)
MAX_ATTEMPTS = 3
# This run trains the 20 jobs only. Audit tasks stay in the state and are not dispatched.
RUN_AUDITS = False
MONITOR_SEEDS = [42, 43, 44, 45, 46]
FREQS = ("30min", "1h", "2h", "day")
GROUPS = (
    ("A", "tod_daytype", "state_aux_gate_tod8_daytype8_projected_all"),
    ("B", "hour_daytype", "state_aux_gate_hour8_daytype8_projected_all"),
    ("C", "joint_slot", "state_aux_gate_joint16_slot_projected_all"),
    ("D", "joint_hour", "state_aux_gate_joint16_hour_projected_all"),
    ("E", "tod_jointhour", "state_aux_gate_tod8_jointhour8_projected_all"),
)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(text: str) -> None:
    OPS.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {text}"
    print(line, flush=True)
    with (OPS / "scheduler.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def start_ticks(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        return int(text.rsplit(")", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def rss_bytes(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        return 0
    return 0


def proc_ticks(pid: int) -> int:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(fields[11]) + int(fields[12])
    except (OSError, IndexError, ValueError):
        return 0


def tree_pids(roots: list[int]) -> set[int]:
    pending = [int(pid) for pid in roots if pid]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            children = Path(f"/proc/{current}/task/{current}/children").read_text().split()
        except OSError:
            continue
        pending.extend(int(item) for item in children)
    return seen


def cpu_sample(roots: list[int], seconds: float = 1.0) -> dict:
    """Busy cores over one window. Aggregate ``/proc/stat`` is converted with the CPU count."""
    def host_pair():
        parts = [int(item) for item in Path("/proc/stat").read_text().split()[1:9]]
        return sum(parts), parts[3] + parts[4]

    members = tree_pids(roots)
    before_host = host_pair()
    before_own = sum(proc_ticks(pid) for pid in members)
    time.sleep(seconds)
    after_host = host_pair()
    after_members = tree_pids(roots)
    after_own = sum(proc_ticks(pid) for pid in after_members)
    elapsed = after_host[0] - before_host[0]
    idle = after_host[1] - before_host[1]
    ncpu = os.cpu_count() or 1
    fraction = 0.0 if elapsed <= 0 else max(0.0, elapsed - idle) / elapsed
    host = fraction * ncpu
    hz = os.sysconf("SC_CLK_TCK")
    own = max(0.0, (after_own - before_own) / hz / seconds)
    load1 = float(Path("/proc/loadavg").read_text().split()[0])
    return {"host_busy": host, "own_busy": own, "load1": load1, "ncpu": ncpu}


def mem_available() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def cgroup_ancestors() -> list[tuple[str, int | None]]:
    """Remainder under every ancestor. ``None`` means that level has no finite cap."""
    current = Path("/proc/self/cgroup").read_text().strip().split(":")[-1]
    node = Path("/sys/fs/cgroup") / current.lstrip("/")
    found = []
    while True:
        limit_path = node / "memory.max"
        if limit_path.is_file():
            text = limit_path.read_text().strip()
            if text == "max":
                found.append((str(node), None))
            else:
                used = int((node / "memory.current").read_text())
                found.append((str(node), max(0, int(text) - used)))
        if node == Path("/sys/fs/cgroup"):
            break
        node = node.parent
    return found


def pressure_full() -> float:
    for line in Path("/proc/pressure/memory").read_text().splitlines():
        if line.startswith("full"):
            for part in line.split():
                if part.startswith("avg10="):
                    return float(part.split("=", 1)[1])
    return 0.0


def query_gpus(*, check_compute_mode: bool = False) -> dict[int, dict]:
    def reading(raw):
        if not check_compute_mode:
            return float(raw)
        try:
            value = float(raw)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    fields = "index,uuid,memory.used,memory.free,utilization.gpu"
    if check_compute_mode:
        fields += ",compute_mode"
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    cards, by_uuid = {}, {}
    for line in listed.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if check_compute_mode:
            # A device without usable telemetry must not hide other healthy cards.
            if len(parts) != 6 or not parts[0].isdigit():
                continue
            mode = parts.pop()
        index, uuid, used, free, util = parts
        cards[int(index)] = {
            "uuid": uuid, "memory_used": reading(used), "memory_free": reading(free),
            "util": reading(util), "pids": set(),
        }
        by_uuid[uuid] = int(index)
        if check_compute_mode:
            cards[int(index)]["compute_mode"] = mode
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid = [part.strip() for part in line.split(",")]
        if uuid in by_uuid:
            cards[by_uuid[uuid]]["pids"].add(int(pid))
    return cards


def gpu_ready(card: dict) -> bool:
    from MSTT.queue_logic import gpu_has_room

    return gpu_has_room(card["memory_free"])


class GpuLease:
    def __init__(self, uuid: str) -> None:
        LOCK_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOCK_DIR / f"{uuid}.lock"
        self.handle = self.path.open("a+", encoding="utf-8")
        self.uuid = uuid

    def acquire(self, payload: dict) -> bool:
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            return False
        self.handle.seek(0)
        self.handle.truncate()
        self.handle.write(json.dumps(payload) + "\n")
        self.handle.flush()
        return True

    def release(self) -> None:
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()


def build_jobs() -> list[dict]:
    jobs = []
    for group, layout, experiment in GROUPS:
        for freq in FREQS:
            dataset = f"variable_{freq}_p5_p15"
            run_id = f"{new_run_id('MSTT', dataset + '|' + group)}_{group.lower()}"
            jobs.append(_blank(group, layout, experiment, freq, dataset, run_id))
    return jobs


def _blank(group, layout, experiment, freq, dataset, run_id, attempt=1) -> dict:
    return {
        "key": f"{group}|{freq}", "group": group, "layout": layout, "frequency": freq,
        "dataset_id": dataset, "experiment_id": experiment, "run_id": run_id,
        "status": "queued", "gpu": None, "gpu_uuid": None, "pid": None, "wrapper_pid": None,
        "start_ticks": None, "cpus": None, "wait_reason": "waiting_for_gpu", "attempt": attempt,
        "first_step": None, "log_offset": 0, "attempts": [], "error": None,
    }


def config_path(job: dict) -> Path:
    return PROJECT / "MSTT/configs/time_decomposition" / f"{job['layout']}.json"


def train_argv(job: dict) -> list[str]:
    """Command the controller's spawn path uses. Finish never points at a fresh 100-epoch train."""
    if job.get("mode") == "finish":
        return [PYTHON, "-m", "MSTT.finish_run", "--run-dir", str(job.get("run_dir") or "")]
    argv = [
        PYTHON, str(PROJECT / "MSTT/train.py"), "--config", str(config_path(job)), "--task", "AllSpC2All",
        "--penetration", "p5_p15", "--dataset-id", job["dataset_id"], "--train-sampling-seed", "42",
        "--experiment-id", job["experiment_id"], "--run-id", job["run_id"], "--monitor-enabled", "1",
        "--device", "cuda:0",
    ]
    if job.get("mode") == "resume" or job.get("resume"):
        directory = Path(job["run_dir"]) if job.get("run_dir") else job_dir(job)
        if directory is not None:
            argv.extend(["--resume", str(Path(directory) / "last_checkpoint.pt")])
    return argv


def job_dir(job: dict) -> Path | None:
    try:
        from MSTT.config import load_config
        from MSTT.train import mstt_locations, resolve_output_root

        config = load_config(config_path(job))
        config["run_id"] = job["run_id"]
        config["dataset_id"] = job["dataset_id"]
        config["experiment_id"] = job["experiment_id"]
        official = resolve_output_root(config, explicit_conservation=config.get("conservation_mode") not in (None, "none"))
        if job.get("result_rel"):
            config["result_rel"] = job["result_rel"]
        places = mstt_locations(config, "AllSpC2All", "p5_p15", official)
        job["result_rel"] = str(places["result_rel"])
        visible = places["visible"]
        return Path(visible)
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        log(f"run directory lookup failed {job['key']}: {exc}")
        return None


def complete_dir(path: Path | None) -> bool:
    if path is None:
        return False
    from MSTT.trainer import run_is_complete

    try:
        return bool(run_is_complete(path))
    except Exception:  # noqa: BLE001
        return False


def valid_last(path: Path | None) -> bool:
    if path is None or not (path / "last_checkpoint.pt").is_file():
        return False
    try:
        import torch

        payload = torch.load(path / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        log(f"last checkpoint unreadable {path}: {exc}")
        return False
    return isinstance(payload, dict) and "model_state_dict" in payload and "optimizer_state_dict" in payload and "epoch" in payload


def owns(job: dict) -> bool:
    pid = job.get("pid")
    if not alive(pid):
        return False
    if job.get("start_ticks") is not None and start_ticks(int(pid)) != int(job["start_ticks"]):
        return False
    text = cmdline(int(pid))
    if str(job["run_id"]) not in text or str(job["dataset_id"]) not in text:
        return False
    return "MSTT/train.py" in text or "MSTT.finish_run" in text


def owns_task(task: dict) -> bool:
    """A recorded audit task is still the live process the controller started."""
    pid = task.get("pid")
    if not alive(pid):
        return False
    if task.get("start_ticks") is None or start_ticks(int(pid)) != int(task["start_ticks"]):
        return False
    command = [str(item) for item in task.get("command") or []]
    text = cmdline(int(pid))
    return bool(command) and " ".join(command[1:]) in text


def fresh_attempt(job: dict, reason: str) -> None:
    previous = job["run_id"]
    job.setdefault("attempts", []).append({
        "run_id": previous, "status": job.get("status"), "reason": reason, "ended": now(),
    })
    dataset = job["dataset_id"]
    job["run_id"] = f"{new_run_id('MSTT', dataset + '|' + job['group'])}_{job['group'].lower()}"
    job["attempt"] = int(job.get("attempt") or 1) + 1
    job["status"] = "queued" if job["attempt"] <= MAX_ATTEMPTS else "blocked"
    job["wait_reason"] = None if job["status"] == "blocked" else "waiting_for_gpu"
    job["pid"] = job["wrapper_pid"] = job["gpu"] = job["gpu_uuid"] = job["start_ticks"] = None
    job["first_step"] = None
    job["log_offset"] = 0
    job["error"] = reason
    if job["status"] == "blocked":
        log(f"blocked {job['key']} after {job['attempt']} attempts: {reason}")
    else:
        log(f"requeue {job['key']} attempt={job['attempt']} previous={previous} because {reason}")


def reconcile(state: dict) -> None:
    snapshot = OPS / f"state.pre_recovery.{time.strftime('%Y%m%dT%H%M%S')}.json"
    if not state.get("reconciled"):
        write_json(snapshot, state)
        log(f"snapshotted previous state to {snapshot.name}")
    cards = {}
    try:
        cards = query_gpus()
    except (OSError, subprocess.CalledProcessError) as exc:
        log(f"gpu query during reconcile failed ({exc})")
    by_uuid = {card["uuid"]: card for card in cards.values()}
    for job in state["jobs"]:
        job.setdefault("attempts", [])
        job.setdefault("attempt", 1)
        directory = job_dir(job)
        job["run_dir"] = None if directory is None else directory.as_posix()
        if job["status"] == "running" and owns(job):
            ticks = start_ticks(int(job["pid"]))
            job["start_ticks"] = ticks
            card = by_uuid.get(job.get("gpu_uuid") or "")
            on_card = card is not None and int(job["pid"]) in card["pids"]
            job["status"] = "running"
            job["wait_reason"] = None
            log(f"adopt {job['key']} pid={job['pid']} ticks={ticks} gpu={job.get('gpu')} on_card={on_card} run_id={job['run_id']}")
            continue
        if job["status"] == "running":
            log(f"running mark is not a live owned process {job['key']} pid={job.get('pid')}")
            settle_job(job, count_failure=True, exit_code=None)
            continue
        if job["status"] == "finish_planned":
            settle_job(job, count_failure=False, exit_code=None)
            continue
        if job["status"] in {"queued", "failed", "launching"} and directory is not None and directory.exists():
            decision = classify_run(directory, run_id=str(job.get("run_id") or "") or None)
            if decision["action"] == "retry":
                fresh_attempt(job, str(decision.get("reason") or "no valid last checkpoint"))
            else:
                settle_job(job, count_failure=False, exit_code=None)
            continue
        if job["status"] == "failed":
            fresh_attempt(job, job.get("error") or "failed")
        elif job["status"] not in {"completed", "blocked"}:
            job["status"] = "queued"
            job["wait_reason"] = "waiting_for_gpu"
    state["reconciled"] = True
    state["version"] = 2


def pick_cpus(count: int, used: set[int]) -> list[int]:
    allowed = [cpu for cpu in sorted(os.sched_getaffinity(0)) if cpu not in used]
    if len(allowed) < count:
        return []
    return allowed[:count]


def spawn(job: dict, gpu: int | None, cpus: list[int]) -> subprocess.Popen:
    log_path = OPS / "logs" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.log"
    receipt = OPS / "receipts" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        PYTHON, str(Path(__file__).resolve()), "--receipt", str(receipt), "--log", str(log_path),
        "--", *train_argv(job),
    ]
    from data_root import code_root
    from task_runtime import runtime_env

    env = runtime_env()
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    threads = str(min(len(cpus), 4))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
        env[name] = threads
    wanted = set(cpus)

    def bind() -> None:
        os.sched_setaffinity(0, wanted)

    return subprocess.Popen(argv, cwd=str(code_root()), env=env, stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=bind)


def serve_receipt(receipt: str, log_path: str, argv: list[str]) -> int:
    path = Path(receipt)
    handle = Path(log_path).open("a", encoding="utf-8")
    from data_root import code_root

    proc = subprocess.Popen(argv, cwd=str(code_root()), stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    write_json(path, {"pid": proc.pid, "state": "running", "argv": argv})
    code = proc.wait()
    write_json(path, {"pid": proc.pid, "state": "exited", "exit_code": code, "argv": argv})
    return int(code)


def classify_run(directory: Path | None, *, run_id: str | None = None) -> dict:
    """Controller view of one run directory, taken from the shared file contract (MSTT/run_contract.py).

    Weights alone never mean the epochs are finished. A readable last checkpoint of this run always
    resumes it, including the zero-extra-epoch resume at the final epoch. Without one, the run needs
    a training-end record or a continuous history with both winners before only the final artifacts
    are filled in.
    """
    from MSTT.run_contract import assess_run

    verdict = assess_run(directory, run_id=run_id)
    phase = verdict["phase"]
    common = {
        "stages": verdict.get("stages") or {}, "missing": verdict.get("missing") or {},
        "reason": verdict.get("reason"),
    }
    if phase == "absent":
        return {"action": "wait", **common}
    if phase == "fresh":
        return {"action": "retry", **common}
    if phase == "complete":
        return {"action": "accept", **common, "checkpoint_sha": verdict.get("checkpoint_sha")}
    if phase == "resume":
        next_epoch = int(verdict["next_epoch"])
        return {
            "action": "resume", **common, "checkpoint_id": verdict.get("checkpoint_id"),
            "epoch": verdict.get("last_epoch"), "next_epoch": next_epoch,
            "zero_extra_epochs": next_epoch >= int(verdict.get("epochs") or 0),
        }
    if phase == "finish":
        return {
            "action": "finish", **common, "finish_gpu": bool(verdict.get("needs_model")),
            "finish_steps": verdict.get("steps"),
            "checkpoint_id": str(verdict.get("checkpoint_sha") or verdict.get("run_id") or ""),
        }
    return {"action": "blocked", **common}


def settle_job(job: dict, *, count_failure: bool, exit_code) -> str:
    """Controller decision for one job. Callers are note_exit, reconcile, adopt, and recover_stuck."""
    from MSTT.queue_logic import apply_run_recovery

    directory = job_dir(job)
    job["run_dir"] = None if directory is None or not Path(directory).exists() else str(directory)
    present = directory if directory is not None and Path(directory).exists() else None
    evidence = classify_run(present, run_id=str(job.get("run_id") or "") or None)
    if evidence["action"] == "wait" and count_failure:
        evidence = {"action": "retry", "reason": str(evidence.get("reason") or "run directory is absent")}
    evidence["count_failure"] = count_failure
    evidence["exit_code"] = exit_code
    evidence["signature"] = _log_signature(job) or (f"exit {exit_code}" if exit_code is not None else str(evidence.get("reason") or ""))
    evidence.setdefault("checkpoint_id", str(job.get("run_id") or ""))
    if evidence["action"] == "retry":
        if not count_failure:
            job["status"] = "queued"
            job["mode"] = None
            job["resume"] = False
            job["wait_reason"] = "waiting_for_gpu"
            return "wait"
        fresh_attempt(job, str(evidence.get("reason") or "no valid last checkpoint"))
        return str(job["status"])
    action = apply_run_recovery(job, evidence)
    log(f"settle {job['key']} -> {action} mode={job.get('mode')} run_id={job.get('run_id')} reason={evidence.get('reason')}")
    return action


def recover_stuck(state: dict) -> None:
    """Turn a leftover finish_planned job into a real resume, finish, accept, or block."""
    for job in state.get("jobs", []):
        if job.get("status") != "finish_planned":
            continue
        action = settle_job(job, count_failure=False, exit_code=None)
        log(f"recover {job['key']} -> {action} mode={job.get('mode')} run_id={job.get('run_id')}")


def note_exit(job: dict, code) -> None:
    """Controller exit path. Resume, finish-only, accept, or block from the run directory."""
    directory = job_dir(job)
    job["run_dir"] = None if directory is None or not Path(directory).exists() else str(directory)
    job["pid"] = job["wrapper_pid"] = job["gpu"] = job["gpu_uuid"] = job["cpus"] = None
    settle_job(job, count_failure=code is not None, exit_code=code)


def _log_signature(job: dict) -> str:
    path = OPS / "logs" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.log"
    if not path.is_file():
        path = OPS / "logs" / f"{job['key'].replace('|', '_')}.log"
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if line.startswith(("TypeError", "RuntimeError", "ValueError", "ReimplementationError", "torch.OutOfMemoryError")):
            return line[:400]
    return ""


def _receipt_for(job: dict) -> dict:
    return read_json(OPS / "receipts" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.json")


def adopt_live(state: dict) -> None:
    """Reattach after a controller restart without minting new run ids.

    A job whose wrapper handle is lost is matched by its recorded pid and start ticks, then by the
    receipt's train pid. A dead job is settled from the run directory, never re-dispatched blindly.
    """
    for job in state["jobs"]:
        if job["status"] not in {"running", "launching"}:
            continue
        if not owns(job):
            train_pid = _receipt_for(job).get("pid")
            if train_pid and alive(train_pid):
                candidate = dict(job, pid=int(train_pid), start_ticks=None)
                if owns(candidate):
                    job["pid"] = int(train_pid)
        if owns(job):
            job["status"] = "running"
            job["start_ticks"] = start_ticks(int(job["pid"]))
            job["wait_reason"] = None
            log(f"reattach {job['key']} pid={job['pid']} ticks={job['start_ticks']}")
            continue
        job["pid"] = None
        settle_job(job, count_failure=True, exit_code=None)
        log(f"reattach settled {job['key']} status={job['status']} mode={job.get('mode')}")


def revalidate_completed(state: dict) -> None:
    """Old ``completed`` records are re-read against the contract at startup.

    A job that still passes becomes ``accepted``. One that no longer passes goes back to
    resume, finish, or blocked from its own evidence, and its audit tasks are released again by the planner.
    """
    state["delivered_local"] = load_planner().task_artifact_ok(OPS, {"kind": "publish", "key": "publish"})
    for job in state["jobs"]:
        if job.get("status") != "completed":
            continue
        directory = Path(job["run_dir"]) if job.get("run_dir") else job_dir(job)
        job["run_dir"] = None if directory is None else str(directory)
        action = settle_job(job, count_failure=False, exit_code=None)
        log(f"revalidate {job['key']} -> {action} accepted={job.get('accepted')}")


def reap_orphan_tasks(state: dict, leases: dict, handles: dict) -> None:
    """Settle audit tasks marked running whose Popen handle is gone.

    The recorded pid and start ticks must still match the command to count as the same process.
    Otherwise the task artifact decides: present means completed, absent means one more attempt.
    """
    planner = load_planner()
    for task in state.get("tasks", []):
        if task.get("status") != "running" or ("task:" + task["key"]) in handles:
            continue
        if owns_task(task):
            continue
        lease = leases.pop(task.get("gpu_uuid") or "", None)
        if lease is not None:
            lease.release()
        if planner.task_artifact_ok(OPS, task):
            task["status"] = "completed"
            task["error"] = None
            if task.get("kind") == "publish":
                state["delivered_local"] = True
            log(f"task adopted from artifact {task['key']}")
        else:
            task["attempts"] = int(task.get("attempts") or 0) + 1
            if task["attempts"] >= MAX_ATTEMPTS:
                task["status"] = "blocked"
                task["error"] = "process ended without its artifact"
            else:
                task["status"] = "queued"
                task["wait_reason"] = "exit_unobserved"
            log(f"task requeued key={task['key']} status={task['status']} attempts={task['attempts']}")
        task["pid"] = task["gpu"] = task["gpu_uuid"] = task["cpus"] = task["start_ticks"] = None


def refresh_first_step(job: dict) -> None:
    path = OPS / "logs" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.log"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    offset = int(job.get("log_offset") or 0)
    if job.get("first_step") != "accepted" and "first_step loss=" in text[offset:]:
        job["first_step"] = "accepted"
        job["log_offset"] = len(text)
        log(f"first step accepted {job['key']} gpu={job['gpu']} uuid={job['gpu_uuid']} cpus={job['cpus']}")
    epoch_started = re.search(r"\bepoch=\d+", text) is not None
    quiet_phase = job.get("mode") == "finish" or bool(job.get("zero_extra_epochs"))
    waited = time.time() - float(job.get("launch_time") or time.time())
    if job.get("storage_calibrated") is False and (epoch_started or (quiet_phase and waited >= 120)):
        job["storage_calibrated"] = True
        job["rss_at_epoch0"] = rss_bytes(int(job["pid"])) if job.get("pid") else 0
        log(f"mapped rss sample {job['key']} rss={job['rss_at_epoch0']}")


def _needs_gpu(job: dict) -> bool:
    return not (job.get("mode") == "finish" and not job.get("finish_gpu"))


def _launch_cpu_finish(state, gate, handles) -> None:
    """Install-only finish does not take a GPU. Replay finish stays on the training launch path."""
    from MSTT.queue_logic import open_attempt

    if int(gate.get("cpu_room") or 0) < 2:
        return
    reserve = 2 * 1024 ** 3
    used = {cpu for job in state["jobs"] if job.get("cpus") for cpu in job["cpus"]}
    used.update(cpu for task in state.get("tasks", []) if task.get("cpus") for cpu in task["cpus"])
    for job in state["jobs"]:
        if job["status"] != "queued" or job.get("mode") != "finish" or job.get("finish_gpu"):
            continue
        if int(gate.get("headroom") or 0) < reserve:
            job["wait_reason"] = "waiting_for_ram"
            continue
        cpus = pick_cpus(2, used)
        if len(cpus) < 2:
            job["wait_reason"] = "waiting_for_cpu"
            return
        open_attempt(job)
        job.update({
            "gpu": None, "gpu_uuid": None, "cpus": cpus, "start": now(),
            "wait_reason": None, "storage_calibrated": True, "launch_time": time.time(),
        })
        write_json(OPS / "state.json", state)
        process = spawn(job, None, cpus)
        job["wrapper_pid"] = process.pid
        handles[job["key"]] = process
        used.update(cpus)
        gate["cpu_room"] -= len(cpus)
        gate["headroom"] -= reserve
        log(f"launching finish {job['key']} wrapper={process.pid} cpus={cpus} run_id={job['run_id']}")
        return


def _launch_tasks(state, gate, handles, leases) -> None:
    from MSTT.queue_logic import admit

    if gate["cpu_room"] < 2:
        return
    done = {task["key"] for task in state.get("tasks", []) if task.get("status") == "completed"}
    training_waiting = any(job["status"] in {"queued", "launching"} for job in state["jobs"])
    used = {cpu for job in state["jobs"] if job.get("cpus") for cpu in job["cpus"]}
    used.update(cpu for task in state.get("tasks", []) if task.get("cpus") for cpu in task["cpus"])
    for task in state.get("tasks", []):
        if task.get("status") != "queued":
            continue
        if any(item not in done for item in task.get("depends") or []):
            task["wait_reason"] = "waiting_for_dependency"
            continue
        if task.get("needs_gpu") and training_waiting:
            task["wait_reason"] = "training_has_priority"
            continue
        reserve = int(task.get("reserve_bytes") or 0)
        if not admit(int(gate["headroom"]), reserve):
            task["wait_reason"] = "waiting_for_ram"
            continue
        cpus = pick_cpus(2, used)
        if len(cpus) < 2:
            task["wait_reason"] = "waiting_for_cpu"
            return
        gpu = None
        card = None
        if task.get("needs_gpu"):
            try:
                cards = query_gpus()
            except (OSError, subprocess.CalledProcessError):
                return
            busy = {job.get("gpu_uuid") for job in state["jobs"] if job["status"] in {"running", "launching"}}
            busy.update(item.get("gpu_uuid") for item in state["tasks"] if item.get("status") == "running")
            for index, candidate in sorted(cards.items()):
                if candidate["uuid"] in busy or not gpu_ready(candidate):
                    continue
                gpu, card = index, candidate
                break
            if card is None:
                task["wait_reason"] = "waiting_for_gpu"
                return
            lease = GpuLease(card["uuid"])
            if not lease.acquire({"key": task["key"], "state": "audit", "holder": os.getpid()}):
                continue
            try:
                occupied = query_gpus()[gpu]
            except (OSError, subprocess.CalledProcessError, KeyError):
                lease.release()
                continue
            if not gpu_ready(occupied) or occupied["uuid"] != card["uuid"]:
                lease.release()
                continue
        else:
            lease = None
        log_path = OPS / "logs" / f"task_{task['key'].replace('|', '_')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("a", encoding="utf-8")
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        wanted = set(cpus)

        def bind(affinity=wanted) -> None:
            os.sched_setaffinity(0, affinity)

        process = subprocess.Popen(
            task["command"], cwd=str(PROJECT), env=env, stdout=handle, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=bind,
        )
        task.update({
            "status": "running", "pid": process.pid, "start_ticks": start_ticks(process.pid), "cpus": cpus, "gpu": gpu,
            "gpu_uuid": None if card is None else card["uuid"], "wait_reason": None, "start": now(),
        })
        handles["task:" + task["key"]] = process
        if lease is not None and card is not None:
            leases[card["uuid"]] = lease
        log(f"task start {task['key']} pid={process.pid} gpu={gpu}")
        return


def load_planner():
    path = AUDIT / "plan.py"
    import importlib
    name = "analysis.mstt_time_decomposition.plan"
    if name in sys.modules and sys.modules[name].__file__ and Path(sys.modules[name].__file__).stat().st_mtime < path.stat().st_mtime:
        return importlib.reload(sys.modules[name])
    return importlib.import_module(name)


def admission(state: dict, sample: dict) -> dict:
    from MSTT.queue_logic import tightest_remaining, unrealized_reserve

    ancestors = cgroup_ancestors()
    available, source = tightest_remaining(mem_available(), ancestors)
    reserved = 0
    for job in state["jobs"]:
        if job["status"] in {"launching", "running"}:
            reserved += unrealized_reserve(job["status"], MAPPED_RESERVE, rss_bytes(int(job["pid"])) if job.get("pid") else 0)
    for task in state.get("tasks", []):
        if task.get("status") in {"launching", "running"}:
            reserved += unrealized_reserve(
                task["status"], int(task.get("reserve_bytes") or 0), rss_bytes(int(task["pid"])) if task.get("pid") else 0,
            )
    headroom = available - MARGIN_BYTES - reserved
    committed = sum(len(job.get("cpus") or []) for job in state["jobs"] if job["status"] in {"running", "launching"})
    committed += sum(len(task.get("cpus") or []) for task in state.get("tasks", []) if task.get("status") == "running")
    external = max(0.0, sample["host_busy"] - sample["own_busy"])
    room = max(0, BUDGET - int(external + 0.999) - committed)
    if sample["load1"] > sample["ncpu"]:
        room = 0
    if pressure_full() > 20.0:
        headroom = min(headroom, 0)
    return {
        "mem_available": available, "memory_constraint": source, "margin": MARGIN_BYTES, "reserved": reserved, "headroom": headroom,
        "external_cores": round(external, 2), "committed_cores": committed, "cpu_room": room,
        "mapped_reserve": MAPPED_RESERVE, "pressure_full_avg10": pressure_full(),
        "host_busy": round(sample["host_busy"], 2), "own_busy": round(sample["own_busy"], 2),
        "load1": round(sample["load1"], 2),
    }


REQUIRED_JOB_FIELDS = ("key", "group", "frequency", "dataset_id", "experiment_id", "run_id", "status")


def load_or_initialize_state() -> tuple[dict | None, str | None]:
    """Return ``(state, None)`` or ``(None, reason)``.

    A missing ``state.json`` is the first start: the 20 jobs (groups A to E, four frequencies) are
    created and written atomically. An existing file is never replaced. One that is empty, unreadable,
    not an object, or whose jobs are absent or malformed stays byte-for-byte on disk and blocks the
    queue with a specific reason, so a parse failure cannot mint new run ids.
    """
    path = OPS / "state.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        jobs = build_jobs()
        keys = [job["key"] for job in jobs]
        if len(jobs) != len(GROUPS) * len(FREQS) or len(set(keys)) != len(keys):
            return None, f"initial job list has {len(jobs)} jobs and {len(set(keys))} unique keys"
        state = {"jobs": jobs, "tasks": [], "started": now(), "version": 2}
        write_json(path, state)
        log(f"initialized a new queue with {len(jobs)} jobs: {', '.join(keys)}")
        return state, None
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"state.json cannot be read: {exc!r}"
    if not raw.strip():
        return None, "state.json is empty"
    try:
        state = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"state.json is not valid JSON: {exc}"
    if not isinstance(state, dict):
        return None, "state.json is not a JSON object"
    jobs = state.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        return None, "state has no jobs"
    for index, job in enumerate(jobs):
        if not isinstance(job, dict):
            return None, f"state job {index} is not an object"
        absent = [name for name in REQUIRED_JOB_FIELDS if not job.get(name)]
        if absent:
            return None, f"state job {index} lacks {', '.join(absent)}"
    keys = [job["key"] for job in jobs]
    if len(set(keys)) != len(keys):
        return None, "state has duplicate job keys"
    if state.get("tasks") is not None and not isinstance(state["tasks"], list):
        return None, "state tasks is not a list"
    return state, None


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--supervise":
        delay = 5
        while True:
            code = subprocess.call([PYTHON, str(Path(__file__).resolve())], cwd=str(PROJECT))
            if code == 0:
                return 0
            log(f"controller exit={code}; restart in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, 300)
    if "--receipt" in sys.argv:
        receipt = sys.argv[sys.argv.index("--receipt") + 1]
        log_path = sys.argv[sys.argv.index("--log") + 1]
        argv = sys.argv[sys.argv.index("--") + 1:]
        return serve_receipt(receipt, log_path, argv)
    OPS.mkdir(parents=True, exist_ok=True)
    lock = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another time-decomposition scheduler holds the lock", file=sys.stderr)
        return 1
    state, problem = load_or_initialize_state()
    if state is None:
        log(f"refusing to continue: {problem}")
        write_json(OPS / "STATUS", {"status": "blocked", "reason": problem, "updated_at": now()})
        return 0
    if not state.get("reconciled"):
        reconcile(state)
        write_json(OPS / "state.json", state)
    adopt_live(state)
    revalidate_completed(state)
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    log(f"scheduler pid={os.getpid()} jobs={len(state['jobs'])} budget={BUDGET}")
    handles: dict[str, subprocess.Popen] = {}
    leases: dict[str, GpuLease] = {}
    for job in state["jobs"]:
        if job["status"] == "running" and job.get("gpu_uuid"):
            lease = GpuLease(job["gpu_uuid"])
            if lease.acquire({"key": job["key"], "pid": job.get("pid"), "state": "adopted", "holder": os.getpid()}):
                leases[job["gpu_uuid"]] = lease
            else:
                log(f"could not reacquire lease {job['gpu_uuid']} for {job['key']}")
    for task in state.get("tasks", []):
        if task.get("status") == "running" and task.get("gpu_uuid") and owns_task(task):
            lease = GpuLease(task["gpu_uuid"])
            if lease.acquire({"key": task["key"], "state": "audit", "pid": task.get("pid"), "holder": os.getpid()}):
                leases[task["gpu_uuid"]] = lease
            else:
                log(f"could not reacquire lease {task['gpu_uuid']} for task {task['key']}")
    reap_orphan_tasks(state, leases, handles)
    while True:
        stop = (OPS / "STOP").is_file()
        for job in state["jobs"]:
            if job["status"] not in {"running", "launching"}:
                continue
            wrapper = handles.get(job["key"])
            if wrapper is not None and wrapper.poll() is not None:
                handles.pop(job["key"], None)
                lease = leases.pop(job.get("gpu_uuid") or "", None)
                if lease is not None:
                    lease.release()
                note_exit(job, wrapper.returncode)
                continue
            if wrapper is None and job.get("pid") and not owns(job):
                receipt = read_json(OPS / "receipts" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.json")
                lease = leases.pop(job.get("gpu_uuid") or "", None)
                if lease is not None:
                    lease.release()
                note_exit(job, receipt.get("exit_code"))
                continue
            if job["status"] == "launching":
                receipt = read_json(OPS / "receipts" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.json")
                train_pid = receipt.get("pid")
                if train_pid and alive(train_pid):
                    job["pid"] = int(train_pid)
                    job["start_ticks"] = start_ticks(int(train_pid))
                    try:
                        cards = query_gpus() if job.get("gpu") is not None else {}
                    except (OSError, subprocess.CalledProcessError):
                        cards = {}
                    card = cards.get(job.get("gpu"))
                    cpu_only = job.get("gpu") is None
                    if cpu_only or (card and int(train_pid) in card["pids"] and card["uuid"] == job.get("gpu_uuid")):
                        job["status"] = "running"
                        job["wait_reason"] = None
                        log(f"handshake {job['key']} pid={train_pid} uuid={None if card is None else card['uuid']}")
            elif job["status"] == "running":
                refresh_first_step(job)
        for task in state.get("tasks", []):
            if task.get("status") != "running":
                continue
            process = handles.get("task:" + task["key"])
            if process is not None and process.poll() is not None:
                handles.pop("task:" + task["key"], None)
                if task.get("gpu_uuid"):
                    lease = leases.pop(task["gpu_uuid"], None)
                    if lease is not None:
                        lease.release()
                succeeded = process.returncode == 0 and load_planner().task_artifact_ok(
                    OPS, task,
                )
                task["status"] = "completed" if succeeded else "queued"
                task["attempts"] = int(task.get("attempts") or 0) + (0 if succeeded else 1)
                if not succeeded and task["attempts"] >= MAX_ATTEMPTS:
                    task["status"] = "blocked"
                    task["error"] = f"exit {process.returncode}" if process.returncode else "exit 0 without its artifact"
                if task["key"] == "publish" and succeeded:
                    state["delivered_local"] = True
                log(f"task {task['status']} {task['key']} exit={process.returncode}")
                task["pid"] = task["gpu"] = task["gpu_uuid"] = task["cpus"] = task["start_ticks"] = None
        reap_orphan_tasks(state, leases, handles)
        roots = [os.getpid()]
        roots.extend(int(job["pid"]) for job in state["jobs"] if job["status"] == "running" and job.get("pid"))
        try:
            sample = cpu_sample(roots)
        except OSError as exc:
            log(f"cpu sample failed ({exc})")
            time.sleep(20)
            continue
        gate = admission(state, sample)
        gate["updated_at"] = now()
        write_json(OPS / "resources.json", gate)
        recover_stuck(state)
        if not stop:
            _launch_cpu_finish(state, gate, handles)
            used = {cpu for job in state["jobs"] if job.get("cpus") for cpu in job["cpus"]}
            queued = [job for job in state["jobs"] if job["status"] == "queued" and _needs_gpu(job)]
            if queued and gate["cpu_room"] >= TRAIN_CORES and gate["headroom"] >= MAPPED_RESERVE:
                try:
                    cards = query_gpus()
                except (OSError, subprocess.CalledProcessError) as exc:
                    log(f"nvidia-smi failed ({exc})")
                    cards = {}
                busy_uuids = {job.get("gpu_uuid") for job in state["jobs"] if job["status"] in {"running", "launching"}}
                for gpu, card in sorted(cards.items()):
                    if not queued or gate["cpu_room"] < TRAIN_CORES or gate["headroom"] < MAPPED_RESERVE:
                        break
                    if card["uuid"] in busy_uuids or not gpu_ready(card):
                        continue
                    lease = GpuLease(card["uuid"])
                    holder = {"key": queued[0]["key"], "state": "launching", "holder": os.getpid(), "gpu": gpu}
                    if not lease.acquire(holder):
                        continue
                    try:
                        occupied = query_gpus()[gpu]
                    except (OSError, subprocess.CalledProcessError, KeyError):
                        lease.release()
                        continue
                    if not gpu_ready(occupied) or occupied["uuid"] != card["uuid"]:
                        lease.release()
                        continue
                    cpus = pick_cpus(min(TRAIN_CORES, gate["cpu_room"]), used)
                    if len(cpus) < 2:
                        lease.release()
                        continue
                    from MSTT.queue_logic import open_attempt

                    job = queued.pop(0)
                    open_attempt(job)
                    job.update({
                        "gpu": gpu, "gpu_uuid": card["uuid"], "cpus": cpus,
                        "start": now(), "wait_reason": None, "storage_calibrated": False,
                        "launch_time": time.time(),
                    })
                    write_json(OPS / "state.json", state)
                    process = spawn(job, gpu, cpus)
                    job["wrapper_pid"] = process.pid
                    handles[job["key"]] = process
                    leases[card["uuid"]] = lease
                    used.update(cpus)
                    busy_uuids.add(card["uuid"])
                    gate["cpu_room"] -= len(cpus)
                    gate["headroom"] -= MAPPED_RESERVE
                    log(
                        f"launching {job['key']} gpu={gpu} uuid={card['uuid']} free_mib={occupied['memory_free']:.0f} "
                        f"wrapper={process.pid} cpus={cpus} run_id={job['run_id']}"
                    )
            for job in state["jobs"]:
                if job["status"] != "queued":
                    continue
                if gate["headroom"] < MAPPED_RESERVE:
                    job["wait_reason"] = "waiting_for_ram"
                elif gate["cpu_room"] < TRAIN_CORES:
                    job["wait_reason"] = "waiting_for_cpu"
                else:
                    job["wait_reason"] = "waiting_for_gpu"
        else:
            for job in state["jobs"]:
                if job["status"] == "queued":
                    job["wait_reason"] = "stopped"
        if RUN_AUDITS:
            try:
                planner = load_planner()
                if planner is not None and hasattr(planner, "schedule"):
                    planner.schedule(state, OPS, PYTHON, gate)
            except Exception as exc:  # noqa: BLE001
                log(f"planner failed: {exc}")
            if not stop:
                _launch_tasks(state, gate, handles, leases)
        public = {
            "updated_at": now(), "pid": os.getpid(), "budget": BUDGET, "resources": gate, "stop": stop,
            "jobs": [{key: job.get(key) for key in (
                "key", "group", "frequency", "dataset_id", "experiment_id", "run_id", "status", "gpu",
                "gpu_uuid", "pid", "cpus", "wait_reason", "first_step", "attempt", "error",
            )} for job in state["jobs"]],
            "tasks": state.get("tasks", []),
        }
        write_json(OPS / "state.json", state)
        write_json(OPS / "status.json", public)
        (OPS / "heartbeat").write_text(now() + "\n", encoding="utf-8")
        terminal = _terminal(state)
        write_json(OPS / "STATUS", {"status": terminal or "running", "updated_at": now(), "pid": os.getpid()})
        if terminal:
            log(f"queue {terminal}")
            return 0
        time.sleep(20)


def _terminal(state: dict) -> str | None:
    jobs_done = all(job["status"] in {"completed", "blocked"} for job in state["jobs"])
    tasks = state.get("tasks") or []
    tasks_done = all(task.get("status") in {"completed", "blocked", "skipped"} for task in tasks) if tasks else False
    if state.get("delivered_local"):
        return "delivered_local"
    if jobs_done and tasks and tasks_done and any(task.get("status") == "blocked" for task in tasks):
        return "blocked"
    if jobs_done and not tasks and all(job["status"] == "blocked" for job in state["jobs"]):
        return "blocked"
    return None


if __name__ == "__main__":
    raise SystemExit(main())
