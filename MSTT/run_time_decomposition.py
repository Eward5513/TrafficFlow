"""Unattended queue for the five time layouts.

One controller, one flock. It adopts live trainings, resumes a valid last checkpoint,
and requeues only the keys that have neither. CPU room is a core count from one
``/proc/stat`` window with this process tree removed. GPU leases stay held until the
worker appears on that UUID. The controller is started with ``--supervise`` outside
a user service so systemd-oomd's user-service kill policy is not the parent.

A host reboot does not restart this process. Logout does not kill it while
``KillUserProcesses`` stays at its default off. ``STOP`` pauses new launches only.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_root import data_root, new_run_id  # noqa: E402

PYTHON = os.environ.get("TRAFFICFLOW_PYTHON", "/home/tzhang174/miniforge3/envs/trafficflow/bin/python")
OPS = data_root() / "xuancheng26/training_results_3s/operations/mstt_time_decomposition"
LOCK_DIR = data_root() / "xuancheng26/training_results_3s/operations/gpu_uuid_locks"
AUDIT = PROJECT / "analysis/mstt_time_decomposition"
BUDGET = 100
TRAIN_CORES = 4
MARGIN_BYTES = 64 * (1024 ** 3)
MAPPED_RESERVE = 12 * (1024 ** 3)
MAX_ATTEMPTS = 3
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


def query_gpus() -> dict[int, dict]:
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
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
        index, uuid, used, free, util = [part.strip() for part in line.split(",")]
        cards[int(index)] = {
            "uuid": uuid, "memory_used": float(used), "memory_free": float(free),
            "util": float(util), "pids": set(),
        }
        by_uuid[uuid] = int(index)
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid = [part.strip() for part in line.split(",")]
        if uuid in by_uuid:
            cards[by_uuid[uuid]]["pids"].add(int(pid))
    return cards


def idle(card: dict) -> bool:
    return not card["pids"] and card["memory_used"] < 800 and card["util"] < 5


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
    return [
        PYTHON, str(PROJECT / "MSTT/train.py"), "--config", str(config_path(job)), "--task", "AllSpC2All",
        "--penetration", "p5_p15", "--dataset-id", job["dataset_id"], "--train-sampling-seed", "42",
        "--experiment-id", job["experiment_id"], "--run-id", job["run_id"], "--monitor-enabled", "1",
        "--device", "cuda:0",
    ]


def job_dir(job: dict) -> Path | None:
    try:
        from MSTT.config import load_config
        from MSTT.trainer import run_directory

        config = load_config(config_path(job))
        config["run_id"] = job["run_id"]
        config["dataset_id"] = job["dataset_id"]
        config["experiment_id"] = job["experiment_id"]
        return run_directory(config["output_root"], "p5_p15", "AllSpC2All", int(config["seed"]), config)
    except Exception as exc:  # noqa: BLE001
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
    return "MSTT/train.py" in text and str(job["run_id"]) in text and str(job["dataset_id"]) in text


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
            job["status"] = "queued"
        if complete_dir(directory):
            job["status"] = "completed"
            job["wait_reason"] = None
            log(f"reuse completed {job['key']} run_id={job['run_id']}")
            continue
        if valid_last(directory):
            job["status"] = "queued"
            job["wait_reason"] = "waiting_for_gpu"
            job["resume"] = True
            log(f"resume {job['key']} from last checkpoint run_id={job['run_id']}")
            continue
        if job["status"] in {"queued", "failed", "launching"} and (directory is not None and directory.exists()):
            fresh_attempt(job, "no owned process and no valid last checkpoint")
        elif job["status"] == "failed":
            fresh_attempt(job, job.get("error") or "failed")
        else:
            job["status"] = "queued"
            job["wait_reason"] = "waiting_for_gpu"
    state["reconciled"] = True
    state["version"] = 2


def pick_cpus(count: int, used: set[int]) -> list[int]:
    allowed = [cpu for cpu in sorted(os.sched_getaffinity(0)) if cpu not in used]
    if len(allowed) < count:
        return []
    return allowed[:count]


def spawn(job: dict, gpu: int, cpus: list[int]) -> subprocess.Popen:
    log_path = OPS / "logs" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.log"
    receipt = OPS / "receipts" / f"{job['key'].replace('|', '_')}_a{job['attempt']}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        PYTHON, str(Path(__file__).resolve()), "--receipt", str(receipt), "--log", str(log_path),
        "--", *train_argv(job),
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    threads = str(min(len(cpus), 4))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
        env[name] = threads
    wanted = set(cpus)

    def bind() -> None:
        os.sched_setaffinity(0, wanted)

    return subprocess.Popen(argv, cwd=str(PROJECT), env=env, stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=bind)


def serve_receipt(receipt: str, log_path: str, argv: list[str]) -> int:
    path = Path(receipt)
    handle = Path(log_path).open("a", encoding="utf-8")
    proc = subprocess.Popen(argv, cwd=str(PROJECT), stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    write_json(path, {"pid": proc.pid, "state": "running", "argv": argv})
    code = proc.wait()
    write_json(path, {"pid": proc.pid, "state": "exited", "exit_code": code, "argv": argv})
    return int(code)


def note_exit(job: dict, code) -> None:
    from MSTT.prediction_archive import plan_finish
    from MSTT.queue_logic import record_failure

    directory = Path(job["run_dir"]) if job.get("run_dir") else job_dir(job)
    job["run_dir"] = None if directory is None else str(directory)
    job["pid"] = job["wrapper_pid"] = job["gpu"] = job["gpu_uuid"] = job["cpus"] = None
    if complete_dir(directory):
        job["status"] = "completed"
        job["wait_reason"] = None
        job["error"] = None
        log(f"train completed {job['key']} exit={code} run_id={job['run_id']}")
        return
    if code is None:
        job["status"] = "queued"
        job["resume"] = valid_last(directory)
        job["wait_reason"] = "exit_unobserved"
        log(f"train exit unobserved {job['key']}; not counted as a failure")
        return
    plan = plan_finish(directory, seeds=[42, 43, 44, 45, 46], count=1, checkpoint_sha=None) if directory is not None else {"action": "incomplete"}
    if plan["action"] in {"accept_historical", "accept_verified"}:
        job["status"] = "completed"
        job["wait_reason"] = None
        return
    if plan["action"] in {"install_capture", "replay_from_best"}:
        job["status"] = "finish_planned"
        job["finish_plan"] = plan
        job["wait_reason"] = "finish_planned"
        log(f"finish planned {job['key']} action={plan['action']} run_id={job['run_id']}")
        return
    signature = _log_signature(job) or f"exit {code}"
    outcome = record_failure(job, signature, str(job.get("run_id") or ""))
    if outcome == "queued" and valid_last(directory):
        job["resume"] = True
        job["wait_reason"] = "waiting_for_gpu"
    log(f"train {outcome} {job['key']} exit={code} failures={job.get('failure_count')} run_id={job['run_id']}")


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


def adopt_live(state: dict) -> None:
    """Reattach after a controller restart without minting new run ids."""
    for job in state["jobs"]:
        if job["status"] not in {"running", "launching"}:
            continue
        if owns(job):
            job["status"] = "running"
            job["start_ticks"] = start_ticks(int(job["pid"]))
            job["wait_reason"] = None
            log(f"reattach {job['key']} pid={job['pid']} ticks={job['start_ticks']}")
            continue
        directory = Path(job["run_dir"]) if job.get("run_dir") else job_dir(job)
        job["run_dir"] = None if directory is None else str(directory)
        if complete_dir(directory):
            job["status"] = "completed"
            job["wait_reason"] = None
        elif valid_last(directory):
            job["status"] = "queued"
            job["resume"] = True
            job["wait_reason"] = "waiting_for_gpu"
            job["pid"] = None
            log(f"reattach found last checkpoint for {job['key']}")
        else:
            fresh_attempt(job, "lost the worker during controller restart")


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
    if job.get("storage_calibrated") is False and "epoch=0" in text:
        job["storage_calibrated"] = True
        job["rss_at_epoch0"] = rss_bytes(int(job["pid"])) if job.get("pid") else 0
        log(f"mapped rss sample {job['key']} rss={job['rss_at_epoch0']}")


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
                if candidate["uuid"] in busy or not idle(candidate):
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
            if not idle(occupied) or occupied["uuid"] != card["uuid"]:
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
            "status": "running", "pid": process.pid, "cpus": cpus, "gpu": gpu,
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
    state = read_json(OPS / "state.json")
    if not state.get("jobs"):
        log("refusing to invent a queue from a missing or empty state")
        write_json(OPS / "STATUS", {"status": "blocked", "reason": "state has no jobs", "updated_at": now()})
        return 0
    if not state.get("reconciled"):
        reconcile(state)
        write_json(OPS / "state.json", state)
    adopt_live(state)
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
                        cards = query_gpus()
                    except (OSError, subprocess.CalledProcessError):
                        cards = {}
                    card = cards.get(job.get("gpu"))
                    if card and int(train_pid) in card["pids"] and card["uuid"] == job.get("gpu_uuid"):
                        job["status"] = "running"
                        job["wait_reason"] = None
                        log(f"handshake {job['key']} pid={train_pid} uuid={card['uuid']}")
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
                task["status"] = "completed" if process.returncode == 0 else "queued"
                task["attempts"] = int(task.get("attempts") or 0) + (0 if process.returncode == 0 else 1)
                if process.returncode != 0 and task["attempts"] >= MAX_ATTEMPTS:
                    task["status"] = "blocked"
                    task["error"] = f"exit {process.returncode}"
                if task["key"] == "publish" and process.returncode == 0:
                    state["published"] = True
                log(f"task {task['status']} {task['key']} exit={process.returncode}")
                task["pid"] = task["gpu"] = task["gpu_uuid"] = task["cpus"] = None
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
        if not stop:
            used = {cpu for job in state["jobs"] if job.get("cpus") for cpu in job["cpus"]}
            queued = [job for job in state["jobs"] if job["status"] == "queued"]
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
                    if card["uuid"] in busy_uuids or not idle(card):
                        continue
                    # One unmeasured mapped launch at a time. Adopted RSS is already inside MemAvailable.
                    if any(job["status"] == "launching" for job in state["jobs"]):
                        break
                    if any(job["status"] == "running" and job.get("storage_calibrated") is False for job in state["jobs"]):
                        break
                    lease = GpuLease(card["uuid"])
                    holder = {"key": queued[0]["key"], "state": "launching", "holder": os.getpid(), "gpu": gpu}
                    if not lease.acquire(holder):
                        continue
                    try:
                        occupied = query_gpus()[gpu]
                    except (OSError, subprocess.CalledProcessError, KeyError):
                        lease.release()
                        continue
                    if not idle(occupied) or occupied["uuid"] != card["uuid"]:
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
                    log(f"launching {job['key']} gpu={gpu} uuid={card['uuid']} wrapper={process.pid} cpus={cpus} run_id={job['run_id']}")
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
    if state.get("published"):
        return "published"
    if jobs_done and tasks and tasks_done and any(task.get("status") == "blocked" for task in tasks):
        return "blocked"
    if jobs_done and not tasks and all(job["status"] == "blocked" for job in state["jobs"]):
        return "blocked"
    return None


if __name__ == "__main__":
    raise SystemExit(main())
