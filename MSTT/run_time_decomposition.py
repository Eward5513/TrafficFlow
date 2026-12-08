"""Unattended queue for the five time-layout groups, four frequencies each.

One process, one flock. It waits for a free GPU, starts a formal training, and keeps the audits inside the same
process tree. The CPU budget is the whole machine: host busy cores come from ``/proc/stat``, this queue's own cores
come from the process-tree CPU time, and new work is started only while ``ceil(external) + already committed`` stays
under 100. Audits are planned by ``analysis/mstt_time_decomposition/plan.py`` when that file is importable; a missing
planner does not stop training. ``STOP`` in the operations directory pauses new launches.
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


def cpu_times() -> tuple[int, int, int]:
    """Total, idle and iowait ticks. Guest is already inside user, so it is not added again."""
    parts = [int(item) for item in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    return sum(parts[:8]), parts[3], parts[4]


def host_busy_cores() -> float:
    """Max busy logical cores over three one-second windows."""
    previous = cpu_times()
    samples = []
    for _ in range(3):
        time.sleep(1)
        current = cpu_times()
        elapsed = current[0] - previous[0]
        busy = elapsed - (current[1] - previous[1]) - (current[2] - previous[2])
        samples.append(busy / elapsed if elapsed else 0.0)
        previous = current
    return max(samples)


def tree_ticks(pid: int) -> int:
    total = 0
    pending = [pid]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            text = Path(f"/proc/{current}/stat").read_text()
            fields = text.rsplit(")", 1)[1].split()
            total += int(fields[11]) + int(fields[12])
            children = Path(f"/proc/{current}/task/{current}/children").read_text().split()
        except OSError:
            continue
        pending.extend(int(item) for item in children)
    return total


def own_busy_cores(pids: list[int], seconds: float = 3.0) -> float:
    before = sum(tree_ticks(pid) for pid in pids)
    time.sleep(seconds)
    after = sum(tree_ticks(pid) for pid in pids)
    hz = os.sysconf("SC_CLK_TCK")
    return max(0.0, (after - before) / hz / seconds)


def query_gpus() -> dict[int, dict]:
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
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
        index, uuid, used, util = [part.strip() for part in line.split(",")]
        cards[int(index)] = {"uuid": uuid, "memory_used": float(used), "util": float(util), "pids": set()}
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


class GpuLock:
    def __init__(self, uuid: str) -> None:
        LOCK_DIR.mkdir(parents=True, exist_ok=True)
        self.handle = (LOCK_DIR / f"{uuid}.lock").open("a+", encoding="utf-8")

    def acquire(self) -> bool:
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            return False
        return True

    def release(self) -> None:
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def build_jobs() -> list[dict]:
    jobs = []
    for group, layout, experiment in GROUPS:
        for freq in FREQS:
            dataset = f"variable_{freq}_p5_p15"
            run_id = f"{new_run_id('MSTT', dataset + '|' + group)}_{group.lower()}"
            jobs.append({
                "key": f"{group}|{freq}", "group": group, "layout": layout, "frequency": freq,
                "dataset_id": dataset, "experiment_id": experiment, "run_id": run_id,
                "status": "queued", "gpu": None, "gpu_uuid": None, "pid": None, "cpus": None,
                "wait_reason": "waiting_for_gpu", "attempt": 0, "first_step": None,
            })
    return jobs


def train_argv(job: dict) -> list[str]:
    config = PROJECT / "MSTT/configs/time_decomposition" / f"{job['layout']}.json"
    return [
        PYTHON, str(PROJECT / "MSTT/train.py"), "--config", str(config), "--task", "AllSpC2All",
        "--penetration", "p5_p15", "--dataset-id", job["dataset_id"], "--train-sampling-seed", "42",
        "--experiment-id", job["experiment_id"], "--run-id", job["run_id"], "--monitor-enabled", "1",
        "--device", "cuda:0",
    ]


def spawn(argv: list[str], log_path: Path, gpu: int, cpus: list[int]) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("a", encoding="utf-8")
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

    return subprocess.Popen(
        argv, cwd=str(PROJECT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=bind,
    )


def free_cores(committed: int, own_pids: list[int]) -> tuple[int, dict]:
    host = host_busy_cores()
    own = own_busy_cores(own_pids) if own_pids else 0.0
    load1 = float(Path("/proc/loadavg").read_text().split()[0])
    # /proc/stat is the cores actually executing. Load average is the runnable pressure, which can sit far above the
    # instantaneous busy count when other users have threads waiting. Count the larger one, and do not count this
    # queue's committed cores a second time when they show up in the load.
    external = max(0.0, host - own, load1 - committed)
    room = max(0, BUDGET - int(external + 0.999) - committed)
    return room, {"host_busy": round(host, 2), "own_busy": round(own, 2), "load1": round(load1, 2),
                  "external": round(external, 2), "committed": committed, "room": room}


def pick_cpus(count: int) -> list[int]:
    """The logical CPUs that gained the most idle time over one second."""
    def idle_map() -> dict[int, int]:
        found = {}
        for line in Path("/proc/stat").read_text().splitlines():
            if not line.startswith("cpu") or line.startswith("cpu "):
                continue
            parts = line.split()
            found[int(parts[0][3:])] = int(parts[4]) + int(parts[5])
        return found

    before = idle_map()
    time.sleep(1)
    after = idle_map()
    ranked = sorted(after, key=lambda cpu: after[cpu] - before.get(cpu, 0), reverse=True)
    return ranked[:count]


def note_finished(job: dict) -> None:
    code = job.pop("_exit", None)
    job["status"] = "completed" if code == 0 else "failed"
    job["exit_code"] = code
    job["end"] = now()
    job["gpu"] = None
    log(f"train {job['status']} {job['key']} exit={code} run_id={job['run_id']}")


def first_step(job: dict) -> None:
    if job.get("first_step"):
        return
    path = OPS / "logs" / f"{job['key'].replace('|', '_')}.log"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    if "first_step loss=" in text:
        job["first_step"] = "accepted"
        log(f"first step accepted {job['key']} gpu={job['gpu']} uuid={job['gpu_uuid']} cpus={job['cpus']}")


def load_planner():
    path = AUDIT / "plan.py"
    if not path.is_file():
        return None
    import importlib
    name = "analysis.mstt_time_decomposition.plan"
    if name in sys.modules and sys.modules[name].__file__ and Path(sys.modules[name].__file__).stat().st_mtime < path.stat().st_mtime:
        return importlib.reload(sys.modules[name])
    return importlib.import_module(name)


def main() -> int:
    OPS.mkdir(parents=True, exist_ok=True)
    lock = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another time-decomposition scheduler holds the lock", file=sys.stderr)
        return 1
    os.setsid() if False else None
    state = read_json(OPS / "state.json")
    if not state.get("jobs"):
        state = {"jobs": build_jobs(), "tasks": [], "started": now()}
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    log(f"scheduler pid={os.getpid()} jobs={len(state['jobs'])} budget={BUDGET}")
    handles: dict[str, subprocess.Popen] = {}
    while True:
        if (OPS / "STOP").is_file():
            log("STOP present; not launching, children keep running")
            time.sleep(20)
            continue
        running = [job for job in state["jobs"] if job["status"] == "running"]
        for job in running:
            process = handles.get(job["key"])
            if process is not None and process.poll() is not None:
                job["_exit"] = process.returncode
                handles.pop(job["key"], None)
                note_finished(job)
            elif process is None and not alive(job.get("pid")):
                job["_exit"] = None
                note_finished(job)
            else:
                first_step(job)
        committed = sum(len(job.get("cpus") or []) for job in state["jobs"] if job["status"] == "running")
        committed += sum(len(task.get("cpus") or []) for task in state["tasks"] if task.get("status") == "running")
        own = [os.getpid()] + [int(job["pid"]) for job in state["jobs"] if job["status"] == "running" and job.get("pid")]
        try:
            room, sample = free_cores(committed, own)
        except OSError as exc:
            log(f"cpu sample failed; not launching ({exc})")
            time.sleep(20)
            continue
        sample["updated_at"] = now()
        write_json(OPS / "resources.json", sample)
        queued = [job for job in state["jobs"] if job["status"] == "queued"]
        launched = False
        if queued and room >= 2:
            try:
                cards = query_gpus()
            except (OSError, subprocess.CalledProcessError) as exc:
                log(f"nvidia-smi failed ({exc})")
                cards = {}
            for gpu, card in sorted(cards.items()):
                if not queued or room < 2:
                    break
                if not idle(card):
                    continue
                lock_gpu = GpuLock(card["uuid"])
                if not lock_gpu.acquire():
                    continue
                try:
                    again = query_gpus()[gpu]
                    if not idle(again) or again["uuid"] != card["uuid"]:
                        continue
                    take = min(TRAIN_CORES, room)
                    cpus = pick_cpus(take)
                    job = queued.pop(0)
                    process = spawn(train_argv(job), OPS / "logs" / f"{job['key'].replace('|', '_')}.log", gpu, cpus)
                    job.update({"status": "running", "gpu": gpu, "gpu_uuid": card["uuid"], "pid": process.pid,
                                "cpus": cpus, "start": now(), "wait_reason": None})
                    handles[job["key"]] = process
                    room -= take
                    launched = True
                    log(f"started {job['key']} gpu={gpu} uuid={card['uuid']} pid={process.pid} cpus={cpus} run_id={job['run_id']}")
                finally:
                    lock_gpu.release()
        for job in state["jobs"]:
            if job["status"] == "queued":
                job["wait_reason"] = "waiting_for_gpu" if room < 2 or not launched else job.get("wait_reason")
        planner = None
        try:
            planner = load_planner()
        except Exception as exc:  # noqa: BLE001
            log(f"planner import failed: {exc}")
        if planner is not None and hasattr(planner, "schedule"):
            try:
                planner.schedule(state, OPS, PYTHON, room)
            except Exception as exc:  # noqa: BLE001
                log(f"planner failed: {exc}")
        public = {"updated_at": now(), "pid": os.getpid(), "budget": BUDGET, "resources": sample,
                  "jobs": [{key: job.get(key) for key in (
                      "key", "group", "frequency", "dataset_id", "experiment_id", "run_id", "status", "gpu",
                      "gpu_uuid", "pid", "cpus", "wait_reason", "first_step", "attempt")} for job in state["jobs"]],
                  "tasks": state.get("tasks", [])}
        write_json(OPS / "state.json", state)
        write_json(OPS / "status.json", public)
        (OPS / "heartbeat").write_text(now() + "\n", encoding="utf-8")
        if all(job["status"] == "completed" for job in state["jobs"]) and planner is not None and getattr(planner, "finished", lambda *_: False)(state):
            log("queue finished")
            return 0
        time.sleep(20)


if __name__ == "__main__":
    raise SystemExit(main())
