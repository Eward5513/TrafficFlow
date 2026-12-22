"""Persistent queue: eight formal trainings (RoadTOD32 and independent NID32 on four frequencies), their audits and report.

Group A ``state_aux_gate_road_tod32_projected_all_monitor``: Value32 | NID16 | TOD16 | RoadTOD32 (free ``[288, N, 32]``
road x time-of-day table), full monitoring. Group B ``state_aux_gate_nid32_zero32_projected_all``: Value32 | NID32 | fixed
zero 32, lightweight checks only. Each (group, frequency) is one formal training on one physical GPU (``cuda:0`` inside the
process, ``CUDA_VISIBLE_DEVICES`` bound by this scheduler).

Coordination reuses ``MSTT/run_id_joint.py`` (per-UUID launch lock, double idle check, compute-PID recheck, older-queue
yield rule, STOP). Nothing here signals another queue's or user's process.

CPU budget. At most ``cpu_budget`` (50) logical CPUs, taken from this process's affinity and cgroup quota, belong to this
queue. The scheduler pins itself to one of them; every training, GPU audit and CPU audit gets an exclusive lease of
CPUs under a global file lock and is bound with ``sched_setaffinity`` in the child before ``exec`` (descendants inherit it).
Leases are reconciled against PID, start time and the actual affinity at every restart and poll. Thread-count environment
variables are set from the lease before any numeric library is imported.

Audit work items are planned by ``analysis/mstt_road_tod32_nid32/plan.py`` (re-imported when the file changes). Dispatch is
bounded by the CPU leases, free GPUs, available memory and task dependencies; there is no fixed small cap.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root, new_run_id, output_root  # noqa: E402
from task_runtime import LazyPath  # noqa: E402
from MSTT import run_id_joint as J  # noqa: E402

OPS_NAME = "mstt_road_tod32_nid32"
OPS = J.OPS_ROOT / OPS_NAME
J.OPS_NAME = OPS_NAME
J.OPS = OPS

PYTHON = sys.executable
AUDIT_PACKAGE = "analysis.mstt_road_tod32_nid32"
AUDIT_DIR = PROJECT_ROOT / "analysis/mstt_road_tod32_nid32"
from experiment_archive import scratch
AUDIT_DATA = LazyPath(lambda: scratch(OPS_NAME) / "products")
MASTER_CONFIG = PROJECT_ROOT / "MSTT/configs/adaptive_capacity_heterogeneity/adaptive32.json"
GROUPS = (
    {"group": "A", "name": "RoadTOD32", "experiment_id": "state_aux_gate_road_tod32_projected_all_monitor",
     "config": PROJECT_ROOT / "MSTT/configs/road_tod32/road_tod32.json", "monitor": True, "monitor_dir": "road_tod",
     "references": ("state_aux_gate_adaptive32_projected_all_monitor", "state_aux_gate_road_dow_tod32_projected_all_monitor")},
    {"group": "B", "name": "NID32", "experiment_id": "state_aux_gate_nid32_zero32_projected_all",
     "config": PROJECT_ROOT / "MSTT/configs/nid32_zero32/nid32_zero32.json", "monitor": False, "monitor_dir": "nid_zero_tail",
     "references": ("state_aux_gate_adaptive32_projected_all_monitor", "staged_nid_d80_ffn160_a")},
)
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
DEFAULT_LIMITS = {
    "cpu_budget": 50,
    "scheduler_cpus": 1,
    "train_cpus": 4,
    "gpu_audit_cpus": 2,
    "heavy_cpu_cpus": 4,
    "light_cpus": 1,
    "min_available_gib": 96,
}
MAX_CPU_BUDGET = 50
MAX_ATTEMPTS = 2
STRUCTURE_MARKERS = ("ReimplementationError: road_tod", "ReimplementationError: nid32", "road_tod layout mismatch",
                     "fixed zero tail layout mismatch")
RUNNING = "running"
WAITING = {"queued", "retry_queued"}
IGNORED_CONFIG_KEYS = {"run_id", "output_root", "run_dir", "device", "created_at", "started_at", "git_commit"}

log_line = J.log_line
atomic_write = J.atomic_write
read_json = J.read_json
now = J.now


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RoadTOD32 / NID32 eight-job queue.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--poll-seconds", type=int, default=20)
    return parser.parse_args()


# ------------------------------------------------------------------ limits
def limits() -> dict:
    stored = read_json(OPS / "limits.json")
    result = dict(DEFAULT_LIMITS)
    for key in DEFAULT_LIMITS:
        if key in stored:
            try:
                result[key] = max(0, int(stored[key]))
            except (TypeError, ValueError):
                pass
    result["cpu_budget"] = min(result["cpu_budget"], MAX_CPU_BUDGET)
    return result


# ------------------------------------------------------------------ CPU budget and leases
def cgroup_cpu_limit() -> int | None:
    """CPUs granted by a cgroup quota, or None when the quota is unlimited."""
    try:
        text = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").split()
        if text and text[0] != "max":
            return max(1, int(int(text[0]) / int(text[1])))
    except (OSError, ValueError, IndexError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8"))
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8"))
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def busy_fraction(seconds: float = 1.0) -> dict[int, float]:
    def snap() -> dict[int, tuple[int, int]]:
        rows = {}
        for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
            if line.startswith("cpu") and line[3:4].isdigit():
                parts = line.split()
                values = [int(item) for item in parts[1:9]]
                rows[int(parts[0][3:])] = (sum(values), values[3] + values[4])
        return rows

    first = snap()
    time.sleep(seconds)
    second = snap()
    result = {}
    for cpu, (total, idle) in second.items():
        base_total, base_idle = first.get(cpu, (total, idle))
        span = max(total - base_total, 1)
        result[cpu] = 1.0 - (idle - base_idle) / span
    return result


class CpuBudget:
    """At most ``cpu_budget`` logical CPUs for every process of this queue, leased under a global file lock."""

    def __init__(self, budget: int) -> None:
        self.ops = OPS
        self.lease_path = OPS / "cpu_leases.json"
        self.lock_path = OPS / "cpu_leases.lock"
        self.pool_path = OPS / "cpu_budget.json"
        self.pool: list[int] = []
        self.budget = int(budget)
        self.peak = {"allocated": 0, "threads_env": 0, "process_threads": 0, "by_kind": {}}
        self.select_pool()

    # -- pool
    def select_pool(self) -> None:
        allowed = sorted(os.sched_getaffinity(0))
        quota = cgroup_cpu_limit()
        effective = min(self.budget, len(allowed), quota if quota is not None else len(allowed))
        stored = read_json(self.pool_path)
        previous = [int(item) for item in stored.get("cpus", [])]
        if previous and set(previous) <= set(allowed) and len(previous) <= effective:
            self.pool = sorted(previous)[:effective]
            chosen_by = "stored"
        else:
            busy = busy_fraction(1.0)
            ranked = sorted(allowed, key=lambda cpu: (busy.get(cpu, 1.0), cpu))
            self.pool = sorted(ranked[:effective])
            chosen_by = "least busy over a 1 s /proc/stat sample"
        atomic_write(self.pool_path, {
            "cpus": self.pool, "count": len(self.pool), "requested_budget": self.budget, "cgroup_cpu_limit": quota,
            "affinity_at_start": allowed, "chosen_by": chosen_by, "updated_at": now(),
            "hard_cap": MAX_CPU_BUDGET,
        })

    def set_budget(self, budget: int) -> None:
        budget = min(int(budget), MAX_CPU_BUDGET)
        if budget != self.budget and budget < len(self.pool):
            self.pool = self.pool[:budget]
            log_line(f"cpu budget lowered to {budget}; pool {self.pool}")
        self.budget = budget

    # -- lease table
    @contextlib.contextmanager
    def locked(self):
        OPS.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read(self) -> dict:
        return read_json(self.lease_path).get("leases", {})

    def _write(self, leases: dict) -> None:
        atomic_write(self.lease_path, {"updated_at": now(), "pool": self.pool, "leases": leases})

    @staticmethod
    def _alive(lease: dict) -> bool:
        pid = lease.get("pid")
        if pid is None:
            return time.time() - float(lease.get("t", 0)) < 600  # a pending lease not yet bound to a child
        if not J.pid_alive(pid):
            return False
        ticks = lease.get("start_ticks")
        return ticks is None or J.proc_start_ticks(int(pid)) == ticks

    def reconcile(self) -> dict:
        with self.locked():
            leases = self._read()
            kept = {}
            for owner, lease in leases.items():
                if self._alive(lease):
                    kept[owner] = lease
                else:
                    log_line(f"cpu lease reclaimed owner={owner} cpus={lease.get('cpus')} pid={lease.get('pid')}")
            if kept != leases:
                self._write(kept)
            return kept

    def allocated(self, leases: dict | None = None) -> set[int]:
        leases = self.reconcile() if leases is None else leases
        return {int(cpu) for lease in leases.values() for cpu in lease["cpus"]}

    def acquire(self, owner: str, count: int, kind: str, gpu: int | None = None) -> list[int] | None:
        count = int(count)
        with self.locked():
            leases = self._read()
            leases = {key: value for key, value in leases.items() if self._alive(value)}
            if owner in leases:
                return [int(cpu) for cpu in leases[owner]["cpus"]]
            used = {int(cpu) for lease in leases.values() for cpu in lease["cpus"]}
            free = [cpu for cpu in self.pool if cpu not in used]
            if len(used) + count > self.budget or len(free) < count:
                return None
            chosen = free[:count]
            leases[owner] = {"cpus": chosen, "kind": kind, "gpu": gpu, "pid": None, "start_ticks": None,
                             "t": time.time(), "granted_at": now()}
            self._write(leases)
            return chosen

    def bind(self, owner: str, pid: int) -> None:
        with self.locked():
            leases = self._read()
            if owner in leases:
                leases[owner]["pid"] = int(pid)
                leases[owner]["start_ticks"] = J.proc_start_ticks(int(pid))
                self._write(leases)

    def release(self, owner: str) -> None:
        with self.locked():
            leases = self._read()
            if leases.pop(owner, None) is not None:
                self._write(leases)

    def lease(self, owner: str) -> dict | None:
        return self._read().get(owner)

    def pin_self(self, owner: str, count: int) -> list[int]:
        cpus = self.acquire(owner, count, "scheduler")
        if cpus is None:
            raise SystemExit("cpu budget cannot give the scheduler its CPU")
        os.sched_setaffinity(0, set(cpus))
        self.bind(owner, os.getpid())
        return cpus

    # -- observation
    def observe(self, owners: dict[str, int]) -> dict:
        """Per-owner process tree: affinity inside the lease, thread counts, totals, running peaks."""
        import psutil

        leases = self.reconcile()
        report, total_threads, violations = {}, 0, []
        leased_pids = {int(item["pid"]) for item in leases.values() if item.get("pid") is not None}
        for owner, lease in leases.items():
            pid = lease.get("pid")
            if pid is None or not J.pid_alive(pid):
                continue
            try:
                root = psutil.Process(int(pid))
                tree = [root]
                pending = [root]
                while pending:  # a child that holds its own lease is observed under that lease, not under its parent
                    for child in pending.pop().children():
                        if int(child.pid) in leased_pids:
                            continue
                        tree.append(child)
                        pending.append(child)
            except psutil.Error:
                continue
            allowed = set(int(cpu) for cpu in lease["cpus"])
            union, threads, outside = set(), 0, []
            for process in tree:
                try:
                    affinity = set(process.cpu_affinity())
                    union |= affinity
                    threads += int(process.num_threads())
                    if not affinity <= allowed:
                        outside.append(process.pid)
                except psutil.Error:
                    continue
            total_threads += threads
            if outside:
                violations.append({"owner": owner, "pids": outside})
            report[owner] = {"pid": int(pid), "cpus": sorted(allowed), "kind": lease.get("kind"), "gpu": lease.get("gpu"),
                             "processes": len(tree), "threads": threads, "affinity_union": sorted(union),
                             "affinity_within_lease": not outside}
        by_kind: dict[str, int] = {}
        for lease in leases.values():
            by_kind[lease.get("kind", "?")] = by_kind.get(lease.get("kind", "?"), 0) + len(lease["cpus"])
        allocated = sum(by_kind.values())
        self.peak["allocated"] = max(self.peak["allocated"], allocated)
        self.peak["process_threads"] = max(self.peak["process_threads"], total_threads)
        for kind, value in by_kind.items():
            self.peak["by_kind"][kind] = max(self.peak["by_kind"].get(kind, 0), value)
        summary = {"updated_at": now(), "budget": self.budget, "pool": self.pool, "allocated_cpus": allocated,
                   "allocated_by_kind": by_kind, "free_cpus": len([c for c in self.pool if c not in self.allocated(leases)]),
                   "total_process_threads_now": total_threads, "peak": self.peak, "affinity_violations": violations,
                   "owners": report, "active_leases": len(leases)}
        previous = read_json(OPS / "resources.json").get("peak", {})
        for key in ("allocated", "process_threads"):
            self.peak[key] = max(self.peak[key], int(previous.get(key, 0) or 0))
        summary["peak"] = self.peak
        atomic_write(OPS / "resources.json", summary)
        return summary


BUDGET: CpuBudget | None = None
PENDING_CPUS: list[int] | None = None


def spawn_bound(command: list[str], log_path: Path, gpu: int | None, *, nice: int = 0, threads: int = 4):
    """``J.spawn`` with the leased CPU set bound before exec and thread variables taken from the lease."""
    cpus = list(PENDING_CPUS or [])
    if not cpus:
        raise RuntimeError("spawn without a CPU lease")
    count = min(len(cpus), 15)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "AUDIT_BLAS_THREADS"):
        env[name] = str(count)
    env["MSTT_CPU_LEASE"] = ",".join(str(cpu) for cpu in cpus)
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{now()}] gpu={gpu} cpus={cpus} threads={count} argv={json.dumps(command)}\n")
    handle.flush()
    argv = (["nice", "-n", str(nice)] + command) if nice else command
    wanted = set(cpus)

    def bind() -> None:
        os.sched_setaffinity(0, wanted)

    process = subprocess.Popen(
        argv, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=bind,
    )
    return process, handle


J.spawn = spawn_bound


def with_lease(owner: str, count: int, kind: str, gpu: int | None, launch):
    """Acquire a lease, run ``launch`` (which spawns), bind the PID, release on any failure."""
    global PENDING_CPUS
    cpus = BUDGET.acquire(owner, count, kind, gpu)
    if cpus is None:
        return None, None
    PENDING_CPUS = cpus
    try:
        result = launch()
    except Exception:
        BUDGET.release(owner)
        raise
    finally:
        PENDING_CPUS = None
    if result is None or result == "withdrawn":
        BUDGET.release(owner)
        return result, cpus
    BUDGET.bind(owner, int(result[0].pid))
    return result, cpus


# ------------------------------------------------------------------ jobs
def group_of(name: str) -> dict:
    return next(item for item in GROUPS if item["group"] == name)


def build_jobs() -> list[dict]:
    jobs = []
    for spec in GROUPS:
        for frequency, dataset_id in DATASETS:
            jobs.append({
                "job_key": f"{spec['experiment_id']}|{dataset_id}|42|42",
                "group": spec["group"], "group_name": spec["name"], "monitor_enabled": spec["monitor"],
                "frequency": frequency, "dataset_id": dataset_id, "experiment_id": spec["experiment_id"],
                "config": spec["config"].as_posix(), "config_sha256": J.sha256_file(spec["config"]),
                "model_seed": 42, "train_sampling_seed": 42, "penetration": "p5_p15",
            })
    return jobs


def unique_run_id(spec: dict) -> str:
    """One id per (group, frequency): the stamp/hash alone repeats when two jobs start in the same second."""
    return f"{new_run_id('MSTT', spec['dataset_id'] + '|' + spec['group'])}_{spec['group'].lower()}"


def label(job: dict) -> str:
    return f"{job['group']}_{job['frequency']}"


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update({
        "run_id": unique_run_id(spec),
        "train_status": "queued", "wait_reason": None, "gpu": None, "gpu_uuid": None, "pid": None, "start_ticks": None,
        "train_attempt": 0, "resume": False, "start_time": None, "end_time": None, "exit_code": None,
        "run_directory": None, "failure_reason": None, "train_log": None, "command": None, "cpus": None,
        "first_step": "not_started", "first_step_detail": None, "completion": None, "config_diff_written": False,
    })
    return job


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs], "tasks": []}
    stored = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in stored.get("jobs", [])}
    jobs = []
    for spec in specs:
        current = known.get(spec["job_key"])
        if current is not None and current.get("config_sha256") != spec["config_sha256"] and current["train_status"] != "completed":
            # The configuration changed: the stored run belongs to another experiment, never claim it.
            with (OPS / "superseded_jobs.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"time": now(), "job": current, "new_config_sha256": spec["config_sha256"]},
                                        ensure_ascii=False) + "\n")
            current = None
        if current is None:
            jobs.append(empty_job(spec))
        else:
            for key in ("config", "frequency", "dataset_id", "experiment_id", "group", "group_name", "monitor_enabled"):
                current[key] = spec[key]
            jobs.append(current)
    return {"gpus": allowed, "jobs": jobs, "tasks": stored.get("tasks", [])}


from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def verify_run(job: dict, path: Path) -> tuple[bool, str]:
    from MSTT.trainer import run_is_complete

    path = Path(path)
    if not run_is_complete(path):
        return False, "run directory is not a finished format-2 result"
    saved = read_json(path / "resolved_config.json")
    model = saved.get("model_config") if isinstance(saved.get("model_config"), dict) else {}
    spec = group_of(job["group"])
    if str(saved.get("experiment_id")) != job["experiment_id"]:
        return False, "experiment id differs"
    if str(saved.get("dataset_id")) != job["dataset_id"]:
        return False, "dataset id differs"
    if int(model.get("d_model", 0)) != 96 or int(model.get("ffn_hidden_dim", 0)) != 176:
        return False, "saved d_model or ffn width differs"
    if bool(saved.get("monitor_enabled", False)) != bool(spec["monitor"]):
        return False, "saved monitor switch differs"
    root = path / "monitoring" / spec["monitor_dir"]
    if job["group"] == "A":
        if str(model.get("adaptive_embedding_index_mode")) != "road_tod" or bool(model.get("use_dow", True)):
            return False, "saved layout is not road_tod without DOW"
        log_path = root / "lookup_epoch_log.jsonl"
        rows = []
        if log_path.is_file():
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len({int(row["epoch"]) for row in rows}) != 100:
            return False, f"lookup log has {len(rows)} rows, expected 100 epochs"
        note = "" if all(row.get("status") == "ok" for row in rows) else " (lookup reconciliation has mismatches)"
    else:
        if int(model.get("fixed_zero_tail_dim", 0)) != 32 or bool(model.get("use_adaptive_embedding", True)):
            return False, "saved layout is not Value32|NID32|zero32"
        note = ""
    if not (root / "first_batch.json").is_file() or not (root / "final.json").is_file():
        return False, "first_batch.json or final.json is missing"
    return True, "complete" + note


def train_command(job: dict) -> list[str]:
    command = [
        PYTHON, str(PROJECT_ROOT / "MSTT/train.py"),
        "--config", job["config"],
        "--task", "AllSpC2All",
        "--penetration", "p5_p15",
        "--dataset-id", job["dataset_id"],
        "--train-sampling-seed", "42",
        "--experiment-id", job["experiment_id"],
        "--run-id", job["run_id"],
        "--monitor-enabled", "true" if job["monitor_enabled"] else "false",
        "--device", "cuda:0",
    ]
    if job.get("resume"):
        directory = locate_run(job)
        checkpoint = None if directory is None else directory / "last_checkpoint.pt"
        if checkpoint is None or not checkpoint.is_file():
            raise RuntimeError(f"{job['job_key']} was marked resume without last_checkpoint.pt")
        command.extend(["--resume", str(checkpoint)])
    return command


def prepare_retry(job: dict) -> None:
    directory = locate_run(job)
    checkpoint = None if directory is None else directory / "last_checkpoint.pt"
    job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
    if not job["resume"]:
        job["run_id"] = unique_run_id(job)
    job["train_status"] = "queued"
    job["wait_reason"] = "retry after a failed attempt"


def note_train_finished(job: dict, exit_code: int | None) -> None:
    BUDGET.release(f"train:{label(job)}")
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["pid"], job["gpu"], job["cpus"] = None, None, None
    directory = locate_run(job)
    if directory is not None:
        job["run_directory"] = directory.as_posix()
    done, why = (False, "run directory is missing") if directory is None else verify_run(job, directory)
    if done and exit_code in (0, None):
        job["train_status"] = "completed"
        job["end_time"] = now()
        job["failure_reason"] = None
        job["wait_reason"] = None
        job["completion"] = {"verified": True, "checked_at": now(), "detail": why}
        checkpoint = Path(job["run_directory"]) / "best_checkpoint.pt"
        job["selected_checkpoint"] = checkpoint.as_posix()
        job["selected_checkpoint_sha256"] = J.sha256_file(checkpoint)
        log_line(f"train completed {job['job_key']} {job['run_directory']} {why}")
        return
    job["failure_reason"] = f"train exit={exit_code}: {why}"
    text = ""
    if job.get("train_log") and Path(job["train_log"]).is_file():
        text = Path(job["train_log"]).read_text(encoding="utf-8", errors="replace")[-12000:]
    structural = next((marker for marker in STRUCTURE_MARKERS if marker in text), None)
    if structural:
        job["train_status"] = "failed"
        job["failure_reason"] += f"; structural error marker {structural!r}"
    else:
        job["train_status"] = "retry_queued" if int(job.get("train_attempt") or 0) < MAX_ATTEMPTS else "failed"
    log_line(f"train {job['train_status']} {job['job_key']} {job['failure_reason']}")
    with (OPS / "retry_reasons.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now(), "job_key": job["job_key"], "attempt": job.get("train_attempt"),
                                 "status": job["train_status"], "reason": job["failure_reason"],
                                 "log": job.get("train_log")}, ensure_ascii=False) + "\n")


def _flat(config: dict) -> dict:
    flat = {}
    for key, value in config.items():
        if key in IGNORED_CONFIG_KEYS or key.startswith("_"):
            continue
        if isinstance(value, dict):
            if key in ("model_config", "input_normalization", "package"):
                for inner, item in value.items():
                    if inner not in IGNORED_CONFIG_KEYS:
                        flat[f"{key}.{inner}"] = item
            continue
        flat[key] = value
    return flat


def _diff(left: dict, right: dict) -> dict:
    a, b = _flat(left), _flat(right)
    return {key: {"reference": a.get(key, "<absent>"), "this_run": b.get(key, "<absent>")}
            for key in sorted(set(a) | set(b)) if a.get(key, "<absent>") != b.get(key, "<absent>")}


def reference_runs(job: dict) -> dict[str, Path | None]:
    spec = group_of(job["group"])
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    found: dict[str, Path | None] = {}
    for experiment in spec["references"]:
        matches = sorted(path for path in training_glob(root, f"physical_*/MSTT/in_all_sp_c__out_all/p5_p15/{experiment}/seed_42/*")
                         if path.is_dir() and (path / "resolved_config.json").is_file() and "_smoke" not in path.parts)
        found[experiment] = matches[-1] if matches else None
    return found


def write_config_diffs(job: dict, run_dir: Path) -> None:
    """Config differences of this run against the master template and the nearest historical references (same frequency)."""
    mine = read_json(run_dir / "resolved_config.json")
    if not mine:
        return
    payload = {"run_id": job["run_id"], "group": job["group"], "dataset_id": job["dataset_id"],
               "against_master_template": {"path": MASTER_CONFIG.as_posix(), "diff": _diff(read_json(MASTER_CONFIG), mine)},
               "against_references": {}}
    for experiment, path in reference_runs(job).items():
        payload["against_references"][experiment] = (
            {"run_dir": None, "diff": None, "note": "no finished run found for this frequency"} if path is None
            else {"run_dir": path.as_posix(), "diff": _diff(read_json(path / "resolved_config.json"), mine)})
    atomic_write(run_dir / "config_diff.json", payload)
    atomic_write(OPS / "config_diffs" / f"{label(job)}.json", payload)
    job["config_diff_written"] = True


def last_epoch(job: dict) -> int | None:
    log = job.get("train_log")
    if not log or not Path(log).is_file():
        return None
    epoch = None
    with Path(log).open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 40000))
        for line in handle.read().decode("utf-8", "replace").splitlines():
            if "] AllSpC2All p5_p15 epoch=" in line:
                try:
                    epoch = int(line.split("epoch=")[1].split()[0])
                except ValueError:
                    pass
    return epoch


def check_first_step(job: dict) -> None:
    """Record the first formal batch once the run has written it; also export the config differences."""
    if job.get("train_status") != RUNNING:
        return
    run_dir = locate_run(job)
    if run_dir is not None and not job.get("config_diff_written"):
        try:
            write_config_diffs(job, run_dir)
        except Exception as exc:  # noqa: BLE001
            log_line(f"config diff failed {label(job)}: {exc}")
    if job.get("first_step") in {"accepted", "failed"}:
        return
    log_path = job.get("train_log")
    if not log_path or not Path(log_path).is_file() or run_dir is None:
        return
    spec = group_of(job["group"])
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    first = read_json(run_dir / "monitoring" / spec["monitor_dir"] / "first_batch.json")
    marker = [line for line in text.splitlines() if "first_step loss=" in line]
    update = first.get("nid_displacement_norm_after_first_step") if job["group"] == "B" else True
    if not first or not marker or update is None:
        return
    detail = {"checked_at": now(), "first_step_line": marker[-1], "first_batch": first,
              "gpu": job.get("gpu"), "gpu_uuid": job.get("gpu_uuid"), "pid": job.get("pid"), "cpus": job.get("cpus")}
    problems = []
    loss = first.get("loss")
    if not isinstance(loss, (int, float)) or loss != loss or abs(loss) == float("inf"):
        problems.append("loss is not finite")
    if job["group"] == "A" and (not first.get("hit_rows") or not first.get("in_optimizer_decay_group")):
        problems.append("table not hit or not in the optimizer")
    if job["group"] == "B":
        if first.get("zero_segment_max_abs_at_first_T_input") != 0.0:
            problems.append("zero segment is not zero at the T input")
        if not first.get("nid_grad_norm_pre_clip"):
            problems.append("NID table has no gradient")
    try:
        cards = J.query_gpus()
        detail["gpu_memory_used_mib_at_first_step"] = cards[int(job["gpu"])]["memory_used"]
    except Exception as exc:  # noqa: BLE001
        detail["gpu_memory_error"] = str(exc)
    job["first_step"] = "failed" if problems else "accepted"
    job["first_step_detail"] = {"status": job["first_step"], "problems": problems, "loss": loss,
                                "gpu_memory_used": detail.get("gpu_memory_used_mib_at_first_step")}
    detail["problems"] = problems
    atomic_write(OPS / "acceptance" / f"{label(job)}_first_step.json", detail)
    log_line(f"first step {job['first_step']} {job['job_key']} loss={loss} gpu={job.get('gpu')} problems={problems}")


def progress_text(job: dict) -> str:
    if job["train_status"] == "completed":
        return "completed"
    if job["train_status"] in WAITING:
        return "queued"
    if job["train_status"] == "failed":
        return "failed"
    epoch = last_epoch(job)
    if epoch is not None:
        return f"epoch {epoch + 1} finished"
    if job.get("first_step") in {"accepted", "failed"}:
        return "optimizer steps running (first step logged)"
    return "loading data (no optimizer step yet)"


# ------------------------------------------------------------------ audit planning
_planner = {"module": None, "mtime": None}


def planner():
    path = AUDIT_DIR / "plan.py"
    if not path.is_file():
        return None
    stamp = path.stat().st_mtime
    try:
        if _planner["module"] is None:
            _planner["module"] = importlib.import_module(f"{AUDIT_PACKAGE}.plan")
        elif _planner["mtime"] != stamp:
            _planner["module"] = importlib.reload(_planner["module"])
        _planner["mtime"] = stamp
    except Exception as exc:  # noqa: BLE001
        log_line(f"audit planner import failed: {exc}")
        return None
    return _planner["module"]


def refresh_tasks(state: dict) -> None:
    module = planner()
    if module is None:
        return
    known = {task["key"]: task for task in state["tasks"]}
    for job in state["jobs"]:
        if job["train_status"] != "completed":
            continue
        try:
            planned = module.plan(dict(job), AUDIT_DATA.as_posix(), PYTHON)
        except Exception as exc:  # noqa: BLE001
            log_line(f"audit plan failed for {label(job)}: {exc}")
            continue
        for item in planned:
            current = known.get(item["key"])
            if current is None:
                current = {**item, "status": "queued", "attempt": 0, "pid": None, "gpu": None, "gpu_uuid": None,
                           "wait_reason": None, "log": None, "exit_code": None, "failure_reason": None,
                           "start_time": None, "end_time": None, "frequency": job["frequency"], "group": job["group"],
                           "cpus_leased": None}
                state["tasks"].append(current)
                known[item["key"]] = current
            else:
                current.update({k: item[k] for k in ("argv", "needs_tasks", "marker", "stage", "kind", "cpus", "mem_gib")
                                if k in item})
            if current["status"] in {"queued", "retry_queued", "blocked"} and marker_done(current):
                current["status"] = "completed"
                current["wait_reason"] = None


def marker_done(task: dict) -> bool:
    return read_json(Path(task["marker"])).get("status") == "complete"


def task_log_path(task: dict) -> Path:
    safe = task["key"].replace("|", "__").replace("/", "_")
    return OPS / "logs" / "audit" / f"{safe}.log"


def dependency_state(task: dict, state: dict) -> tuple[str, str]:
    by_key = {t["key"]: t for t in state["tasks"]}
    for key in task.get("needs_tasks") or []:
        other = by_key.get(key)
        if other is None:
            return "blocked", f"waiting for {key} to be planned"
        if other["status"] == "failed":
            return "failed", f"dependency {key} failed"
        if other["status"] != "completed":
            return "blocked", f"waiting for {key} ({other['status']})"
    return "ready", ""


def finish_task(task: dict, code: int | None) -> None:
    BUDGET.release(f"audit:{task['key']}")
    task["exit_code"] = None if code is None else int(code)
    task["pid"], gpu = None, task.get("gpu")
    task["gpu"], task["cpus_leased"] = None, None
    task["end_time"] = now()
    if marker_done(task):
        task["status"] = "completed"
        task["failure_reason"] = None
        log_line(f"audit completed {task['key']}")
        return
    task["failure_reason"] = f"exit={code}; marker not complete (gpu was {gpu})"
    task["status"] = "retry_queued" if int(task["attempt"]) < MAX_ATTEMPTS else "failed"
    log_line(f"audit {task['status']} {task['key']} {task['failure_reason']}")


def counts(state: dict) -> dict:
    running_tasks = [t for t in state["tasks"] if t["status"] == RUNNING]
    return {
        "train": sum(1 for j in state["jobs"] if j["train_status"] == RUNNING),
        "gpu_audit": sum(1 for t in running_tasks if t["kind"] == "gpu"),
        "cpu_audit": sum(1 for t in running_tasks if t["kind"] == "cpu"),
        "by_stage": {stage: sum(1 for t in running_tasks if t["stage"] == stage)
                     for stage in sorted({t["stage"] for t in state["tasks"]})},
    }


def write_status(state: dict, extra: dict, resources: dict) -> None:
    rows = []
    for job in state["jobs"]:
        row = {k: job.get(k) for k in (
            "group", "group_name", "frequency", "dataset_id", "experiment_id", "monitor_enabled", "train_status", "gpu",
            "gpu_uuid", "pid", "cpus", "train_attempt", "run_id", "run_directory", "wait_reason", "failure_reason",
            "first_step", "first_step_detail", "completion", "selected_checkpoint_sha256")}
        row["progress"] = progress_text(job)
        rows.append(row)
    summary: dict = {}
    for task in state["tasks"]:
        summary.setdefault(task["stage"], {}).setdefault(task["status"], 0)
        summary[task["stage"]][task["status"]] += 1
    atomic_write(OPS / "status.json", {"updated_at": now(), "jobs": rows, "audit_summary": summary,
                                       "cpu": {k: resources.get(k) for k in (
                                           "budget", "pool", "allocated_cpus", "allocated_by_kind", "peak",
                                           "total_process_threads_now", "affinity_violations")},
                                       **extra})


def save_state(state: dict, allowed: list[int], extra: dict) -> None:
    atomic_write(OPS / "state.json", {
        "gpus": allowed, "jobs": J.public(state["jobs"]), "tasks": J.public(state["tasks"]),
        "updated_at": now(), **extra,
    })


def maybe_report(state: dict) -> None:
    if not all(j["train_status"] == "completed" for j in state["jobs"]):
        return
    module = planner()
    if module is None or not hasattr(module, "report_command"):
        return
    if any(t["status"] not in {"completed", "failed"} for t in state["tasks"]):
        return
    pid_path = OPS / "report.pid"
    if pid_path.is_file() and J.pid_alive(pid_path.read_text(encoding="utf-8").strip() or 0):
        return
    marker = AUDIT_DATA / "markers" / "report.done.json"
    if read_json(marker).get("status") == "complete":
        return
    cpus = BUDGET.acquire("audit:report", int(limits()["light_cpus"]) + 1, "report")
    if cpus is None:
        return
    global PENDING_CPUS
    PENDING_CPUS = cpus
    try:
        process, _handle = J.spawn(module.report_command(AUDIT_DATA.as_posix(), PYTHON),
                                   OPS / "logs" / "audit" / "report.log", None, nice=5)
    finally:
        PENDING_CPUS = None
    BUDGET.bind("audit:report", int(process.pid))
    pid_path.write_text(str(process.pid), encoding="utf-8")
    log_line(f"started report pid={process.pid} cpus={cpus}")


def write_launch_artifacts() -> None:
    def run(*argv: str) -> str:
        return subprocess.run(argv, cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=False).stdout

    path = OPS / "launch"
    path.mkdir(parents=True, exist_ok=True)
    (path / "code_head.txt").write_text(run("git", "rev-parse", "HEAD"), encoding="utf-8")
    (path / "git_status_at_launch.txt").write_text(run("git", "status", "--short"), encoding="utf-8")
    (path / "code_diff_at_launch.patch").write_text(run("git", "diff", "HEAD"), encoding="utf-8")
    (path / "config_sha256.txt").write_text(
        "".join(f"{J.sha256_file(spec['config'])}  {spec['config'].as_posix()}\n" for spec in GROUPS), encoding="utf-8")


def adopt(state: dict) -> None:
    """After a restart: match each running job and task to its PID, start time and CPU lease, else reclaim."""
    for job in state["jobs"]:
        if job["train_status"] != RUNNING:
            continue
        pid, ticks = job.get("pid"), job.get("start_ticks")
        alive = J.pid_alive(pid) and (ticks is None or J.proc_start_ticks(int(pid)) == ticks)
        if not alive:
            note_train_finished(job, job.get("exit_code"))
            continue
        lease = BUDGET.lease(f"train:{label(job)}")
        affinity = sorted(os.sched_getaffinity(int(pid)))
        if lease is None:
            log_line(f"adopt training {job['job_key']} pid={pid}: no lease on record, claiming actual affinity {affinity}")
            granted = BUDGET.acquire(f"train:{label(job)}", len(affinity), "train", job.get("gpu"))
            if granted is not None:
                BUDGET.bind(f"train:{label(job)}", int(pid))
        elif set(affinity) != set(lease["cpus"]):
            log_line(f"adopt training {job['job_key']} pid={pid}: affinity {affinity} differs from lease {lease['cpus']}")
        else:
            log_line(f"adopt training {job['job_key']} pid={pid} gpu={job['gpu']} uuid={job.get('gpu_uuid')} cpus={affinity}")
    for task in state["tasks"]:
        if task["status"] != RUNNING:
            continue
        pid = task.get("pid")
        if not J.pid_alive(pid):
            finish_task(task, None)
        else:
            log_line(f"adopt audit {task['key']} pid={pid} gpu={task.get('gpu')}")


def main() -> int:
    global BUDGET
    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another RoadTOD32/NID32 scheduler holds the lock", file=sys.stderr)
        return 1
    if not (OPS / "limits.json").is_file():
        atomic_write(OPS / "limits.json", DEFAULT_LIMITS)
    current = limits()
    BUDGET = CpuBudget(current["cpu_budget"])
    scheduler_cpus = BUDGET.pin_self("scheduler", int(current["scheduler_cpus"]))
    state = load_state(allowed)
    atomic_write(OPS / "plan.json", {"jobs": build_jobs(), "gpus": allowed, "exclusive_gpu": True, "limits": current,
                                     "cpu_pool": BUDGET.pool, "scheduler_cpus": scheduler_cpus})
    write_launch_artifacts()
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    my_start = J.proc_start_ticks(os.getpid())
    running_handles: dict[str, tuple] = {}
    adopt(state)
    last_limits = None
    log_line(f"scheduler pid={os.getpid()} jobs={len(state['jobs'])} gpus={allowed} cpu_pool={BUDGET.pool} "
             f"scheduler_cpus={scheduler_cpus} limits={json.dumps(current)}")
    while True:
        current = limits()
        BUDGET.set_budget(current["cpu_budget"])
        if current != last_limits:
            log_line(f"effective limits {json.dumps(current)}")
            atomic_write(OPS / "effective_limits.json", {"updated_at": now(), **current})
            last_limits = current
        if (OPS / "STOP_FORCE").is_file():
            log_line("STOP_FORCE present; stopping this queue's processes")
            for item in list(state["jobs"]) + list(state["tasks"]):
                status = item.get("train_status", item.get("status"))
                if status == RUNNING and item.get("pid"):
                    J.stop_own_process(int(item["pid"]))
                    if "train_status" in item:
                        item["train_status"] = "queued"
                    else:
                        item["status"] = "retry_queued"
                    item["pid"], item["gpu"] = None, None
            save_state(state, allowed, {})
            return 0
        try:
            cards = J.query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        for job in state["jobs"]:
            if job["train_status"] != RUNNING:
                continue
            entry = running_handles.get(job["job_key"])
            if entry is not None:
                code = entry[0].poll()
                if code is None:
                    continue
                entry[1].close()
                running_handles.pop(job["job_key"], None)
                note_train_finished(job, int(code))
            elif not J.pid_alive(job.get("pid")):
                note_train_finished(job, None)
        for task in state["tasks"]:
            if task["status"] != RUNNING:
                continue
            entry = running_handles.get(task["key"])
            if entry is not None:
                code = entry[0].poll()
                if code is None:
                    continue
                entry[1].close()
                running_handles.pop(task["key"], None)
                finish_task(task, int(code))
            elif not J.pid_alive(task.get("pid")):
                finish_task(task, None)
        for job in state["jobs"]:
            check_first_step(job)
            if job["train_status"] == "retry_queued":
                prepare_retry(job)
        for task in state["tasks"]:
            if task["status"] == "retry_queued":
                task["wait_reason"] = "retry after a failed attempt"
        refresh_tasks(state)
        stop = (OPS / "STOP").is_file()
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(item["gpu"]) for item in list(state["jobs"]) + list(state["tasks"])
                        if item.get("gpu") is not None and item.get("train_status", item.get("status")) == RUNNING)
        used = counts(state)
        hold, _waiting = J.older_queue_hold(my_start)
        memory = J.available_gib()
        # 1) trainings first
        if not stop:
            for job in state["jobs"]:
                if job["train_status"] not in WAITING:
                    continue
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    job["wait_reason"] = f"no idle GPU among {allowed}: compute pids " + json.dumps(
                        {i: sorted(cards[i]["pids"]) for i in allowed if i in cards and cards[i]["pids"]})
                    continue
                if hold is not None:
                    job["wait_reason"] = hold
                    continue
                if memory < current["min_available_gib"]:
                    job["wait_reason"] = f"available memory {memory:.0f} GiB < {current['min_available_gib']}"
                    continue
                gpu = free[0]
                job["train_attempt"] = int(job["train_attempt"]) + 1
                job["command"] = train_command(job)
                job["train_log"] = (OPS / "logs" / f"train_{label(job)}_{job['train_attempt']}.log").as_posix()
                result, cpus = with_lease(
                    f"train:{label(job)}", current["train_cpus"], "train", gpu,
                    lambda: J.launch_on_gpu(job, gpu, cards, job["command"], Path(job["train_log"]), job["job_key"], my_start))
                if cpus is None:
                    job["train_attempt"] = int(job["train_attempt"]) - 1
                    job["wait_reason"] = f"cpu budget: {current['train_cpus']} CPUs not available"
                    continue
                if result is None or result == "withdrawn":
                    job["train_attempt"] = int(job["train_attempt"]) - 1
                    occupied.add(gpu)
                    continue
                process, handle = result
                running_handles[job["job_key"]] = (process, handle)
                job.update({"train_status": RUNNING, "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"], "pid": int(process.pid),
                            "start_ticks": J.proc_start_ticks(int(process.pid)), "cpus": cpus,
                            "wait_reason": None, "start_time": job["start_time"] or now(), "first_step": "not_started"})
                occupied.add(gpu)
                used["train"] += 1
                with (OPS / "commands.jsonl").open("a", encoding="utf-8") as handle_out:
                    handle_out.write(json.dumps({"time": now(), "job_key": job["job_key"], "run_id": job["run_id"],
                                                 "gpu": gpu, "gpu_uuid": cards[gpu]["uuid"], "cpus": cpus,
                                                 "argv": job["command"]}, ensure_ascii=False) + "\n")
                log_line(f"started training {label(job)} gpu={gpu} uuid={cards[gpu]['uuid']} pid={process.pid} cpus={cpus} "
                         f"run_id={job['run_id']} argv={json.dumps(job['command'])}")
        # 2) audit work items
        training_waiting = any(j["train_status"] in WAITING for j in state["jobs"])
        for task in state["tasks"]:
            if task["status"] in {"completed", "failed", RUNNING}:
                continue
            dependency, why = dependency_state(task, state)
            if dependency == "failed":
                task["status"], task["failure_reason"] = "failed", why
                continue
            if dependency == "blocked":
                task["status"], task["wait_reason"] = "blocked", why
                continue
            if task["status"] == "blocked":
                task["status"] = "queued"
            if stop:
                task["wait_reason"] = "paused by STOP"
                continue
            if memory < max(current["min_available_gib"], int(task.get("mem_gib", 0))):
                task["wait_reason"] = f"available memory {memory:.0f} GiB too low"
                continue
            want = int(task.get("cpus") or (current["gpu_audit_cpus"] if task["kind"] == "gpu" else current["heavy_cpu_cpus"]))
            owner = f"audit:{task['key']}"
            if task["kind"] == "cpu":
                result, cpus = with_lease(owner, want, "cpu_audit", None,
                                          lambda: J.spawn(task["argv"], task_log_path(task), None, nice=5))
                if cpus is None:
                    task["wait_reason"] = f"cpu budget: {want} CPUs not available"
                    continue
                process, handle = result
                gpu = None
            else:
                if training_waiting:
                    task["wait_reason"] = "a training is still waiting for a card"
                    continue
                free = [index for index in allowed if index in cards and index not in occupied]
                if not free:
                    task["wait_reason"] = "no idle GPU"
                    continue
                if hold is not None:
                    task["wait_reason"] = hold
                    continue
                gpu = free[0]
                result, cpus = with_lease(owner, want, "gpu_audit", gpu,
                                          lambda: J.launch_on_gpu(task, gpu, cards, task["argv"], task_log_path(task),
                                                                  task["key"], my_start))
                if cpus is None:
                    task["wait_reason"] = f"cpu budget: {want} CPUs not available"
                    continue
                if result is None or result == "withdrawn":
                    occupied.add(gpu)
                    continue
                process, handle = result
                task["gpu_uuid"] = cards[gpu]["uuid"]
                occupied.add(gpu)
            task["log"] = task_log_path(task).as_posix()
            running_handles[task["key"]] = (process, handle)
            task.update({"status": RUNNING, "pid": int(process.pid), "gpu": gpu, "attempt": int(task["attempt"]) + 1,
                         "start_time": now(), "wait_reason": None, "cpus_leased": cpus})
            used["gpu_audit" if task["kind"] == "gpu" else "cpu_audit"] += 1
            log_line(f"started audit {task['key']} kind={task['kind']} gpu={gpu} pid={process.pid} cpus={cpus}")
        maybe_report(state)
        resources = BUDGET.observe({})
        extra = {"limits": current, "stop": stop, "older_queue_hold": hold, "counts": used,
                 "available_memory_gib": round(memory, 1)}
        save_state(state, allowed, extra)
        write_status(state, extra, resources)
        done = all(j["train_status"] in {"completed", "failed"} for j in state["jobs"]) and all(
            t["status"] in {"completed", "failed"} for t in state["tasks"])
        if done and read_json(AUDIT_DATA / "markers" / "report.done.json").get("status") == "complete":
            log_line("queue drained")
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
