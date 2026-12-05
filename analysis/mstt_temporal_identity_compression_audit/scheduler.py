"""CPU-aware persistent process pool for the frozen replays.

One subprocess per job (clean memory, no shared torch state). Worker count follows the machine: new workers
start only while measured CPU use plus the threads of recently started workers stays below ``cpu_fraction`` of
the logical cores and memory stays above the reserve. Running workers are never killed for load.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

from analysis.mstt_temporal_identity_compression_audit.common import CODE, atomic_json, read_json, sub

RAMP_SECONDS = 75.0
LAUNCH_COOLDOWN = 6.0


class Governor:
    def __init__(self, threads: int, cpu_fraction: float, max_workers: int, memory_reserve_gb: float, per_worker_gb: float) -> None:
        self.threads = threads
        self.logical = psutil.cpu_count(logical=True) or 1
        self.physical = psutil.cpu_count(logical=False) or self.logical
        self.cpu_fraction = cpu_fraction
        self.max_workers = max_workers
        self.memory_reserve = memory_reserve_gb * 2**30
        self.per_worker = per_worker_gb * 2**30
        self.last_launch = 0.0
        psutil.cpu_percent(interval=None)

    def snapshot(self, workers: list["Worker"]) -> dict[str, Any]:
        busy = psutil.cpu_percent(interval=None) / 100.0 * self.logical
        load1 = os.getloadavg()[0]
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        now = time.time()
        ramping = sum(self.threads for w in workers if now - w.started < RAMP_SECONDS)
        rss = 0
        cpu_ours = 0.0
        for worker in workers:
            try:
                info = worker.proc_info()
                rss += info[0]
                cpu_ours += info[1]
            except psutil.Error:
                pass
        return {"time": now, "busy_cores": busy, "load1": load1, "available_gb": memory.available / 2**30, "swap_used_gb": swap.used / 2**30,
                "workers": len(workers), "ramping_threads": ramping, "worker_rss_gb": rss / 2**30, "worker_cpu_cores": cpu_ours / 100.0}

    def may_launch(self, snap: dict[str, Any]) -> bool:
        if snap["workers"] >= self.max_workers or time.time() - self.last_launch < LAUNCH_COOLDOWN:
            return False
        budget = self.cpu_fraction * self.logical
        demand = max(snap["busy_cores"], 0.0) + snap["ramping_threads"] * 0.6 + self.threads * 0.8
        if demand > budget:
            return False
        if snap["available_gb"] * 2**30 - self.per_worker < self.memory_reserve:
            return False
        if snap["swap_used_gb"] > 8.0 and snap["available_gb"] < 200:
            return False
        return True


class Worker:
    def __init__(self, job: dict[str, Any], job_file: Path, process: subprocess.Popen, log: Path) -> None:
        self.job, self.job_file, self.process, self.log = job, job_file, process, log
        self.started = time.time()
        self.peak_rss = 0
        try:
            self._ps = psutil.Process(process.pid)
            self._ps.cpu_percent(interval=None)
        except psutil.Error:
            self._ps = None

    def proc_info(self) -> tuple[int, float]:
        if self._ps is None:
            return 0, 0.0
        rss = self._ps.memory_info().rss
        self.peak_rss = max(self.peak_rss, rss)
        return rss, self._ps.cpu_percent(interval=None)

    def keys(self) -> set:
        job = self.job
        return {(job["model_key"], job["split"], job["seed"], job["window"], c) for c in job["candidates"]}


class AdoptedProcess:
    """A replay worker started by an earlier orchestrator instance: watched through psutil, exit code recovered from its outcome file."""

    def __init__(self, process: "psutil.Process") -> None:
        self.process = process
        self.pid = process.pid

    def poll(self) -> int | None:
        try:
            if self.process.is_running() and self.process.status() != psutil.STATUS_ZOMBIE:
                return None
        except psutil.Error:
            pass
        return 0


class Pool:
    def __init__(self, governor: Governor) -> None:
        self.governor = governor
        self.workers: list[Worker] = []
        self.dead: set = set()
        self.attempts: dict[tuple, int] = {}
        self.finished = 0
        self.failed = 0
        self.state_dir = sub("state")
        self.job_dir = sub("state", "jobs")
        self.log_dir = sub("logs", "replay")
        self.resource_log = sub("logs") / "resource_log.csv"
        self.counter = 0

    def adopt(self) -> int:
        """Take over replay workers that outlive a previous orchestrator so their cids are not launched twice."""
        known = {w.process.pid for w in self.workers}
        adopted = 0
        for process in psutil.process_iter(["pid", "cmdline", "username"]):
            try:
                cmd = process.info["cmdline"] or []
                if process.info["pid"] in known or "analysis.mstt_temporal_identity_compression_audit.frozen_replay" not in cmd or "--job" not in cmd:
                    continue
                job_file = Path(cmd[cmd.index("--job") + 1])
                job = read_json(job_file)
                if job is None:
                    continue
                worker = Worker(job, job_file, AdoptedProcess(process), self.log_dir / (job_file.stem + ".log"))
                worker.started = process.create_time()
                self.workers.append(worker)
                adopted += 1
            except (psutil.Error, ValueError, IndexError):
                continue
        return adopted

    def inflight(self) -> set:
        out: set = set()
        for worker in self.workers:
            out |= worker.keys()
        return out

    def launch(self, job: dict[str, Any]) -> None:
        self.counter += 1
        stamp = f"{int(time.time())}_{os.getpid()}_{self.counter}"
        job_file = self.job_dir / f"{stamp}.json"
        atomic_json(job_file, job)
        log = self.log_dir / f"{stamp}.log"
        env = dict(os.environ)
        env.update({"CUDA_VISIBLE_DEVICES": "", "KMP_BLOCKTIME": "0", "OMP_WAIT_POLICY": "PASSIVE", "PYTHONUNBUFFERED": "1"})
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[name] = str(self.governor.threads)
        with open(log, "ab") as handle:
            process = subprocess.Popen(
                [sys.executable, "-m", "analysis.mstt_temporal_identity_compression_audit.frozen_replay", "--job", str(job_file),
                 "--threads", str(self.governor.threads)],
                cwd=CODE, env=env, stdout=handle, stderr=subprocess.STDOUT, preexec_fn=lambda: os.nice(10))
        self.workers.append(Worker(job, job_file, process, log))
        self.governor.last_launch = time.time()

    def reap(self) -> list[dict[str, Any]]:
        events = []
        for worker in list(self.workers):
            code = worker.process.poll()
            if code is None:
                continue
            self.workers.remove(worker)
            outcome = read_json(worker.job_file.with_suffix(".outcome.json"))
            ok = code == 0 and outcome is not None and not outcome.get("failures")
            if ok:
                self.finished += 1
            else:
                self.failed += 1
                for key in worker.keys():
                    self.attempts[key] = self.attempts.get(key, 0) + 1
                    if self.attempts[key] >= 2:
                        self.dead.add(key)
                with open(self.state_dir / "failures.jsonl", "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"time": time.time(), "exit_code": code, "job": worker.job, "log": str(worker.log),
                                             "failures": (outcome or {}).get("failures", [])}, ensure_ascii=False) + "\n")
            events.append({"ok": ok, "exit": code, "seconds": time.time() - worker.started, "peak_rss_gb": worker.peak_rss / 2**30,
                           "model_key": worker.job["model_key"], "phase": worker.job["phase"]})
            if ok:
                for suffix in (".json", ".outcome.json"):
                    try:
                        worker.job_file.with_suffix(suffix).unlink()
                    except OSError:
                        pass
        return events

    def log_resources(self, snap: dict[str, Any]) -> None:
        new = not self.resource_log.exists()
        with open(self.resource_log, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["time", "workers", "busy_cores", "load1", "available_gb", "swap_used_gb", "worker_rss_gb", "worker_cpu_cores", "finished", "failed"])
            writer.writerow([f"{snap['time']:.0f}", snap["workers"], f"{snap['busy_cores']:.1f}", f"{snap['load1']:.1f}", f"{snap['available_gb']:.1f}",
                             f"{snap['swap_used_gb']:.2f}", f"{snap['worker_rss_gb']:.1f}", f"{snap['worker_cpu_cores']:.1f}", self.finished, self.failed])
