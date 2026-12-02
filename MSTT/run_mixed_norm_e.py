"""Independent poller for MSTT mixed-normalization experiment E.

Polls physical GPU indexes 0, 1, 2, and 3 only. A card is free when nvidia-smi
lists no compute process on it. One task uses one card. This process does not
signal, stop, or schedule baseline jobs, and it does not look at GPU 4-7.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import new_run_id, xuancheng26_model_results_3s_dir

EXPERIMENT = "state_aux_gate_d128_projected_all_train_sampling43_mixed_norm_e_monitor"
GPU_INDEXES = (0, 1, 2, 3)
DATASETS = (
    "variable_30min_p5_p15",
    "variable_1h_p5_p15",
    "variable_2h_p5_p15",
    "variable_day_p5_p15",
)
POLL_SECONDS = 15
MAX_ATTEMPTS = 2
OPS = xuancheng26_model_results_3s_dir("MSTT").parent / "operations" / EXPERIMENT
CONFIG = PROJECT_ROOT / "MSTT" / "configs" / "all_sp_c_state_aux_gate_d128_projected_mixed_norm_e.json"
PYTHON = os.environ.get("TRAFFICFLOW_PYTHON", sys.executable)


def query_pids() -> dict[int, set[int]]:
    """Map a physical GPU index to compute-process pids. A failed query is not an empty card."""
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    pids: dict[int, set[int]] = {}
    uuid_to_index: dict[str, int] = {}
    for line in listed.stdout.splitlines():
        if not line.strip():
            continue
        index_text, uuid = [part.strip() for part in line.split(",", 1)]
        index = int(index_text)
        uuid_to_index[uuid] = index
        pids.setdefault(index, set())
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid_text = [part.strip() for part in line.split(",", 1)]
        if uuid not in uuid_to_index:
            raise RuntimeError(f"compute process on unknown GPU {uuid}")
        pids.setdefault(uuid_to_index[uuid], set()).add(int(pid_text))
    return pids


def query_occupied() -> set[int]:
    return {index for index, pids in query_pids().items() if pids}


def empty_state() -> dict:
    jobs = {}
    for dataset_id in DATASETS:
        jobs[dataset_id] = {
            "dataset_id": dataset_id,
            "run_id": new_run_id("MSTT", dataset_id),
            "status": "pending",
            "gpu": None,
            "pid": None,
            "attempts": 0,
            "exit_code": None,
        }
    return {"experiment_id": EXPERIMENT, "gpus": list(GPU_INDEXES), "jobs": jobs}


def load_state() -> dict:
    path = OPS / "state.json"
    if not path.is_file():
        return empty_state()
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state: dict) -> None:
    OPS.mkdir(parents=True, exist_ok=True)
    temporary = OPS / f".state.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, OPS / "state.json")


def pid_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def launch(job: dict, gpu: int) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job['dataset_id']}.log"
    command = [
        PYTHON,
        str(PROJECT_ROOT / "MSTT" / "train.py"),
        "--config",
        str(CONFIG),
        "--task",
        "AllSpC2All",
        "--penetration",
        "p5_p15",
        "--dataset-id",
        job["dataset_id"],
        "--train-sampling-seed",
        "43",
        "--experiment-id",
        EXPERIMENT,
        "--monitor-level",
        "4",
        "--embedding-dropout-scope",
        "base",
        "--input-normalization-mode",
        "mixed_sqrt_log_zscore",
        "--run-id",
        job["run_id"],
        "--device",
        "cuda:0",
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["MSTT_NUM_THREADS"] = "8"
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "8"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] gpu={gpu} cmd={' '.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(command, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
    job["_handle"] = handle
    return process


def reclaim_finished(state: dict, running: dict[str, subprocess.Popen]) -> None:
    for dataset_id, process in list(running.items()):
        code = process.poll()
        if code is None:
            continue
        job = state["jobs"][dataset_id]
        handle = job.pop("_handle", None)
        if handle is not None:
            handle.close()
        job["exit_code"] = int(code)
        job["pid"] = None
        job["gpu"] = None
        if code == 0:
            job["status"] = "completed"
            print(f"[mixed-norm-e] completed {dataset_id}", flush=True)
        else:
            job["status"] = "failed"
            print(f"[mixed-norm-e] failed {dataset_id} exit={code} attempts={job['attempts']}", flush=True)
        del running[dataset_id]


def maybe_retry(state: dict) -> None:
    for job in state["jobs"].values():
        if job["status"] == "failed" and int(job["attempts"]) < MAX_ATTEMPTS and not pid_alive(job.get("pid")):
            job["status"] = "pending"
            print(f"[mixed-norm-e] retry {job['dataset_id']} attempt {int(job['attempts']) + 1}", flush=True)


def main() -> int:
    OPS.mkdir(parents=True, exist_ok=True)
    state = load_state()
    for dataset_id in DATASETS:
        state["jobs"].setdefault(dataset_id, empty_state()["jobs"][dataset_id])
    running: dict[str, subprocess.Popen] = {}
    adopted: dict[str, int] = {}
    for job in state["jobs"].values():
        if job["status"] == "running" and pid_alive(job.get("pid")):
            adopted[job["dataset_id"]] = int(job["pid"])
            print(f"[mixed-norm-e] {job['dataset_id']} already running pid={job['pid']} gpu={job['gpu']}", flush=True)
        elif job["status"] == "running":
            job["status"] = "pending"
            job["pid"] = None
            job["gpu"] = None
    save_state(state)
    while True:
        for dataset_id, pid in list(adopted.items()):
            if pid_alive(pid):
                continue
            job = state["jobs"][dataset_id]
            job["status"] = "pending"
            job["pid"] = None
            job["gpu"] = None
            del adopted[dataset_id]
            print(f"[mixed-norm-e] adopted process {pid} for {dataset_id} exited; resume or skip on next launch", flush=True)
        reclaim_finished(state, running)
        maybe_retry(state)
        pending = [job for job in state["jobs"].values() if job["status"] == "pending"]
        active = [job for job in state["jobs"].values() if job["status"] == "running"]
        if not pending and not active and not running:
            save_state(state)
            failed = [job["dataset_id"] for job in state["jobs"].values() if job["status"] != "completed"]
            print(f"[mixed-norm-e] stopped failed={failed or 'none'}", flush=True)
            return 1 if failed else 0
        used = {int(job["gpu"]) for job in state["jobs"].values() if job["status"] == "running" and job.get("gpu") is not None}
        free: list[int] = []
        if pending:
            try:
                occupied = query_occupied()
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                print(f"[mixed-norm-e] GPU query failed: {exc}", flush=True)
                occupied = set(GPU_INDEXES)
            free = [gpu for gpu in GPU_INDEXES if gpu not in occupied and gpu not in used]
        print(
            f"[mixed-norm-e] poll pending={len(pending)} running={len(active)} free={free} occupied_ours={sorted(used)}",
            flush=True,
        )
        if pending:
            for gpu in list(free):
                if not pending:
                    break
                job = pending.pop(0)
                process = launch(job, gpu)
                job["status"] = "running"
                job["gpu"] = gpu
                job["pid"] = int(process.pid)
                job["attempts"] = int(job["attempts"]) + 1
                running[job["dataset_id"]] = process
                print(f"[mixed-norm-e] started {job['dataset_id']} gpu={gpu} pid={process.pid}", flush=True)
                time.sleep(3)
                try:
                    others = query_pids().get(gpu, set()) - {int(process.pid)}
                except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                    others = set()
                    print(f"[mixed-norm-e] post-launch GPU query failed: {exc}", flush=True)
                if others:
                    print(
                        f"[mixed-norm-e] GPU {gpu} also has pids {sorted(others)}; stopping our job so the other process keeps the card",
                        flush=True,
                    )
                    process.terminate()
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=20)
                    handle = job.pop("_handle", None)
                    if handle is not None:
                        handle.close()
                    job["status"] = "pending"
                    job["pid"] = None
                    job["gpu"] = None
                    job["attempts"] = max(0, int(job["attempts"]) - 1)
                    del running[job["dataset_id"]]
        persisted = {key: value for key, value in state.items() if key != "jobs"}
        persisted["jobs"] = {
            name: {key: value for key, value in job.items() if key != "_handle"}
            for name, job in state["jobs"].items()
        }
        save_state(persisted)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
