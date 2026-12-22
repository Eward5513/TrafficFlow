"""Train Adaptive32 with SwiGLU hidden width 256 on the four p5_p15 frequencies.

This queue is separate from the road-class, IO-gate, forecast, and p5_p35
schedulers. It does not read, rewrite, or signal their state. A job starts
only on a GPU whose compute-process list is empty, and that list is checked
again immediately before the process is created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root, new_run_id, output_root  # noqa: E402
from task_runtime import LazyPath, scheduler_dir  # noqa: E402

OPS = LazyPath(lambda: scheduler_dir("mstt_ad32_ffn256"))
PYTHON = sys.executable
CONFIG = PROJECT_ROOT / "MSTT/configs/ffn_capacity/adaptive32_ffn256.json"
BASELINE = PROJECT_ROOT / "MSTT/configs/adaptive_capacity_heterogeneity/adaptive32.json"
EXPERIMENT = "state_aux_gate_adaptive32_ffn256_projected_all_monitor"
BASELINE_EXPERIMENT = "state_aux_gate_adaptive32_projected_all_monitor"
DATASETS = (
    ("30min", "variable_30min_p5_p15"),
    ("1h", "variable_1h_p5_p15"),
    ("2h", "variable_2h_p5_p15"),
    ("day", "variable_day_p5_p15"),
)
EXPECTED_TOTAL = 722_176
EXPECTED_FFN = 73_728
BASELINE_TOTAL = 699_136
BASELINE_FFN = 50_688


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_jobs() -> list[dict]:
    digest = sha256_file(CONFIG)
    jobs = []
    for frequency, dataset_id in DATASETS:
        jobs.append(
            {
                "job_key": f"{EXPERIMENT}|{dataset_id}|42|42",
                "frequency": frequency,
                "dataset_id": dataset_id,
                "experiment_id": EXPERIMENT,
                "config": CONFIG.as_posix(),
                "config_sha256": digest,
                "model_seed": 42,
                "train_sampling_seed": 42,
                "penetration": "p5_p15",
            }
        )
    if len(jobs) != 4 or len({job["job_key"] for job in jobs}) != 4:
        raise RuntimeError("the FFN-256 queue must contain 4 distinct jobs")
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Schedule Adaptive32 FFN hidden width 256 on four free GPUs.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--poll-seconds", type=int, default=15)
    return parser.parse_args()


def _build_model(path: Path):
    import numpy as np

    from MSTT.config import load_config, task_spec
    from MSTT.model.graph import build_spatial_graph
    from MSTT.model.mstt import MSTT
    from MSTT.trainer import model_config

    config = load_config(path)
    task = task_spec("AllSpC2All")
    built = model_config(config, task)
    adjacency = np.zeros((int(config["num_nodes"]), int(config["num_nodes"])), dtype=np.uint8)
    graph = build_spatial_graph(adjacency, "bidirectional")
    model = MSTT(built, graph, target_mean=[1.0, 1.0, 1.0, 1.0], target_std=[1.0, 1.0, 1.0, 1.0])
    return config, model


def _ffn_report(model) -> dict:
    ffn = model.blocks[0].ffn
    first, last = model.projection.mlp[0], model.projection.mlp[-1]
    widths = model.embedding_summary()["concat_widths"]
    return {
        "d_model": int(model.config.d_model),
        "num_heads": int(model.blocks[0].temporal.num_heads),
        "head_dim": int(model.blocks[0].temporal.head_dim),
        "spatial_num_heads": int(model.blocks[0].spatial.num_heads),
        "spatial_head_dim": int(model.blocks[0].spatial.head_dim),
        "spatial_attention": str(model.config.spatial_attention),
        "use_qk_norm": bool(model.config.use_qk_norm),
        "use_rope": bool(model.config.use_rope),
        "ffn_count": 1,
        "ffn_hidden_dim": int(ffn.w_gate.out_features),
        "gate_projection": [int(ffn.w_gate.in_features), int(ffn.w_gate.out_features), ffn.w_gate.bias is not None],
        "value_projection": [int(ffn.w_value.in_features), int(ffn.w_value.out_features), ffn.w_value.bias is not None],
        "output_projection": [int(ffn.w_out.in_features), int(ffn.w_out.out_features), ffn.w_out.bias is not None],
        "ffn_parameters": int(sum(param.numel() for param in ffn.parameters())),
        "head_projection": [int(model.head.proj.in_features), int(model.head.proj.out_features)],
        "projection_mlp": [
            int(first.in_features), int(first.out_features), int(last.in_features), int(last.out_features),
        ],
        "embedding_widths": widths,
        "total_parameters": int(model.parameter_count()),
    }


def verify_structure() -> dict:
    """CPU-only check that 256 is the width actually built, then record it."""
    baseline_config, baseline = _build_model(BASELINE)
    config, model = _build_model(CONFIG)
    changed = sorted(
        key for key in set(baseline_config) | set(config)
        if baseline_config.get(key) != config.get(key)
    )
    base_shapes = {name: tuple(param.shape) for name, param in baseline.named_parameters()}
    new_shapes = {name: tuple(param.shape) for name, param in model.named_parameters()}
    shape_changes = sorted(name for name in base_shapes if base_shapes[name] != new_shapes[name])
    report = _ffn_report(model)
    baseline_report = _ffn_report(baseline)
    report["baseline_total_parameters"] = baseline_report["total_parameters"]
    report["baseline_ffn_parameters"] = baseline_report["ffn_parameters"]
    report["parameter_reduction"] = baseline_report["total_parameters"] - report["total_parameters"]
    report["config_fields_changed"] = changed
    report["parameter_shapes_changed"] = shape_changes
    errors = []
    if changed != ["experiment_id", "ffn_hidden_dim"]:
        errors.append(f"config fields changed: {changed}")
    if config["experiment_id"] != EXPERIMENT or baseline_config["experiment_id"] != BASELINE_EXPERIMENT:
        errors.append("experiment id drifted")
    if int(config["ffn_hidden_dim"]) != 256 or int(baseline_config["ffn_hidden_dim"]) != 176:
        errors.append("ffn_hidden_dim was not applied from the JSON")
    if report["ffn_parameters"] != EXPECTED_FFN or baseline_report["ffn_parameters"] != BASELINE_FFN:
        errors.append(f"FFN params {report['ffn_parameters']} baseline {baseline_report['ffn_parameters']}")
    if report["total_parameters"] != EXPECTED_TOTAL or baseline_report["total_parameters"] != BASELINE_TOTAL:
        errors.append(f"total params {report['total_parameters']} baseline {baseline_report['total_parameters']}")
    if report["parameter_reduction"] != BASELINE_FFN - EXPECTED_FFN:
        errors.append(f"reduction {report['parameter_reduction']}")
    if report["gate_projection"] != [96, 256, False] or report["value_projection"] != [96, 256, False]:
        errors.append(f"input projections {report['gate_projection']} {report['value_projection']}")
    if report["output_projection"] != [256, 96, False]:
        errors.append(f"output projection {report['output_projection']}")
    if report["head_projection"] != [1152, 4] or report["projection_mlp"] != [100, 32, 32, 4]:
        errors.append(f"head/projection changed {report['head_projection']} {report['projection_mlp']}")
    if report["num_heads"] != 4 or report["head_dim"] != 24 or report["spatial_head_dim"] != 24:
        errors.append("attention width changed")
    if report["embedding_widths"] != {"value": 32, "node": 16, "tod": 8, "dow": 8, "adaptive": 32}:
        errors.append(f"embedding widths {report['embedding_widths']}")
    if base_shapes.keys() != new_shapes.keys() or any("ffn" not in name for name in shape_changes):
        errors.append(f"non-FFN shapes changed: {shape_changes}")
    if errors:
        raise SystemExit("FFN-256 structure check failed: " + "; ".join(errors))
    OPS.mkdir(parents=True, exist_ok=True)
    atomic_write(OPS / "structure_check.json", report)
    print(
        f"[ffn256] parameters={report['total_parameters']} ffn={report['ffn_parameters']} "
        f"hidden={report['ffn_hidden_dim']} reduction={report['parameter_reduction']}",
        flush=True,
    )
    return report


def query_gpus() -> dict[int, dict]:
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True,
    )
    cards: dict[int, dict] = {}
    by_uuid = {}
    for line in listed.stdout.splitlines():
        if not line.strip():
            continue
        index_text, uuid, used, total = [part.strip() for part in line.split(",")]
        index = int(index_text)
        by_uuid[uuid] = index
        cards[index] = {"uuid": uuid, "memory_used": used, "memory_total": total, "pids": set()}
    for line in apps.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid_text = [part.strip() for part in line.split(",")]
        cards[by_uuid[uuid]]["pids"].add(int(pid_text))
    if not cards:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return cards


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def descendant_of(pid: int, root: int) -> bool:
    current = int(pid)
    seen: set[int] = set()
    while current > 0 and current not in seen:
        if current == int(root):
            return True
        seen.add(current)
        status = Path(f"/proc/{current}/status")
        if not status.is_file():
            return False
        parent = 0
        for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PPid:"):
                parent = int(line.split()[1])
                break
        current = parent
    return False


def log_line(text: str) -> None:
    OPS.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {text}"
    print(line, flush=True)
    with (OPS / "scheduler.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def empty_job(spec: dict) -> dict:
    job = dict(spec)
    job.update(
        {
            "run_id": new_run_id("MSTT", spec["dataset_id"]),
            "status": "pending",
            "gpu": None,
            "gpu_uuid": None,
            "pid": None,
            "attempt": 0,
            "resume": False,
            "start_time": None,
            "end_time": None,
            "exit_code": None,
            "run_directory": None,
            "failure_reason": None,
        }
    )
    return job


def load_state(allowed: list[int]) -> dict:
    path = OPS / "state.json"
    specs = build_jobs()
    if not path.is_file():
        return {"gpus": allowed, "jobs": [empty_job(spec) for spec in specs]}
    state = json.loads(path.read_text(encoding="utf-8"))
    known = {job["job_key"]: job for job in state.get("jobs", [])}
    state["jobs"] = [known.get(spec["job_key"]) or empty_job(spec) for spec in specs]
    state["gpus"] = allowed
    return state


from data_root import training_glob


def locate_run(job: dict) -> Path | None:
    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/{job['run_id']}")
        if "_smoke" not in path.parts and path.is_dir()
    ]
    return matches[0] if len(matches) == 1 else None


def finished_elsewhere(job: dict) -> Path | None:
    """A completed official run for this experiment and dataset, whatever its run id."""
    from MSTT.trainer import run_is_complete

    root = output_root() / "xuancheng26/training_results_3s/datasets" / job["dataset_id"]
    matches = [
        path for path in training_glob(root, f"physical_*/MSTT/*/*/{job['experiment_id']}/seed_42/*")
        if "_smoke" not in path.parts and path.is_dir() and run_is_complete(path)
    ]
    return matches[0] if matches else None


def completion(job: dict) -> tuple[bool, str]:
    from MSTT.trainer import run_is_complete

    directory = locate_run(job)
    if directory is None:
        other = finished_elsewhere(job)
        if other is not None:
            job["run_directory"] = other.as_posix()
            return True, "existing completed run"
        return False, "official run directory is missing"
    job["run_directory"] = directory.as_posix()
    if not run_is_complete(directory):
        return False, "run directory is not a finished format-2 result"
    return True, "checkpoint_comparison status=complete"


def launch(job: dict, gpu: int) -> subprocess.Popen:
    log_dir = OPS / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"ffn256_{job['frequency']}_{job['attempt'] + 1}.log"
    command = [
        PYTHON, str(PROJECT_ROOT / "MSTT/train.py"),
        "--config", job["config"],
        "--task", "AllSpC2All",
        "--penetration", "p5_p15",
        "--dataset-id", job["dataset_id"],
        "--train-sampling-seed", "42",
        "--experiment-id", job["experiment_id"],
        "--monitor-enabled", "true",
        "--run-id", job["run_id"],
        "--device", "cuda:0",
    ]
    if job.get("resume"):
        directory = locate_run(job)
        checkpoint = None if directory is None else directory / "last_checkpoint.pt"
        if checkpoint is None or not checkpoint.is_file():
            raise RuntimeError(f"{job['job_key']} was marked resume without last_checkpoint.pt")
        command.extend(["--resume", str(checkpoint)])
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONUNBUFFERED"] = "1"
    for name in ("MSTT_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "4"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] gpu={gpu} cmd={' '.join(command)}\n")
    handle.flush()
    process = subprocess.Popen(
        command, cwd=str(PROJECT_ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    job["log"] = log_path.as_posix()
    job["_handle"] = handle
    return process


def stop_own_process(pid: int) -> None:
    try:
        os.kill(int(pid), signal.SIGTERM)
    except OSError:
        return
    deadline = time.time() + 10
    while time.time() < deadline and pid_alive(pid):
        time.sleep(0.2)
    if pid_alive(pid):
        try:
            os.kill(int(pid), signal.SIGKILL)
        except OSError:
            return


def mark_finished(job: dict, exit_code: int | None) -> None:
    job["exit_code"] = None if exit_code is None else int(exit_code)
    job["end_time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    job["pid"] = None
    job["gpu"] = None
    done, reason = completion(job)
    if exit_code in (0, None) and done:
        job["status"] = "completed"
        job["failure_reason"] = None
        log_line(f"completed {job['job_key']}")
        return
    job["failure_reason"] = reason
    job["status"] = "retry_pending" if int(job["attempt"]) < 2 else "failed"
    log_line(f"{job['status']} {job['job_key']} exit={exit_code} {reason}")


def write_status(state: dict) -> None:
    rows = []
    for job in state["jobs"]:
        rows.append(
            {
                "frequency": job["frequency"],
                "dataset_id": job["dataset_id"],
                "experiment_id": job["experiment_id"],
                "status": job["status"],
                "gpu": job.get("gpu"),
                "pid": job.get("pid"),
                "attempt": job.get("attempt"),
                "run_id": job["run_id"],
                "run_directory": job.get("run_directory"),
                "log": job.get("log"),
                "failure_reason": job.get("failure_reason"),
            }
        )
    atomic_write(OPS / "status.json", {"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "jobs": rows})


def main() -> int:
    import fcntl

    args = parse_args()
    allowed = [int(item) for item in str(args.gpus).split(",") if item != ""]
    OPS.mkdir(parents=True, exist_ok=True)
    lock_handle = (OPS / "scheduler.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another FFN-256 scheduler holds the lock", file=sys.stderr)
        return 1
    verify_structure()
    state = load_state(allowed)
    atomic_write(OPS / "plan.json", {"jobs": build_jobs(), "gpus": allowed, "exclusive_gpu": True})
    (OPS / "scheduler.pid").write_text(str(os.getpid()), encoding="utf-8")
    running: dict[str, subprocess.Popen] = {}
    for job in state["jobs"]:
        existing = finished_elsewhere(job)
        if existing is not None and job["status"] != "running":
            job["status"] = "completed"
            job["run_directory"] = existing.as_posix()
            log_line(f"already complete {job['job_key']} {existing}")
            continue
        if job["status"] == "running" and not pid_alive(job.get("pid")):
            mark_finished(job, job.get("exit_code"))
        elif job["status"] == "running":
            log_line(f"adopt {job['job_key']} pid={job['pid']} gpu={job['gpu']}")
    log_line(f"scheduler pid={os.getpid()} gpus={allowed}")
    stop_logged = False
    while True:
        stop_new = (OPS / "STOP").is_file()
        if stop_new and not stop_logged:
            log_line("STOP file present; not launching new jobs")
        stop_logged = stop_new
        try:
            cards = query_gpus()
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            log_line(f"nvidia-smi failed; not launching ({exc})")
            time.sleep(int(args.poll_seconds))
            continue
        for key, process in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            job = next(item for item in state["jobs"] if item["job_key"] == key)
            handle = job.pop("_handle", None)
            if handle is not None:
                handle.close()
            mark_finished(job, int(code))
            del running[key]
        for job in state["jobs"]:
            if job["status"] == "retry_pending":
                directory = locate_run(job)
                checkpoint = None if directory is None else directory / "last_checkpoint.pt"
                job["resume"] = bool(checkpoint is not None and checkpoint.is_file())
                if not job["resume"]:
                    job["run_id"] = new_run_id("MSTT", job["dataset_id"])
                job["status"] = "pending"
        occupied = {index for index, card in cards.items() if card["pids"]}
        occupied.update(int(job["gpu"]) for job in state["jobs"] if job["status"] == "running" and job.get("gpu") is not None)
        for job in state["jobs"]:
            if stop_new or job["status"] != "pending":
                continue
            if finished_elsewhere(job) is not None:
                job["status"] = "completed"
                job["run_directory"] = finished_elsewhere(job).as_posix()
                log_line(f"already complete {job['job_key']}")
                continue
            free = [index for index in allowed if index in cards and index not in occupied]
            if not free:
                log_line(f"no free GPU among {allowed}; waiting")
                break
            gpu = free[0]
            try:
                fresh = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
                log_line(f"nvidia-smi failed before launch ({exc})")
                break
            if fresh[gpu]["pids"]:
                occupied.add(gpu)
                log_line(f"gpu {gpu} became occupied before launch; skipping")
                continue
            process = launch(job, gpu)
            time.sleep(2)
            try:
                confirm = query_gpus()
            except (OSError, subprocess.CalledProcessError, RuntimeError):
                confirm = fresh
            foreign = {pid for pid in confirm.get(gpu, {}).get("pids", set()) if not descendant_of(int(pid), int(process.pid))}
            if foreign:
                stop_own_process(int(process.pid))
                handle = job.pop("_handle", None)
                if handle is not None:
                    handle.close()
                job["attempt"] = int(job["attempt"]) + 1
                job["status"] = "retry_pending"
                job["failure_reason"] = f"gpu {gpu} occupied by {sorted(foreign)}"
                log_line(job["failure_reason"])
                continue
            job["status"] = "running"
            job["attempt"] = int(job["attempt"]) + 1
            job["gpu"] = gpu
            job["gpu_uuid"] = fresh[gpu]["uuid"]
            job["pid"] = int(process.pid)
            job["start_time"] = job["start_time"] or time.strftime("%Y-%m-%dT%H:%M:%S")
            running[job["job_key"]] = process
            occupied.add(gpu)
            log_line(f"started {job['job_key']} gpu={gpu} pid={process.pid} run_id={job['run_id']}")
        public = [{key: value for key, value in job.items() if key != "_handle"} for job in state["jobs"]]
        atomic_write(OPS / "state.json", {"gpus": allowed, "jobs": public, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        write_status({"jobs": public})
        if not any(job["status"] in {"pending", "running", "retry_pending"} for job in state["jobs"]):
            log_line("queue drained")
            return 0
        time.sleep(int(args.poll_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
