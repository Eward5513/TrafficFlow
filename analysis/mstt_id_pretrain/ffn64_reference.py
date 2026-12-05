"""Multi-K clustering and frozen replacement on the four finished FFN64 week (TID) checkpoints.

Gives the FFN96 audit a like-for-like FFN64 reference. The checkpoints are only read.
Clustering runs on CPU; each intervention takes one GPU that has no compute process.
Outputs go to <ops>/ffn64_reference/{clusters,interventions}/week/<frequency>.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_root import data_root  # noqa: E402


THREADS = {name: "4" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MSTT_NUM_THREADS")}


def idle_gpus(allowed: list[int]) -> list[int]:
    listed = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], check=True, capture_output=True, text=True)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], check=True, capture_output=True, text=True)
    busy = {line.strip() for line in apps.stdout.splitlines() if line.strip()}
    free = []
    for line in listed.stdout.splitlines():
        index, uuid = [part.strip() for part in line.split(",")]
        if int(index) in allowed and uuid not in busy:
            free.append(int(index))
    return free


def main() -> int:
    parser = argparse.ArgumentParser(description="FFN64 TID multi-K reference.")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    allowed = [int(item) for item in args.gpus.split(",") if item]
    ops_root = data_root() / "xuancheng26/training_results_3s/operations"
    state = json.loads((ops_root / "mstt_id_pretrain/state.json").read_text(encoding="utf-8"))
    ref = ops_root / "mstt_id_pretrain_ffn96/ffn64_reference"
    python = os.environ.get("TRAFFICFLOW_PYTHON", sys.executable)
    jobs = [job for job in state["jobs"] if job["axis"] == "week" and job["train_status"] == "completed"]
    for job in jobs:
        cluster = subprocess.run([python, "-m", "analysis.mstt_id_pretrain.cluster_multik", "--run-dir", job["run_directory"],
                                  "--output-dir", str(ref / "clusters/week" / job["frequency"])], cwd=str(PROJECT_ROOT), env=dict(os.environ, **THREADS))
        if cluster.returncode != 0:
            print(f"cluster failed for {job['frequency']}", flush=True)
            return cluster.returncode
    running: dict[str, subprocess.Popen] = {}
    pending = list(jobs)
    log_dir = ref / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    while pending or running:
        for key, process in list(running.items()):
            if process.poll() is not None:
                print(f"intervene {key} exit={process.returncode}", flush=True)
                del running[key]
        free = [gpu for gpu in idle_gpus(allowed) if gpu not in {int(p.gpu) for p in running.values()}]
        while pending and free:
            job = pending.pop(0)
            gpu = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", **THREADS)
            log = (log_dir / f"intervene_week_{job['frequency']}.log").open("a", encoding="utf-8")
            process = subprocess.Popen(
                [python, "-m", "analysis.mstt_id_pretrain.intervene_multik", "--run-dir", job["run_directory"],
                 "--cluster-dir", str(ref / "clusters/week" / job["frequency"]),
                 "--output-dir", str(ref / "interventions/week" / job["frequency"]), "--device", "cuda:0"],
                cwd=str(PROJECT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
            process.gpu = gpu  # type: ignore[attr-defined]
            running[job["frequency"]] = process
            print(f"started intervene {job['frequency']} gpu={gpu} pid={process.pid}", flush=True)
        time.sleep(int(args.poll_seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
