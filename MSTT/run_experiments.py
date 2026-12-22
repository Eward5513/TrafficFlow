"""Schedule MSTT runs over tasks x penetrations. Nothing starts without an explicit selection.

    python MSTT/run_experiments.py --all_tasks --all_penetrations --dry_run
    python MSTT/run_experiments.py --tasks I2I All2All --penetrations p05 p70 --gpus 5 6
    python MSTT/run_experiments.py --summarize

Each job is a ``train.py`` subprocess pinned with ``CUDA_VISIBLE_DEVICES``.
``--gpus`` gives one worker per listed GPU (repeat an id to run two jobs on
it); without it jobs run one at a time on ``--device`` (default ``auto``).
Completed runs are skipped by ``train.py`` unless ``--overwrite`` is passed
through. Logs: ``<output_root>/_logs/<rate>_<task>.log``.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MSTT.config import RATES, TASKS, load_config, rate_tag  # noqa: E402

TRAIN_SCRIPT = Path(__file__).resolve().parent / "train.py"


def parse_args(argv=None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Batch-run MSTT experiments.", allow_abbrev=False)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=None)
    parser.add_argument("--all_tasks", "--all-tasks", dest="all_tasks", action="store_true")
    parser.add_argument("--penetrations", "--rates", dest="penetrations", nargs="+", default=None)
    parser.add_argument("--all_penetrations", "--all-penetrations", dest="all_penetrations", action="store_true")
    parser.add_argument("--gpus", nargs="+", type=int, default=None)
    parser.add_argument("--device", default="auto", help="used when --gpus is not given")
    parser.add_argument("--order", choices=("rate_major", "task_major"), default="rate_major")
    parser.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true")
    parser.add_argument("--summarize", action="store_true", help="rebuild overall_summary from finished runs")
    parser.add_argument("--output_root", "--output-root", dest="output_root", default=None)
    args, passthrough = parser.parse_known_args(argv)
    if passthrough and passthrough[0] == "--":
        passthrough = passthrough[1:]
    return args, passthrough


def job_list(args: argparse.Namespace) -> list[tuple[str, str]]:
    tasks = list(TASKS) if args.all_tasks else list(args.tasks or [])
    rates = list(RATES) if args.all_penetrations else [rate_tag(item) for item in (args.penetrations or [])]
    if not tasks or not rates:
        raise SystemExit("select tasks (--tasks / --all_tasks) and penetrations (--penetrations / --all_penetrations)")
    if args.order == "rate_major":
        return [(task, rate) for rate in rates for task in tasks]
    return [(task, rate) for task in tasks for rate in rates]


def summarize(output_root: Path) -> None:
    from MSTT.trainer import merge_summary, run_is_complete, summary_from_disk

    rows = []
    from data_root import training_glob, xuancheng26_training_results_3s_root
    root = xuancheng26_training_results_3s_root()
    if output_root.is_relative_to(root) and "_smoke" not in output_root.parts:
        metadata = (p / "run_metadata.json" for p in training_glob(
            root, "datasets/*/physical_*/MSTT/*/*/*/seed_*/*") if p.is_relative_to(output_root) or output_root.name == "MSTT")
    else:
        metadata = output_root.glob("in_*__out_*/p*/seed_*/run_metadata.json")
    for meta in sorted(metadata):
        if run_is_complete(meta.parent):
            rows.append(summary_from_disk(meta.parent))
    merged = merge_summary(output_root, rows) if rows else []
    print(f"{len(merged)} rows -> {output_root / 'overall_summary.csv'}")


def _deferred_result(log_path: Path) -> tuple[str, str, bool] | None:
    """Read the last train.py summary. The log handle is already closed."""
    task_id = result_rel = None
    smoke = False
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text.startswith("TRAFFICFLOW_RESULT "):
            continue
        try:
            payload = json.loads(text.split(" ", 1)[1])
        except (IndexError, json.JSONDecodeError):
            continue
        if payload.get("result_rel"):
            result_rel = str(payload["result_rel"])
            task_id = Path(result_rel).name
            smoke = bool(payload.get("smoke"))
    if task_id is None or result_rel is None:
        return None
    return task_id, result_rel, smoke


def run_job(task: str, rate: str, gpu: int | None, device: str, passthrough: list[str], log_dir: Path) -> int:
    from data_root import code_root
    from task_runtime import publish_result, runtime_env, working_result
    from MSTT.train import _mstt_contract

    command = [sys.executable, str(TRAIN_SCRIPT), "--task", task, "--penetration", rate, "--defer-publish", *passthrough]
    env = runtime_env()
    env["PYTHONUNBUFFERED"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        command += ["--device", "cuda:0"]
    else:
        command += ["--device", device]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{rate}_{task}.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] gpu={gpu} cmd={' '.join(command)}\n")
        handle.flush()
        status = subprocess.run(command, cwd=str(code_root()), env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        handle.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] exit={status}\n")
    if status == 0:
        found = _deferred_result(log_path)
        if found is not None:
            task_id, result_rel, smoke = found
            if not smoke:
                destination = working_result(task_id, result_rel)
                if destination.is_dir():
                    shutil.copy2(log_path, destination / "launcher.log")
                try:
                    publish_result(task_id, result_rel, contract=_mstt_contract)
                except Exception as exc:  # noqa: BLE001
                    print(f"[run_experiments] publish pending {task} {rate}: {exc}", flush=True)
                    status = 2
    print(f"[run_experiments] {task} {rate} gpu={gpu} exit={status} log={log_path}", flush=True)
    return status


def main(argv=None) -> int:
    args, passthrough = parse_args(argv)
    output_root = Path(args.output_root or load_config(None)["output_root"])
    if args.output_root:
        passthrough += ["--output-root", str(output_root)]
    if args.summarize:
        summarize(output_root)
        return 0
    jobs = job_list(args)
    print(f"[run_experiments] {len(jobs)} jobs, workers={args.gpus or [args.device]}, extra={passthrough}")
    for task, rate in jobs:
        print(f"  {rate} {task}")
    if args.dry_run:
        return 0
    from task_runtime import scheduler_dir

    from data_root import new_run_id
    os.environ.setdefault("TRAFFICFLOW_BATCH_ID", new_run_id("MSTT"))
    log_dir = scheduler_dir("mstt_run_experiments") / "_logs"
    pending: "queue.Queue[tuple[str, str]]" = queue.Queue()
    for job in jobs:
        pending.put(job)
    failures: list[tuple[str, str, int]] = []
    lock = threading.Lock()

    def worker(gpu: int | None) -> None:
        while True:
            try:
                task, rate = pending.get_nowait()
            except queue.Empty:
                return
            status = run_job(task, rate, gpu, args.device, passthrough, log_dir)
            if status != 0:
                with lock:
                    failures.append((task, rate, status))

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in (args.gpus or [None])]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    summarize(output_root)
    if failures:
        print(f"[run_experiments] {len(failures)} failed: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
