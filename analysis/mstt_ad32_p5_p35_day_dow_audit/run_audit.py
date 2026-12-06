"""Single entry point of the 5%-35% day / DOW CPU audit.

    python -m analysis.mstt_ad32_p5_p35_day_dow_audit.run_audit            # everything (resumable)
    python -m analysis.mstt_ad32_p5_p35_day_dow_audit.run_audit --stages replay,analyze,report

The first thing it does is re-execute itself inside a new user cgroup scope
(``systemd-run --user --scope -p TasksMax=50``), then it checks that ``pids.max`` is 50 and that it is a
member. Every job (light analysis stages and CPU replay shards) is a child process of this controller,
single-threaded (OMP/MKL/OpenBLAS/BLIS/NumExpr/Arrow = 1, torch intra=1 inter=1, no DataLoader workers,
``CUDA_VISIBLE_DEVICES=""``). The controller never starts a helper thread; it polls ``pids.current`` from its
main loop and launches a job only when the live task count plus the new job stays below the cap minus a margin.
No GPU is requested, no training is submitted, run directories and datasets are read only.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C  # noqa: E402

TASKS_MAX = 50
MARGIN = 4
PKG = "analysis.mstt_ad32_p5_p35_day_dow_audit"
REPLAY_DIR = C.AUDIT_DATA / "replay"
LOG_DIR = C.AUDIT_DATA / "logs"
MAIN_IVS = "original,mean,zero,wkwe"
SUB_IVS = "original," + ",".join(f"sub{a}" for a in range(7))
CROSS_IVS = "original,mean,zero"
SPLIT_WINDOWS = {"validation": 1108, "test": 1385}
ALL_STAGES = ("registry", "reproduce", "sampling", "replay", "analyze", "report")


def reexec_in_scope() -> None:
    if os.environ.get("AUDIT_IN_SCOPE") == "1":
        return
    if shutil.which("systemd-run") is None:
        print("[audit] systemd-run is unavailable; refusing to continue without a pids cap", file=sys.stderr)
        raise SystemExit(2)
    unit = f"trafficflow-dow-audit-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    cmd = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"TasksMax={TASKS_MAX}",
           "env", "AUDIT_IN_SCOPE=1", f"AUDIT_SCOPE_UNIT={unit}", sys.executable, "-m", f"{PKG}.run_audit", *sys.argv[1:]]
    os.execvp(cmd[0], cmd)


def cgroup_dir() -> Path:
    rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    return Path("/sys/fs/cgroup") / rel.lstrip("/")


def verify_scope() -> dict:
    cg = cgroup_dir()
    pids_max = (cg / "pids.max").read_text().strip()
    members = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    ok = pids_max == str(TASKS_MAX) and os.getpid() in members and cg.name.endswith(".scope")
    info = {"cgroup": cg.as_posix(), "pids_max": pids_max, "controller_pid": os.getpid(),
            "controller_is_member": os.getpid() in members, "unit": os.environ.get("AUDIT_SCOPE_UNIT"), "ok": ok}
    if not ok:
        raise SystemExit(f"[audit] scope check failed: {info}")
    return info


def tree_snapshot(cg: Path) -> dict:
    procs = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    rss = 0
    nlwp = 0
    for pid in procs:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            continue
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                rss += int(line.split()[1])
            elif line.startswith("Threads:"):
                nlwp += int(line.split()[1])
    return {"pids_current": int((cg / "pids.current").read_text()), "processes": len(procs), "nlwp_sum": nlwp,
            "rss_gb": rss / 1048576.0}


class Job:
    def __init__(self, name: str, argv: list[str], out: Path | None, cost: float, deps: tuple = (), kind: str = "replay"):
        self.name, self.argv, self.out, self.cost, self.deps, self.kind = name, argv, out, cost, deps, kind
        self.prio = 0
        self.proc = None
        self.started = None
        self.status = "pending"

    def done(self) -> bool:
        return self.out is not None and self.out.with_suffix(".json").exists() and _valid(self)


def _valid(job: Job) -> bool:
    try:
        data = C.read_json(job.out.with_suffix(".json"))
    except Exception:  # noqa: BLE001
        return False
    want = job.argv[job.argv.index("--ivs") + 1].split(",") if "--ivs" in job.argv else []
    return all(k in data.get("ivs", []) for k in want) and "inflow_mae" in data


def replay_job(freq, model_band, data_band, split, seed, ivs, group) -> Job:
    job = _replay_job(freq, model_band, data_band, split, seed, ivs, group)
    job.prio = {"main": 0 if freq == "day" else 3, "sub": 1, "cross": 2}[group]
    return job


def _replay_job(freq, model_band, data_band, split, seed, ivs, group) -> Job:
    tag = f"{model_band}__{freq}__data_{data_band}__{split}__seed{seed}__{group}"
    out = REPLAY_DIR / group / tag
    n_forward = len(ivs.split(",")) + (0 if "original" in ivs.split(",") else 1)
    cost = SPLIT_WINDOWS[split] * n_forward
    argv = [sys.executable, "-m", f"{PKG}.replay", "--freq", freq, "--model-band", model_band, "--data-band", data_band,
            "--split", split, "--seed", str(seed), "--ivs", ivs, "--out", out.as_posix()]
    return Job(tag, argv, out, cost)


def build_replay_jobs() -> list[Job]:
    jobs: list[Job] = []
    for freq in ("day", *[f for f in C.FREQS if f != "day"]):
        for band in C.BANDS:
            for split in ("test", "validation"):
                for seed in C.SAMPLING_SEEDS:
                    jobs.append(replay_job(freq, band, band, split, seed, MAIN_IVS, "main"))
        if freq == "day":
            for band in C.BANDS:
                for split in ("test", "validation"):
                    for seed in C.SAMPLING_SEEDS:
                        jobs.append(replay_job("day", band, band, split, seed, SUB_IVS, "sub"))
            for model_band, data_band in (("p5_p15", "p5_p35"), ("p5_p35", "p5_p15")):
                for split in ("test", "validation"):
                    for seed in C.SAMPLING_SEEDS:
                        jobs.append(replay_job("day", model_band, data_band, split, seed, CROSS_IVS, "cross"))
    return jobs


def stage_job(stage: str, deps: tuple = ()) -> Job:
    out = C.OUT / "tables" / f".{stage}.stage"
    return Job(f"stage_{stage}", [sys.executable, "-m", f"{PKG}.{stage}"], None, 0.0, deps, kind="stage")


def run_pool(jobs: list[Job], workers: int, cg: Path, trace_path: Path, state: dict) -> None:
    pending = [j for j in jobs if not j.done()]
    skipped = len(jobs) - len(pending)
    print(f"[audit] {len(jobs)} jobs, {skipped} already complete, {len(pending)} to run, workers={workers}", flush=True)
    stage_done: set[str] = set()
    running: list[Job] = []
    peak = state.setdefault("peak", {"pids_current": 0, "nlwp_sum": 0, "rss_gb": 0.0, "running": 0})
    last_trace = 0.0
    failures: list[str] = []
    trace = trace_path.open("a", encoding="utf-8")
    if trace.tell() == 0:
        trace.write("time,pids_current,processes,nlwp_sum,rss_gb,running\n")
    pending.sort(key=lambda j: (j.kind != "stage", j.prio, -j.cost))
    while pending or running:
        for job in list(running):
            code = job.proc.poll()
            if code is None:
                continue
            running.remove(job)
            job.status = "ok" if code == 0 else f"exit_{code}"
            if code != 0:
                failures.append(job.name)
            else:
                stage_done.add(job.name)
            print(f"[audit] {job.status} {job.name} {time.time() - job.started:.0f}s "
                  f"(running={len(running)}, pending={len(pending)})", flush=True)
        snap = tree_snapshot(cg)
        for key in ("pids_current", "nlwp_sum", "rss_gb"):
            peak[key] = max(peak[key], snap[key])
        peak["running"] = max(peak["running"], len(running))
        if time.time() - last_trace > 30:
            trace.write(f"{C.now()},{snap['pids_current']},{snap['processes']},{snap['nlwp_sum']},{snap['rss_gb']:.1f},{len(running)}\n")
            trace.flush()
            last_trace = time.time()
        while pending and len(running) < workers and snap["pids_current"] + 1 <= TASKS_MAX - MARGIN:
            ready = next((j for j in pending if all(d in stage_done for d in j.deps)), None)
            if ready is None:
                break
            if ready.kind == "stage" and running and any(r.kind == "stage" for r in running):
                break
            pending.remove(ready)
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            log = (LOG_DIR / f"{ready.name}.log").open("w", encoding="utf-8")
            ready.proc = subprocess.Popen(ready.argv, cwd=CODE, stdout=log, stderr=subprocess.STDOUT,
                                          env={**os.environ, "PYTHONPATH": CODE.as_posix()})
            ready.started = time.time()
            running.append(ready)
            snap["pids_current"] += 1
        time.sleep(4)
    trace.close()
    state["failures"] = failures
    if failures:
        print(f"[audit] FAILED jobs: {failures}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", default=",".join(ALL_STAGES))
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args()
    reexec_in_scope()
    scope = verify_scope()
    cg = cgroup_dir()
    stages = [s for s in args.stages.split(",") if s]
    unknown = set(stages) - set(ALL_STAGES)
    if unknown:
        raise SystemExit(f"unknown stages {unknown}")
    C.AUDIT_DATA.mkdir(parents=True, exist_ok=True)
    C.OUT.joinpath("tables").mkdir(exist_ok=True)
    state: dict = {"scope": scope, "started": C.now(), "stages": stages, "workers": args.workers}
    jobs: list[Job] = []
    previous: tuple = ()
    for stage in ("registry", "reproduce", "sampling"):
        if stage in stages:
            jobs.append(stage_job(stage))
    if "replay" in stages:
        jobs.extend(build_replay_jobs())
    deps = tuple(f"stage_{s}" for s in ("registry", "reproduce", "sampling") if s in stages)
    for stage in ("analyze", "report"):
        if stage in stages:
            jobs.append(stage_job(stage, deps=deps + previous))
            previous = previous + (f"stage_{stage}",)
    if "analyze" in stages or "report" in stages:
        # analysis stages read replay shards: they must wait for every replay job of this invocation
        for job in jobs:
            if job.kind == "stage" and job.name in ("stage_analyze", "stage_report"):
                job.deps = job.deps + tuple(j.name for j in jobs if j.kind == "replay")
    # the dependency check only knows jobs that finished in this invocation; completed ones count as done
    for job in jobs:
        if job.kind == "replay" and job.done():
            pass
    state["job_count"] = len(jobs)
    t0 = time.time()
    trace_path = C.AUDIT_DATA / "resource_trace.csv"
    pre_done = {j.name for j in jobs if j.kind == "replay" and j.done()}
    for job in jobs:
        job.deps = tuple(d for d in job.deps if d not in pre_done)
    run_pool(jobs, args.workers, cg, trace_path, state)
    state["finished"] = C.now()
    state["wall_seconds"] = time.time() - t0
    final = tree_snapshot(cg)
    state["final_snapshot"] = final
    log = C.OUT / "tables" / "resource_peaks.json"
    previous_state = C.read_json(log) if log.exists() else {"invocations": []}
    previous_state["invocations"].append(state)
    C.write_json(log, previous_state)
    print(f"[audit] done wall={state['wall_seconds']:.0f}s peak={state['peak']} failures={state.get('failures')}", flush=True)
    if state.get("failures"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
