"""One entry point for the TOD hourly CPU audit.

    python -m analysis.mstt_tod_hourly_cpu_audit.run_all --max-cpus 90 --resume --publish

The process moves into one user scope with TasksMax=90, then binds itself and every child to at most 90
logical CPUs. A second launcher exits while the lock is held. ``--publish`` commits and pushes this
directory only, after the report exists and every shard succeeded.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse  # noqa: E402
import fcntl  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[2]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from analysis.mstt_tod_hourly_cpu_audit import common as C  # noqa: E402

PKG = "analysis.mstt_tod_hourly_cpu_audit"
MARGIN = 8


def reexec(cap: int) -> None:
    if os.environ.get("AUDIT_IN_SCOPE") == "1":
        return
    if shutil.which("systemd-run") is None:
        raise SystemExit("systemd-run is unavailable; refusing to run without a task cap")
    unit = f"trafficflow-tod-hourly-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    cmd = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"TasksMax={cap}",
           "env", "AUDIT_IN_SCOPE=1", f"AUDIT_SCOPE_UNIT={unit}", sys.executable, "-m", f"{PKG}.run_all", *sys.argv[1:]]
    os.execvp(cmd[0], cmd)


def cgroup_dir() -> Path:
    rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    return Path("/sys/fs/cgroup") / rel.lstrip("/")


def bind_cpus(cap: int) -> list[int]:
    allowed = sorted(os.sched_getaffinity(0))
    chosen = allowed[:cap]
    os.sched_setaffinity(0, set(chosen))
    return chosen


def verify_scope(cap: int) -> dict:
    cg = cgroup_dir()
    pids_max = (cg / "pids.max").read_text().strip()
    members = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    info = {"cgroup": cg.as_posix(), "pids_max": pids_max, "controller_pid": os.getpid(),
            "controller_is_member": os.getpid() in members, "unit": os.environ.get("AUDIT_SCOPE_UNIT"),
            "ok": pids_max == str(cap) and os.getpid() in members}
    if not info["ok"]:
        raise SystemExit(f"scope check failed: {info}")
    return info


def try_cpuset(cg: Path, chosen: list[int]) -> str:
    if not chosen:
        return "empty"
    spec = f"{chosen[0]}-{chosen[-1]}" if chosen == list(range(chosen[0], chosen[-1] + 1)) else ",".join(map(str, chosen))
    path = cg / "cpuset.cpus"
    if not path.exists():
        return "cpuset.cpus absent"
    try:
        path.write_text(spec)
    except OSError as exc:
        return f"failed: {exc}"
    return f"wrote {spec}"


def cpu_usec(cg: Path) -> int:
    for line in (cg / "cpu.stat").read_text().splitlines():
        if line.startswith("usage_usec"):
            return int(line.split()[1])
    return 0


def snapshot(cg: Path) -> dict:
    procs = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    rss = threads = 0
    for pid in procs:
        try:
            text = Path(f"/proc/{pid}/status").read_text()
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("VmRSS:"):
                rss += int(line.split()[1])
            elif line.startswith("Threads:"):
                threads += int(line.split()[1])
    return {"pids_current": int((cg / "pids.current").read_text()), "processes": len(procs),
            "threads": threads, "rss_gb": rss / 1048576.0}


def lock():
    C.AUDIT_DATA.mkdir(parents=True, exist_ok=True)
    handle = (C.AUDIT_DATA / "run_all.lock").open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        raise SystemExit(f"another run_all holds the lock (pid {handle.read().strip()})")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


class Job:
    def __init__(self, name: str, argv: list[str], out: Path):
        self.name, self.argv, self.out = name, argv, out
        self.proc = None
        self.started = None
        self.tries = 0

    def done(self) -> bool:
        path = self.out.with_suffix(".json")
        if not path.is_file():
            return False
        data = C.read_json(path)
        if data.get("status") != "complete" or data.get("code_version") != C.CODE_VERSION:
            return False
        return self.name == "profile" or data.get("reconcile_ok") is True


def build_jobs() -> list[Job]:
    jobs = [Job("profile", [sys.executable, "-m", f"{PKG}.profile"], C.AUDIT_DATA / "profile_done")]
    for band in C.BANDS:
        for freq in C.FREQS:
            for split in ("validation", "test"):
                for seed in C.SAMPLING_SEEDS:
                    out = C.AUDIT_DATA / "replay" / f"{band}__{freq}__{split}__seed{seed}"
                    argv = [sys.executable, "-m", f"{PKG}.replay", "--freq", freq, "--model-band", band,
                            "--split", split, "--seed", str(seed), "--out", out.as_posix()]
                    jobs.append(Job(out.name, argv, out))
    return jobs


def run_pool(jobs: list[Job], cap: int, cg: Path, state: dict) -> None:
    pending = [j for j in jobs if not j.done()]
    print(f"[audit] {len(jobs)} jobs, {len(jobs) - len(pending)} reused, {len(pending)} to run, cap={cap}", flush=True)
    running: list[Job] = []
    peak = state.setdefault("peak", {"pids_current": 0, "threads": 0, "rss_gb": 0.0, "running": 0})
    failures: list[str] = []
    checked = False
    while pending or running:
        for job in list(running):
            code = job.proc.poll()
            if code is None:
                continue
            running.remove(job)
            if code == 0 and job.done():
                print(f"[audit] ok {job.name} {time.time() - job.started:.0f}s (running={len(running)} pending={len(pending)})", flush=True)
                continue
            if job.tries < 2:
                pending.append(job)
                print(f"[audit] retry {job.name} exit={code} (running={len(running)} pending={len(pending)})", flush=True)
            else:
                failures.append(job.name)
                print(f"[audit] fail {job.name} exit={code}", flush=True)
        snap = snapshot(cg)
        for key in ("pids_current", "threads", "rss_gb"):
            peak[key] = max(peak[key], snap[key])
        peak["running"] = max(peak["running"], len(running))
        if running and not checked:
            text = Path(f"/proc/{running[0].proc.pid}/status").read_text()
            allowed = next(line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("Cpus_allowed_list"))
            state["worker_affinity"] = allowed
            checked = True
        while pending and snap["pids_current"] + 1 <= cap - MARGIN:
            job = pending.pop(0)
            job.tries += 1
            log = C.AUDIT_DATA / "logs" / f"{job.name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            job.proc = subprocess.Popen(job.argv, cwd=CODE, stdout=log.open("w"), stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONPATH": CODE.as_posix(), "PYTHONUNBUFFERED": "1"})
            job.started = time.time()
            running.append(job)
            snap["pids_current"] += 1
        time.sleep(4)
    state["failures"] = failures


def publish() -> str:
    env = {**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "pack.threads", "GIT_CONFIG_VALUE_0": "1"}
    subprocess.run(["git", "add", "--", PKG.replace(".", "/")], cwd=CODE, check=True, env=env)
    message = "MSTT TOD hourly CPU audit: frozen 5-minute versus clock-hour sharing on eight Adaptive32 runs"
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=CODE, check=True, env=env)
    subprocess.run(["git", "push"], cwd=CODE, check=True, env=env)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True, check=True, env=env).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-cpus", type=int, default=C.TASKS_MAX)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cap = min(args.max_cpus, C.TASKS_MAX)
    reexec(cap)
    chosen = bind_cpus(cap)
    scope = verify_scope(cap)
    scope["cpuset"] = try_cpuset(cgroup_dir(), chosen)
    held = lock()
    C.OUT.joinpath("tables").mkdir(exist_ok=True)
    state = {"scope": scope, "cap": cap, "affinity": chosen, "affinity_count": len(chosen),
             "affinity_first": chosen[0], "affinity_last": chosen[-1], "cpuset": scope["cpuset"],
             "started": C.now(), "command": "python -m analysis.mstt_tod_hourly_cpu_audit.run_all --max-cpus 90 --resume --publish"}
    cg = cgroup_dir()
    usage0 = cpu_usec(cg)
    t0 = time.time()
    jobs = build_jobs()
    run_pool(jobs, cap, cg, state)
    wall = time.time() - t0
    state["wall_seconds"] = wall
    state["equivalent_cpus"] = round((cpu_usec(cg) - usage0) / 1e6 / wall, 2) if wall else None
    state["finished"] = C.now()
    state["complete"] = sum(1 for job in jobs if job.done())
    state["expected"] = len(jobs)
    C.write_json(C.OUT / "tables" / "resource.json", state)
    subprocess.run([sys.executable, "-m", f"{PKG}.analyze"], cwd=CODE, check=False,
                   env={**os.environ, "PYTHONPATH": CODE.as_posix()})
    subprocess.run([sys.executable, "-m", f"{PKG}.report"], cwd=CODE, check=False,
                   env={**os.environ, "PYTHONPATH": CODE.as_posix()})
    print(f"[audit] done wall={wall:.0f}s peak={state['peak']} failures={state['failures']}", flush=True)
    if state["failures"]:
        raise SystemExit(f"failed jobs: {state['failures']}")
    if args.publish:
        sha = publish()
        print(f"[audit] published {sha}", flush=True)


if __name__ == "__main__":
    main()
