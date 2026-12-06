"""One entry point for the workday/holiday CPU audit, from the shards to the published report.

    python -m analysis.mstt_workday_holiday_cpu_audit.run_all --max-threads 90 --resume --publish

The process re-executes itself inside one user scope (``systemd-run --user --scope -p TasksMax=90``) and checks that
``pids.max`` is 90 and that it is a member. Every child is single threaded, so the scope is the budget for the whole
tree. A job starts only while the live task count stays below the cap minus a margin. With ``--publish`` the same
process commits and pushes the report when every shard is present.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ARROW_NUM_THREADS"):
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

from analysis.mstt_workday_holiday_cpu_audit import common as C  # noqa: E402

MARGIN = 6
PKG = "analysis.mstt_workday_holiday_cpu_audit"


def reexec_in_scope(cap: int) -> None:
    if os.environ.get("AUDIT_IN_SCOPE") == "1":
        return
    if shutil.which("systemd-run") is None:
        raise SystemExit("systemd-run is unavailable; refusing to run without a task cap")
    unit = f"trafficflow-workday-holiday-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    cmd = ["systemd-run", "--user", "--scope", "-q", f"--unit={unit}", "-p", f"TasksMax={cap}",
           "env", "AUDIT_IN_SCOPE=1", f"AUDIT_SCOPE_UNIT={unit}", sys.executable, "-m", f"{PKG}.run_all", *sys.argv[1:]]
    os.execvp(cmd[0], cmd)


def cgroup_dir() -> Path:
    rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
    return Path("/sys/fs/cgroup") / rel.lstrip("/")


def verify_scope(cap: int) -> dict:
    cg = cgroup_dir()
    pids_max = (cg / "pids.max").read_text().strip()
    members = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    ok = pids_max == str(cap) and os.getpid() in members and cg.name.endswith(".scope")
    info = {"cgroup": cg.as_posix(), "pids_max": pids_max, "controller_pid": os.getpid(),
            "controller_is_member": os.getpid() in members, "unit": os.environ.get("AUDIT_SCOPE_UNIT"), "ok": ok}
    if not ok:
        raise SystemExit(f"scope check failed: {info}")
    return info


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


class Job:
    def __init__(self, name: str, argv: list[str], out: Path | None):
        self.name, self.argv, self.out = name, argv, out
        self.proc = None
        self.started = None
        self.status = "pending"

    def done(self) -> bool:
        if self.out is None or not self.out.with_suffix(".json").is_file():
            return False
        data = C.read_json(self.out.with_suffix(".json"))
        if data.get("status") != "complete":
            return False
        # replay shards must match the intervention version; the profile marker only needs to be complete
        return self.name == "profile" or data.get("code_version") == C.CODE_VERSION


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
    while pending or running:
        for job in list(running):
            code = job.proc.poll()
            if code is None:
                continue
            running.remove(job)
            job.status = "ok" if code == 0 and job.done() else f"exit_{code}"
            if job.status != "ok":
                failures.append(job.name)
            print(f"[audit] {job.status} {job.name} {time.time() - job.started:.0f}s "
                  f"(running={len(running)} pending={len(pending)})", flush=True)
        snap = snapshot(cg)
        for key in ("pids_current", "threads", "rss_gb"):
            peak[key] = max(peak[key], snap[key])
        peak["running"] = max(peak["running"], len(running))
        while pending and snap["pids_current"] + 1 <= cap - MARGIN:
            job = pending.pop(0)
            log = (C.AUDIT_DATA / "logs" / f"{job.name}.log")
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
    subprocess.run(["git", "add", PKG.replace(".", "/")], cwd=CODE, check=True, env=env)
    message = "Workday/holiday CPU audit: official 2023 calendar against the seven-row DOW on eight Adaptive32 runs"
    subprocess.run(["git", "commit", "-q", "-m", message], cwd=CODE, check=True, env=env)
    subprocess.run(["git", "push"], cwd=CODE, check=True, env=env)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-threads", type=int, default=C.TASKS_MAX)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cap = min(args.max_threads, C.TASKS_MAX)
    reexec_in_scope(cap)
    scope = verify_scope(cap)
    C.AUDIT_DATA.mkdir(parents=True, exist_ok=True)
    (C.OUT / "tables").mkdir(exist_ok=True)
    state: dict = {"scope": scope, "started": C.now(), "cap": cap}
    jobs = build_jobs()
    state["jobs"] = len(jobs)
    t0 = time.time()
    run_pool(jobs, cap, cgroup_dir(), state)
    state["replay_seconds"] = time.time() - t0
    if state["failures"]:
        C.write_json(C.OUT / "tables" / "run_state.json", state)
        raise SystemExit(f"failed jobs: {state['failures']}")
    subprocess.run([sys.executable, "-m", f"{PKG}.report"], cwd=CODE, check=True,
                   env={**os.environ, "PYTHONPATH": CODE.as_posix()})
    state["finished"] = C.now()
    state["wall_seconds"] = time.time() - t0
    C.write_json(C.OUT / "tables" / "run_state.json", state)
    print(f"[audit] done wall={state['wall_seconds']:.0f}s peak={state['peak']}", flush=True)
    if args.publish:
        sha = publish()
        print(f"[audit] published {sha}", flush=True)


if __name__ == "__main__":
    main()
