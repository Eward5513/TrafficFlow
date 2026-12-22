"""Version, CPU2 and GPU4 boundaries. Never call a training or legacy audit entry point."""

import fcntl
import importlib.metadata
import os
from pathlib import Path
import socket
import subprocess
import sys

from analysis.mstt_temporal_mix_e_rep_audit.resources import mount
from analysis.mstt_temporal_mix_e_rep_audit.share96.runtime import MountWait, checked
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha
from data_root import code_root, output_root, tmp_root
from MSTT.run_temporal_mix_e_stage2 import GIB, THREAD_VARIABLES
from MSTT.run_time_decomposition import cmdline

from . import BATCH, FREQUENCIES, HERE, REPORT, SPEC
from .storage import control

PREVIOUS = "mstt-rep-share96-v1"


def previous():
    old = control().parent / PREVIOUS
    if not old.exists():
        return dict(phase="absent", bound=False)
    settings = checked(old / "settings.json")
    checkout = settings["identity"]["roots"]["code_root"]
    state = read(old / "status.json")
    different = Path(checkout) != code_root()
    busy = False
    with (old / "queue.lock").open("rb") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
    pid = state.get("pid")
    held = (busy or bool(state.get("active")) or bool(state.get("awaiting_receipt"))
            or state["phase"] not in ("complete", "partial", "blocked", "stopped", "report_input_failure")
            or (pid and "MSTT.run_rep_learning_auto" in cmdline(pid)))
    return dict(batch=PREVIOUS, phase=state["phase"], head=state.get("commit"), pid=pid, checkout=checkout,
                heartbeat=(old / "heartbeat").stat().st_mtime, queue_busy=busy,
                active=list(state.get("active", {})), bound=bool(not different and held))


def configure():
    os.environ.setdefault("TRAFFICFLOW_CODE_ROOT", str(HERE.parents[1]))
    check(code_root() == Path.cwd().resolve() and socket.gethostname().split(".")[0].lower() == "gpu4",
          "launch in the GPU4 checkout root")
    old = control().parent / PREVIOUS / "settings.json"
    if old.is_file():
        identity = checked(old)["identity"]
        root = Path(identity["root"])
        check(root.parts[-3:] == ("trafficflow", "audits", PREVIOUS), root)
        check(Path(identity["cpu2"]) == output_root() and
              Path(identity["lock_root"]) == control().parent / "gpu_uuid_locks", old)
        os.environ.setdefault("TRAFFICFLOW_CPU2_CANONICAL", identity["canonical"])
        os.environ.setdefault("TRAFFICFLOW_BULK_ROOT", str(root.parents[2]))
        check(os.environ["TRAFFICFLOW_CPU2_CANONICAL"] == identity["canonical"], old)
    for name in ("TRAFFICFLOW_CPU2_CANONICAL", "TRAFFICFLOW_BULK_ROOT"):
        check(os.environ.get(name), f"{name} missing and no prior registration")
    os.environ["TRAFFICFLOW_DATA_ROOT"] = str(output_root())
    check(control().resolve() == control() and not tmp_root().is_relative_to(code_root()), control())


def threads(count):
    return {k: str(count) for k in (*THREAD_VARIABLES, "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def root_dir():
    return Path(os.environ["TRAFFICFLOW_BULK_ROOT"]) / "trafficflow/audits" / BATCH


def mounts():
    bulk = Path(os.environ["TRAFFICFLOW_BULK_ROOT"])
    official = output_root()
    check(bulk.is_absolute() and bulk.resolve() == bulk and not bulk.is_relative_to(official)
          and not bulk.is_relative_to(code_root()) and not official.is_relative_to(code_root()), bulk)
    result = {}
    for name, p in (("canonical", official), ("bulk", bulk)):
        try:
            result[name] = mount(p, canonical=name == "canonical", writable=name == "bulk")
        except (FileNotFoundError, ValueError, subprocess.SubprocessError) as exc:
            raise MountWait(f"cannot verify CPU2 {p}: {exc}") from exc
    if result["canonical"]["source"] != result["bulk"]["source"]:
        raise MountWait(f"CPU2 exports differ {result}")
    for p, base in [(root_dir(), bulk), (bulk / "trafficflow/audits", bulk),
                    (official / "xuancheng26/training_data_3s", official),
                    (official / "xuancheng26/training_results_3s", official)]:
        check(p.resolve() == p, p)
        if p.exists() and p.stat().st_dev != base.stat().st_dev:
            raise MountWait(f"unexpected device {p}")
    os.environ["NID_BULK_DEVICE"] = str(bulk.stat().st_dev)
    return result


def capacity(jobs):
    per_freq = SPEC["per_frequency_gib"]*GIB
    peak = per_freq*len(FREQUENCIES)
    retained = count = 0
    for freq in FREQUENCIES:
        used = 0
        for stage in jobs[freq]["completed"]:
            # recover() verified these immutable stages. Leave unsealed blocks and pending files uncredited.
            folder = root_dir() / "evidence" / freq / stage
            for path in folder.rglob("*.npy"):
                used += path.stat().st_size
                count += 1
        retained += min(per_freq, used)
    records = {}
    for name, parent in (("bulk", root_dir()), ("delivery", HERE)):
        request = 2*peak-retained if name == "bulk" else 12_000_000
        inodes = max(1000, 120000-count) if name == "bulk" else 128
        margin = 5*GIB if name == "bulk" else 0
        stats = os.statvfs(parent)
        free = stats.f_bavail*stats.f_frsize
        check(free >= request+margin and stats.f_favail >= inodes,
              f"{parent}: need {request+margin} bytes and {inodes} inodes, have {free}, {stats.f_favail}")
        records[name] = dict(free=free, inodes=stats.f_favail, peak=peak, needed=request,
                             needed_inodes=inodes, margin=margin)
    return records


def git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=code_root()).strip()


def identity():
    root = code_root()
    branch = git("branch", "--show-current")
    check(branch == "exp/mstt-rep_learning", branch)
    check(not previous()["bound"], "Share96 still owns this checkout")
    files = [root / p for p in ("data_root.py", "task_runtime.py", "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv",
                                 "analysis/mstt_temporal_mix_e_adaptive0_nid_audit/common.py",
                                 "analysis/mstt_temporal_mix_e_rep_audit/__init__.py",
                                 "analysis/mstt_temporal_mix_e_rep_audit/resources.py", "reimplementation/stgcn/validation.py")]
    for sub in ("MSTT", "reimplementation/common", "analysis/mstt_id_pretrain", "analysis/mstt_temporal_mix_e_rep_audit/share96",
                "analysis/mstt_temporal_mix_e_stage2_audit", "analysis/mstt_temporal_mix_e_stage2_w112_audit", "analysis/mstt_nid_time_audit"):
        files.extend((root / sub).rglob("*.py"))
    files.extend((root / "MSTT/configs").rglob("*.json"))
    history = HERE.parent / "mstt_id_pretrain_ffn96"
    files.extend(history / f for f in ("manifest.json", "run_status.csv", "checkpoint_comparison.csv"))
    for freq in FREQUENCIES:
        files.append(history / "clusters/road" / freq / "manifest.json")
        files.extend(history / "clusters/road" / freq / "k_4" / file
                     for file in ("assignments.csv", "assignments.npy", "manifest.json"))
    files.extend([HERE / "README.md", HERE / "protocol.json"])
    return dict(host=socket.gethostname(), checkout=str(root), branch=branch, head=git("rev-parse", "HEAD"),
                implementation=digest({str(f.relative_to(root)): sha(f) for f in files}),
                python=sys.version, interpreter=sys.executable, config=digest(SPEC), scratch=str(root_dir()),
                output=str(output_root()), canonical=os.environ["TRAFFICFLOW_CPU2_CANONICAL"],
                tmp=str(tmp_root()), delivery=str(REPORT),
                packages={p: importlib.metadata.version(p) for p in ("torch", "numpy", "scikit-learn", "matplotlib")})
