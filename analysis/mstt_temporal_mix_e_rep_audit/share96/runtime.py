"""Storage and machine checks. Scheduler coordination stays local even during a server outage."""
from collections import defaultdict
import errno
import os
from pathlib import Path
import socket
import subprocess
import tempfile

from data_root import PathLayoutError, code_root, data_root, output_root, tmp_root, runtime_roots
from task_runtime import gpu_lock_dir, tasks_root
from reimplementation.common.errors import ReimplementationError
from MSTT.run_temporal_mix_e_stage2 import GIB
from analysis.mstt_temporal_mix_e_stage2_audit.run import code_identity
from analysis.mstt_temporal_mix_e_stage2_audit.common import DATA, check, digest, read, sha
from analysis.mstt_temporal_mix_e_stage2_w112_audit import PRIOR
from ..resources import mount, cpu_budget
from . import OLD, SPEC, BATCH, control


class MountWait(RuntimeError):
    pass


def mount_error(exc):
    if isinstance(exc, (MountWait, subprocess.TimeoutExpired)):
        return True
    if isinstance(exc, subprocess.CalledProcessError):
        return bool(exc.cmd and exc.cmd[0] == "findmnt")
    return isinstance(exc, OSError) and exc.errno in {
        errno.EIO, errno.ESTALE, errno.ENOTCONN, errno.ETIMEDOUT, errno.EHOSTDOWN,
        errno.EHOSTUNREACH, errno.ENETDOWN, errno.ENETUNREACH, errno.ECONNRESET,
    }


def failure_kind(exc):
    # Publication can wrap a filesystem error in a path-contract exception.
    if isinstance(exc, PathLayoutError) and isinstance(exc.__cause__, OSError):
        return failure_kind(exc.__cause__)
    if mount_error(exc):
        return "mount"
    if isinstance(exc, (ValueError, LookupError, TypeError, FileNotFoundError, AssertionError,
                        ArithmeticError, ImportError, AttributeError, SystemExit, ReimplementationError,
                        PathLayoutError)):
        return "permanent"
    return "transient"


def roots():
    gpu4 = socket.gethostname().split(".")[0].lower() == "gpu4"
    canonical = os.environ.get("TRAFFICFLOW_CPU2_CANONICAL")
    bulk = os.environ.get("TRAFFICFLOW_BULK_ROOT")
    check(canonical and ":" in canonical and bulk, "configure CPU2 canonical identity and mounted bulk root")
    cpu2 = output_root() if gpu4 else Path(os.environ.get("TRAFFICFLOW_CPU2_ROOT", output_root()))
    scratch = Path(bulk)
    for p in (scratch, cpu2, output_root(), tmp_root()):
        check(p.is_absolute() and p == p.resolve() and not p.is_relative_to(code_root()), p)
    for p in (scratch, cpu2):
        if not p.is_dir():
            raise MountWait(f"CPU2 path unavailable {p}")
        try:
            fs = subprocess.check_output(["findmnt", "-n", "-T", str(p), "-o", "FSTYPE"],
                                         text=True, timeout=10).strip()
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise MountWait(f"cannot verify CPU2 mount {p}") from exc
        if fs not in ("nfs", "nfs4"):
            raise MountWait(f"CPU2 NFS unavailable {p} ({fs})")
    try:
        archive = mount(cpu2, canonical=True, writable=True)
        bulk_mount = mount(scratch, writable=True)
    except FileNotFoundError as exc:
        if exc.filename == "findmnt":
            raise
        raise MountWait("CPU2 disappeared while verifying the mount") from exc
    check(archive["source"] == bulk_mount["source"], "bulk NFS export differs from CPU2")
    os.environ["TRAFFICFLOW_CPU2_OUTPUT_ROOT"] = str(cpu2)
    os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"] = archive["source"]
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    if gpu4:
        os.environ["TRAFFICFLOW_DATA_ROOT"] = str(cpu2)
    check(not data_root().is_relative_to(code_root()), "data root in checkout")
    for tree in (DATA, Path("xuancheng26/training_results_3s")):
        check(not scratch.is_relative_to(cpu2/tree), "bulk under canonical tree")
    check(tasks_root() == scratch/"trafficflow/tasks", "bulk task path")
    root = scratch/"trafficflow/audits"/BATCH
    check(root.resolve() == root and control().resolve() == control(), "unexpected link")
    for p in (root, root/"runtime", root/"mapped", root/"evidence", root/"packages", tasks_root()):
        check(p.resolve() == p and (not p.exists() or p.stat().st_dev == scratch.stat().st_dev), p)
    if gpu4:
        for p in (cpu2/DATA, cpu2/"xuancheng26/training_results_3s", cpu2/".publish-locks",
                  cpu2/".publish-staging", cpu2/".publish-conflicts"):
            check(p == p.resolve() and (not p.exists() or p.stat().st_dev == cpu2.stat().st_dev), p)
    check(output_root().is_dir() and os.access(output_root(), os.W_OK), "output root not writable")
    return cpu2, root


def runtime(root, token):
    folder = root/"runtime"/token
    folder.mkdir(parents=True, exist_ok=True)
    check(folder.resolve() == folder and folder.stat().st_dev == root.stat().st_dev, folder)
    for key in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
        os.environ[key] = str(folder)
    tempfile.tempdir = str(folder)
    os.environ["MSTT_REP_SHARE96"] = "1"


def identity():
    cpu2, root = roots()
    code = code_root()
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True, cwd=code).strip()
    check(branch == "exp/mstt-rep_learning", branch)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=code).strip()
    check(gpu_lock_dir() == tmp_root()/"trafficflow/control/gpu_uuid_locks", "shared locks")
    prior = code/"analysis/mstt_temporal_mix_e_stage2_audit/report"/PRIOR
    transfer = read(prior/"manifest.json")["transfer_sha256"]
    check(transfer == read(OLD/"manifest.json")["prior_transfer_sha256"], "old transfer binding")
    extra = {str(p.relative_to(code)): sha(p) for folder in (OLD.parents[1],
             code/"analysis/mstt_temporal_mix_e_stage2_w112_audit", code/"analysis/mstt_temporal_mix_e_stage2_single_frequency")
             for p in folder.rglob("*.py")}
    return dict(**code_identity(), branch=branch, commit=head, implementation=digest(extra), host=socket.gethostname(),
                roots=runtime_roots(), lock_root=str(gpu_lock_dir()), transfer=transfer, sources=sha(OLD/"sources.json"),
                prior=sha(OLD/"manifest.json"), wrapper=sha(code/"MSTT/run_rep_learning_auto.sh"),
                spec=digest(SPEC), canonical=os.environ["TRAFFICFLOW_CPU2_CANONICAL"], cpu2=str(cpu2), root=str(root))


def plan(cpu2, root):
    old = code_root()/"analysis/mstt_temporal_mix_e_stage2_audit/report"/PRIOR/"transfer_manifest.json"
    check(sha(old) == read(OLD/"manifest.json")["prior_transfer_sha256"], "transfer manifest mismatch")
    mapped = read(old)["mapped_bytes_estimate"]
    # Dual captures, evaluation, four large joint tables and five full witnesses, staging during publication.
    runs = 28*8 + 4*18
    budgets = [(root, mapped+(runs+100+80)*GIB), (output_root(), runs*GIB)]
    if cpu2 != output_root():
        budgets.append((cpu2, runs*GIB))
    required = defaultdict(int)
    for p, amount in budgets:
        required[str(p.stat().st_dev)] += amount
    for p, _ in budgets:
        stats = os.statvfs(p)
        check(stats.f_bavail*stats.f_frsize >= required[str(p.stat().st_dev)]+20*GIB and stats.f_favail >= 100000,
              f"capacity for 32 runs, publication and replay at {p}: {dict(required)}")
    check(cpu_budget() >= 2, "insufficient CPU budget")
    return dict(bytes_by_device=required, mapped_bytes=mapped, max_runs=32, roles=2, margin_gib=20,
                audit_gib=180, threads=dict(train=8, gpu=4, cpu=8), affinity=sorted(os.sched_getaffinity(0)),
                cpu_budget=cpu_budget(), cpu_workers=SPEC["cpu_workers"], reserve_gib=SPEC["reserve_gib"])


def checked(path):
    value = read(path)
    check(value["sha256"] == digest(value["payload"]), f"hash mismatch {path}")
    return value["payload"]


def persist(path, payload):
    from analysis.mstt_temporal_mix_e_stage2_audit.common import write
    write(path, dict(payload=payload, sha256=digest(payload)))
