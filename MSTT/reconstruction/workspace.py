"""Batch-private scratch and immutable storage identities for the GPU1 matrix."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import data_root as dr
import experiment_archive as ar
import task_runtime as rt
from experiment_archive import require

POLICY = "gpu1_stream_v1"


def mount(path):
    fields = subprocess.check_output(
        ["findmnt","-n","-T",str(path),"-o","TARGET,SOURCE,FSTYPE,OPTIONS"], text=True).split()
    require(len(fields) == 4 and "rw" in fields[3].split(","), f"mount unavailable or read-only: {path}")
    target, source, kind = fields[:3]
    require(path.stat().st_dev == Path(target).stat().st_dev and os.access(path, os.W_OK | os.X_OK), path)
    return dict(path=str(path), target=target, source=source, kind=kind, device=path.stat().st_dev,
                inode=path.stat().st_ino)


def activate(batch, scratch, command):
    require(socket.gethostname().split(".")[0].lower() == "gpu1", POLICY)
    require(batch == rt.validate_task_id(batch) and scratch.is_absolute() and scratch.resolve() == scratch
            and scratch.is_dir() and scratch.stat().st_uid == os.getuid(), "unsafe scratch")
    local = mount(scratch)
    require(local["target"] != "/" and local["kind"] not in ("nfs","nfs4","tmpfs")
            and scratch.name == "trafficflow-main_exp", "expected dedicated mounted local root")
    work = ar.safe(scratch,batch)
    lock = ar.safe(ar.cpu_root(),Path(".trafficflow-snapshots")/batch/"retiring.json")
    require(command=="retire" or not lock.exists(), "retired batch, see CPU2 control archive")
    if command == "run":
        require(not (rt.control_dir()/"mstt_reconstruction"/batch).exists(), "legacy batch exists")
        work.mkdir(mode=0o700, exist_ok=True)
        require(not (lock.parent/"identity.json").exists() and
                all(p.name in ("runtime","controller-01.log","tmux.sock") for p in work.iterdir()),
                "reserved batch or unexpected prior content")
    require(work.is_dir() and work.stat().st_dev == scratch.stat().st_dev and work.stat().st_uid == os.getuid(), work)
    for k in ("TRAFFICFLOW_RESULT_REL","TRAFFICFLOW_AUDIT_SOURCES","TRAFFICFLOW_EVIDENCE_MAP",
              "TRAFFICFLOW_AUDIT_GENERATION"):
        os.environ.pop(k, None)
    os.environ.update(MSTT_RECONSTRUCTION_WORK=str(work), TRAFFICFLOW_BATCH_ID=batch)
    set_temp(work/"runtime")
    require(rt.private_batch() == work, work)


def set_temp(root, env=None):
    current = env is None
    if current:
        env = os.environ
    require(root == root.resolve() and root.is_relative_to(rt.private_batch()), root)
    root.mkdir(parents=True, exist_ok=True)
    for key in ("TEMP","TMP","TMPDIR"):
        env[key] = str(root)
    for key in ("XDG_CACHE_HOME","CUDA_CACHE_PATH","TORCH_HOME","TORCH_EXTENSIONS_DIR",
                "TORCHINDUCTOR_CACHE_DIR","TRITON_CACHE_DIR","MPLCONFIGDIR","NUMBA_CACHE_DIR"):
        env[key] = str(root/key.lower())
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if current:
        sys.dont_write_bytecode = True
        tempfile.tempdir = str(root)


def lock_identity(path):
    st = path.stat()
    require(not path.is_symlink() and path.resolve() == path, path)
    return [st.st_dev,st.st_ino]


def identity(uuids):
    work = rt.private_batch()
    cpu = ar.cpu_root()
    require(work and cpu == dr.output_root() and cpu.is_relative_to("/mnt") and work.stat().st_dev != cpu.stat().st_dev,
            "expected mounted CPU2 output and separate private scratch")
    locks = rt.gpu_lock_dir()
    return dict(local=mount(work.parent), work=mount(work), remote=mount(cpu), locks=lock_identity(locks),
                devices={u:lock_identity(locks/(u+".lock")) for u in sorted(uuids)})


def check(plan):
    if "storage" in plan:
        expected = plan["storage"]
        require(identity(expected["devices"]) == expected, "batch mount or UUID lock identity changed")
        require(rt.private_batch().name == plan["batch"], "batch workspace changed")
        if "settings" in plan["config"]:
            require(dr.data_root() == dr.output_root() == ar.cpu_root() and
                    mount(dr.xuancheng26_training_3s_root()) == plan["data_mount"], "changed CPU2 data mount")


def remote(plan):
    """Separate from the three frozen products, even after final delivery."""
    cpu = ar.cpu_root()
    require(cpu == dr.output_root() and cpu.stat().st_dev == plan["storage"]["remote"]["device"], cpu)
    return ar.safe(cpu, Path(".trafficflow-snapshots")/plan["batch"]/plan["generation"])


def reserve(plan):
    check(plan)
    base = remote(plan)
    base.parent.mkdir(parents=True,exist_ok=True)
    with ar.locked(base.parent/"generation.lock"):
        marker = base.parent/"identity.json"
        require(not marker.exists() and not base.exists(), "batch already reserved on CPU2")
        ar.record(marker,dict(batch=plan["batch"],generation=plan["generation"],plan=ar.identifier(plan)))
        ar.record(base/"plan.json",plan)
    print(dict(storage=plan["storage"],tasks=str(rt.tasks_root()),temporary=tempfile.gettempdir(),
               cache=str(rt.task_dir("mstt_mapped_windows")/"window_cache"),
               locks=plan["lock_dir"], snapshots=str(base),output=plan["cpu_root"],
               log_root=str(rt.task_dir("reconstruct_"+plan["batch"])/"logs"),
               control=str(rt.private_batch()/"control"), python=sys.executable,argv=sys.argv),flush=True)
