"""Common physical device identity, authorization and process-lifetime locking."""
import ctypes
import fcntl
import os
from pathlib import Path
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET

import task_runtime as rt
from experiment_archive import require
from .protocol import CAP


def probe(uid=None):
    cmd = ["nvidia-smi","-q","-x"]
    if uid:
        cmd.extend(["-i",uid])
    root = ET.fromstring(subprocess.check_output(cmd,timeout=20))
    rows = {}
    for gpu in root.findall("gpu"):
        key = gpu.findtext("uuid")
        require(key == "GPU-"+str(uuid.UUID(key[4:])) and key not in rows,key)
        index = gpu.findtext("minor_number")
        r = rows[key] = dict(time=time.time(),index=index,uuid=key,model=gpu.findtext("product_name"),
                             valid=False,pids=[],mode=gpu.findtext("compute_mode"))
        try:
            for field in ("used","total","free","reserved"):
                r[field] = int(gpu.findtext("fb_memory_usage/"+field).split()[0])
            r["util"] = int(gpu.findtext("utilization/gpu_util").split()[0])
            procs = gpu.find("processes")
            if procs is None or (procs.text or "").strip() == "N/A":
                continue
            r["pids"] = [int(p.findtext("pid")) for p in procs.findall("process_info")]
            r["valid"] = (r["mode"] == "Default" and 0 <= r["util"] <= 100 and min(r["used"],r["free"]) >= 0
                          and abs(r["total"]-r["reserved"]-r["used"]-r["free"]) <= 32
                          and os.access("/dev/nvidia"+index,os.R_OK|os.W_OK))
        except (ValueError,TypeError,AttributeError,IndexError) as exc:
            r["error"] = str(exc)
    require(rows and (not uid or list(rows)==[uid]),"missing physical GPU")
    return rows


def empty(r):
    return r["valid"] and not r["pids"] and r["used"] <= 32 and r["util"] == 0


def allowed():
    rows = probe()
    mapping = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],
                                      text=True,timeout=20)
    require({u.strip():i.strip() for i,u in (line.split(",") for line in mapping.splitlines())}
            == {k:r["index"] for k,r in rows.items()},"device index mismatch")
    for var in ("NVIDIA_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","SLURM_JOB_GPUS","SLURM_STEP_GPUS"):
        mask = os.getenv(var)
        if mask is not None and mask != "all":
            tokens = mask.split(",")
            rows = {k:r for k,r in rows.items() if k in tokens or r["index"] in tokens}
    require(rows and any(r["valid"] for r in rows.values()),"no valid authorized GPU telemetry")
    return {k:r["index"] for k,r in rows.items() if os.access("/dev/nvidia"+r["index"],os.R_OK|os.W_OK)}


def acquire(path):
    require(path == path.resolve() and not path.is_symlink(),path)
    fd = path.open("r+" if path.name.startswith("GPU-") else "a")
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    return fd


def inode(st):
    return [st.st_dev,st.st_ino]


def binding(uid):
    path = rt.gpu_lock_dir()/(uid+".lock")
    require(path == path.resolve() and path.is_file(),path)
    return dict(path=str(path),inode=inode(path.stat()))


def verify_fd(fd,path):
    require(inode(os.fstat(fd)) == inode(path.stat()) and path == path.resolve(),path)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    require(acquire(path) is None, "lock not visible through shared path")


def check_limit(active):
    require(len(active) == len(set(a["uuid"] for a in active.values())) <= CAP,active)


def check_device(uid):
    # The driver enumerates the masked device before the first CUDA context.
    driver = ctypes.CDLL("libcuda.so.1")
    count,dev = ctypes.c_int(),ctypes.c_int()
    buf = (ctypes.c_ubyte*16)()
    require(os.environ["CUDA_VISIBLE_DEVICES"] == uid and driver.cuInit(0)==0
            and driver.cuDeviceGetCount(ctypes.byref(count))==0 and count.value==1
            and driver.cuDeviceGet(ctypes.byref(dev),0)==0
            and driver.cuDeviceGetUuid(ctypes.byref(buf),dev)==0
            and "GPU-"+str(uuid.UUID(bytes=bytes(buf)))==uid,"CUDA UUID mismatch")
