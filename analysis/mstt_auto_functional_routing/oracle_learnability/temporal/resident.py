"""One anonymous tmpfs allocation per live object. Only the controller owns its lifetime."""
import math
import mmap
import os
from pathlib import Path
import shutil
import tempfile

from ..frozen.inventory import SHARD
from ..protocol import N, SIZE, W, require

SHM = Path("/dev/shm")
CALENDAR = ("target_slot", "window_start_slot", "day_index", "day_type")
FLAT = [[SIZE, 1152], "float32"]
FIELDS = dict(SHARD, values=[[W, 12, N, 6], "float32"], flat=FLAT,
              **{k: [[W], "int64"] for k in CALENDAR})
WIDTH = dict(float32=4, float64=8, uint8=1, bool=1, int64=8)
OFFSETS = {}
BYTES = 0
for field, (shape, dtype) in FIELDS.items():
    OFFSETS[field] = BYTES
    BYTES += math.prod(shape)*WIDTH[dtype]*40


def capacity():
    mounts = Path("/proc/self/mounts").read_text().splitlines()
    require(any(line.split()[1:3] == [str(SHM), "tmpfs"] and "rw" in line.split()[3].split(",")
                for line in mounts) and SHM.resolve() == SHM and os.access(SHM, os.W_OK | os.X_OK),
            "writable GPU4 tmpfs required")
    return shutil.disk_usage(SHM)


def allocate():
    # No persistent filename, including on controller/worker death.
    f = tempfile.TemporaryFile(dir=SHM)
    try:
        require(os.fstat(f.fileno()).st_dev == SHM.stat().st_dev, "unexpected shared device")
        os.posix_fallocate(f.fileno(), 0, BYTES)
        return f
    except BaseException:
        f.close()
        raise


def mapping(req):
    import numpy as np

    fd = int(os.environ["AFR5_RAM_FD"])
    stat = os.fstat(fd)
    require([stat.st_dev, stat.st_ino, stat.st_size] == req["shared_identity"]
            and stat.st_size == BYTES, "wrong resident object")
    # The writer publishes on process exit. Readers have private, demand-paged
    # views so an accidental in-place operation cannot modify another trajectory.
    writable = req["stage"] in ("prepare", "cache", "rebuild")
    buf = mmap.mmap(fd, BYTES, access=mmap.ACCESS_WRITE if writable else mmap.ACCESS_COPY)
    return {k: np.ndarray((40*shape[0], *shape[1:]), dtype, buffer=buf, offset=OFFSETS[k])
            for k, (shape, dtype) in FIELDS.items()}


def portion(memory, first, count=1):
    result = {}
    for k, array in memory.items():
        n = FIELDS[k][0][0]
        result[k] = array[first*n:(first+count)*n]
    return result


def batch_from(part):
    import torch

    windows = len(part["values"])
    require(part["fixed"].size == windows * N, "fixed route alignment")
    return dict(x=torch.from_numpy(part["values"]),
                fixed_route_ids=torch.from_numpy(part["fixed"].reshape(windows, N)),
                **{k: torch.from_numpy(part[k]) for k in CALENDAR})
