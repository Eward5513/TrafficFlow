"""GPU4-specific direct persistence and effective resource limits. No local fallback."""
import io
import sys
import os
from pathlib import Path
import time

from data_root import output_root

GIB = 1024 ** 3
CPU2 = Path("/mnt/cpu2Data")
TARGET = CPU2 / "tzhang174/TrafficFlow"
SOURCE = "10.120.16.205:/data"
STATS = dict(checkpoint_bytes=0, serialize_seconds=0., write_seconds=0.)
_buffers = {}
_device = None


def resources():
    mem = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("MemTotal:", "MemAvailable:"))}
    available, total = mem["MemAvailable"], mem["MemTotal"]
    cpus = min(96, len(os.sched_getaffinity(0)))
    root = Path("/sys/fs/cgroup")
    node = root / Path("/proc/self/cgroup").read_text().strip().split(":")[-1].lstrip("/")
    while node.is_relative_to(root):
        if (node / "memory.max").is_file():
            limit = (node / "memory.max").read_text().strip()
            if limit != "max":
                total = min(total, int(limit))
                available = min(available, int(limit) - int((node / "memory.current").read_text()))
        if (node / "cpu.max").is_file():
            quota, period = (node / "cpu.max").read_text().split()
            if quota != "max":
                cpus = min(cpus, int(quota) // int(period))
        node = node.parent
    return dict(available=available, total=total, reserve=max(64 * GIB, total // 5), cpus=cpus)


def check_mount(path=None):
    global _device
    lines = Path("/proc/self/mounts").read_text().splitlines()
    if not any(row.split()[:3] == [SOURCE, str(CPU2), "nfs4"] and "rw" in row.split()[3].split(",")
               for row in lines):
        raise OSError("CPU2 NFS is absent or read-only")
    dev = CPU2.stat().st_dev
    if output_root().resolve() != TARGET or TARGET.stat().st_dev != dev or _device not in (None, dev):
        raise OSError("CPU2 root/device changed")
    if not os.access(TARGET, os.W_OK | os.X_OK):
        raise PermissionError(TARGET)
    _device = dev
    parent = Path(path or TARGET).resolve()
    if not parent.is_relative_to(TARGET):
        raise OSError(f"not a CPU2 result: {parent}")
    while not parent.exists():
        parent = parent.parent
    if parent.stat().st_dev != dev:
        raise OSError("unexpected result filesystem")
    return dict(source=SOURCE, mount=str(CPU2), fstype="nfs4", device=dev, root=str(TARGET))


def guard_writes():
    """Also cover mkdir/open/rename inside inherited archive and monitor writers."""
    check_mount()

    def verify(event, args):
        if event == "open":
            if not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                return
            names = args[:1]
        elif event in ("os.remove", "os.mkdir"):
            names = args[:1]
        elif event == "os.rename":
            names = args[:2]
        else:
            return
        for name in names:
            if isinstance(name, (str, bytes)) and os.fsdecode(name).startswith(str(CPU2) + "/"):
                check_mount(os.fsdecode(name))

    os.environ.setdefault("TRAFFICFLOW_CPU2_OUTPUT_ROOT", str(TARGET))
    os.environ.setdefault("TRAFFICFLOW_CPU2_MOUNT_SOURCE", SOURCE)
    sys.addaudithook(verify)


def direct():
    return os.getenv("MSTT_AFR_DIRECT") == "1"


def append(path, line):
    now = time.monotonic()
    if path not in _buffers:
        _buffers[path] = io.StringIO(), now
    lines, start = _buffers[path]
    lines.write(line)
    if lines.tell() >= 65536 or now - start >= 5:
        flush(path)


def flush(path=None):
    for p in ([path] if path else list(_buffers)):
        check_mount(p)
        if not p.parent.is_dir():
            p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(_buffers[p][0].getvalue())
        del _buffers[p]


def checkpoint(path, payload):
    import torch

    from reimplementation.common.utils.checkpoint import CHECKPOINT_KEYS
    if not set(CHECKPOINT_KEYS).issubset(payload):
        raise ValueError("missing checkpoint fields")
    check_mount(path)
    start = time.monotonic()
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    view = buffer.getbuffer()
    ready = time.monotonic()
    pending = path.with_suffix(f".{os.getpid()}.tmp")
    with pending.open("wb") as stream:
        for offset in range(0, len(view), 8 << 20):
            stream.write(view[offset:offset+(8 << 20)])
        stream.flush()
        os.fsync(stream.fileno())
    check_mount(path)
    os.replace(pending, path)
    STATS["checkpoint_bytes"] += len(view)
    STATS["serialize_seconds"] += ready - start
    STATS["write_seconds"] += time.monotonic() - ready


class ValidationCache:
    """One TaskRun pins the base loaders. Only additional validation seeds are evictable."""
    def __init__(self, run, limit, seconds):
        from collections import OrderedDict
        import hashlib

        self.entries = OrderedDict()
        self.stats = dict(hits=0, misses=0, evictions=0, load_seconds=seconds)
        self.limit = min(limit, int(os.getenv("MSTT_AFR_CACHE_GIB", "128"))) * GIB
        self.size = sum(self.bytes(d) for d in run.datasets.values())
        if self.size > self.limit:
            raise MemoryError("base datasets exceed cache budget")
        d = run.datasets.get("validation")
        if d is not None:
            self.key = (run.config["dataset_id"], d.split, run.rate, run.package["split_manifest_sha256"],
                        run.package["state_normalization_sha256"], run.config["input_normalization_mode"],
                        tuple(run.graph_info["node_ids"]), run.config["calendar_sha256"],
                        hashlib.sha256((Path(run.config["sampling_root"]).parent /
                                        "all_sp_c_normalization.json").read_bytes()).hexdigest(),
                        tuple(zip(d.dates, map(int, d.target_slot))))
            run.loaders["validation"].validation_cache = self

    @staticmethod
    def bytes(d):
        return sum(getattr(d, k).nbytes for k in ("x", "y", "x_raw", "y_raw", "target_slot",
                                                 "day_index", "window_start_slot", "day_type")) + getattr(
            getattr(d, "routes", None), "nbytes", 0)

    def evict(self):
        _, old = self.entries.popitem(last=False)
        self.size -= self.bytes(old.dataset)
        self.stats["evictions"] += 1

    def clear(self):
        while self.entries:
            self.evict()

    def get(self, seed, base):
        key = self.key, seed
        mem = resources()
        need = self.bytes(base)
        while self.entries and mem["available"] < mem["reserve"] + 3 * need:
            self.evict()
            mem = resources()
        if key in self.entries:
            self.stats["hits"] += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        while self.entries and self.size + need > self.limit:
            self.evict()
        if mem["available"] < mem["reserve"] + 3 * need:
            raise MemoryError("validation working set would violate RAM reserve")
        self.stats["misses"] += 1
        self.start = time.monotonic()

    def put(self, seed, loader):
        self.stats["load_seconds"] += time.monotonic() - self.start
        n = self.bytes(loader.dataset)
        if self.size + n <= self.limit:
            self.entries[self.key, seed] = loader
            self.size += n
