"""Local admission. Shared resources() still supplies affinity and cgroup v2 minima."""
import os
from pathlib import Path
import shutil

from analysis.mstt_auto_functional_routing.oracle_learnability.run import GIB, THREADS, resources

# Processes, operator threads, memory GiB, incremental scratch GiB.
LIMITS = {"prepare": (8, 4, 16, 8), "lock": (8, 15, 40, 4),
          "score": (24, 5, 40, 6), "cross": (8, 4, 16, 2)}


def environment(threads):
    env = {k: "1" for k in THREADS}
    env.update(OMP_NUM_THREADS=str(threads), OMP_THREAD_LIMIT=str(threads),
               OMP_MAX_ACTIVE_LEVELS="1", OMP_NESTED="FALSE", OMP_DYNAMIC="FALSE",
               MKL_DYNAMIC="FALSE", NUMEXPR_MAX_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    return env


def snapshot():
    raw = resources()
    cpus, total, available = (raw[k] for k in ("cpus", "total", "available"))
    # Also honor legacy hierarchies on hybrid hosts.
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        for kind in set(controllers.split(",")) & {"cpu", "memory"}:
            base = root/kind
            p = base/relative.lstrip("/")
            while p.is_relative_to(base):
                if kind == "cpu" and (p/"cpu.cfs_quota_us").exists():
                    quota = int((p/"cpu.cfs_quota_us").read_text())
                    if quota > 0:
                        cpus = min(cpus, quota//int((p/"cpu.cfs_period_us").read_text()))
                if kind == "memory" and (p/"memory.limit_in_bytes").exists():
                    limit = int((p/"memory.limit_in_bytes").read_text())
                    total = min(total, limit)
                    available = min(available, limit-int((p/"memory.usage_in_bytes").read_text()))
                p = p.parent
    reserve = max(128*GIB, (15*total+99)//100)
    return dict(cpus=cpus, total=total, available=available, reserve=reserve, load1=raw["load1"],
                workers=min(960*GIB, max(0, available-reserve-8*GIB)))


def process(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
        fields = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in lines)
                  if k in ("VmRSS", "VmHWM", "Threads")}
        return dict(rss=fields["VmRSS"]*1024, peak=fields["VmHWM"]*1024, threads=fields["Threads"])
    except (OSError, KeyError, ValueError):
        return dict(rss=0, peak=0, threads=None)


def disk(scratch, output, checkout, increment=0, report=0, archive=0):
    demands = {}
    for path, size in ((scratch, 6*GIB+increment), (output, GIB+report), (checkout, max(archive, 12_000_000))):
        while not path.exists():
            path = path.parent
        device = path.stat().st_dev
        row = demands.setdefault(device, dict(paths=[], free=shutil.disk_usage(path).free, need=0))
        row["paths"].append(str(path))
        row["need"] += size
    return [r for r in demands.values() if r["free"] < r["need"]]


def cpu_cap(hw, args):
    return max(0, min(120, args.cpus, hw["cpus"]-1))


class Admission:
    def __init__(self, stage, args, paths, pending):
        jobs, threads, gib, scratch = LIMITS[stage]
        self.args, self.paths = args, paths
        self.memory, self.scratch = gib*GIB, scratch*GIB
        self.start = snapshot()
        cap = cpu_cap(self.start, args)
        self.pool = sorted(os.sched_getaffinity(0))[:cap]
        self.limits = dict(stage=jobs, user=args.jobs or jobs, cpu=cap,
                           memory=self.start["workers"]//self.memory, pending=pending)
        slots = min(self.limits.values())
        self.limits["disk"] = next((i for i in range(slots, 0, -1)
                                    if not disk(*paths, increment=i*self.scratch)), 0)
        self.slots = min(self.limits.values())
        self.threads = min(threads, cap//max(1, self.slots))
        self.peak = 0
        self.wait = {}

    def allocate(self, active):
        hw = snapshot()
        used = {i for _, _, cpus in active.values() for i in cpus}
        free = [i for i in self.pool if i not in used and i in os.sched_getaffinity(0)]
        remaining = cpu_cap(hw, self.args)-len(used)
        threads = min(remaining, len(free), self.threads)
        metrics = [process(child.pid) for child, _, _ in active.values()]
        needed = self.memory+sum(max(0, self.memory-m["rss"]) for m in metrics)
        shortage = disk(*self.paths, increment=(1+len(active))*self.scratch)
        self.wait = {}
        if (not self.slots or threads < 1 or shortage or hw["workers"] < needed
                or any(m["peak"] > self.memory for m in metrics)):
            self.wait = dict(cpu_remaining=remaining, disk=shortage, memory_required=needed,
                             live=hw, stage_limits=self.limits, processes=metrics)
            return []
        self.peak = max(self.peak, len(active)+1)
        return free[:threads]
