"""Preserve the CPU2 cgroup, memory, disk and live-worker checks."""
import os

from analysis.mstt_afr_conditional_tendency_audit.capacity import (
    Admission, GIB, cpu_cap, disk, environment, process, snapshot)

# Slots, useful operator threads, RSS GiB, incremental disk GiB.
# Decode includes 20 training days per seed. Cross includes full-side arrays,
# sorting scratch and sparse matching cells. Projection uses one day per worker.
LIMITS = dict(prepare=(16, 2, 18, 12), history=(4, 1, 8, 1), controls=(12, 1, 10, 2),
              lock=(8, 15, 48, 3), test=(16, 2, 16, 4), diagnostics=(4, 1, 10, 2),
              score=(24, 5, 24, 5), cross=(16, 1, 32, 3), report=(1, 4, 48, 1))


class Budget(Admission):
    def __init__(self, stage, args, paths, pending):
        jobs, threads, memory, scratch = LIMITS[stage]
        self.args, self.paths = args, paths
        self.memory, self.scratch = memory*GIB, scratch*GIB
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
        self.peak, self.wait = 0, {}
