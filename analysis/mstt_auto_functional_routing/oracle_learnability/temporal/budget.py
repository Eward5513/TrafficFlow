"""Reserve monotonic occupancy before registration. The controller alone updates the ledger."""
from pathlib import Path
import signal
import time

from ..frozen.store import seal, stopped, unseal
from ..protocol import require
from .design import LIMIT


class BudgetStop(Exception):
    pass


def boundary(req, seconds=0):
    if stopped(req):
        raise InterruptedError("STOP")
    if req["uuid"] and time.monotonic()+seconds+45 >= req["deadline"]:
        raise BudgetStop("reservation boundary")


def arm(req):
    # A final backstop for a stalled worker. Only this process receives SIGALRM.
    remaining = req["deadline"]-time.monotonic()-20
    if remaining <= 0:
        raise BudgetStop("expired reservation")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining)


class Ledger:
    def __init__(self, ops):
        self.path = ops/"gpu_hours.json"
        if self.path.exists():
            self.rows = unseal(self.path, dict(limit=LIMIT))["attempts"]
        else:
            require(not any((ops/"attempts").glob("*/*/*/*/registered.json")), "lost budget ledger")
            self.rows = {}
            self.save()

    def save(self):
        seal(self.path, dict(limit=LIMIT, attempts=self.rows, **self.summary()))

    def summary(self):
        used = sum(r.get("seconds", 0) for r in self.rows.values())
        held = sum(r["reserved"] for r in self.rows.values() if "seconds" not in r)
        live = sum(max(0, time.monotonic()-r["start"]) for r in self.rows.values() if "seconds" not in r)
        return dict(used_hours=used/3600, live_hours=live/3600, outstanding_hours=held/3600,
                    remaining_seconds=LIMIT-used-held)

    def reserve(self, req, seconds, start):
        key = req["generation"]
        require(key not in self.rows and 0 < seconds <= self.summary()["remaining_seconds"], "reservation")
        self.rows[key] = dict(stage=req["stage"], key=req["key"], uuid=req["uuid"], attempt=req["attempt"],
                              started=time.time(), boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                              start=start, reserved=seconds, deadline=start+seconds)
        self.save()

    def finish(self, token, status, recovered=False):
        row = self.rows[token]
        if "seconds" in row:
            return
        end = time.monotonic()
        ended = time.time()
        conservative = False
        if recovered or end > row["deadline"]:
            # Exclude controller downtime if a sealed worker receipt provides the end of work.
            try:
                receipt = unseal(Path(row["attempt"])/"receipt.json", dict(generation=token, uuid=row["uuid"]))
                end, ended = receipt["end_monotonic"], receipt["ended"]
                status = receipt["status"]
            except (OSError, ValueError, KeyError):
                conservative = True
                end = row["deadline"]
        elapsed = end-row["start"]
        require(elapsed >= 0, "monotonic clock identity")
        row.update(status=status, ended=ended, end=end, seconds=elapsed, conservative=conservative,
                   hours=elapsed/3600)
        row.update(cumulative_hours=self.summary()["used_hours"],
                   remaining_hours=self.summary()["remaining_seconds"]/3600)
        self.save()
