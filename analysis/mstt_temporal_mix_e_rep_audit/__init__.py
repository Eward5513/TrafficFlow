"""GPU4 representation studies. All mutable batch state except the global GPU locks is on CPU2."""
import os
from pathlib import Path

from data_root import data_root, output_root
from task_runtime import tasks_root
from analysis.mstt_temporal_mix_e_stage2_audit.common import Audit, check
from analysis.mstt_temporal_mix_e_stage2_w112_audit import PRIOR, Study as WideStudy

BATCH = "gpu4-rep-w112-frozen96-v1"
D80_BATCH = "gpu4-rep-d80-st16-nojh-v1"
INPUT_FAILURE = 5


class Study(WideStudy):
    dual = True

    def __init__(self, batch=BATCH):
        check(batch in (BATCH, D80_BATCH), batch)
        self.d80 = batch == D80_BATCH
        self.name = batch
        self.root = tasks_root().parent / "audits" / batch
        self.control = self.root / "control"
        self.report = Path(__file__).resolve().parent / "report" / batch
        self.input, self.source = data_root(), output_root()
        self.plan = self.control / "plan.json"
        self.stop = self.control / "STOP"
        self.prior = Audit(PRIOR)
        self.packages = self.root / "packages"
        for path in (self.root, self.control, self.packages, self.root / "mapped", self.root / "cache",
                     self.root / "runtime", self.root / "input", self.root / "workers", self.root / "reports"):
            check(path.resolve() == path, f"unexpected scratch link {path}")
            if path.exists():
                check(path.stat().st_dev == Path(os.environ["TRAFFICFLOW_BULK_ROOT"]).stat().st_dev,
                      f"nested mount in scratch {path}")
        os.environ.update(MSTT_REP_PACKAGES=str(self.packages), MSTT_REP_CACHE=str(self.root / "mapped"))

    def run(self, key):
        return self.source / self.sources[key]["relative"]
