"""GPU3 paired Stage 2 study. Keep worker imports free of numerical libraries."""
from pathlib import Path

from data_root import code_root, data_root, output_root, tmp_root
from task_runtime import validate_task_id
from analysis.mstt_temporal_mix_e_stage2_audit.common import Audit, check, digest, read, sha

OPS = "mstt_temporal_mix_e_stage2_w112"
PRIOR = "gpu3-stage2-st24-pe8-full"


class Study(Audit):
    def __init__(self, batch):
        self.name = validate_task_id(batch)
        base = tmp_root() / "trafficflow"
        self.control = base / "control" / OPS / self.name
        self.root = base / "audits" / OPS / self.name
        self.report = Path(__file__).resolve().parent / "report" / self.name
        self.input = data_root()
        self.source = self.root / "source/TrafficFlow"
        self.plan = self.control / "plan.json"
        self.stop = self.control / "STOP"
        self.prior = Audit(PRIOR)
        for path, parent in ((self.control, base), (self.root, base), (self.report, self.report.parent)):
            check(path.resolve().is_relative_to(parent.resolve()) and not path.is_symlink(), path)
        for root in (tmp_root(), self.input, output_root()):
            check(not root.resolve().is_relative_to(code_root()), root)

    def load(self):
        super().load()
        pair = self.control / "pairs" / (digest(self.sources) + ".json")
        check(sha(pair) == self.config["pairing_sha256"] and read(pair) == self.sources, "pairing identity")
        return self

    def run(self, key):
        job = self.sources[key]
        return (output_root() if job["kind"] == "new112" else self.source) / job["relative"]

    def package_index(self):
        return self.config["packages"]
