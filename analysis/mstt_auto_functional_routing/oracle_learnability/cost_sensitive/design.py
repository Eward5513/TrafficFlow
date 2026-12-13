"""Locked inputs and independent stage fingerprints. No numerical imports here."""
from pathlib import Path

from data_root import code_root
from ..frozen.plan import classifier_plan
from ..frozen.runtime import code as frozen_code
from ..frozen.store import BATCH as OLD, KEYS
from ..protocol import paths, sha

BATCH = "timee_afr_v3_cost_sensitive_router_cpu2"
VERSION = "afr_cost_sensitive_v3"
REVIEW = "7ed4cc16d1d47fd963feb0f7fd47495f01844c04"
RUN = "e73ebd1863ebd1e6335b872a5e34a565f8346215"
GEN = "64278442f7e448e580ed8c8070ddf7f7"
SIGNATURE = "a0de8660ab2bd45d7f8fc8eec05d80ed424666214a9e45b164d9c4067b6781ba"
FAILED = "f4f41748715ec15e88c827b0df2bc84ab7dce4a95b97e2d1910060618c08ad07"
REPAIR = "C_1h"
NEW = ["I_CE", "I_GAP_CE", "I_EXPECTED_REGRET"]
REFERENCE = "P_CE"
MAE = "best_inflow_mae"
BA = "best_balanced_accuracy"
REPLAY = dict(point_atol=.0005, point_rtol=.00002, metric_atol=1e-5, metric_rtol=1e-5,
              max_daily_flip_fraction=1e-5, max_absolute_cost_per_row=1e-4, forward_batch=4,
              margin="GPU logit gap <= sum(abs(logit changes)) + 1e-6")


def archive():
    return paths(OLD)[2]/"partial_review"/GEN


def plan():
    old = classifier_plan()
    return dict(protocol=VERSION, keys=KEYS, seed=42, priority=NEW, selection=[MAE, BA],
                min_delta=old["min_delta"], maximum=50, neural=old["neural"], parameters=1586,
                input="unchanged FP32 mean96", decision="hard argmax, ties to zero",
                normalization="FP64 mean abs(e1-e0) over train42 only, FP32 normalized weights",
                targets={REFERENCE: "production", **{m: "inflow" for m in NEW}},
                objectives=dict(P_CE="CE(production)", I_CE="CE(inflow)",
                                I_GAP_CE="gap/s * CE(inflow)", I_EXPECTED_REGRET="gap/s * p[1-inflow]"),
                reference="v2 mlp96 except independent C_1h replication", replay=REPLAY,
                gap_bins="unique validation quartiles, right closed, high strictly > q75",
                threshold="validation p1 > t, ties prefer .5 then closest then smallest",
                calibration="ten uniform bins, descriptive only", saturation="p1 <= .001 or >= .999")


def fingerprint(stage):
    here = Path(__file__).resolve().parent
    files = ["design.py", "__main__.py", "runtime.py"]
    files += dict(source=["source.py"], repair=["source.py", "repair.py"],
                  fit=["source.py", "fit.py"], evaluate=["source.py", "evaluate.py"],
                  threshold=["threshold.py"], report=["report.py", "README.md"])[stage]
    result = {str((here/f).relative_to(code_root())): sha(here/f) for f in files}
    # Include helpers actually imported, never the historical directory-wide LODO glob.
    shared = ["protocol", "run", "frozen_run", "frozen/runtime", "frozen/store", "frozen/plan",
              "frozen/inventory", "evidence"]
    shared += dict(source=["samples"], repair=["samples"], fit=["samples", "frozen/fit", "frozen/classifiers"],
                   evaluate=["samples", "frozen/classifiers", "frozen/evaluate"],
                   threshold=["frozen/classifiers"], report=["delivery"])[stage]
    for f in shared:
        p = here.parent/(f+".py")
        result[str(p.relative_to(code_root()))] = sha(p)
    result["data_root.py"] = sha(code_root()/"data_root.py")
    if stage == "repair":
        result.update(frozen_code("extract"))
    return result
