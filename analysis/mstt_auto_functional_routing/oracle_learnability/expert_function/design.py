"""Predeclared matrix, deployment information sets and review identity."""
from pathlib import Path
import subprocess

from data_root import code_root
from ..frozen.store import KEYS
from ..protocol import NAME, SIZE, digest, read, records, require, sha

HERE = Path(__file__).resolve().parent
BRANCH = "exp/mstt-functional-routing"
BASE = "4eabd95b5ad916b678e283bb86032b726e1ddc64"
GEN = "c38abd46e6174bf9a72980c051350e3d"
SOURCE = "timee_afr_v5_temporal_flatten_two_stage_gpu4"
BATCH = "timee_afr_expert_function_routing_error_cpu2"
STAGES = ("prepare", "lock", "score")
TARGETS = ("inflow", "task")
DEFAULTS = ("GLOBAL", "ROAD-COST")
COVER = (0., .001, .005, .01, .02, .05, .1, .2, .5, 1.)
# Preserve coverage indices and tie priority. The final point has no coverage target.
POINT_IDS = ("none", *(f"coverage_{x:g}" for x in COVER[1:-1]), "all", "zero")
TAILS = (.01, .05, .1)
# Ordered from parent to child. Only these fields may enter a fitted lookup.
TABLES = {
    "TIME-hour": ("hour",), "TIME-TOD": ("tod",), "TIME-rest": ("rest",),
    "TIME": ("hour", "rest"), "STATIC": ("indegree", "outdegree"),
    "OBS-current": ("observed", "count_bin"), "OBS-history": ("density", "trend"),
    "ROAD-hour": ("road", "hour"), "ROAD-rest": ("road", "rest"),
    "ROAD-TIME": ("road", "hour", "rest"),
    "ROAD-current": ("road", "observed"), "ROAD-history": ("road", "density"),
    "ROAD-OBS": ("road", "observed", "density"),
    "ROAD-TIME-OBS": ("road", "observed", "period", "density"),
    "+CANDIDATE": ("road", "observed", "period", "density", "order"),
}
RIDGE = ("ROAD-TIME-OBS-ridge", "+CANDIDATE-ridge")
OBS = ("inflow", "outflow", "accumulation_start", "accumulation_end", "speed", "count",
       "available", "valid_fraction", "inflow_zero_fraction", "count_sum", "count_mean",
       "count_sd", "count_change", "flow_change", "flow_trend", "flow_sd", "net_flow")
PRE = (*OBS, "sin_tod", "cos_tod", "rest", "morning", "evening")
POST = ("prediction0", "prediction1", "difference", "disagreement", "projection0", "projection1")
OPTIONS = ((20, 50, None), (50, 200, .995))
PLAN = dict(batch=BATCH, source=SOURCE, commit=BASE, generation=GEN, keys=KEYS,
            targets=TARGETS, defaults=DEFAULTS, coverage=COVER, point_ids=POINT_IDS,
            zero_threshold=0., concentration=TAILS,
            tables=TABLES, options=OPTIONS, ridge=RIDGE, penalty=1000, pre=PRE, post=POST,
            stages=STAGES, cost="D=loss0-loss1", boundary="strict >, keep ties together")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=code_root(), text=True).strip()


def review():
    return code_root()/"analysis"/NAME/"report/gpu4"/SOURCE/GEN


def inventory():
    folder = review()
    path = folder/"artifact_manifest.json"
    require(git("rev-parse", f"{BASE}:{path.relative_to(code_root())}") == git("hash-object", str(path)),
            "untrusted v5 manifest")
    manifest = read(path)
    require(manifest["generation"] == GEN and manifest["status"] == "complete", path)
    for item in manifest["files"]:
        file = folder/item["path"]
        require(file.stat().st_size == item["bytes"] and sha(file) == item["sha256"], file)
    qc = read(folder/"QC.json")
    require(qc["passed"] and qc["generation"] == GEN and qc["status"] == "complete"
            and (qc["trained"], qc["audits"], qc["thresholds"]) == (50, 24, 8), qc)
    declared = {tuple(slot) for slot in read(folder/"plan.json")["slots"]}
    selected = {(r["key"], r["method"]): r for r in records(folder/"snapshot_selection.csv")}
    require(len(declared) == 50 and declared == set(selected), "v5 method grid")
    verified = set()
    for r in records(folder/"classifier_metrics.csv"):
        slot = (r["key"], r["method"])
        if slot not in declared or r["split"] != "validation":
            continue
        s = selected[slot]
        require(slot not in verified and s["status"] == "trained" and r["snapshot"] == "best_inflow_mae"
                and int(r["rows"]) == 20*SIZE
                and abs(float(s["validation_mae"])-float(r["inflow_mae"])) < 1e-10, slot)
        verified.add(slot)
    require(verified == declared, "v5 validation inventory")
    return dict(manifest_sha=sha(path), qc=qc, plan_sha=digest(PLAN), validation_slots=len(verified))
