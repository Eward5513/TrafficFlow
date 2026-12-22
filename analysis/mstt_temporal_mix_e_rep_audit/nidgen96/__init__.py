"""GPU1 NID-generated positions. No old experiment is loaded at import."""
import os
from pathlib import Path

import data_root as dr
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    Audit, CHECKPOINTS, DATA, MAIN, LOSS, QUOTAS, SEEDS, SPLITS, STATES,
    check, csv_table, digest, read, rows, sha, write,
)

CODE = Path(__file__).resolve().parents[3]
SPEC = read(CODE/"MSTT/configs/temporal_mix_e_rep/nidgen96.json")
BATCH = SPEC["batch"]
MODULE = "mstt_temporal_mix_e_rep_audit"
REPORT = CODE/"analysis"/MODULE/"report"/BATCH
OLD = REPORT.parent.relative_to(CODE)/"mstt-rep-share96-v1"
ARMS = ("A", "B", "C", "D")
GROUPS = ("E", *ARMS)
FREQ = ("30min", "1h", "2h", "day")
ROLES = (MAIN, LOSS)
LIMIT = 4
check(tuple(SPEC["arms"]) == ARMS and tuple(SPEC["sources"]) == FREQ, "NID matrix")
check(SPEC["sources"] == {f: v[0] for f, v in read(CODE/"MSTT/configs/temporal_mix_e_rep/share96.json")[
    "sources"].items()}, "historical E identities")


def ops():
    return dr.tmp_root()/"trafficflow/control"/BATCH


def matrix():
    plan = {}
    def add(key, *deps, gpu=False, priority=0):
        check(key not in plan and all(k in plan for k in deps), key)
        plan[key] = dict(needs=list(deps), gpu=gpu, priority=priority)
        return key
    freq_jobs = []
    for f in FREQ:
        prep = add(f+"/data/prepare")
        reviews = []
        for a in GROUPS:
            k = f+"/"+a+"/"
            if a == "E":
                src = add(k+"history", prep)
            else:
                train = add(k+"train", prep, gpu=True, priority=2)
                src = add(k+"publish", train)
            gpu = add(k+"replay", src, prep, gpu=True, priority=1)
            result = add(k+"score", gpu, prep, src)
            reviews.append(add(k+"archive", result, gpu, src))
        freq_jobs.append(add(f+"/all/compare", *reviews, prep))
    add("joint/all/report", *freq_jobs)
    return plan


def register():
    runs = {}
    for f in FREQ:
        ds = "variable_"+f+"_p5_p15"
        for a in GROUPS:
            historical = a == "E"
            run = SPEC["sources"][f] if historical else dr.new_run_id("MSTT", ds)+"_"+a.lower()
            exp = (read(CODE/SPEC["reference"])["experiment_id"] if historical else
                   "state_aux_gate_nidgen96_v1_"+SPEC["arms"][a][0])
            path = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), "all_sp_c",
                "all", "p5_p15", 42, model_name="MSTT", experiment_id=exp, dataset_id=ds, run_id=run)
            path = dr.resolve_training(path)
            rel = path.relative_to(dr.output_root())
            info = dr.parse_canonical_run(rel)
            check(info["run_id"] == run and (historical or info["layout"] == "training" and not path.exists()), path)
            runs[f+"/"+a] = dict(run_id=run, relative=str(rel), experiment_id=exp, frequency=f, dataset_id=ds,
                                  kind="e" if historical else "nidgen", key=f+"/"+a, roles=list(ROLES))
    check(len({r["run_id"] for r in runs.values()}) == 20, "run collision")
    return runs


class Study(Audit):
    # Mapped cache, dual splits and archived physical raw values. No classification catalog.
    dual = share96 = True
    d80 = False

    def __init__(self, state, key):
        self.state, self.key = state, key
        self.freq, self.arm, self.stage = key.split("/")
        self.input = dr.data_root()
        self.root = Path(state["root"])
        self.name = BATCH
        self.config = dict(datasets={f: "variable_"+f+"_p5_p15" for f in FREQ}, errors={})
        self.sources = {}
        self.cache = self.path(key)
        self.progress = ops()/"attempts"/state["jobs"][key]["token"]/"progress.json"
        self.signature = state["jobs"][key]["signature"]
        os.environ.update(MSTT_REP_CACHE=str(self.root/"mapped"), MSTT_REP_INPUT_SHA=state["protocol"])

    def path(self, key):
        return self.root/"evidence"/key/self.state["jobs"][key]["generation"]

    def prep(self, frequency):
        return self.path(frequency+"/data/prepare")

    def part(self, stage, arm=None, freq=None):
        return self.path(f"{freq or self.freq}/{arm or self.arm}/{stage}")

    def source(self):
        return read(self.part("history" if self.arm == "E" else "publish")/"source.json")

    def run(self, key):
        return dr.output_root()/self.state["runs"][key]["relative"]

    def data(self, split, seed):
        from analysis.mstt_temporal_mix_e_stage2_audit.prepare import open_data
        return open_data(self, self.freq, split, seed)

    def progress_at(self, **values):
        import time
        write(self.progress, dict(time=time.time(), **values))
