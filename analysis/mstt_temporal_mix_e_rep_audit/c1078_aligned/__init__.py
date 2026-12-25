"""C1078 original-node initialization. No training path for either historical arm."""
import data_root as dr
import experiment_index as idx
from ..posgen96 import (CODE, FREQ, MODULE, ROLES, UNITS, Study as BaseStudy, check, digest, read)

SPEC = read(CODE/"MSTT/configs/temporal_mix_e_rep/c1078_aligned.json")
BATCH = SPEC["batch"]
REPORT = CODE/"analysis"/MODULE/"report"/BATCH
ALIGNED, LEGACY, TIMEE = "C1078_aligned", "C1078", "E"
ARMS = (ALIGNED,)
GROUPS = (ALIGNED, LEGACY, TIMEE)
PAIRS = ((ALIGNED, TIMEE), (ALIGNED, LEGACY), (LEGACY, TIMEE))
DIAG = "epoch_82"
check(tuple(SPEC["arms"]) == ARMS and tuple(SPEC["sources"]) == FREQ
      and all(tuple(v) == GROUPS[1:] for v in SPEC["sources"].values()), "aligned matrix")
check(SPEC["diagnostic"] == dict(frequency="2h", epoch_no=82, C1078=ROLES[1], E=ROLES[0]), "fixed diagnostic")


def ops():
    return dr.tmp_root()/"trafficflow/control"/BATCH


def matrix():
    plan = {}

    def add(key, *deps, gpu=False, priority=0):
        check(key not in plan and all(k in plan for k in deps), key)
        plan[key] = dict(needs=list(deps), gpu=gpu, priority=priority)
        return key

    comparisons = []
    for f in FREQ:
        prep = add(f+"/data/prepare")
        old = add(f+"/C1078/history")
        e = add(f+"/E/history", priority=2)
        k = f+"/"+ALIGNED+"/"
        train = add(k+"train", prep, old, gpu=True, priority=-1)
        publish = add(k+"publish", train, priority=-1)
        replay = add(k+"replay", publish, prep, gpu=True)
        score = add(k+"score", replay, publish, prep)
        archive = add(k+"archive", score, replay, publish, train)
        comparisons.append(add(f+"/all/compare", archive, old, e, prep))
    add("joint/all/report", *comparisons)
    check([k for k in plan if k.endswith("/train")] == [f+"/"+ALIGNED+"/train" for f in FREQ]
          and len(FREQ) == 4, "training grant")
    return plan


def register():
    from MSTT.config import task_spec
    task = task_spec("AllSpC2All")
    check((task.input_type, task.target_type) == ("all_sp_c", "all"), "task")
    runs = {}
    experiments = {ALIGNED: SPEC["experiment_id"], LEGACY: "state_aux_gate_posgen96_v1_c1078",
                   TIMEE: read(CODE/SPEC["reference"])["experiment_id"]}
    for f in FREQ:
        ds = "variable_"+f+"_p5_p15"
        for arm in GROUPS:
            exp = experiments[arm]
            run = dr.new_run_id("MSTT", ds)+"_aligned" if arm == ALIGNED else SPEC["sources"][f][arm]
            path = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), task.input_type,
                    task.target_type, "p5_p15", 42, model_name="MSTT", experiment_id=exp, dataset_id=ds, run_id=run)
            rel = str(path.relative_to(dr.output_root()))
            info = dr.parse_canonical_run(rel)
            check(info["dataset_id"] == ds and info["experiment_id"] == exp and info["run_id"] == run
                  and info["physical_definition_version"] == "independent_fcd_v1" and info["model_seed"] == "42"
                  and (arm != ALIGNED or (info["layout"] == "training" and not path.exists())), rel)
            key = f+"/"+arm
            runs[key] = dict(run_id=run, relative=rel, experiment_id=exp, frequency=f, dataset_id=ds,
                             kind="e" if arm == TIMEE else "posgen", share96=False, key=key, roles=list(ROLES))
    check(len({r["run_id"] for r in runs.values()}) == 12, "run collision")
    return runs


class Study(BaseStudy):
    def job(self, arm):
        return self.state["runs"][self.freq+"/"+arm]

    def historical(self, arm):
        return read(self.part("history", arm)/"source.json")

    def source(self):
        return read(self.part("publish", ALIGNED)/"source.json")

    def index_stage(self, receipt):
        if self.stage in ("publish", "report", "compare", "train"):
            return
        source = self.freq+"/"+self.arm
        stage = self.state["jobs"][self.key]
        item = idx.event("audit", ["progress", source], BATCH)
        item.update(time=idx.timestamp(), code=receipt["result"]["code"], identity=source+" / "+self.stage,
                    conditions=f"variable_{self.freq}_p5_p15 p5_p15 independent_fcd_v1 MSTT AllSpC2All "
                               "model=42 train=42 eval=42–46 schedule=42",
                    scope="阶段 QC 通过 · "+stage["generation"]+" · "+receipt["checksum"])
        if self.stage != "prepare":
            item["runs"] = self.job(self.arm)["relative"]
        if self.stage == "history":
            item["scope"] += " · 历史训练与原评分只读复用，原回执见分频来源清单"
            item["archive"] = receipt["result"]["previous"]
        elif self.stage == "archive":
            item["archive"] = receipt["result"]["receipt"]
        else:
            item.pop("archive", None)
        idx.update(item)
