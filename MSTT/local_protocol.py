"""Identity and filesystem layout shared by the isolated pointwise stages."""
from itertools import product
from pathlib import Path
import sys

import data_root as roots
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    FREQ, N, W, SIZE, SEEDS, CHANNELS, digest, read, require, sha, write)
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import (
    atomic, checked, ref, seal, unseal)

ROOT = roots.code_root()
OUT = roots.output_root()
BASE = roots.xuancheng26_training_results_3s_root()
CONFIG = ROOT / "MSTT/configs/observation_correction/local_calibration_144.json"
SPEC = read(CONFIG)
BATCH = SPEC["batch"]
BRANCH = "exp/mstt-observation-correction"
MODULE = "MSTT.run_local_observation_calibration"
NAME = "mstt_observation_correction"
OPS = BASE / "operations" / NAME / BATCH
AUDIT = BASE / "audits" / NAME / BATCH
SCRATCH = OUT / ".trafficflow-scratch" / BATCH
REVIEW = ROOT / "analysis" / NAME / "report/gpu4" / BATCH
OLD = REVIEW.parent / "timee_obs_correction_gpu4_v1"
PARENT = CONFIG.parents[1] / "time_decomposition/tod_jointhour.json"
RATE = "p5_p15"
PHYSICAL = "independent_fcd_v1"
SIDES = ("train", "validation", "test")
COUNTS = dict(zip(SIDES, (20, 20, 25)))
POINTS = {s: n * SIZE for s, n in COUNTS.items()}
FEATURES = ["A", "T", "C", "X0", "q0", "e0", "C-A", "T-A"] + [
    f"{v}{j}" for j in range(1, 6) for v in ("X", "q", "e")] + ["speed_valid"]


def matrix(previous=None):
    t = SPEC["training"]
    parent = read(PARENT)
    require(all(parent[k] == v for k, v in t.items() if k in parent)
            and t["model_seed"] == t["schedule_seed"] == t["shuffle_seed"] == 42, "TimeE budget")
    require(tuple(SPEC["frequencies"]) == FREQ and list(SPEC["identities"]) == [f"I{i}" for i in range(6)]
            and [sum(x.values()) for x in SPEC["identities"].values()] == [0, 8, 12, 16, 20, 16]
            and SPEC["features"] == {"F1": 8, "F2": 24} and SPEC["heads"] == {"R1": 1, "R2": 2, "R3": 1}
            and set(SPEC["cuts_and_counts"]) == {g+"_"+f for g in "CE" for f in FREQ}, "matrix")
    jobs = {}
    for f, i, x, r in product(FREQ, SPEC["identities"], SPEC["features"], SPEC["heads"]):
        arm = "__".join((i, x, r))
        key = f"{f}__{arm}"
        dataset = f"variable_{f}_{RATE}"
        experiment = "timee_local_v1_" + key
        run = f"{BATCH}_{key}_seed42"
        incoming = "local_calibration_" + x.lower()
        dest = roots.sampling_run_results_dir(BASE, incoming, "inflow", RATE, 42, model_name="MSTT",
                physical_version=PHYSICAL, dataset_id=dataset, experiment_id=experiment, run_id=run,
                result_rel=previous[key]["result_rel"] if previous is not None else None)
        width = SPEC["features"][x]
        jobs[key] = dict(**t, key=key, batch=BATCH, frequency=f, arm=arm, focus=arm == SPEC["focus"],
                         protocol=SPEC["protocol"], task="LocalCalibration2I", dataset_id=dataset,
                         physical_definition_version=PHYSICAL, observation_key=RATE, experiment_id=experiment,
                         run_id=run, result_rel=str(dest.relative_to(OUT)), input_type=incoming, target_type="inflow",
                         identity=i, features=x, head=r, input_dim=width, feature_order=FEATURES[:width],
                         tables=SPEC["identities"][i], outputs=SPEC["heads"][r], precision="float32",
                         initialization="zero_last_T" if r == "R3" else "zero_last_clamp_1/3",
                         scaler=f"{f}/train42_zscore", base_train_predictions="in_sample")
    for k in ("key", "experiment_id", "result_rel", "run_id"):
        require(len({j[k] for j in jobs.values()}) == 144, k)
    require(sum(j["focus"] for j in jobs.values()) == 4, "focus")
    return jobs


def fingerprints():
    code = ROOT / "MSTT"
    package = ROOT / "analysis" / NAME
    common = ROOT / "reimplementation/common"
    afr = ROOT / "analysis/mstt_auto_functional_routing/oracle_learnability"
    train = [ROOT/"data_root.py", ROOT/"task_runtime.py", CONFIG, PARENT, code/"config.py", code/"trainer.py",
             code/"time_calendar.py", code/"time_tables.py", code/"observation_prior.py", code/"run_contract.py",
             code/"run_observation_correction.py", code/"local_protocol.py", code/"local_training.py",
             package/"audit.py", afr/"protocol.py", afr/"frozen/store.py",
             ROOT/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"]
    for folder in (code/"model", code/"data", code/"utils", common):
        train.extend(folder.rglob("*.py"))
    audit = package / "local_calibration"
    def hashes(files):
        return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
    return dict(training=hashes(train), controller=sha(code/"run_local_observation_calibration.py"),
                masks=hashes([audit/"masks.py", afr/"expert_function/source.py", afr/"frozen/inventory.py"]),
                audit=hashes([audit/"audit.py"]), report=hashes([audit/"report.py", afr/"delivery.py"]))


def plan(previous=None):
    from importlib.metadata import version
    require(sha(OLD/"manifest.json") == SPEC["observation_manifest"], "observation manifest")
    manifest = read(OLD/"manifest.json")
    for key in ("batch.json", "QC.json", "FIELDS.md"):
        evidence(key, manifest)
    qc = read(OLD/"QC.json")
    require(qc["batch"] == OLD.name and not qc["blockers"] and qc["windows"] == POINTS
            and set(qc["audited"]) == set(FREQ), "observation acceptance")
    return dict(batch=BATCH, protocol=SPEC["protocol"], spec=SPEC, jobs=matrix(previous), code=str(ROOT),
                train_code=fingerprints()["training"], observation=manifest["batch.json"][1],
                data=str(roots.data_root()), output=str(OUT), scratch=str(SCRATCH),
                versions=dict(python=sys.version, numpy=version("numpy"), torch=version("torch")))


def evidence(name, manifest=None):
    if manifest is None:
        require(sha(OLD/"manifest.json") == SPEC["observation_manifest"], "upstream seal")
        manifest = read(OLD/"manifest.json")
    from experiment_archive import evidence as archived
    path = archived(OLD/name)
    require(manifest[name] == [path.stat().st_size, sha(path)], path)
    return path


def work(job):
    return SCRATCH / "trafficflow/tasks" / job["run_id"] / job["result_rel"]


def receipt(stage, key):
    return OPS / "receipts" / stage / (key+".json")


def product_of(stage, key):
    row = unseal(receipt(stage, key), dict(stage=stage, key=key, batch=BATCH))
    return checked(row["product"])


def package(freq, test=False):
    path = product_of("test_data" if test else "prepare", freq)
    doc = read(path)
    require(doc["frequency"] == freq and doc["batch"] == BATCH and doc["test"] == test, path)
    return doc


def selection(freq):
    path = product_of("selection_lock", freq)
    doc = read(path)
    require(doc["frequency"] == freq and len(doc["ranking"]) == len(doc["winners"]) == 36
            and doc["package"] == sha(product_of("prepare", freq)), path)
    return doc


def split_days(days, sides):
    for split in sides:
        for seed in ((42,) if split == "train" else SEEDS):
            for date in days[split]:
                yield split, seed, date, f"{split}_{seed}_{date}"


def inventory(folder):
    return {str(p.relative_to(folder)): [p.stat().st_size, sha(p)] for p in sorted(folder.rglob("*"))
            if p.is_file()}
