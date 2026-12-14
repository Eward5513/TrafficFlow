"""One fixed matrix. All persisted result locations are relative to the output root."""
from pathlib import Path

from data_root import code_root, output_root, sampling_run_results_dir, xuancheng26_training_results_3s_root
from ..oracle_learnability.expert_function import design as evidence
from ..oracle_learnability.protocol import FREQ, NAME, SEEDS, digest, read, require, sha

BATCH = "timee_afr_expert_feature_regression_stage2_gpu4"
PROTOCOL = "afr_stack_inflow_12_last_v1"
RATE = "p5_p15"
PHYSICAL = "independent_fcd_v1"
TASK = "AFRStack2I"
KEYS = tuple(g+"_"+f for f in FREQ for g in "CE")
CONFIG = Path("MSTT/configs/afr_stack.json")


def paths():
    base = xuancheng26_training_results_3s_root()
    return (base/"operations"/NAME/BATCH, base/"audits"/NAME/BATCH,
            code_root()/"analysis"/NAME/"report/gpu4"/BATCH)


def scratch():
    # Keep training_results_3s out of the prefix. run_directory splits on its first occurrence.
    return output_root()/".trafficflow-scratch"/BATCH


def matrix():
    spec = read(code_root()/CONFIG)
    require(set(spec["runs"]) == set(KEYS) and len(set(spec["runs"].values())) == 8, "eight unique runs")
    jobs = {}
    for key in KEYS:
        group, freq = key.split("_")
        source = spec["sources"][group]
        dataset = f"variable_{freq}_p5_p15"
        rid = spec["runs"][key]
        path = sampling_run_results_dir(xuancheng26_training_results_3s_root()/"MSTT",
                "afr_stack_inflow", "inflow", RATE, 42, physical_version=PHYSICAL, dataset_id=dataset,
                model_name="MSTT", experiment_id=source["experiment_id"], run_id=rid)
        jobs[key] = dict(key=key, group="Stack-"+group, frequency=freq, dataset_id=dataset, **source,
                         run_id=rid, result_rel=str(path.relative_to(output_root())), task=TASK,
                         physical_definition_version=PHYSICAL, observation_key=RATE, schedule_seed=42,
                         model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=list(SEEDS))
    require(jobs["C_day"]["experiment_id"] != jobs["E_day"]["experiment_id"], "experiments")
    return jobs


def plan():
    root = code_root()
    parent = CONFIG.parent/read(root/CONFIG)["parent"]
    require(evidence.git("hash-object", str(parent)) == "771769577d66101a3629135eee9d3c21baaf1185",
            "TimeE parent changed")
    files = [CONFIG, parent, Path("MSTT/configs/default.json"), Path("data_root.py"), Path("task_runtime.py"),
             Path("reimplementation/stgcn/validation.py"), Path("analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv")]
    for directory in ("MSTT", "reimplementation/common", "analysis/"+NAME):
        files.extend(p.relative_to(root) for p in (root/directory).rglob("*.py") if "report" not in p.parts)
    return dict(batch=BATCH, protocol=PROTOCOL, jobs=matrix(), source_commit=evidence.BASE,
                generation=evidence.GEN, source_batch=evidence.SOURCE,
                implementation=digest({str(p): sha(root/p) for p in files}),
                source_manifest=sha(evidence.review()/"artifact_manifest.json"))


def config_for(job, package, manifest):
    from MSTT.config import load_config
    from reimplementation.common.data.sampling_seeds import configure_sampling

    spec = read(code_root()/CONFIG)
    cfg = load_config((code_root()/CONFIG).parent/spec["parent"])
    cfg.update(spec["overrides"])
    cfg.update(dataset_id=job["dataset_id"], explicit_path_keys=["dataset_id"],
               experiment_id=job["experiment_id"], run_id=job["run_id"],
               stack_manifest=str(manifest.relative_to(output_root())), stack_sha256=sha(manifest),
               input_normalization_sha256=package["scaler_sha256"])
    cfg = configure_sampling(cfg, model_name="MSTT")
    require(all(cfg[k] == job[k] for k in ("physical_definition_version", "dataset_id", "model_seed",
                "train_sampling_seed", "evaluation_sampling_seeds", "experiment_id", "run_id"))
            and cfg["schedule_sha256"] == package["schedule_sha256"], "configuration identity")
    return cfg
