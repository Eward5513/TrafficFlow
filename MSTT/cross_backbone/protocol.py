"""Locked batch and CPU2 paths. Importing this module never allocates a GPU."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from functools import lru_cache

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha

CONFIG = Path(__file__).resolve().parents[1] / "configs"
PARENT = CONFIG / "time_decomposition/tod_jointhour.json"
RECIPE = CONFIG / "cross_backbone.json"
SPEC = read(RECIPE)
MODULE = "mstt_cross_backbone"
TASK = "AllSpC2All"
BRANCH = "exp/mstt-observation-model"
BATCH = rt.validate_task_id(SPEC["batch"])
CAP = SPEC["gpu_cap"]
SEEDS = SPEC["evaluation"]
ROLES = SPEC["roles"]
FREQ = SPEC["frequencies"]
KEY = SPEC["observation_key"]
GEN = "g01"
BASE = ar.RESULTS / "audits" / MODULE / BATCH / "products/report/all"
REPORT = f"analysis/{MODULE}/report/{BATCH}/{GEN}_test/REPORT.md"
CONDITIONS = "宣城 · independent_fcd_v1 · AllSpC2All · p5_p15 · 30min/1h/2h/day · m42 s42 日程与拟合42 e42–46"


def check_fields(actual, expected, label):
    bad = {k: (actual.get(k, "<missing>"), v) for k, v in expected.items() if k not in actual or actual[k] != v}
    require(not bad, (label, bad))


def freeze(path, body):
    body = json.loads(json.dumps(body, allow_nan=False))
    if path.exists():
        require(read(path) == body, f"immutable record changed: {path}")
    else:
        record(path, body)
    return sha(path)


def site():
    root = ar.cpu_root()
    mount = subprocess.check_output(["findmnt", "-n", "-T", str(root), "-o",
                                     "SOURCE,FSTYPE,TARGET,OPTIONS"], text=True).split()
    require(socket.gethostname() == "gpu4" and idx.ref() == BRANCH and
            dr.code_root() == Path.cwd() == CONFIG.parents[1], "launch worktree")
    require(dr.data_root() == dr.output_root() == root and "rw" in mount[3].split(",")
            and os.access(root, os.W_OK) and rt.tasks_root().is_relative_to(root / ".trafficflow-scratch")
            and rt.gpu_lock_dir() == dr.tmp_root() / "trafficflow/control/gpu_uuid_locks", "mount or locks")
    require(os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH and CAP == 4 and SEEDS == list(range(42, 47))
            and FREQ == ["30min", "1h", "2h", "day"] and ROLES == list("THLR")
            and KEY == "p5_p15" and SPEC["variant"] == "four" and SPEC["seed"] == 42
            and SPEC["physical"] == dr.PHYSICAL_DEFINITION_VERSION == "independent_fcd_v1"
            and set(SPEC["native"]) == {"stid", "staeformer", "graph_wavenet"}, "batch contract")
    return dict(export=mount[:3], host=socket.gethostname(), root=str(root), code_root=str(dr.code_root()),
                local=str(local()), python=sys.executable, branch=BRANCH)


@lru_cache(None)
def scratch():
    return rt.task_dir(BATCH)


def local():
    return rt.scheduler_dir(BATCH)


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def final(job):
    return rt.official_result(job["result_rel"])


def product(stage):
    return ar.safe(dr.output_root(), BASE / (GEN + "_" + stage))


def dataset(freq):
    return f"variable_{freq}_{KEY}"


def unit(freq):
    return dict(key=f"{KEY}_{freq}_m42_s42", frequency=freq, observation_key=KEY, dataset_id=dataset(freq),
                model_seed=42, train_sampling_seed=42, schedule_seed=42, fit_sampling_seed=42,
                validation_sampling_seeds=SEEDS, test_sampling_seeds=SEEDS, variants=["four"])


def matrix():
    from MSTT.config import task_spec
    task = task_spec(TASK)
    require((task.in_channels, task.out_channels) == (6, 4), TASK)
    cases = {}
    for model in SPEC["native"]:
        for f in FREQ:
            key = f"{model}_{f}"
            case = cases[key] = {**unit(f), "key": key, "model_name": model, "jobs": {}}
            for role in ROLES:
                name = key + "_" + role
                run = rt.validate_task_id(BATCH + "_" + name)
                exp = f"{SPEC['version']}_{model}_{role}"
                base = dr.xuancheng26_training_results_3s_root()
                parent = dr.experiment_dir(base, dataset(f), SPEC["physical"], model, task.input_type,
                                           task.target_type, KEY, exp)
                candidate = parent / "training" / "seed_42" / dr.result_component(run)
                rel = str(candidate.relative_to(dr.output_root()))
                path = dr.sampling_run_results_dir(base, task.input_type,
                       task.target_type, KEY, 42, physical_version=SPEC["physical"], model_name=model,
                       dataset_id=dataset(f), experiment_id=exp, run_id=run, result_rel=rel)
                require(path == candidate, rel)
                check_fields(dr.parse_canonical_run(rel), dict(model_name=model, dataset_id=dataset(f),
                             physical_definition_version=SPEC["physical"], layout="training", model_seed="42",
                             experiment_id=exp, observation_key=KEY, input_type="all_sp_c", target_type="all",
                             run_id=run), rel)
                case["jobs"][role] = dict(name=name, case=key, frequency=f, role=role, model_name=model,
                      run_id=run, experiment_id=exp, result_rel=rel, inputs=f,
                      requires=["inputs/" + f, "native/" + key],
                      acceptance=["gradients", "two minima", "strict reload", "intervention",
                                  "replay e42-46", "global seal", "test e42-46", "publication", "CPU2 SHA256"])
    jobs = [j for c in cases.values() for j in c["jobs"].values()]
    require(len(cases) == 12 and len(jobs) == 48 and
            all(len({j[k] for j in jobs}) == 48 for k in ("name", "run_id", "result_rel")), "matrix")
    return cases


def jobs(plan):
    return [plan["cases"][m + "_" + f]["jobs"][r] for m in SPEC["native"] for f in FREQ for r in ROLES]


def plan_path():
    return product("plan") / "plan.json"


def load_plan():
    plan = read(plan_path())
    require(sha(plan_path()) == read(scratch() / "plan_pin.json")["sha256"] and plan["site"] == site()
            and plan["recipe"] == SPEC and plan["cases"] == matrix(), "plan identity")
    return plan


def information(f):
    return read(product("plan") / f / "data.json")


def closed():
    require(not (product("test") / "opening.json").exists() and not (scratch() / "opened.json").exists(),
            "already opened")


def require_access(access, case, info):
    opening = read(product("test") / "opening.json")
    require(access and access == identifier(opening) and read(scratch() / "opened.json") == opening
            and opening["plan"] == sha(plan_path()) and opening["inputs"][case["frequency"]] == identifier(info)
            and opening["batch"] == BATCH and len(opening["cases"]) == 12, "test access denied")
    for stage, receipt in opening["receipts"].items():
        require(receipt["path"] == str(product(stage).relative_to(dr.output_root())) and
                sha(ar.safe(dr.output_root(), receipt["receipt"])) == receipt["sha256"], stage)


def progress(stage, message):
    item = idx.event("progress", [MODULE, GEN, stage], BATCH)
    item.update(identity=f"{MODULE}/{GEN}/{stage}", conditions=CONDITIONS, runs=f"清单 {BASE}/{GEN}_plan/plan.json",
                code=idx.head(), time=idx.timestamp(), scope=message)
    idx.update(item)
    record(scratch() / "progress.json", dict(stage=stage, message=message, time=item["time"]))
    print(item["time"], stage, message, flush=True)


def archive(stage, identity, message, report=None):
    path = product(stage)
    rel = str(path.relative_to(ar.cpu_root()))
    receipt = ar.archive(path, rel, dict(batch=BATCH, generation=GEN, stage=stage, **identity))
    require(ar.verify(receipt) == path, stage)
    freeze(scratch() / "receipts" / (stage + ".json"), receipt)
    item = idx.event("audit", rel, BATCH)
    item.update(identity=f"{MODULE}/{GEN}_{stage}", conditions=CONDITIONS, archive=receipt,
                runs=f"48 身份见 {BASE}/{GEN}_plan/plan.json", scope=message)
    idx.update(item, {REPORT: report} if report else None)
    return receipt
