"""One fixed GPU4 experiment. Native TimeE provenance uses the parent's schema."""
from __future__ import annotations

from contextvars import ContextVar
import json
import os
from pathlib import Path
import subprocess

import data_root as dr
import experiment_archive as ar
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha

MODULE = "mstt_split_prior"
BATCH = "sp4d30a"
BRANCH = "exp/mstt-functional-routing"
OLD = ("T", "H", "L", "R")
NEW = ("RH", "RL")
PRIORS = ("R", *NEW)
FREQ = ("30min", "1h", "2h", "day")
PANEL = list(range(42, 47))
ARMS = ("A", "B", "C", "D")
DEPENDENCIES = {arm: list(OLD if arm in ("A", "B") else ("T", "H", "L", *NEW)) for arm in ARMS}
VERSION = "timee-dual-v1"
TASK = "AllSpC2All"
PREFIX = "timee_reconstruction_v1_"
CONFIG = Path(__file__).resolve().parents[1] / "configs"
PARENT = CONFIG / "time_decomposition/tod_jointhour.json"

# Only a worker which verified the actual opening may use a native test loader.
_native = ContextVar("native_reconstruction", default=None)
_started = ContextVar("reconstruction_first_forward", default=None)


def mark_forward(device):
    """A reservation or a CUDA context alone never releases the first-cohort limit."""
    notify = _started.get()
    if notify is not None and device.type == "cuda":
        notify()
        _started.set(None)


def check_fields(actual, expected, label):
    bad = {k: (actual.get(k, "<missing>"), v) for k, v in expected.items()
           if k not in actual or actual[k] != v}
    require(not bad, f"{label} (actual, expected) {bad}")



def control(batch=BATCH):
    require(batch == BATCH == os.environ["TRAFFICFLOW_BATCH_ID"], batch)
    return rt.task_dir(BATCH)/"journal"


def snapshot_root(plan):
    return ar.safe(ar.cpu_root(), Path(".trafficflow-snapshots")/BATCH/plan["generation"])


def snapshot(plan, job):
    require(job["train"] and job["role"] in NEW, job)
    return ar.safe(snapshot_root(plan)/"training", job["result_rel"])


def product(plan, stage):
    relative = ar.RESULTS / "audits" / MODULE / plan["batch"] / "products/report/all"
    return ar.safe(ar.cpu_root(), relative / (plan["generation"] + "_" + dr.result_component(stage)))


def immutable(path, body):
    body = json.loads(json.dumps(body, default=str, allow_nan=False))
    if path.exists():
        require(read(path) == body, f"changed immutable record {path}")
    else:
        record(path, body)
    return sha(path)


def source_files():
    root = dr.code_root()
    require(root == CONFIG.parents[1] and (root/"data_root.py").is_file(), "wrong code root")
    names = subprocess.check_output(["git", "ls-files", "-z", "--", "MSTT", "reimplementation/common",
                                     "data_root.py", "task_runtime.py", "experiment_*.py"], cwd=root).decode()
    selected = [n for n in names.split("\0") if n.endswith(".py") and not n.startswith("MSTT/test_")]
    selected.extend(["MSTT/configs/split_prior.json", str(PARENT.relative_to(root)), "MSTT/configs/default.json",
                     "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"])
    return {n:sha(root/n) for n in selected}


def source_id():
    return identifier(source_files())



def relative(case, experiment, run, layout):
    require(layout in ("legacy", "training"), layout)
    base = dr.xuancheng26_training_results_3s_root()
    parent = dr.experiment_dir(base, case["dataset_id"], dr.PHYSICAL_DEFINITION_VERSION,
                               "MSTT", "all_sp_c", "all", case["observation_key"], experiment)
    candidate = parent / "training" / f"seed_{case['model_seed']}" / dr.result_component(run)
    rel = dr.training_candidates(candidate)[int(layout == "legacy")].relative_to(dr.output_root())
    path = dr.sampling_run_results_dir(base, "all_sp_c", "all", case["observation_key"],
                                       case["model_seed"], dataset_id=case["dataset_id"], model_name="MSTT",
                                       experiment_id=experiment, run_id=run, result_rel=rel)
    require(path == dr.output_root()/rel and dr.parse_canonical_run(path)["layout"] == layout, rel)
    return str(rel)



def active(cfg):
    return "reconstruction" in cfg or str(cfg.get("experiment_id", "")).startswith(PREFIX)


def guard(cfg, *, test=False, train=False):
    if not active(cfg):
        return
    token = _native.get()
    tag = cfg.get("reconstruction")
    require(token and tag and token["tag"] == tag and cfg["run_id"] == token["run"]
            and token["result_rel"] == cfg.get("result_rel") and cfg["experiment_id"] == PREFIX + tag["role"], "use MSTT.split_prior for this run")
    if test:
        require(token["stage"] == "finish" and token["opening"] == sha(token["path"]),
                "native test access before verified opening")
    if train:
        require(token["stage"] == "train" and not token["path"].exists(), "training after exposure")


def native_scope(cfg, plan, stage):
    path = product(plan, "test") / "opening.json"
    opening = None
    role = cfg["reconstruction"]["role"]
    case = next((c for c in plan["cases"].values() if role in c["jobs"]
                 and c["jobs"][role]["result_rel"] == cfg["result_rel"]), None)
    require(role in NEW and case and case["jobs"][role]["train"] and case["jobs"][role]["run_id"] == cfg["run_id"],
            "not planned for native execution")
    sealed = None
    if stage in ("finish", "publish"):
        from .bundle import verify_opening
        opening = verify_opening(plan,case)
        sealed = read(product(plan,"seal")/case["key"]/(role+".json"))
        check_fields(sealed, dict(role=role, job=case["jobs"][role], fit_id=cfg["reconstruction"]["fit_id"]), role)
        stage = "finish"
    return _native.set(dict(tag=cfg["reconstruction"], run=cfg["run_id"], stage=stage,
                            result_rel=cfg["result_rel"], opening=opening, path=path, sealed=sealed))


def check_native_result(directory, cfg):
    if active(cfg):
        from .checkpoints import verify_selected
        guard(cfg, test=True)
        verify_selected(directory, _native.get()["sealed"])


def reset_scope(token):
    _native.reset(token)


def guard_split(split):
    token = _native.get()
    if split == "test" and token is not None:
        require(token["stage"] == "finish" and token["opening"] == sha(token["path"]),
                "test split closed in this worker")


def guard_archive(path):
    """Check the owning run even for a nested by_loss or _capture file."""
    guard_split("test")
    path = Path(path)
    for folder in (path, *path.parents):
        config = folder/"resolved_config.json"
        run = dr.parse_canonical_run(folder)
        if run and run["experiment_id"].startswith(PREFIX):
            require(config.is_file(), f"missing formal run identity {folder}")
            saved = read(config)
            check_fields(saved, {k:run[k] for k in ("experiment_id","run_id")}, folder)
            guard(saved, test=True)
            return
        if config.is_file():
            guard(read(config), test=True)
        if run:
            return


def supervised(outputs, target, cfg):
    tag = cfg.get("reconstruction")
    if not tag or tag["role"] not in ("H", "L", *NEW):
        return outputs, target
    import torch
    index = torch.as_tensor(tag["indices"], device=target.device, dtype=torch.long)
    require(index.numel() == 703 and target.shape[-2] == 1406, "specialist denominator")
    return ({**outputs, **{k: outputs[k].index_select(-2, index) for k in ("final_pred", "raw_pred")}},
            target.index_select(-2, index))


def seeds(cfg, split):
    return cfg.get("reconstruction", {}).get("panels", {}).get(
        split, cfg.get("evaluation_sampling_seeds", list(dr.SAMPLING_SEEDS)))


def check_cache(dataset, cfg):
    if not active(cfg):
        return
    split = dataset.split
    seed = next(i for i in dr.SAMPLING_SEEDS if dr.sampling_window_root(
        dr.sampling_root_from_window(dataset.data_root), i) == dataset.data_root)
    tag = cfg["reconstruction"]
    expected = tag["files"][split][str(seed)]
    sources = {str(Path(row["path"]).relative_to(dataset.data_root)): row["sha256"]
               for row in dataset.manifest["sources"]}
    require(sources == expected, f"mapped cache mismatch {split}/{seed}")
    require(dataset.manifest["days"] == tag["days"][split] and
            set(dataset.manifest["arrays"]) == set(dataset._arrays), "mapped fields/order")
    for name, digest in dataset.manifest["arrays"].items():
        path = dataset.directory / f"{name}.npy"
        stat = path.stat()
        key = (path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if key not in _verified:
            _verified[key] = sha(path)
        require(_verified[key] == digest, f"damaged mapped array {path}")


# Cache only digests, never mmap handles or observations.
_verified = {}
