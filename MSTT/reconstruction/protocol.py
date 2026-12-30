"""Immutable batch identity, canonical paths and the native trainer's test boundary."""
from __future__ import annotations

from contextvars import ContextVar
import itertools
import json
from pathlib import Path
import re
import socket
import subprocess

import data_root as dr
import experiment_archive as ar
import experiment_index as index
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha

MODULE = "mstt_reconstruction"
VERSION = "timee-dual-v1"
# Byte-exact compatible versions of the portable reader. All numerical dependencies stay pinned.
LEGACY_READER = "bad017f73b8e28a2eb327a68ceea6d7288bd22565df7994091c65ff853b05adf"
SETTING_READER = "be24ba24e36264d5ae0f513a14db52385170b3e89f678949f45d502f532b0cf0"
TASK = "AllSpC2All"
PREFIX = "timee_reconstruction_v1_"
CONFIG = Path(__file__).resolve().parents[1] / "configs"
PARENT = CONFIG / "time_decomposition/tod_jointhour.json"
VARIANTS = ("three", "four", "three_r2", "four_r2")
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


def control(batch):
    if (base := rt.private_batch()) is not None:
        require(base.name == rt.validate_task_id(batch), batch)
        return ar.safe(base, "control")
    return ar.safe(rt.scheduler_dir(MODULE), rt.validate_task_id(batch))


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
    selected.extend([str(PARENT.relative_to(root)), "MSTT/configs/default.json",
                     "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"])
    return {n:sha(root/n) for n in selected}


def source_id():
    return identifier(source_files())


def matrix(plan):
    """Independently derive all expected cells and round-trip every canonical leaf."""
    if "storage" not in plan:
        return
    from . import main6
    if main6.selected(plan):
        return main6.matrix(plan)
    cfg = plan["config"]
    seeds = list(range(42,47))
    check_fields(cfg, dict(observation_keys=["p5_p15","p5_p35"], frequencies=["30min","1h","2h","day"],
                 model_seeds=[42], schedule_seed=42, variants=["four"], train_sampling_seeds=seeds,
                 validation_sampling_seeds=seeds, test_sampling_seeds=seeds), "locked matrix")
    expected = set()
    paths, runs, datasets = set(), set(), set()
    for obs,f,s in itertools.product(cfg["observation_keys"],cfg["frequencies"],seeds):
        key = f"{obs}_{f}_m42_s{s}"
        expected.add(key)
        case = plan["cases"][key]
        dataset = f"variable_{f}_{obs}"
        datasets.add(dataset)
        check_fields(case,dict(key=key,frequency=f,observation_key=obs,dataset_id=dataset,model_seed=42,
                     schedule_seed=42,train_sampling_seed=s,validation_sampling_seeds=seeds,
                     test_sampling_seeds=seeds,variants=["four"]), key)
        require(set(case["jobs"]) == set("THLR"),key)
        for role,job in case["jobs"].items():
            run = f"{plan['batch']}_{key}_{role}"
            rel = relative(case,PREFIX+role,run,"training")
            check_fields(job,dict(role=role,train=True,run_id=run,result_rel=rel,experiment_id=PREFIX+role,
                         checkpoint_pin=None,receipt_pin=None),key)
            check_fields(dr.parse_canonical_run(rel), dict(dataset_id=dataset, model_seed="42", layout="training",
                         run_id=run, observation_key=obs, experiment_id=PREFIX+role, model_name="MSTT",
                         physical_definition_version=dr.PHYSICAL_DEFINITION_VERSION, input_type="all_sp_c",
                         target_type="all"),run)
            runs.add(run)
            paths.add(rel)
    require(expected == set(plan["cases"]) and len(datasets)==8 and len(paths)==len(runs)==160, "matrix")
    check_fields(plan["counts"],dict(train=160,reuse=0,validation=160,fit=40,replay=40,test=40,
                 finish=160,endpoints=40),"plan counts")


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


def _pin(spec, name, frequency):
    if name not in spec:
        return None
    value = spec[name][frequency]
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value),
            f"invalid {name} for {frequency}")
    return value


def build_plan(args):
    dr.assert_code_and_data_separated()
    batch = rt.validate_task_id(args.batch)
    cfg = read(args.config)
    from . import main6, workspace
    if "settings" in cfg:
        return main6.build(args, batch)
    dual = "observation_keys" in cfg
    default = read(CONFIG/("reconstruction_train5.json" if dual else "reconstruction.json"))
    require(set(cfg)==set(default) and dual == (rt.private_batch() is not None), "plan fields or scratch policy")
    if dual:
        require(args.config.resolve()==CONFIG/"reconstruction_train5.json" and cfg["execution"] == workspace.POLICY
                and not any((args.reuse,args.frequency,args.train_roles,
                args.variants,args.limit)) and args.gpus, "fresh full matrix requires unrestricted authorized devices")
    require(type(cfg["schedule_seed"]) is int and cfg["schedule_seed"] >= 0, "schedule seed")
    require(set(cfg["frequencies"]) <= set(dr.VARIABLE_MODES), "unknown schedule frequency")
    if args.frequency:
        require(args.frequency in cfg["frequencies"], args.frequency)
        cfg["frequencies"] = [args.frequency]
    if args.variants:
        cfg["variants"] = args.variants
    for key in ("model_seeds", "train_sampling_seeds", "validation_sampling_seeds", "test_sampling_seeds",
                "frequencies", "variants"):
        values = cfg[key]
        require(isinstance(values, list) and values and len(set(values)) == len(values), key)
        if key.endswith("_seeds"):
            require(all(type(v) is int and 0 <= v < 2**32 for v in values), key)
            if key != "model_seeds":
                require(set(values) <= set(dr.SAMPLING_SEEDS), key)
    require(set(cfg["variants"]) <= set(VARIANTS), "unknown ablation")
    require(set(cfg["resources"]) == set(default["resources"])
            and all(type(n) is int and n > 0 for n in cfg["resources"].values()), "resources")
    roles = "THLR" if any(v.startswith("four") for v in cfg["variants"]) else "THR"
    reuse = read(args.reuse) if args.reuse else None
    fresh = set(args.train_roles or ())
    require(not fresh or reuse, "train-roles needs a reuse manifest")
    require(fresh <= set(roles), fresh)
    cases = {}
    trains = 0
    observations = cfg["observation_keys"] if dual else [cfg["observation_key"]]
    for obs, f, model, train in itertools.product(observations, cfg["frequencies"], cfg["model_seeds"], cfg["train_sampling_seeds"]):
        key = rt.validate_task_id((obs+"_" if dual else "")+f"{f}_m{model}_s{train}")
        case = dict(key=key, frequency=f, model_seed=model, train_sampling_seed=train,
                    schedule_seed=cfg["schedule_seed"], observation_key=obs,
                    dataset_id=dr.result_component(f"variable_{f}_{obs}"),
                    validation_sampling_seeds=cfg["validation_sampling_seeds"],
                    test_sampling_seeds=cfg["test_sampling_seeds"], variants=cfg["variants"], jobs={})
        if reuse is not None:
            check_fields(reuse, {k: case[k] for k in ("model_seed","train_sampling_seed","schedule_seed",
                                                      "observation_key","validation_sampling_seeds")}, "reuse")
        for role in roles:
            if reuse is not None and role not in fresh:
                spec = reuse["roles"][role]
                run = spec["runs"][f] if "runs" in spec else spec["template"].format(f=f)
                experiment, layout = spec["experiment_id"], spec["layout"]
                pin = _pin(spec, "sha256", f)
                receipt_pin = _pin(spec, "receipt_sha256", f)
                if args.reuse.resolve() == CONFIG/"reconstruction_history.json":
                    require(pin and receipt_pin, f"missing historical digests for {role} {f}")
                train_role = False
            else:
                run = rt.validate_task_id(f"{batch}_{key}_{role}")
                experiment, layout, pin, receipt_pin = PREFIX + role, "training", None, None
                trains += 1
                train_role = True
            rel = relative(case, experiment, run, layout)
            case["jobs"][role] = dict(role=role, train=train_role, run_id=run, experiment_id=experiment,
                                      result_rel=rel, checkpoint_pin=pin, receipt_pin=receipt_pin)
        cases[key] = case
    n = len(cases)
    total = n*len(roles)
    jobs = [j["result_rel"] for c in cases.values() for j in c["jobs"].values()]
    require(len(set(jobs)) == total, "duplicate sources")
    plan = dict(batch=batch, version=VERSION, config=cfg, cases=cases,
                generation="v1_"+identifier([batch, cases, VERSION])[:16],
                host=socket.gethostname(), branch=index.ref(), code=index.head(), source=source_id(),
                roots=dr.runtime_roots(), cpu_root=str(ar.cpu_root()), lock_dir=str(rt.gpu_lock_dir()),
                counts=dict(train=trains, reuse=total-trains, validation=total, fit=n, replay=n,
                            test=n, finish=trains, endpoints=n*len(cfg["variants"])))
    if dual:
        from .devices import authorized
        import sys
        plan.update(storage=workspace.identity(authorized(args.gpus)), files=source_files(),
                    argv=sys.argv, config_sha256=sha(args.config), python=sys.executable)
        require(plan["source"] == identifier(plan["files"]) and plan["branch"]=="main", "wrong source")
        matrix(plan)
    return plan


def check_revision(plan, repair_from=None):
    """Keep the original plan. Explicit repairs can change only infrastructure."""
    from .workspace import check, remote
    check(plan)
    require(read(remote(plan)/"plan.json")==plan, "CPU2 plan mismatch")
    from . import main6
    files = source_files()
    if main6.selected(plan):
        main6.matrix(plan)
        files.update(main6.sources())
        main6.committed(files)
    else:
        require(sha(CONFIG/"reconstruction_train5.json")==plan["config_sha256"], "changed training recipe")
    source = identifier(files)
    if plan["source"] == source:
        return
    allowed = {"MSTT/reconstruction/"+n+".py" for n in
               ("scheduler","storage","workspace","devices","delivery","report","transfer","workflow")}
    if main6.selected(plan):
        allowed.add("MSTT/reconstruction/main6_report.py")
    changed = sorted(n for n in files.keys() | plan["files"].keys() if files.get(n)!=plan["files"].get(n))
    path = control(plan["batch"])/"repairs"/(source+".json")
    preflight = "MSTT/reconstruction/data.py" in changed
    if preflight:
        allowed.add("MSTT/reconstruction/data.py")
    require(set(changed) <= allowed, f"changed scientific dependencies {changed}")
    if not path.exists():
        require(repair_from == plan["code"], "review and supply the original --repair-from SHA")
        if preflight:
            state = control(plan["batch"])
            require(not any((state/name).exists() for name in ("dispatch.json","pending","done","exposed.json"))
                    and not (remote(plan)/"training").exists() and not product(plan,"seal").exists()
                    and not product(plan,"test").exists(), "data repair after dispatch")
        subprocess.run(["git","merge-base","--is-ancestor",repair_from,"HEAD"],check=True)
        subprocess.run(["git","diff","--quiet","HEAD","--",*changed],check=True)
        immutable(path,dict(parent=repair_from,code=index.head(),plan=identifier(plan),source=source,
                            files=files,changed=changed,scope="preflight only" if preflight else "infrastructure only"))
    check_fields(read(path),dict(plan=identifier(plan),source=source,files=files,changed=changed),path)
    immutable(remote(plan)/"repairs"/path.name,read(path))


def load_plan(batch, *, delivery=False, repair_from=None):
    plan = read(control(batch)/"plan.json")
    require(plan["batch"] == batch and plan["host"] == socket.gethostname()
            and plan["branch"] == index.ref() and plan["roots"] == dr.runtime_roots()
            and plan["lock_dir"] == str(rt.gpu_lock_dir()) and plan["cpu_root"] == str(ar.cpu_root()),
            "batch location changed")
    require(identifier(plan) == read(control(batch)/"identity.json")["plan"], "edited batch plan")
    if "storage" in plan:
        require(plan["version"] == VERSION, "protocol change")
        check_revision(plan,repair_from)
    elif not delivery:
        require(plan["source"] == source_id() and plan["version"] == VERSION,
                "scientific code changed, use a new batch or restore the recorded source")
    return plan


def active(cfg):
    return "reconstruction" in cfg or str(cfg.get("experiment_id", "")).startswith(PREFIX)


def guard(cfg, *, test=False, train=False):
    if not active(cfg):
        return
    token = _native.get()
    tag = cfg.get("reconstruction")
    require(token and tag and token["tag"] == tag and cfg["run_id"] == token["run"]
            and token["result_rel"] == cfg.get("result_rel") and cfg["experiment_id"] == PREFIX + tag["role"], "use MSTT.reconstruct for this run")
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
    require(case and case["jobs"][role]["train"] and case["jobs"][role]["run_id"] == cfg["run_id"],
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
    if not tag or tag["role"] not in ("H", "L"):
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
