"""Configuration, input receipts and independent enumeration for the Xuancheng main table."""
from __future__ import annotations

from pathlib import Path
import subprocess

import data_root as dr
import experiment_archive as ar
from experiment_archive import require

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "MSTT/configs/reconstruction_xuancheng_main6.json"
PRODUCTION = ROOT / "dataset/xuancheng26/model_prep"
RANGE = PRODUCTION / "configs/variable_p10_p30.json"
RECIPE_SHA = "5d36bedf101845313d2e582d1fc7c7a31540198803a1c579ea644b9e90a8ecbb"
RANGE_SHA = "dd6548af5f7eb3db992fa5b9b21331128d0f8710ac789df6eb93962851639fce"
FREQUENCIES = ("30min", "1h", "2h", "day")
SEEDS = list(range(42, 47))
SPLITS = {"train": 600, "validation": 120, "test": 150}
COUNTS = dict(train=120, reuse=0, validation=120, fit=30, replay=30, test=30, finish=120, endpoints=30)
DATES = [f"2023_04_{d:02}" for d in range(1, 31) if d != 9]
DAYS = dict(train=DATES[:20], validation=DATES[20:24], test=DATES[24:])


def selected(plan):
    return "settings" in plan["config"]


def recipe():
    require(ar.sha(RECIPE) == RECIPE_SHA and ar.sha(RANGE) == RANGE_SHA, "main6 recipe changed")
    cfg = ar.read(RECIPE)
    expected = [("fixed", "fixed_uniform", f"p{rate}", "fixed") for rate in (10, 20)]
    expected += [("variable", f"variable_{f}_p10_p30", "p10_p30", f) for f in FREQUENCIES]
    require(cfg["settings"] == [dict(zip(("kind", "dataset_id", "observation_key", "frequency"), row))
                               for row in expected], "settings or order")
    require(cfg["model_seeds"] == [42] and cfg["variants"] == ["four"] and cfg["schedule_seed"] == 42
            and cfg["execution"] == "gpu1_stream_v1"
            and all(cfg[k + "_sampling_seeds"] == SEEDS for k in SPLITS), "locked main6 seeds")
    return cfg


def setting(row):
    obs = row["observation_key"]
    return "fixed_" + obs if row["kind"] == "fixed" else obs + "_" + row["frequency"]


def identity(case):
    if "setting" not in case:
        return {}
    return {k: case[k] for k in ("kind", "setting", "observation_key", "frequency")}


def build(args, batch):
    """Keep the original single and dual matrix builders completely separate."""
    import itertools
    import socket
    import sys
    import numpy as np
    import torch
    import experiment_index as index
    import task_runtime as rt
    from . import protocol as p, workspace
    from .devices import authorized

    cfg = recipe()
    require(args.config.resolve() == RECIPE and rt.private_batch() and args.gpus and
            all(getattr(args, k) is None for k in ("reuse", "frequency", "train_roles", "variants", "limit")),
            "main6 requires the exact recipe, a private workspace and unrestricted devices")
    devices = authorized(args.gpus)
    require(len(devices) == len(args.gpus) and set(args.gpus) == set(devices), "use full UUIDs")
    cases = {}
    for spec, model, train in itertools.product(cfg["settings"], cfg["model_seeds"], cfg["train_sampling_seeds"]):
        name = setting(spec)
        key = rt.validate_task_id(f"{name}_m{model}_s{train}")
        case = dict(**spec, setting=name, key=key, model_seed=model, train_sampling_seed=train,
                    schedule_seed=cfg["schedule_seed"] if spec["kind"] == "variable" else None,
                    validation_sampling_seeds=cfg["validation_sampling_seeds"],
                    test_sampling_seeds=cfg["test_sampling_seeds"], variants=cfg["variants"], jobs={})
        for role in "THLR":
            run = rt.validate_task_id(f"{batch}_{key}_{role}")
            experiment = p.PREFIX + role
            case["jobs"][role] = dict(role=role, run_id=run, experiment_id=experiment, train=True,
                result_rel=p.relative(case, experiment, run, "training"), checkpoint_pin=None, receipt_pin=None)
        require(key not in cases, key)
        cases[key] = case
    n = len(cases)
    total = sum(len(c["jobs"]) for c in cases.values())
    files = p.source_files() | sources()
    committed(files)
    plan = dict(batch=batch, version=p.VERSION, config=cfg, config_sha256=ar.sha(args.config), cases=cases,
                generation="v1_"+ar.identifier([batch, cases, p.VERSION])[:16],
                host=socket.gethostname(), branch=index.ref(), code=index.head(), files=files,
                source=ar.identifier(files), storage=workspace.identity(devices),
                data_mount=workspace.mount(dr.xuancheng26_training_3s_root()), data_receipt=receipt(batch),
                roots=dr.runtime_roots(), cpu_root=str(ar.cpu_root()), lock_dir=str(rt.gpu_lock_dir()),
                argv=sys.argv, python=sys.executable, environment=dict(python=sys.version, numpy=np.__version__,
                    torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()),
                counts=dict(train=total, reuse=0, validation=total, fit=n, replay=n, test=n,
                            finish=total, endpoints=n*len(cfg["variants"])))
    require(plan["branch"] == "main", "main6 requires main")
    matrix(plan)
    return plan


def network():
    root = dr.xuancheng26_training_3s_root()
    metadata = ar.read(root/"dataset_metadata.json")
    entry = metadata["input_file_sha256"]["net.xml"]
    path = Path(metadata["net_file"])
    require(path.is_absolute() and path.name == "xuancheng_tls_3s.net.xml" and str(path) == entry["path"]
            and ar.sha(path) == entry["sha256"], "3-second network source mismatch")
    return path


def sources():
    files = [RECIPE, RANGE, ROOT/"data_root.py", Path(__file__).resolve()]
    files.extend(p for p in PRODUCTION.glob("*.py") if not p.name.startswith("test_"))
    return {str(p.relative_to(ROOT)): ar.sha(p) for p in files}


def committed(files):
    require(ROOT == dr.code_root(), "wrong checkout")
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *files], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files], cwd=ROOT, check=True)


def matrix(plan):
    from .protocol import PREFIX, relative
    cfg = recipe()
    require(plan["config"] == cfg and plan["config_sha256"] == RECIPE_SHA and plan["counts"] == COUNTS,
            "main6 configuration or job counts")
    require(plan["generation"] == "v1_"+ar.identifier([plan["batch"], plan["cases"], plan["version"]])[:16]
            and ar.identifier(plan["files"]) == plan["source"], "main6 generation or code")
    expected, paths, runs = {}, set(), set()
    for spec in cfg["settings"]:
        for s in SEEDS:
            label = setting(spec)
            key = f"{label}_m42_s{s}"
            case = dict(**spec, setting=label, key=key, model_seed=42, train_sampling_seed=s,
                        schedule_seed=None if spec["kind"] == "fixed" else 42,
                        validation_sampling_seeds=SEEDS, test_sampling_seeds=SEEDS, variants=["four"], jobs={})
            for role in "THLR":
                run = f"{plan['batch']}_{key}_{role}"
                rel = relative(case, PREFIX+role, run, "training")
                info = dr.parse_canonical_run(rel)
                wanted = dict(dataset_id=spec["dataset_id"], observation_key=spec["observation_key"],
                              physical_definition_version=dr.PHYSICAL_DEFINITION_VERSION, model_name="MSTT",
                              input_type="all_sp_c", target_type="all", experiment_id=PREFIX+role,
                              model_seed="42", layout="training", run_id=run)
                require(info and all(info.get(k) == v for k, v in wanted.items()), rel)
                case["jobs"][role] = dict(role=role, run_id=run, train=True, result_rel=rel,
                                          experiment_id=PREFIX+role, checkpoint_pin=None, receipt_pin=None)
                paths.add(rel)
                runs.add(run)
            expected[key] = case
    require(plan["cases"] == expected and len(paths) == len(runs) == 120 and len(expected) == 30,
            "main6 cases, jobs or canonical paths")


def evidence(batch):
    return ar.RESULTS / "audits/mstt_reconstruction" / dr.result_component(batch) / "products/report/all/data_v1"


def receipt(batch):
    """Only proof of readiness and byte hashes enter the closed method chain."""
    root = ar.cpu_root()
    rel = evidence(batch)
    key = ar.identifier(str(rel))
    marker = ar.safe(root, ar.REGISTRY / "objects" / key / "verified.json")
    doc = ar.read(marker)
    require(doc["path"] == str(rel) and doc["identity"]["batch"] == batch
            and doc["identity"]["sources"] == sources(), "unverified main6 data build")
    result = dict(path=str(rel), receipt=str(marker.relative_to(root)), sha256=ar.sha(marker),
                  files=len(doc["files"]), bytes=sum(v["bytes"] for v in doc["files"].values()))
    folder = ar.verify(result)
    summary = ar.read(folder/"accepted.json")
    require(summary["batch"] == batch and summary["splits"] == SPLITS
            and summary["settings"] == recipe()["settings"] and summary["units"] == 870,
            "incomplete main6 data")
    require(dr.data_root() == dr.output_root() == root and summary["root"] == str(dr.xuancheng26_training_3s_root()),
            "main6 roots changed")
    return result


def verify_panel(plan, records):
    """Match the closed panel to the independently archived byte inventory."""
    require(receipt(plan["batch"]) == plan["data_receipt"], "changed QC archive")
    folder = ar.cpu_root()/plan["data_receipt"]["path"]
    pins = ar.read(folder/"integrity.json")
    expected = {setting(row) for row in recipe()["settings"]}
    require(set(pins) == expected, "QC settings")
    for key, case in plan["cases"].items():
        info = records[key]
        pin = pins[case["setting"]]
        require(len(pin["days"]) == 145 and all(info[k] == v for k, v in identity(case).items())
                and all(info[k] == v for k, v in pin["metadata"].items()), f"metadata mismatch {key}")
        for name, hashes in info["files"].items():
            require(pin["days"][name] == dict(**hashes, identity=info["identities"][name]), (key, name))
