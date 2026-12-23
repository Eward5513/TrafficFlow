"""Immutable experiment identities. No CUDA or filesystem access at import."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_index as index
import task_runtime as rt
from experiment_archive import read, record, require, sha

PROJECT = Path(__file__).resolve().parents[2]
PLAN = PROJECT / "MSTT/configs/road_class_experts/timee_frozen.json"
BASE = PROJECT / "MSTT/configs/time_decomposition/tod_jointhour.json"
QUEUE = "timee_frozen_specialists_v1"
BRANCH = "exp/mstt-functional-routing"
MODULE = "mstt_timee_frozen"
FREQ = ("30min", "1h", "2h", "day")
KEYS = tuple(g+"-"+f for g in "ABC" for f in FREQ)
DAYS = {s: [f"2023_04_{i:02d}" for i in days if i != 9] for s, days in
        (("train", range(1, 22)), ("validation", range(22, 26)), ("test", range(26, 31)))}
COUNTS = {s: len(v)*277 for s, v in DAYS.items()}
SEEDS = list(range(42, 47))
TASK, RATE = "AllSpC2All", "p5_p15"
BEST = {"I": "best_checkpoint.pt", "J": "best_by_loss_checkpoint.pt"}
PRIOR = (ar.RESULTS / "audits/timee_loo_fusion/20261221T193721_67f2d743/products/report/all"
         / "20261222T165054Z_151628dc9a")
PRIOR_RECEIPT = "7753fb22f683318e8340813dae3dbbd578a72061fe2480732bb6e4ba910a88e7"


def control():
    return dr.tmp_root() / "trafficflow/control" / QUEUE


def stable(path, value):
    encoded = json.loads(json.dumps(value, default=str, allow_nan=False))
    if path.exists():
        require(read(path) == encoded, f"identity changed: {path}")
    else:
        record(path, encoded)
    return sha(path)


def digest(x):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def history_identity():
    root = ar.cpu_root()
    marker = root / ar.REGISTRY / "objects" / ar.identifier(str(PRIOR)) / "verified.json"
    require(sha(marker) == PRIOR_RECEIPT and read(marker)["path"] == str(PRIOR), marker)
    path = root / PRIOR / "identity.json"
    require(sha(path) == read(marker)["files"][path.name]["sha256"], path)
    return read(path)


def path_for(dataset, experiment, run, rel=None):
    from MSTT.config import task_spec
    task = task_spec(TASK)
    base = dr.xuancheng26_training_results_3s_root()
    if rel is None:
        experiment_path = dr.experiment_dir(base, dataset, dr.PHYSICAL_DEFINITION_VERSION, "MSTT",
                                            task.input_type, task.target_type, RATE, experiment)
        rel = (experiment_path / "training/seed_42" / run).relative_to(dr.output_root())
    p = dr.sampling_run_results_dir(base, task.input_type, task.target_type, RATE, 42, model_name="MSTT",
                                    dataset_id=dataset, experiment_id=experiment, run_id=run, result_rel=rel)
    require(dr.resolve_training(p) == p == dr.output_root()/rel and dr.parse_canonical_run(p), p)
    return p


def jobs(batch, generation, plan):
    require(plan["queue"] == QUEUE and plan["max_devices"] == 4 and plan["epochs_per_stage"] == 100
            and plan["seed"] == 42 and plan["task"] == TASK and plan["observation_key"] == RATE
            and set(plan["groups"]) == set("ABC") and set(plan["parents"]) == set(FREQ)
            and PLAN.parents[1]/plan["parent_config"] == BASE, PLAN)
    result = {}
    for key in KEYS:
        g, f = key.split("-")
        item = plan["groups"][g]
        require(item["experts"] == 2**"ABC".index(g), key)
        run = f"{batch}_{g}_{f}"
        dataset = dr.variable_dataset_id(f, .05, .15)
        root = path_for(dataset, item["experiment_id"], run)
        audit = dr.audit_generation_dir(root.parents[2], "assigned_replay", batch, generation)
        result[key] = dict(**item, key=key, freq=f, group=g, dataset_id=dataset, run_id=run,
                           result_rel=str(root.relative_to(dr.output_root())),
                           audit_rel=str(audit.relative_to(dr.output_root())))
    require(len({v["result_rel"] for v in result.values()}) == 12, "duplicate runs")
    return result


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def replay(job):
    return rt.task_dir("replay_"+job["run_id"]) / "products"


def joint(state):
    return rt.task_dir("joint_"+state["batch"]) / state["generation"]


def heartbeat(key, **details):
    row = dict(time=index.timestamp(), pid=os.getpid(), key=key, **details)
    record(control()/"progress"/(key+".json"), row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def update(state, key, detail, *, failed=False, receipt=None, reports=None):
    """Store cumulative stage history independently of the standard publish receipt."""
    job = state["jobs"].get(key)
    batch = state["batch"]
    name = job["audit_rel"] if job else state["joint_rel"]
    item = index.event("audit", name, batch)
    with ar.locked(index.control() / (item["key"]+".lock")):
        item = index.event("audit", name, batch)
        item.update(identity=f"{key} · {name}", conditions="p5_p15 · physical_independent_fcd_v1 · MSTT "
                    "in_all_sp_c__out_all · 模型/训练抽样/日程各42 · 评估42–46",
                    runs=(job["result_rel"]+" · 父 "+state["plan"]["parents"][job["freq"]][0] if job
                          else "A/B/C × 30min/1h/2h/day，详见本批十二项及联合清单"))
        line = f"{index.timestamp()} {index.head()[:10]} {detail}"
        events = item.setdefault("events", [])
        if not events or events[-1].split(" ", 2)[-1] != detail:
            events.append(line)
        item["time"] = index.timestamp()
        item["scope"] = f"基线 {state['base']}，启动 {state['started']}。"+ "。".join(events)
        if failed:
            item["failure"] = detail
        else:
            item.pop("failure", None)
        if receipt:
            item["archive"] = receipt
        index.update(item, reports=reports, commit=False)


def configuration(job):
    from MSTT.config import load_config, overlay_args, validate_config
    cfg = overlay_args(load_config(BASE), argparse.Namespace(dataset_id=job["dataset_id"]))
    cfg.update({k: job[k] for k in ("run_id", "result_rel", "experiment_id")})
    validate_config(cfg)
    return cfg


def teacher(cfg, graph, mean, std, identity):
    import torch
    from MSTT.trainer import model_config, assert_model_checkpoint_matches, assert_conservation_checkpoint
    from MSTT.config import task_spec
    from MSTT.model.mstt import MSTT

    p = Path(identity["file"])
    require(sha(p) == identity["checkpoint"], p)
    saved = torch.load(p, weights_only=False, map_location="cpu")
    spec = model_config(cfg, task_spec(TASK))
    assert_model_checkpoint_matches(saved, spec.to_dict())
    assert_conservation_checkpoint(saved, cfg, normalization_sha256=cfg["normalization_sha256"])
    require(saved["epoch"] == identity["epoch_zero_based"] and saved["config"]["run_id"] == identity["run"]
            and saved["config"]["experiment_id"] == identity["experiment"]
            and saved["graph_sha256"] == identity["sources"]["graph"]
            and saved["data_file_sha256"] == identity["train_sha256"], p)
    net = MSTT(spec, graph, target_mean=mean, target_std=std)
    for field in ("target_mean", "target_std"):
        require(torch.equal(getattr(net.projection, field), saved["model_state_dict"]["projection."+field]), field)
    net.load_state_dict(saved["model_state_dict"], strict=True)
    require(net.parameter_count() == 699464, "parent parameter count")
    return net.eval().requires_grad_(False)


def inspect(job, plan, *, defer_test=False):
    """CPU only. Cross-check the four main winners, mapped sources and all scaler bindings."""
    import numpy as np
    from MSTT.config import task_spec
    from MSTT.data.dataset import input_scaler, target_scaler, validate_state_package, train_data_sha256
    from MSTT.data.graph import load_r_graph
    from MSTT.data.road_flow_classes import resolve_softmix_classes
    from MSTT.time_calendar import load_calendar, calendar_sha256
    from MSTT.run_contract import assess_run
    from reimplementation.common.data.state_windows import all_sp_c_normalization_file

    f, ds = job["freq"], job["dataset_id"]
    cfg = configuration(job)
    prior = history_identity()
    ref = prior["networks"][f]
    src = ref["sources"]
    parent = prior["runs"][f]["E"]
    require([parent["run"], parent["epoch_zero_based"]+1, parent["checkpoint"]] == plan["parents"][f]
            and parent["experiment"] == plan["parent"] == read(BASE)["experiment_id"], parent)
    root = path_for(ds, parent["experiment"], parent["run"], parent["path"])
    for filename, field in (("resolved_config.json", "config"), ("run_metadata.json", "metadata"),
                            ("best_checkpoint.pt", "checkpoint")):
        require(sha(root/filename) == parent[field], root/filename)
    rt.metadata_complete(root)
    if defer_test:
        # assess_run opens prediction archives, including test. Only authenticate
        # the fit and pinned artifacts until the caller's test barrier is open.
        from MSTT.run_contract import history_rows, training_evidence
        ok, detail = training_evidence(root, history_rows(root), 100, parent["run"])
        require(ok, detail)
        status = {"phase": "training_verified_test_deferred"}
    else:
        status = assess_run(root, run_id=parent["run"], epochs=100)
        require(status["phase"] == "complete", status)
    saved, meta = read(root/"resolved_config.json"), read(root/"run_metadata.json")
    require(meta["sample_counts"] == COUNTS and meta["best_epoch"] == parent["epoch_zero_based"]
            and meta["epochs_executed"] == 100 and not meta["smoke"], root)
    for name, expected in read(BASE).items():
        if name not in ("experiment_id", "output_root"):
            require(cfg[name] == saved[name] == expected, (name, cfg[name], saved[name], expected))
    for key in ("dataset_id", "physical_definition_version", "schedule_sha256", "definition_sha256",
                "normalization_sha256", "train_sampling_seed", "model_seed", "evaluation_sampling_seeds"):
        require(cfg[key] == saved[key], (root, key))
    require(saved["task"] == TASK and saved["penetration"] == RATE and cfg["observation_keys"] == [RATE]
            and cfg["evaluation_sampling_seeds"] == SEEDS and cfg["schedule_sha256"] == src["schedule"], ds)
    dataset = dr.resolve_xuancheng_dataset(dataset_id=ds)
    manifest = read(dataset["manifest_path"])
    require(manifest == ref["dataset"] and manifest["schedule_seed"] == manifest["fit_sampling_seed"] == 42
            and manifest["mode"] == f and manifest["dataset_status"] == "ready", ds)
    task = task_spec(TASK)
    base = Path(cfg["data_root"])
    package = validate_state_package(base, num_nodes=1406, n_his=12)
    require(package["days"] == DAYS == prior["days"] and package["sample_counts"] == COUNTS, ds)
    graph, info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                               window_node_mapping=Path(package["node_mapping"]), expected_nodes=1406,
                               direction=cfg["spatial_direction"])
    # The resolver adds class provenance in-place. It belongs to the private
    # branches only. Keep the model config of the native parent untouched.
    grouping = cfg.copy()
    table = resolve_softmix_classes(grouping)
    require(grouping["road_class_identity"] == src["classes"] and info["node_ids"] == table["road_ids"] == prior["road"]
            and info["graph_sha256"] == src["graph"] == meta["graph"]["graph_sha256"]
            and len(set(info["node_ids"])) == 1406 and np.array_equal(table["road_class_id"], prior["cls"]), ds)
    cal = load_calendar()
    require(calendar_sha256() == saved["calendar_sha256"] == src["calendar"], "calendar")
    for split in ("train", "validation"):
        dt = np.repeat([int(cal[d]["arranged_rest"]) for d in DAYS[split]], 277).astype(np.int64)
        require(digest(dt) == saved["day_type_sha256"][split], split)
    hashes = {}
    for seed in SEEDS:
        data = dr.sampling_window_root(dataset["sampling_root"], seed)
        for name in ("node_mapping.csv", "state_normalization.json", "split_manifest.json"):
            require(sha(data/name) == src[name], data/name)
        require(sha(all_sp_c_normalization_file(data)) == src["input_scaler"], data)
        input_scaler(data, RATE, task)
        for split, days in DAYS.items():
            if split == "train" and seed != 42:
                continue
            for day in days:
                for field in (task.input_type, task.target_type):
                    p = data/RATE/split/day/(field+".npz")
                    require(p.is_file() and p.stat().st_size > 0, p)
                    hashes[str(p)] = sha(p)
    train = train_data_sha256(base, RATE, task, DAYS["train"])
    require(meta["data_file_sha256"] == ref["train_sha256"] == train
            and meta["split_manifest_sha256"] == src["split_manifest.json"]
            and meta["state_normalization_sha256"] == cfg["normalization_sha256"] == src["state_normalization.json"], ds)
    ident = dict(**parent, file=str(root/"best_checkpoint.pt"), sources=src, train_sha256=train,
                 windows=hashes, deciles_sha=digest(table["flow_decile"]), manifest=manifest,
                 publication=status["phase"], strict=True, projection_scaler=True)
    net = teacher(cfg, graph, *target_scaler(base, task), ident)
    if defer_test:
        ident["parameters"] = {name: list(p.shape) for name, p in net.named_parameters()}
        ident["high_mask"] = digest(np.asarray(table["road_class_id"]) >= 2)
    return ident
