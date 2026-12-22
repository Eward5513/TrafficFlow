"""Bind the eight scalar runs to the immutable TimeE and observation audit sources."""
import hashlib
import json
from pathlib import Path
import subprocess

import data_root as roots
from MSTT.run_contract import history_rows, sha256_file
from MSTT.run_observation_correction import (
    CONFIG, FREQ, OUT, RATE, RESULT, ROOT, SEEDS, TASK, configuration, read, require, write,
)

MATRIX = CONFIG / "observation_model/matrix.json"
SPEC = read(MATRIX)
BATCH = SPEC["batch"]
OPS = RESULT / "operations/mstt_observation_model" / BATCH
SCRATCH = OUT / ".trafficflow-scratch" / BATCH
PACKAGE = ROOT / "analysis/mstt_observation_model"
DELIVERY = PACKAGE / "report/gpu4" / BATCH
OLD = SPEC["historical_batch"]
TREE = "analysis/mstt_observation_correction/report/gpu4/" + OLD
SPLITS = ("validation", "test")
KEYS = [a+"_"+f for f in FREQ for a in "QU"]
DAYS = {s: [f"2023_04_{i:02}" for i in days if i != 9] for s, days in
        (("train", range(1, 22)), ("validation", range(22, 26)), ("test", range(26, 31)))}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def historical_bytes(name):
    from experiment_archive import historical
    # This batch predates the model branch and is pinned to the correction experiment.
    source = ("exp/mstt-observation-correction", SPEC["historical_commit"])
    return historical(TREE, TREE+"/"+name, origin=source).read_bytes()


def legacy(name, manifest):
    data = historical_bytes(name)
    require([len(data), digest(data)] == manifest[name], name)
    return data


def receipt(key, stage):
    return OPS / "receipts" / key / (stage+".json")


def protocol(cfg):
    expected = dict(epochs=100, batch_size=16, eval_batch_size=32, learning_rate=.001,
                    weight_decay=.0001, clip_grad_norm=5., lr_scheduler="cosine", lr_warmup_epochs=5,
                    dropout=.1, attention_dropout=.1, embedding_dropout=.1, input_normalization_mode="zscore",
                    loss="mae_raw", monitor_enabled=True, chunked_eval=True, allow_tf32=False, amp="none",
                    max_train_batches=None, max_eval_batches=None, early_stop_patience=None,
                    train_sampling_seed=42, evaluation_sampling_seeds=SEEDS, model_seed=42, seed=42,
                    num_heads=4, ffn_hidden_dim=176, time_layout="tod_jointhour", num_layers=1,
                    value_embedding_mode="state_aux_gate", d_model=96, head_type="flatten",
                    attention_order="TS", num_nodes=1406, input_window=12, forecast_horizon=0,
                    target_mode="last-observed-step", physical_definition_version="independent_fcd_v1",
                    selection_metric="mean_validation_mae", channel_balance="none")
    if cfg.get("observation_mode") == "history_scalar":
        expected.update(conservation_mode="none", projection_raw_loss_weight=0.)
    for k, v in expected.items():
        require(cfg[k] == v, (k, cfg[k], v))


def controls(f, old, manifest, graph, package, source_sha):
    import torch
    from MSTT.model.functional_routing import digest as state_digest
    from MSTT.time_calendar import calendar_sha256
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory

    evidence = json.loads(legacy(f+"/weights.json", manifest))
    info, states = {}, {}
    for arm in "ACE":
        job = old["controls"][f] if arm == "E" else old["jobs"][arm+"_"+f]
        cfg = configuration(f, arm)
        directory = run_directory(resolve_output_root(cfg), RATE, TASK, 42, dict(cfg, result_rel=job["relative_path"]))
        row = evidence[arm]
        require(directory == OUT/job["relative_path"] and directory.name == job["run_id"] == row["run_id"],
                (arm, directory))
        path = directory/"best_checkpoint.pt"
        sha = sha256_file(path)
        require(sha == row["sha256"], path)
        if arm == "E":
            require(job["sha256"] == sha, arm)
        ck = torch.load(path, weights_only=False, map_location="cpu")
        history = history_rows(directory)
        require(len(history) == 100 and min(history, key=lambda r: r["selection_value"])["epoch"]
                == ck["epoch"] == row["epoch"], path)
        require(ck["graph_sha256"] == graph["graph_sha256"] and ck["data_file_sha256"] == source_sha
                and ck["normalization_sha256"] == package["state_normalization_sha256"], path)
        resolved = read(directory/"resolved_config.json")
        for key in ("run_id", "dataset_id", "experiment_id", "physical_definition_version", "schedule_sha256",
                    "train_sampling_seed", "model_seed", "evaluation_sampling_seeds", "time_layout", "input_window",
                    "input_normalization_mode", "conservation_mode", "projection_supervision"):
            require(resolved[key] == cfg[key] == row["config"][key] == ck["config"][key], (arm, key))
        require(resolved["calendar_sha256"] == calendar_sha256() and resolved["task"] == TASK
                and resolved["penetration"] == RATE, directory)
        info[arm] = dict(relative_path=job["relative_path"], run_id=path.parent.name, epoch=ck["epoch"],
                         sha256=sha, experiment_id=cfg["experiment_id"], calendar_sha256=calendar_sha256(),
                         config_sha256=sha256_file(directory/"resolved_config.json"))
        if arm in "AC":
            states[arm] = state_digest((k, v) for k, v in ck["model_state_dict"].items()
                                       if not k.startswith(("expected.", "gain.")))
    binding = evidence["C"]["config"]["prior_binding"]
    require(states["A"] == states["C"] == binding["state_sha256"] and binding["sha256"] == info["A"]["sha256"]
            and binding["run_id"] == info["A"]["run_id"], (f, "frozen A"))
    info["C"]["prior_binding"] = binding
    return info


def bind_data(f, cfg, old, manifest):
    from MSTT.config import task_spec
    from MSTT.data.dataset import validate_state_package, input_scaler, target_scaler
    from MSTT.data.graph import load_r_graph

    root = Path(cfg["data_root"])
    base = Path(cfg["sampling_root"]).parent
    ds = read(base/"dataset_manifest.json")
    require(ds["dataset_id"] == cfg["dataset_id"] and ds["mode"] == f and ds["observation_keys"] == [RATE]
            and ds["physical_definition_version"] == cfg["physical_definition_version"]
            and ds["schedule_sha256"] == cfg["schedule_sha256"] and ds["sampling_seeds"] == SEEDS
            and ds["fit_sampling_seed"] == 42 and ds["dataset_status"] == "ready", f)
    package = validate_state_package(root, num_nodes=1406, n_his=12)
    data = old["data"][f]
    for field in ("sample_counts", "days", "split_manifest_sha256", "state_normalization_sha256"):
        require(package[field] == data[field], (f, field))
    require(data["days"] == DAYS and data["sample_counts"] == {s: 277*len(d) for s, d in DAYS.items()}, f)
    _, graph = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                            window_node_mapping=root/"node_mapping.csv", expected_nodes=1406,
                            direction=cfg["spatial_direction"])
    edges = list(graph["node_ids"])
    require(edges == data["edges"] and len(set(edges)) == 1406 and all(isinstance(e, str) for e in edges), f)
    spec = task_spec(TASK)
    scales = [v.tolist() for v in (*input_scaler(root, RATE, spec), *target_scaler(root, spec))]
    require(scales == data["scales"] and sha256_file(base/"penetration_schedule.json") == data["schedule"], f)
    evidence = json.loads(legacy(f+"/data.json", manifest))
    files, truth = {}, {}
    for seed in SEEDS:
        window = roots.sampling_window_root(cfg["sampling_root"], seed)
        for meta in ("split_manifest.json", "state_normalization.json", "node_mapping.csv"):
            require(sha256_file(window/meta) == sha256_file(root/meta), (seed, meta))
        for split, days in DAYS.items():
            if split == "train" and seed != 42:
                continue
            rec = evidence["train" if split == "train" else split+str(seed)]
            require(rec["n"] == len(days)*277*1406 and max(rec["inverse_max"]) < .001
                    and rec["truth"] == truth.setdefault(split, rec["truth"]), (split, seed))
            sources = {Path(s["path"]): s for s in rec["sources"]}
            expected = {window/RATE/split/day/name for day in days for name in ("all_sp_c.npz", "all.npz")}
            require(set(sources) == expected and len(sources) == len(rec["sources"]), (split, seed))
            for path in sorted(expected):
                item = sources[path]
                require(path.stat().st_size == item["size"] and sha256_file(path) == item["sha256"], path)
                files[str(path.relative_to(base))] = [item["size"], item["sha256"]]
    h = hashlib.sha256()
    for kind in ("all_sp_c", "all"):
        for day in DAYS["train"]:
            h.update(f"{kind}/{day}:".encode())
            h.update(files[str((root/RATE/"train"/day/(kind+".npz")).relative_to(base))][1].encode())
    return dict(**package, edges=edges, scales=scales, files=files, graph=graph["graph_sha256"],
                schedule=data["schedule"], manifest=ds, manifest_sha256=sha256_file(base/"dataset_manifest.json"),
                auxiliary_sha256=sha256_file(base/"all_sp_c_normalization.json"), source_sha256=h.hexdigest(),
                controls=controls(f, old, manifest, graph, package, h.hexdigest()))


def plan(training):
    from MSTT.config import task_spec, validate_config
    from MSTT.data.history_scalar import fit
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory, model_config

    raw = historical_bytes("manifest.json")
    manifest = json.loads(raw)
    old = json.loads(legacy("batch.json", manifest))
    require(old["batch"] == OLD and read(CONFIG/"observation_correction/matrix.json")["parent"] == SPEC["parent"],
            OLD)
    jobs, data, hashes = {}, {}, {}
    for f in FREQ:
        print("preflight", f, "checking input and frozen controls", flush=True)
        cfg = configuration(f, "E")
        protocol(cfg)
        data[f] = d = bind_data(f, cfg, old, manifest)
        require(d["edges"] == data[FREQ[0]]["edges"], f)
        names = {f"{f}/{split}_{date}_{seed}.npz" for split in SPLITS for date in DAYS[split] for seed in SEEDS}
        require(len(names) == 45 and names == {n for n in manifest if n.startswith(f+"/") and n.endswith(".npz")}, f)
        for s in SPLITS:
            names.update(f"{f}/{s}_{table}.csv" for table in ("metrics", "expectation"))
        names.update([f+"/weights.json", f+"/data.json", "batch.json"])
        for name in sorted(names):
            legacy(name, manifest)
            hashes[name] = manifest[name]
        stats = fit(Path(cfg["data_root"]), RATE, DAYS["train"])
        for arm in "QU":
            key = arm+"_"+f
            task = task_spec(SPEC[arm]["task"])
            run = dict(cfg, experiment_id=SPEC[arm]["experiment_id"], run_id=BATCH+"_"+key,
                       observation_mode="history_scalar", conservation_mode="none", projection_raw_loss_weight=0.,
                       scalar_target=stats[task.target_type], source_sha256=d["source_sha256"],
                       window_storage="ram", save_validation_predictions=True)
            validate_config(run)
            protocol(run)
            model = model_config(run, task)
            require(model.in_channels == 6 and model.out_channels == 1, key)
            path = run_directory(resolve_output_root(run), RATE, task.name, 42, run)
            jobs[key] = dict(key=key, frequency=f, task=task.name, run_id=path.name,
                             relative_path=str(path.relative_to(OUT)), config=run)
        print("bound", f, stats, flush=True)
    require(list(jobs) == KEYS and len(set(j["relative_path"] for j in jobs.values())) == 8, "matrix")
    return dict(batch=BATCH, spec=SPEC, jobs=jobs, data=data, legacy_files=hashes,
                historical_manifest_sha256=digest(raw), training=training, code=str(ROOT), output=str(OUT),
                scratch=str(SCRATCH), input=str(roots.data_root()),
                stages=dict(train=KEYS, archive=KEYS, audit={f: [a+"_"+f for a in "QU"] for f in FREQ},
                            report=list(FREQ), acceptance="combined"))
