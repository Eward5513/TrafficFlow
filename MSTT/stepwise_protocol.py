"""Frozen matrix, sampled windows and CPU2 identities for the GPU2 TimeE batch."""
import hashlib
import json
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.count_protocol import BRANCH, NAME, input_data
from MSTT.run_observation_correction import (CONFIG, FREQ, OUT, RATE, ROOT, SEEDS, configuration,
                                              read, require, sources)
from MSTT.signed_projection_protocol import sampling

SPEC = read(CONFIG/"observation_correction/stepwise.json")
BATCH = SPEC["batch"]
BASE = OUT/ar.RESULTS
OPS = BASE/"operations"/NAME/BATCH
PLAN = OPS/"batch.json"
AUDIT = BASE/"audits"/NAME/BATCH/"products/report/all"
DOCS = ROOT/"analysis"/NAME/"report/gpu2"/BATCH
CONTROL = dr.tmp_root()/"trafficflow/control"/BATCH
COUNTS = dict(train=5540, validation=1108, test=1385)
ARMS = "ABCDE"
NEW = ARMS[:-1]
KEYS = [a+"_"+f for f in FREQ for a in NEW]
PARENT = "state_aux_gate_tod8_jointhour8_projected_all"


def version():
    base = sources()["training"]
    for name in ("MSTT/stepwise_training.py", "MSTT/configs/observation_correction/stepwise.json",
                 "MSTT/afr_runtime.py", "MSTT/identity_runtime.py", "MSTT/monitor_io_joint.py",
                 "MSTT/monitor_ffn_capacity.py", "MSTT/monitor_road_experts.py",
                 "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"):
        base[name] = ar.sha(ROOT/name)
    other = {name: ar.sha(ROOT/name) for name in (
        "MSTT/run_stepwise.py", "MSTT/stepwise_protocol.py", "MSTT/run_time_decomposition.py",
        "MSTT/run_local_observation_calibration.py", "MSTT/run_observation_correction.py",
        "MSTT/count_protocol.py", "MSTT/signed_projection_protocol.py", "MSTT/projection_aux_truth.py",
        "experiment_archive.py", "experiment_delivery.py", "experiment_index.py",
        "analysis/mstt_observation_correction/stepwise/audit.py",
        "analysis/mstt_observation_correction/stepwise/report.py")}
    return dict(training=ar.identifier(base), files=base, other=other)


def matrix():
    from MSTT.config import task_spec, validate_config
    from MSTT.train import resolve_output_root
    from MSTT.trainer import model_config, run_directory

    require(SPEC["parent"] == "time_decomposition/tod_jointhour.json" and tuple(SPEC["controls"]) == FREQ
            and "".join(SPEC["arms"]) == NEW and BATCH == "timee_stepwise_gpu2_v1", SPEC)
    jobs = {}
    for f in FREQ:
        parent = configuration(f, "E")
        require(parent["experiment_id"] == PARENT and parent["run_id"] == SPEC["controls"][f]["run_id"]
                and parent["dataset_id"] == f"variable_{f}_p5_p15" and parent["observation_keys"] == [RATE]
                and parent["evaluation_sampling_seeds"] == SEEDS and parent["train_sampling_seed"] == 42
                and parent["seed"] == parent["model_seed"] == 42 and parent["projection_weights"] == "dynamic"
                and parent["count_projection"] == "E" and not parent["joint_obs_lower_bound"]
                and parent["result_write_mode"] == "staging" and parent["conservation_mode"] == "projected"
                and parent["time_layout"] == "tod_jointhour" and parent["value_embedding_mode"] == "state_aux_gate"
                and parent["monitor_enabled"] and parent["chunked_eval"] and parent["window_storage"] == "mapped"
                and parent["epochs"] == 100 and not parent["early_stop_patience"], f)
        for arm, dims in zip(ARMS, [(1, 1), (4, 1), (4, 4), (6, 4), (6, 4)]):
            key = arm+"_"+f
            cfg = parent.copy()
            task = "AllSpC2All"
            if arm in NEW:
                task, mode, experiment = SPEC["arms"][arm]
                cfg.update(value_embedding_mode=mode, conservation_mode="none", conservation_lambda=0.,
                           projection_raw_loss_weight=0., experiment_id=experiment, stepwise_arm=arm,
                           reference_config_path="MSTT/configs/"+SPEC["parent"], run_id=BATCH+"_"+key)
            validate_config(cfg)
            t = task_spec(task)
            mc = model_config(cfg, t)
            require((t.in_channels, t.out_channels) == dims and mc.d_model == 96
                    and mc.adaptive_embedding_dim == 32 and mc.ffn_hidden_dim == 176, key)
            candidate = run_directory(resolve_output_root(cfg), RATE, task, 42, cfg)
            path = dr.training_candidates(candidate)[int(arm == "E")]
            rel = str(path.relative_to(OUT))
            info = dr.parse_canonical_run(rel)
            require(info["layout"] == ("legacy" if arm == "E" else "training") and info["model_name"] == "MSTT"
                    and info["dataset_id"] == cfg["dataset_id"] and info["experiment_id"] == cfg["experiment_id"]
                    and info["physical_definition_version"] == "independent_fcd_v1" and info["model_seed"] == "42"
                    and info["input_type"] == t.input_type and info["target_type"] == t.target_type
                    and info["run_id"] == cfg["run_id"] and info["observation_key"] == RATE, rel)
            cfg["result_rel"] = rel
            jobs[key] = dict(key=key, arm=arm, frequency=f, task=task, config=cfg, relative_path=rel,
                             run_id=path.name, schedule_seed=42, inputs=t.input_channels, outputs=t.output_channels,
                             delta={k:v for k,v in cfg.items() if parent.get(k) != v},
                             control=SPEC["controls"][f] if arm == "E" else None)
    require(len(jobs) == len(set(j["relative_path"] for j in jobs.values())) ==
            len(set(j["run_id"] for j in jobs.values())) == 20 and len(KEYS) == 16
            and len({j["config"]["experiment_id"] for j in jobs.values()}) == 5, "matrix")
    return json.loads(json.dumps(jobs, default=str))


def receipt(key):
    return OPS/"receipts"/(key+".json")


def inputs(f):
    return OPS/"inputs"/(f+".json")


def work(job):
    return runtime.working_result(job["run_id"], job["relative_path"])


def register(job, state, result=None, audit=None, code=None):
    item = delivery.training_event(job["relative_path"], BATCH)
    info = dr.parse_canonical_run(job["relative_path"])
    info.pop("results_root")
    info.update(frequency=job["frequency"], task=job["task"], schedule_seed=42,
                train_sampling_seed=42, eval_sampling_seeds=SEEDS)
    item.update(conditions=delivery.conditions(info), time=idx.timestamp(), scope=delivery.public(state))
    if code:
        item["code"] = code
    if result:
        item.pop("failure", None)
        item["archive"] = result["archive"]
        item["scope"] += f" · 主权重 {result['sha']} · 回执 {result['archive']['sha256']}"
    if audit:
        item["linked_audit"] = " · ".join([audit["path"], audit["receipt"], audit["sha256"]])
    idx.update(item)


def describe_file(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, ar.sha(path)]


def check_inputs(f, evidence):
    path = inputs(f)
    require(evidence == ar.sha(path), path)
    data = read(path)
    for name, (size, mtime, _) in data["locked"].items():
        st = Path(name).stat()
        require((st.st_size, st.st_mtime_ns) == (size, mtime), name)
    return data


def truth(data, split, day):
    import numpy as np
    from MSTT.projection_aux_truth import CHANNELS

    path = dr.sequence_targets_dir()/split/(day+".npz")
    entry = data["targets"][day]
    require(entry["split"] == split and ar.sha(path) == entry["sha256"], path)
    with np.load(path) as z:
        y = z["full_raw"]
        require(str(z["date"]) == day and str(z["split"]) == split and y.shape == (288, 1406, 4)
                and z["edge_ids"].tolist() == data["edges"] and z["channels"].tolist() == CHANNELS
                and int(z["day_index"]) == int(data["calendar"][day]["dow"])
                and np.array_equal(z["time_bin"], np.arange(288))
                and np.array_equal(z["start_time"], np.arange(288)*300) and np.isfinite(y).all(), path)
        return y[11:, None]


def prepare(f, jobs):
    """Build only missing native maps. Verify the three input packs against each other and the release."""
    import numpy as np
    from MSTT.config import task_spec
    from MSTT.data.dataset import input_scaler, target_scaler, train_data_sha256
    from MSTT.data.graph import load_r_graph
    from MSTT.data.mapped_windows import open_mapped_split, FIELDS
    from MSTT.projection_aux_truth import source_manifest
    from MSTT.time_calendar import attach, digest_of_labels

    cfg = jobs["E_"+f]["config"]
    data = input_data(f, cfg)
    data.update(sampling=sampling(f, cfg, data), targets=source_manifest(dr.sequence_targets_dir()),
                locked={}, sources={}, labels={}, counts={}, train_hash={}, maps={})
    root = Path(cfg["sampling_root"]).parent
    graph, info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                               window_node_mapping=Path(data["node_mapping"]), expected_nodes=1406,
                               direction=cfg["spatial_direction"])
    require(graph.num_nodes == 1406 and data["edges"] == info["node_ids"] and data["sample_counts"] == COUNTS, f)
    data.update(graph=info["graph_sha256"], nodes=ar.sha(Path(data["node_mapping"])))
    norm = read(root/"shared/state_normalization.json")
    aux = read(root/"all_sp_c_normalization.json")
    target = read(root/"shared/target_normalization.json")
    manifest = read(root/"shared/state_window_manifest.json")
    require(all(v["fit_split"] == "train" and v["training_days"] == data["days"]["train"]
                for v in (norm, aux, target)) and norm["target_source_sha256"] == data["target"]
            and target["target"] == norm["target"] and norm["fit_sampling_seed"] == aux["fit_sampling_seed"] == 42
            and manifest["samples_per_day"] == 277 and manifest["output_steps"] == 1
            and all(manifest[s] == d for s,d in data["days"].items())
            and manifest["schedule_sha256"] == norm["schedule_sha256"] == cfg["schedule_sha256"]
            and read(root/"all_sp_c_ready.json")["normalization_sha256"] == data["auxiliary"], f)
    scale_id = ar.identifier({k:norm[k] for k in ("input", "target", "definition_sha256")})
    data["scalers"] = dict(state=norm, aux=aux, target=target)
    xim, xis, ym, ys = [np.asarray(v, dtype="f4") for v in data["scales"]]
    tasks = {a:task_spec(jobs[a+"_"+f]["task"]) for a in NEW}
    for a, t in tasks.items():
        window = Path(cfg["data_root"])
        scales = (*input_scaler(window, RATE, t), *target_scaler(window, t))
        require(all(np.array_equal(v, expected[:len(v)]) for v, expected in zip(scales, data["scales"])), a)
        data["train_hash"][a] = train_data_sha256(window, RATE, t, data["days"]["train"])
    for path in (root/"dataset_manifest.json", root/"penetration_schedule.json", root/"all_sp_c_normalization.json",
                 root/"shared/state_normalization.json", root/"shared/node_mapping.csv", root/"shared/split_manifest.json",
                 root/"shared/state_window_manifest.json", root/"shared/target_normalization.json", Path(cfg["graph_path"])):
        data["locked"][str(path)] = describe_file(path)

    for seed in SEEDS:
        base = dr.sampling_window_root(cfg["sampling_root"], seed)
        for split, days in data["days"].items():
            print("windows", f, seed, split, flush=True)
            used = split != "train" or seed == 42
            maps = {}
            if used:
                for a,t in tasks.items():
                    ds = open_mapped_split(base, RATE, split, input_type=t.input_type, target_type=t.target_type,
                                           n_his=12, num_nodes=1406, output_steps=1, expected_count=COUNTS[split])
                    maps[a] = ds
                    m = ds.manifest
                    required = {str(base/RATE/split/d/(kind+".npz")) for d in days for kind in (t.input_type,t.target_type)}
                    require(m["days"] == days and {s["path"] for s in m["sources"]} == required
                            and (ds.x.shape, ds.y.shape) == ((COUNTS[split],12,1406,t.in_channels),
                                                           (COUNTS[split],1,1406,t.out_channels)), m["fingerprint"])
                    for s in m["sources"]:
                        if s["path"] not in data["locked"]:
                            data["locked"][s["path"]] = describe_file(Path(s["path"]))
                        size, _, sha = data["locked"][s["path"]]
                        require((size,sha) == (s["size"],s["sha256"]), s)
                        if a == "D":
                            data["sources"][str(Path(s["path"]).relative_to(root))] = sha
                    data["maps"][f"{seed}/{split}/{a}"] = str(ds.directory)
                    for name in ["manifest.json", *(n+".npy" for n in FIELDS)]:
                        data["locked"][str(ds.directory/name)] = describe_file(ds.directory/name)
                    label = digest_of_labels(attach(ds, split))
                    require(data["labels"].setdefault(split, label) == label, split)
            count = 0
            for day in days:
                folder = base/RATE/split/day
                ident = read(folder/"day_identity.json")
                vehicle = data["sampling"]["draws"][f"{day}/{seed}"][1]
                require(ident["dataset_id"] == cfg["dataset_id"] and ident["date"] == day
                        and ident["split"] == split and ident["sampling_seed"] == seed and ident["observation_key"] == RATE
                        and ident["vehicle_list_sha256"] == vehicle and ident["node_order_sha256"] == data["nodes"]
                        and ident["schedule_sha256"] == cfg["schedule_sha256"] and ident["scaler_sha256"] == scale_id
                        and ident["definition_sha256"] == cfg["definition_sha256"], folder)
                starts = np.arange(277)
                dow = np.full(277, int(data["calendar"][day]["dow"]))
                section = slice(count,count+277)
                target_day = truth(data, split, day)
                for kind in ("inflow", "all", "all_sp_c"):
                    with np.load(folder/(kind+".npz")) as z:
                        require(np.array_equal(z["window_start_slot"], starts) and np.array_equal(z["target_slot"], starts+11)
                                and np.array_equal(z["day_index"], dow), (folder, kind))
                        if kind != "all_sp_c":
                            require(np.array_equal(z["y_raw"], target_day[..., :1 if kind == "inflow" else 4]), folder)
                count += 277
                if not used:
                    continue
                daily = base.parents[1]/"model_prepared/traffic_observations"/RATE/(day+".npz")
                with np.load(daily) as z:
                    speed, number = z["average_speed_raw"], z["speed_observation_count"]
                    require(str(z["date"]) == day and str(z["dataset_id"]) == cfg["dataset_id"]
                            and int(z["sampling_seed"]) == seed and z["edge_ids"].tolist() == data["edges"]
                            and str(z["vehicle_list_sha256"]) == vehicle and np.array_equal(z["time_bins"],np.arange(288))
                            and np.all(speed[number == 0] == 0) and (number >= 0).all(), daily)
                data["locked"][str(daily)] = describe_file(daily)
                raw = maps["D"].x_raw[section]
                require(np.array_equal(raw[1:,:-1],raw[:-1,1:]) and
                        np.array_equal(np.concatenate([raw[0],raw[1:,-1]])[...,4:], np.stack([speed,number],-1)), folder)
                for a, ds in maps.items():
                    width, out = tasks[a].in_channels, tasks[a].out_channels
                    require(np.array_equal(ds.day_index[section],dow) and np.array_equal(ds.window_start_slot[section],starts)
                            and np.array_equal(ds.target_slot[section],starts+11)
                            and np.array_equal(ds.x_raw[section],raw[..., :width])
                            and np.array_equal(ds.x[section],maps["D"].x[section,...,:width])
                            and np.array_equal(ds.y_raw[section],target_day[..., :out])
                            and np.array_equal(ds.y[section],maps["D"].y[section,...,:out]), (folder,a))
                require(np.allclose(maps["D"].y[section], (target_day-ym)/ys, rtol=2e-6, atol=2e-6), folder)
                for i in range(0,277,32):
                    x = maps["D"].x[section][i:i+32]
                    require(np.isfinite(x).all() and np.allclose(x,(raw[i:i+32]-xim)/xis,rtol=2e-6,atol=2e-6), folder)
            require(count == COUNTS[split], (split, seed))
            data["counts"][f"{seed}/{split}"] = count
    require(len(data["maps"]) == 44, f)
    ar.record(inputs(f), data)
    return ar.sha(inputs(f))


def historical(job, data):
    """Authenticate the original CPU2 receipt, the selected weights and all archived window sources."""
    rel, control = job["relative_path"], job["control"]
    marker = ar.REGISTRY/"objects"/ar.identifier(rel)/"verified.json"
    obj = dict(path=rel, receipt=str(marker), sha256=control["receipt"])
    root = ar.verify(obj)
    manifest = read(OUT/marker)
    require(manifest["identity"] == delivery.training_info(root)
            and ar.sha(root/"best_checkpoint.pt") == control["checkpoint"], rel)
    obj.update(files=len(manifest["files"]), bytes=sum(r["bytes"] for r in manifest["files"].values()))
    old = {}
    for record in sorted((BASE/"operations/mstt_time_decomposition/window_cache").glob("*/manifest.json")):
        m = read(record)
        if job["config"]["dataset_id"] in Path(m["data_root"]).parts:
            require(m["input_type"] == "all_sp_c" and m["target_type"] == "all" and m["rate"] == RATE
                    and m["days"] == data["days"][m["split"]], record)
            for entry in m["sources"]:
                name = entry["path"].split(job["config"]["dataset_id"]+"/",1)[1]
                require(old.setdefault(name,entry["sha256"]) == entry["sha256"], name)
    require(old == data["sources"], ("historical window sources", rel))
    return dict(archive=obj, sha=control["checkpoint"], window_sources=ar.identifier(old), reuse=True)
