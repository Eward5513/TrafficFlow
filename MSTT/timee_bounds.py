"""One immutable training identity, authenticated read-only controls and dated CPU2 windows."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.observation_model import DAYS, SPLITS, protocol
from MSTT.run_contract import assess_run, history_rows, sha256_file as sha
from MSTT.run_observation_correction import (
    CONFIG, OUT, ROOT, RATE, SEEDS, TASK, read, require, write, sources, fingerprint,
)

BATCH = "timee_mse_obsbounds_gpu4_v1"
RUN = BATCH + "_30min"
EXPERIMENT = "timee_mse_joint_obs_lower_v1"
BRANCH = "exp/mstt-observation-model"
MODULE = "mstt_observation_model"
DATASET = "variable_30min_p5_p15"
OLD = "timee_signed_projection_abcd_gpu1_v1"
OLD_OPS = OUT/ar.RESULTS/"operations/mstt_observation_correction"/OLD
OPS = OUT/ar.RESULTS/"operations"/MODULE/BATCH
REPORT = ROOT/"analysis"/MODULE/"report/gpu4"/BATCH
PACKAGE = ROOT/"analysis"/MODULE/"bounds"
BASE = CONFIG/"time_decomposition/tod_jointhour.json"
CONFIG_PATH = CONFIG/"observation_model"/(EXPERIMENT+".json")
PARENT = dr.experiment_dir(ar.RESULTS, DATASET, dr.PHYSICAL_DEFINITION_VERSION, "MSTT",
                           "all_sp_c", "all", RATE, EXPERIMENT)
REL = PARENT/"training/seed_42"/RUN
CONTROL = {
    "E0": ("20261208T170949_d053eed0_e", "2912fbda1c97585f57379ca644d2f66269ded8492ada18278216f4233df5f681"),
    "H": ("timee_obs_correction_gpu4_v1_A_30min", "0adb00f8017bc2911c9b007ae71f819bc825f253fdd930b061e05e0b67cf3d4b")
}
PROTOCOL = dict(observation_mode="none", projection_mlp_hidden_dim=32, joint_obs_lower_bound=True,
                projection_supervision="all", conservation_mode="projected", projection_raw_loss_weight=.5,
                projection_consistency_weight=0., tsf_io_gate=False, loss="mse_raw", functional_routing="none",
                window_storage="mapped", device="cuda:0", experiment_id=EXPERIMENT, dataset_id=DATASET,
                run_id=RUN, monitor_level=4, num_workers=0)


def revision():
    training = sources()["training"]
    training.update(fingerprint([CONFIG_PATH, ROOT/"MSTT/bounds_monitor.py", ROOT/"MSTT/monitor_io_joint.py",
                                 ROOT/"MSTT/identity_runtime.py", ROOT/"MSTT/nid_zero_tail.py",
                                 ROOT/"MSTT/afr_runtime.py", ROOT/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"]))
    return dict(commit=idx.head(), training=training, audit=fingerprint(PACKAGE.glob("*.py")),
                controller=fingerprint([ROOT/"MSTT/run_timee_bounds.py", Path(__file__).resolve(),
                                        ROOT/"experiment_archive.py", ROOT/"experiment_delivery.py",
                                        ROOT/"experiment_index.py", ROOT/"MSTT/observation_model.py",
                                        ROOT/"MSTT/run_observation_correction.py", ROOT/"MSTT/run_time_decomposition.py"]))


def configuration():
    from MSTT.config import (load_config, overlay_args, validate_config, task_spec, validate_tsf_mode,
                             validate_conservation_task, validate_value_embedding_task)
    from MSTT.train import mstt_locations, resolve_output_root

    def load(path, rid):
        cfg = overlay_args(load_config(path), argparse.Namespace(dataset_id=DATASET))
        # The ordinary model defaults to "none" in MSTTConfig, outside the flat CLI defaults.
        # Persist it for strict resume and retention of this run's last checkpoint.
        cfg.setdefault("observation_mode", "none")
        cfg["run_id"] = rid
        validate_config(cfg)
        return cfg

    e0, m = load(BASE, CONTROL["E0"][0]), load(CONFIG_PATH, RUN)
    protocol(e0)
    require(m == dict(e0, experiment_id=EXPERIMENT, run_id=RUN, joint_obs_lower_bound=True, loss="mse_raw"),
            "unplanned resolved differences")
    require(all(m[k] == v for k, v in PROTOCOL.items()), "TimeE protocol")
    for validate in (validate_tsf_mode, validate_conservation_task, validate_value_embedding_task):
        validate(m, task_spec(TASK))
    m["result_rel"] = str(REL)
    loc = mstt_locations(m, TASK, RATE, resolve_output_root(m))
    require(loc["official_run"] == OUT/REL and loc["temp_run"] == runtime.task_dir(RUN)/REL
            and not loc["smoke"] and dr.parse_canonical_run(REL)["layout"] == "training", loc)
    return json.loads(json.dumps(m)), loc


def old_stage(stage):
    rec = read(OLD_OPS/"receipts"/stage/"30min.json")
    folder = OLD_OPS/"attempts"/stage/"30min"/rec["attempt"]
    require(rec["batch"] == OLD and rec["key"] == "30min" and rec["stage"] == stage and rec["exit_code"] == 0
            and sha(folder/"result.json") == rec["sha256"] and sha(OLD_OPS/"batch.json") == rec["batch_sha"], stage)
    archive = read(folder/"result.json")["archive"]
    path = ar.verify(archive)
    require(path.name == stage+"_30min_"+rec["attempt"] and OLD in path.parts, path)
    return archive


def checkpoints(old, data, plan):
    import torch
    from MSTT.prediction_archive import verify_seed_coverage
    records = {}
    freeze = read(OUT/old["freeze"]["path"]/"models.json")["models"]
    fit = read(OUT/old["fit"]["path"]/"lock.json")
    for name, (rid, digest) in CONTROL.items():
        ref = freeze[name]
        path = ar.verify(ref["archive"])
        require(path == Path(plan["immutable"][name]) == OUT/ref["path"] and path.name == rid
                and dr.parse_canonical_run(path)["layout"] == "legacy", path)
        best = path/"best_checkpoint.pt"
        require(sha(best) == digest == ref["sha"] == fit["models"][name] ==
                read(path/"archive_acceptance.json")["checkpoint_sha256"], path)
        ck = torch.load(best, weights_only=False, map_location="cpu")
        history = history_rows(path)
        require(len(history) == 100 and min(history, key=lambda r: r["selection_value"])["epoch"]
                == ref["epoch"] == ck["epoch"] == 77, name)
        require(ck["data_file_sha256"] == data["source_sha256"] and ck["graph_sha256"] == data["graph"]
                and ck["normalization_sha256"] == data["state_normalization_sha256"], name)
        cfg = read(path/"resolved_config.json")
        require(cfg["calendar_sha256"] == data["calendar_sha256"] and cfg["schedule_sha256"] == data["schedule_sha256"]
                and cfg["task"] == TASK and cfg["penetration"] == RATE and cfg["run_id"] == rid
                and cfg["dataset_id"] == DATASET and cfg["model_seed"] == cfg["train_sampling_seed"] == 42
                and cfg["evaluation_sampling_seeds"] == SEEDS and cfg["time_layout"] == "tod_jointhour"
                and cfg["loss"] == "mae_raw" and not cfg["joint_obs_lower_bound"], name)
        if name == "H":
            require(cfg["observation_mode"] == "prior" and ref["isolation"]["max_change"] == 0, "H not isolated")
        verify_seed_coverage(path, seeds=SEEDS, splits=SPLITS, checkpoint_sha=digest, counts=data["sample_counts"])
        records[name] = {k: ref[k] for k in ("path","sha","epoch","archive","val","peak","isolation")}
        records[name]["config_sha"] = sha(path/"resolved_config.json")
    return records


def windows(cfg, split, seed):
    from MSTT.data.mapped_windows import open_mapped_split
    from MSTT.time_calendar import attach
    base = dr.sampling_window_root(cfg["sampling_root"], seed)
    return attach(open_mapped_split(base, RATE, split, input_type="all_sp_c", target_type="all",
                                   n_his=12, num_nodes=1406, output_steps=1, expected_count=277*len(DAYS[split])), split)


def data_binding(cfg, old):
    import numpy as np
    from MSTT.config import task_spec
    from MSTT.data.dataset import validate_state_package, target_scaler, input_scaler
    from MSTT.data.graph import load_r_graph
    from MSTT.time_calendar import calendar_sha256, digest_of_labels, load_calendar
    hist = read(OLD_OPS/"batch.json")["data"]["30min"]
    root, base = Path(cfg["data_root"]), Path(cfg["sampling_root"]).parent
    ds = read(base/"dataset_manifest.json")
    require(ds["dataset_id"] == DATASET and ds["mode"] == "30min" and ds["observation_keys"] == [RATE]
            and ds["sampling_seeds"] == SEEDS and ds["schedule_seed"] == hist["schedule_seed"]
            and ds["physical_definition_version"] == dr.PHYSICAL_DEFINITION_VERSION
            and ds["dataset_status"] == "ready" and ds["schedule_sha256"] == cfg["schedule_sha256"], ds)
    files = {}
    for key, name in (("manifest", "dataset_manifest.json"), ("auxiliary", "all_sp_c_normalization.json"),
                      ("target", "shared/target_normalization.json"), ("physical", "shared/physical_definition.json"),
                      ("schedule", "penetration_schedule.json")):
        files[name] = sha(base/name)
        require(files[name] == hist[key], name)
    data = validate_state_package(root, num_nodes=1406, n_his=12)
    for k in ("days", "sample_counts", "split_manifest_sha256", "state_normalization_sha256"):
        require(data[k] == hist[k], k)
    _, graph = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                            window_node_mapping=root/"node_mapping.csv", expected_nodes=1406,
                            direction=cfg["spatial_direction"])
    edges = list(graph["node_ids"])
    task = task_spec(TASK)
    scales = [s.tolist() for s in (*input_scaler(root, RATE, task), *target_scaler(root, task))]
    require(data["days"] == DAYS and calendar_sha256() == hist["calendar_sha256"] and scales == hist["scales"]
            and edges == hist["edges"] and len(set(edges)) == 1406 and all(type(e) is str for e in edges), "input identity")
    labels, qc, calendar = {}, {}, load_calendar()
    for split in DAYS:
        signed = OUT/old[("validation" if split == "train" else split)+"_sources"]["path"]
        keys = read(signed/"keys.json")
        if split != "train":
            require(keys["edges"] == edges and keys["days"] == DAYS[split] and keys["seeds"] == SEEDS, keys["days"])
        source = read(signed/"qc.json")
        for seed in ([42] if split == "train" else SEEDS):
            print("bind windows", split, seed, flush=True)
            window = dr.sampling_window_root(cfg["sampling_root"], seed)
            for meta in ("node_mapping.csv","state_normalization.json","split_manifest.json"):
                require(sha(window/meta) == sha(root/meta), (seed, meta))
            evidence = source["train" if split == "train" else str(seed)]
            expected = {dr.resolve_role_path(s["path"], role="input", parameter="source"): s["sha256"]
                        for s in evidence["sources"]}
            mapped = windows(cfg, split, seed)
            require(mapped.directory.is_relative_to(runtime.task_dir(RUN)), mapped.directory)
            require({Path(s["path"]): s["sha256"] for s in mapped.manifest["sources"]} == expected, (split, seed))
            digest = digest_of_labels(mapped)
            require(labels.setdefault(split, digest) == digest, "calendar shifted between sampling seeds")
            counter = Counter()
            for i, date in enumerate(DAYS[split]):
                folder = window/RATE/split/date
                for file in ("all_sp_c.npz", "all.npz"):
                    digest = sha(folder/file)
                    require(digest == expected[folder/file], folder/file)
                    files[str((folder/file).relative_to(base))] = digest
                identity = read(folder/"day_identity.json")
                require(identity["date"] == date and identity["sampling_seed"] == seed and identity["split"] == split
                        and identity["schedule_sha256"] == ds["schedule_sha256"]
                        and identity["vehicle_list_sha256"] == hist["sampling"]["draws"][f"{date}/{seed}"][1], folder)
                sl = slice(i*277, (i+1)*277)
                x, y = mapped.x_raw[sl, -1, :, :4], mapped.y_raw[sl, 0]
                require(x.shape == y.shape == (277,1406,4) and np.array_equal(mapped.target_slot[sl], np.arange(11,288))
                        and (mapped.day_type[sl] == int(calendar[date]["arranged_rest"])).all()
                        and np.isfinite(x).all() and np.isfinite(y).all(), folder)
                counter.update(n=x.shape[0]*1406, Y=int(y[...,0].sum(dtype="f8")), X=int(x[...,0].sum(dtype="f8")),
                               negative_x=int((x<0).sum()), negative_y=int((y<0).sum()),
                               above=int((x>y).sum()), unbalanced=int((y[...,0]+y[...,2]!=y[...,1]+y[...,3]).sum()))
            require(counter["n"] == evidence["n"], counter)
            qc[f"{split}_{seed}"] = dict(counter)
    h = hashlib.sha256()
    for kind in ("all_sp_c","all"):
        for day in DAYS["train"]:
            name = str((root/RATE/"train"/day/(kind+".npz")).relative_to(base))
            h.update(f"{kind}/{day}:{files[name]}".encode())
    require([qc["train_42"][k] for k in ("Y","X")] == [86581901,8776573], qc["train_42"])
    return dict(data, files=files, edges=edges, graph=graph["graph_sha256"], calendar_sha256=calendar_sha256(),
                schedule_seed=ds["schedule_seed"], schedule_sha256=ds["schedule_sha256"], labels=labels,
                scales=scales, source_sha256=h.hexdigest(), qc=qc)


def bind(plan):
    cfg, loc = configuration()
    require(str(loc["official_run"]) == plan["train"][0]["path"] and len(plan["train"]) == 1
            and str(runtime.task_dir(RUN)) == plan["scratch"], "incorrect plan")
    require(not any(p.exists() for p in dr.training_candidates(OUT/REL)) and not loc["temp_run"].exists()
            and not runtime.read_publish_status(RUN), "untracked existing run")
    old = {s: old_stage(s) for s in ("freeze","validation_sources","test_sources","fit","score")}
    data = data_binding(cfg, old)
    controls = checkpoints(old, data, plan)
    return dict(config=cfg, plan=plan, old=old, data=data, controls=controls, rel=str(REL),
                code=str(ROOT), output=str(OUT), input=str(dr.data_root()), scratch=str(runtime.task_dir(RUN)))


def differences(before, after, prefix=""):
    rows = []
    for k in sorted(set(before) | set(after)):
        a, b = before.get(k), after.get(k)
        key = prefix+k
        if type(a) is dict and type(b) is dict:
            rows.extend(differences(a, b, key+"."))
        elif a != b or k not in before or k not in after:
            leaf = key.split(".")[-1]
            group = ("science" if leaf in ("loss","joint_obs_lower_bound") else
                     "identity" if leaf in ("run_id","experiment_id","result_rel") else
                     "path" if "path" in key or "root" in key or isinstance(a,str) and a.startswith("/") else
                     "monitor" if "monitor" in key or "device" in key else "schema_or_derived")
            rows.append(dict(key=key, category=group, E0=a, M=b, present=[k in before, k in after]))
    return rows


def fit(batch, folder):
    import torch
    from MSTT.bounds_monitor import BoundsMonitor
    from MSTT.trainer import train_task
    from MSTT.train import _mstt_contract
    cfg, loc = configuration()
    require(cfg == batch["config"] and not loc["official_run"].exists(), "training identity changed")
    runtime.begin_task(RUN)
    temp = loc["temp_run"]
    verdict = assess_run(temp, run_id=RUN, epochs=100)
    print("recovery", verdict, flush=True)
    if verdict["phase"] in ("fresh","blocked") and temp.exists():
        require(not (temp/"last_checkpoint.pt").exists() and not (temp/"training_finished.json").exists(), verdict)
        require(not history_rows(temp) and not (temp/"best_checkpoint.pt").exists(), "progress needs review")
        temp.rename(folder/"interrupted")
    elif verdict["phase"] == "resume":
        last = torch.load(temp/"last_checkpoint.pt", map_location="cpu", weights_only=False)
        require(all(last["config"][k] == v for k,v in PROTOCOL.items()) and last["scheduler_state_dict"]
                and last["optimizer_state_dict"]["state"] and last["rng_state"]["loader"] is not None
                and last["rng_state"]["cuda"] and len(last["history"]) == last["epoch"]+1, verdict)
        del last
    else:
        require(verdict["phase"] == "absent", verdict)
    cfg["official_output_root"] = str(loc["official_base"].relative_to(OUT))
    train_task(cfg, task=TASK, rate=RATE, output_root=loc["write_base"], bounds_monitor=BoundsMonitor)
    _mstt_contract(temp)
    return dict(verdict=verdict, best=sha(temp/"best_checkpoint.pt"), last=sha(temp/"last_checkpoint.pt"))


def evidence(path, batch):
    import torch
    from MSTT.bounds_monitor import PROBES
    from MSTT.train import _mstt_contract
    _mstt_contract(path)
    cfg = read(path/"resolved_config.json")
    require(all(cfg[k] == v for k,v in PROTOCOL.items()) and cfg["day_type_sha256"] ==
            {s:batch["data"]["labels"][s] for s in ("train","validation")}, "resolved config")
    rows = history_rows(path)
    require([r["epoch"] for r in rows] == list(range(100)), "incomplete training")
    root = path/"monitoring/bounds"
    for epoch in PROBES:
        probe = read(root/f"probe_{epoch:03}.json")
        require(probe["rng_unchanged"] and set(probe["adam_step_increments"]) == {1} and
                sum(probe["mask16"]) == 16*1406 and (root/f"probe_{epoch:03}.npz").stat().st_size, epoch)
    with (root.parent/"steps.jsonl").open() as f:
        for epoch in range(1,101):
            record = read(root/f"epoch_{epoch:03}.json")
            require(record["samples"] == 5540 and record["updates"] == 347 and not record["skipped"]
                    and record["history"] == rows[epoch-1], epoch)
            for step in range(347):
                line = json.loads(next(f))
                require(line["epoch_no"] == epoch and line["step_index"] == step and
                        line["sample_count"] == (16 if step<346 else 4) and not line["nonfinite"]
                        and not line["optimizer_step_skipped"], (epoch, step))
        require(not f.read().strip(), "duplicate steps")
    stages = [json.loads(s) for s in (root.parent/"joint_projection_stages.jsonl").read_text().splitlines()]
    require({s["checkpoint"] for s in stages} == {"best_by_inflow","best_by_loss"} and
            all(sorted(map(int,s["per_seed"])) == SEEDS for s in stages), "stages")
    require(len((root.parent/"joint_projection_epochs.jsonl").read_text().splitlines()) >= 100, "epoch probes")
    winners = {}
    for role, metric, name in (("main","selection_value","best_checkpoint.pt"),
                               ("loss","val_objective_loss","best_by_loss_checkpoint.pt"),
                               ("last",None,"last_checkpoint.pt")):
        ck = torch.load(path/name, weights_only=False, map_location="cpu")
        expected = min(rows,key=lambda r:r[metric]) if metric else rows[-1]
        require(ck["epoch"] == expected["epoch"] and ck["data_file_sha256"] == batch["data"]["source_sha256"]
                and ck["graph_sha256"] == batch["data"]["graph"] and ck["config"]["run_id"] == RUN, name)
        if not metric:
            require(ck["scheduler_state_dict"] and ck["optimizer_state_dict"]["state"] and ck["rng_state"]["cuda"]
                    and ck["rng_state"]["loader"] is not None and ck["history"] == rows
                    and ck["best_epoch"]+1 == winners["main"]["epoch"]
                    and ck["best_by_loss_epoch"]+1 == winners["loss"]["epoch"], "last checkpoint")
        winners[role] = dict(epoch=ck["epoch"]+1, sha=sha(path/name), value=expected[metric] if metric else None)
    return winners


def publish(batch, train):
    from MSTT.train import _mstt_contract
    temp = runtime.working_result(RUN, REL)
    dest = OUT/REL
    if not dest.exists():
        require(train["best"] == sha(temp/"best_checkpoint.pt") and train["last"] == sha(temp/"last_checkpoint.pt"), RUN)
        evidence(temp, batch)
        runtime.publish_result(RUN, REL, contract=_mstt_contract, cleanup=False)
    item = delivery.register_training(dest, batch=BATCH)
    require(ar.verify(item["archive"]) == dest and delivery.accepted(item), "archive")
    if temp.exists():
        require(ar.snapshot(temp) == read(OUT/item["archive"]["receipt"])["files"], "published bytes differ")
    return dict(item=item, winners=evidence(dest, batch), publication=runtime.read_publish_status(RUN), verified=time.time())
