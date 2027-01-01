"""Recompute the sealed primary outputs on the official Cartesian product of keys."""
import csv
import hashlib
from pathlib import Path
import shutil

import numpy as np

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from MSTT.stepwise_protocol import (ARMS, BATCH, CONFIG, COUNTS, DOCS, FREQ, NAME, NEW, OPS, OUT, PLAN,
                                    RATE, SEEDS, SPEC, inputs, read, receipt, require, truth)

ATOL = 1e-5
FP32 = 1e-4


def identity(job, data, result):
    import torch
    from MSTT.config import task_spec
    from MSTT.run_contract import history_rows
    from MSTT.trainer import assert_model_checkpoint_matches, assert_conservation_checkpoint, model_config

    arm, cfg = job["arm"], job["config"]
    root = OUT/job["relative_path"]
    actual, meta, rows = read(root/"resolved_config.json"), read(root/"run_metadata.json"), history_rows(root)
    task = task_spec(job["task"])
    keys = set(read(CONFIG/SPEC["parent"])) - {"output_root", "device"}
    keys.update(("dataset_id", "normalization_sha256", "schedule_sha256", "run_id", "physical_definition_version"))
    differences = {k:[cfg[k],actual.get(k)] for k in sorted(keys) if cfg[k] != actual.get(k)}
    require(not differences, differences)
    require(actual["task"] == task.name and actual["penetration"] == RATE and not actual["smoke"]
            and actual["input_channels"] == task.in_channels and actual["output_channels"] == task.out_channels
            and actual["input_type"] == task.input_type and actual["target_type"] == task.target_type
            and actual.get("projection_weights","dynamic") == "dynamic" and actual.get("count_projection","E") == "E"
            and actual.get("observation_mode","none") == "none" and not actual.get("joint_obs_lower_bound")
            and not actual.get("projection_aux") and not actual.get("flow_stock") and not actual.get("signed_projection")
            and actual["calendar_sha256"] == data["calendar_sha256"]
            and actual["day_type_sha256"] == {s:data["labels"][s] for s in ("train","validation")}, root)
    require(meta["status"] == "completed" and meta["run_id"] == root.name and meta["sample_counts"] == COUNTS
            and meta["epochs_in_history"] == meta["total_epochs_executed"] == 100
            and meta["data_file_sha256"] == data["train_hash"]["D" if arm == "E" else arm]
            and meta["graph"]["graph_sha256"] == data["graph"]
            and all(meta[k] == data[k] for k in ("split_manifest_sha256", "state_normalization_sha256"))
            and meta["optimizer"] == "AdamW" and meta["scheduler"] == "libcity_cosine_warmup"
            and meta["selection_prediction"] == "final" and not meta["early_stopped"]
            and meta["training_loss"] == ("final_mae_raw + 0.5 * raw_mae_raw + 0 * raw_conservation_mae"
                                          if arm == "E" else "mae_raw"), root)
    require([r["epoch"] for r in rows] == list(range(100)) and all(
        r["train_batches"] == 347 and np.isfinite(r["selection_value"]) and r["val_inflow_mae"] == r["selection_value"]
        and r["val_objective_raw_weight"] == (.5 if arm == "E" else 0.)
        and r["inflow_rule"] == ("not_applicable" if arm == "A" else "applicable")
        for r in rows), root)
    epoch, secondary = (min(rows,key=lambda row:row[k])["epoch"] for k in ("selection_value","val_objective_loss"))
    best = rows[epoch]["selection_value"]
    require(epoch == meta["best_epoch"] and best == meta["best_metric"] and
            read(root/"archive_acceptance.json")["checkpoint_sha256"] == result["sha"], root)
    names = ["best_checkpoint.pt","best_by_loss_checkpoint.pt"]
    hashes = {name:ar.sha(root/name) for name in names}
    require(hashes[names[0]] == result["sha"], root)
    if arm in NEW:
        names.append("last_checkpoint.pt")
        hashes[names[-1]] = ar.sha(root/names[-1])
    for name, expected in zip(names, [epoch,secondary,99]):
        ck = torch.load(root/name, map_location="cpu", weights_only=False)
        require(ck["config"]["run_id"] == root.name and ck["task"] == task.name and ck["epoch"] == expected
                and ck["data_file_sha256"] == meta["data_file_sha256"] and ck["graph_sha256"] == data["graph"]
                and ck["normalization_sha256"] == data["state_normalization_sha256"]
                and ck["model_parameter_count"] == meta["parameter_count"], (name,root))
        assert_model_checkpoint_matches(ck, model_config(cfg, task).to_dict())
        assert_conservation_checkpoint(ck,cfg,normalization_sha256=data["state_normalization_sha256"])
        state = ck["model_state_dict"]
        require(tuple(state["head.proj.weight"].shape) == (task.out_channels,1152)
                and any(k.startswith("embedding.auxiliary_gate.") for k in state) == (arm in "DE")
                and any(k.startswith("projection.") for k in state) == (arm == "E")
                and any(k.startswith("embedding.value_mlps.") for k in state) == (arm != "A")
                and ("embedding.value_projection.weight" in state) == (arm == "A"), root)
        if name != "last_checkpoint.pt":
            rule = "best_by_loss" if arm == "A" or name == names[1] else "best_by_inflow"
            require(ck["selection_rule"] == rule, (root,name))
        else:
            require(ck["history"] == rows and ck["scheduler_state_dict"] and ck["rng_state"], root)
    init = read(root/"adaptive_initial_spectrum.json")
    first = read(root/"time_first_step.json")
    require(first["optimizer_step_completed"] and first["run_id"] == root.name and
            first["data_file_sha256"] == meta["data_file_sha256"] and
            all(t["max_abs_update"] > 0 for t in first["tables"].values()), root)
    with np.load(root/"time_tables_init.npz") as z:
        time_init = {k:hashlib.sha256(z[k].tobytes()).hexdigest() for k in ("tod","jointhour")}
    evidence = dict(arm=arm, frequency=job["frequency"], run_id=root.name, task=task.name,
                    checkpoint=hashes, primary=epoch+1, secondary=secondary+1, validation=best,
                    inputs=job["inputs"], targets=job["outputs"], parameters=meta["parameter_count"],
                    optimizer=meta["optimizer"], model_seed=42, train_sampling_seed=42, schedule_seed=42,
                    eval_sampling_seeds=SEEDS, epochs=len(rows), gpu=first["gpu_uuid"], temporal=time_init,
                    adaptive_energy=init["energy_total"], loss=meta["training_loss"], config_delta=job["delta"],
                    gate=arm in "DE", projection=arm == "E", version=meta["code_version"],
                    dataset_id=cfg["dataset_id"], physical=cfg["physical_definition_version"],
                    monitor=read(root/"monitoring/summary.json")["status"], source=result)
    if arm in NEW:
        initial = read(root/"stepwise_init.json")
        probe = read(root/"stepwise_first.json")
        seal = read(root/"stepwise_selection.json")
        require(initial["parameters"] == meta["parameter_count"] and initial["inputs"] == job["inputs"]
                and initial["targets"] == job["outputs"] and probe["x"][-1] == task.in_channels
                and probe["y"][-1] == task.out_channels and abs(np.mean(probe["per_channel"])-probe["loss"]) < ATOL
                and seal["primary"] == result["sha"] and seal["epoch"] == epoch
                and seal["secondary"] == hashes[names[1]] and seal["validation"] == ar.sha(root/"validation_sampling_metrics.json")
                and first["gpu_uuid"] == read(PLAN)["uuid"] and actual["stepwise_arm"] == arm, root)
        require([c["channel"] for c in read(root/"input_normalization.json")["channels"]] == job["inputs"], root)
        for row in rows:
            vals = [row[f"validation_seed_{s}_inflow_mae"] for s in SEEDS]
            require(row["train_samples"] == 5540 and abs(np.mean(vals)-row["selection_value"]) < 1e-10
                    and row["val_objective_raw"] == 0 and not {"train_raw_mae","train_conservation_loss"} & row.keys()
                    and abs(row["val_mae"]-row["val_objective_loss"]) < ATOL, row["epoch"])
        evidence.update(initial=initial, probe=probe, seal=seal,
                        order=ar.identifier([r["sample_order_sha256"] for r in rows]),
                        rng=ar.identifier([[r["rng_start_sha256"],r["rng_end_sha256"]] for r in rows]))
    return evidence


def paired_init(evidence):
    base = evidence["D"]
    for a in NEW:
        observed, reference = evidence[a], base["initial"]
        init = observed["initial"]
        require(observed["order"] == base["order"] and observed["probe"]["sample_index"] == base["probe"]["sample_index"]
                and init["reference"] == reference["reference"] and init["inflow_head"] == reference["inflow_head"], a)
        for k,v in init["tensors"].items():
            if k.startswith("embedding.value_projection.") or k.startswith("head.proj.") and a in "AB":
                continue
            require(v == reference["tensors"][k], (k,a))
    require(evidence["A"]["probe"]["target_sha256"] == evidence["B"]["probe"]["target_sha256"]
            and evidence["B"]["probe"]["input_sha256"] == evidence["C"]["probe"]["input_sha256"]
            and evidence["C"]["probe"]["target_sha256"] == base["probe"]["target_sha256"], "first batch")
    require(all(v["temporal"] == base["temporal"] for v in evidence.values()), "time tables")
    return dict(order=base["order"], reference=base["initial"]["reference"],
                identical_rng=len({evidence[a]["rng"] for a in NEW}) == 1,
                adaptive_energy={a:v["adaptive_energy"] for a,v in evidence.items()})


def score(root, source, data, split, seed, native):
    path = root/"predictions"/f"seed_{seed}"/(split+".npz")
    n, width = COUNTS[split], len(source["targets"])
    key = dict(run_id=root.name, split=split, seed=seed, checkpoint_role="inflow", sample_count=n,
               checkpoint_sha256=source["source"]["sha"])
    require(read(path.with_suffix(".identity.json")) == key, path)
    total = np.zeros(width, dtype=np.float64)
    square = residual_sum = maximum = replay = 0.
    zeros = negative = 0
    with np.load(path,allow_pickle=False) as z:
        pred, y = z["pred_raw"], z["y_raw"]
        require(pred.shape == y.shape == (n,1,1406,width) and np.isfinite(pred).all()
                and np.array_equal(z["sample_index"].reshape(-1),np.arange(n))
                and np.array_equal(z["window_start_slot"].reshape(-1), np.arange(n)%277)
                and np.array_equal(z["target_slot"].reshape(-1), np.arange(n)%277+11), path)
        days = z["day_index"].reshape(-1)
        require(days.shape == (n,), path)
        if source["projection"]:
            raw, w = z["raw_pred_physical"], z["correction_weights"]
            require(raw.shape == w.shape == pred.shape and np.isfinite(w).all() and (w >= 0).all()
                    and (w <= 1).all() and np.max(np.abs(w.astype("f8").sum(-1)-1)) <= 1e-6, path)
        else:
            require("correction_weights" not in z.files, path)
        for i,day in enumerate(data["days"][split]):
            span = slice(277*i,277*(i+1))
            require(np.all(days[span] == int(data["calendar"][day]["dow"])) and
                    np.array_equal(y[span],truth(data,split,day)[..., :width]), (path,day))
            p = pred[span].astype("f8")
            e = p - y[span]
            total += np.abs(e).sum((0,1,2))
            square += np.square(e[...,0]).sum()
            zeros += int(np.count_nonzero(y[span,...,0] == 0))
            negative += int(np.count_nonzero(p[...,0] < 0))
            if width == 4:
                r = np.abs((p[...,3]-p[...,2])-(p[...,0]-p[...,1]))
                residual_sum += r.sum()
                maximum = max(maximum,float(r.max()))
            if source["projection"]:
                b = raw[span]
                residual = b[...,3]-b[...,2]-b[...,0]+b[...,1]
                projected = b - residual[...,None]*(w[span]*np.array([-1,1,-1,1], dtype="f4"))
                delta = float(np.max(np.abs(projected - p)))
                require(delta < FP32 and maximum < FP32, (day,delta,maximum))
                replay = max(replay,delta)
    size = n*1406
    values = {name+"_mae":float(v/size) for name,v in zip(source["targets"],total)}
    values["inflow_rmse"] = float(np.sqrt(square/size))
    diff = {k:v-native[k] for k,v in values.items()}
    require(native["sample_count"] == n and native["clipped_negative_predictions"] == 0
            and all(abs(v) < ATOL for v in diff.values()), (path, diff))
    if width == 4:
        values.update(residual_mae=residual_sum/size, residual_max=maximum)
    return dict(**key, **values, points=size, true_zero=zeros, retained_negative=negative,
                native_delta=diff, projection_replay_max=replay if source["projection"] else None,
                member=str(path.relative_to(root)))


def stage(f, jobs, folder):
    data = read(inputs(f))
    evidence, scores = {}, {}
    for a in ARMS:
        key = a+"_"+f
        if a == "E" and not receipt(key).exists():
            continue
        j = jobs[key]
        source = read(receipt(key))
        require(ar.verify(source["archive"]) == OUT/j["relative_path"], key)
        evidence[a] = identity(j, data, source)
        scores[a] = {}
    checks = paired_init(evidence)
    ar.record(folder/"identity.json",evidence)
    shutil.copyfile(inputs(f),folder/"inputs.json")
    ar.record(folder/"keys.json",dict(axes=["split","sampling_seed","date","target_slot","sample_index","edge_id"],
              days=data["days"], edges=data["edges"], seeds=SEEDS, slots=list(range(11,288)), sample_index="277*day_in_split+slot-11",
              truth="shared/sequence_targets_12step/{split}/{date}.npz full_raw[11:] and predictions y_raw"))
    for split in ("validation","test"):
        for arm, source in evidence.items():
            root = OUT/jobs[arm+"_"+f]["relative_path"]
            report = read(root/(split+"_sampling_metrics.json"))
            require(report["std_ddof"] == 1 and sorted(map(int,report["per_seed"])) == SEEDS, root)
            rows = [score(root,source,data,split,s,report["per_seed"][str(s)]) for s in SEEDS]
            for k in ("inflow_mae","inflow_rmse"):
                vals = [r[k] for r in rows]
                require(abs(np.mean(vals)-report["mean"][k]) < ATOL and abs(np.std(vals,ddof=1)-report["std"][k]) < ATOL, root)
            if split == "validation":
                require(abs(report["mean"]["inflow_mae"] - source["validation"]) < ATOL, root)
            scores[arm][split] = rows
    checks.update(atol=ATOL, fp32=FP32, matched=len(evidence)*10, missing_E="E" not in evidence,
                  max_delta=max(abs(d) for item in scores.values() for series in item.values()
                                for row in series for d in row["native_delta"].values()))
    ar.record(folder/"QC.json",checks)
    ar.record(folder/"scores.json",scores)
    with (folder/"scores.csv").open("w",encoding="utf-8",newline="") as stream:
        fields = ["arm","split","seed","points","true_zero","retained_negative","inflow_mae","inflow_rmse",
                  "outflow_mae","accumulation_start_mae","accumulation_end_mae","residual_mae","residual_max"]
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for a,splits in scores.items():
            for rows in splits.values():
                writer.writerows(dict(r,arm=a) for r in rows)
    return evidence, scores, checks


def index_audit(item, jobs):
    """Describe the verified sources without truncating a list of experiment paths."""
    require(item["batch"] == BATCH and item["module"] == NAME and item["kind"] == "audit"
            and item["inputs"] == sorted(j["relative_path"] for j in jobs), item["key"])
    keys = {j["key"] for j in jobs}
    frequencies = [f for f in FREQ if any(j["frequency"] == f for j in jobs)]
    datasets = [f"variable_{f}_{RATE}" for f in frequencies]
    new = {f"{a}_{f}" for f in frequencies for a in NEW}
    controls = {f"E_{f}" for f in frequencies}
    require(new and new <= keys <= (new | controls) and len(keys) == len(jobs)
            and {j["config"]["dataset_id"] for j in jobs} == set(datasets), keys)
    missing = [f for f in frequencies if f"E_{f}" not in keys]
    item["conditions"] = ("、".join(datasets) + " · independent_fcd_v1 · MSTT · " + RATE
                          + " · 日程、模型、训练采样种子均为 42 · 验证与测试采样 42–46")
    item["runs"] = (f"新训 {len(new)} 项 · 只读复用 E {len(keys & controls)} 项"
                    + (" · 缺失 E " + "、".join(missing) if missing else " · 无缺失")
                    + " · 运行与回执见清单 identity.runs")
    idx.update(item)


def deliver(folder, jobs, reports, scope):
    item = delivery.deliver(folder, DOCS/folder.name, module=NAME, batch=BATCH, generation=folder.name,
                            runs=[j["relative_path"] for j in jobs], scope=scope, reports=reports, commit=False)
    require(item["index"] == "written" and ar.verify(item["archive"]) == folder, folder)
    item["scope"] = scope+" · 回执 "+item["archive"]["sha256"]
    index_audit(item, jobs)
    return dict(archive=item["archive"], reports=item["reports"], index=item["key"])
