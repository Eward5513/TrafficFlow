"""Paired physical-scale CPU reconciliation. No training or inference in this stage."""
import csv
from datetime import datetime
import json
import shutil

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from experiment_archive import read, record, require, sha
from .inputs import FREQ, N, W, p, cached_scene, exact
from .protocol import ARMS, BATCH, GEN, MODULE, audit_path, cache, control, final


def metrics(pred, true):
    require(pred.shape == true.shape and np.isfinite(pred).all() and np.isfinite(true).all(), "prediction shape/finiteness")
    y = true.astype(np.float64).reshape(-1,4)
    err = pred.astype(np.float64).reshape(-1,4) - y
    mae = np.abs(err).sum(axis=0)/len(y)
    denom = abs(y[:,0]).sum()
    return dict(points=len(y), zero_inflow=int((y[:,0] == 0).sum()), negative_predictions=int((pred < 0).sum()),
                mae=float(mae.mean()), inflow_rmse=float(np.sqrt(np.dot(err[:,0],err[:,0])/len(y))),
                inflow_wape=float(100*abs(err[:,0]).sum()/denom) if denom else None, zero_denominator=not denom,
                **{name+"_mae":float(mae[i]) for i,name in enumerate(p.STATES)})


def verify_selection(job, d):
    history = read(d/"training_history.json")
    freeze = read(d/"selection.json")
    reload = read(d/"validation_reload.json")
    opened = read(d/"test_open.json")
    require(freeze["frozen"] < reload["time"] < opened["opened"] and reload["passed"]
            and sha(d/"selection.json") == reload["selection_sha256"]
            and sha(d/"validation_reload.json") == opened["validation"], "test gate")
    require(freeze["seal"]["history"] == sha(d/"training_history.json") and
            freeze["seal"]["config"] == sha(d/"resolved_config.json"), "seal mismatch")
    best, objective, wait = [], [], 0
    for i, row in enumerate(history):
        draws = row["validation"]["per_seed"]
        require(row["epoch"] == i and sorted(draws) == list(map(str,p.SEEDS))
                and all(v["points"] == W*2*N and v["sample_count"] == 2*W for v in draws.values()), i)
        scores = [v[job["selection"]] for v in draws.values()]
        loss = [v["objective_loss"] for v in draws.values()]
        if job["model_name"] == "MSTT":
            require(all(abs(v["objective_loss"]-v["mae"]-0.5*v["pre_projection_mae"]) < 1e-10
                        for v in draws.values()), i)
        b = job["batch_size"]
        require(row["train_batches"] == (756+b-1)//b and row["tail"] == (756%b or b), i)
        best.append(np.mean(scores))
        objective.append(np.mean(loss))
        wait = i-int(np.argmin(best))
        require(abs(best[-1]-row["selection_value"]) < 1e-10 and
                abs(objective[-1]-row["val_objective_loss"]) < 1e-10, i)
        if job["model_name"] == "staeformer" and wait == 20:
            require(i+1 == len(history), "patience exceeded")
    require(len(history) == job["epochs"] or (job["model_name"] == "staeformer" and wait == 20), len(history))
    choices = freeze["seal"]["choices"]
    for name, winner in choices.items():
        values = best if name == "best_checkpoint.pt" else objective
        require(winner["epoch"] == int(np.argmin(values)) and winner["sha256"] == sha(d/name)
                and abs(winner["value"]-min(values)) < 1e-10, name)
    main = choices["best_checkpoint.pt"]
    require(main == reload["main"], "wrong primary")
    if job["model_name"] == "MSTT":
        require("best_by_loss_checkpoint.pt" in choices, "secondary missing")
        health = [json.loads(row) for row in (d/"monitoring/health.jsonl").read_text().splitlines()]
        require(len(health) == 100 and all(not row["missing"] and row["optimizer_updates"] == 48
                and row["val_windows"] == 1890 for row in health), "TimeE monitoring")
    return main, history, opened["opened"]


def check_inputs(job, d, previous, split, seed, opened):
    evidence = read(d/"data_qc"/f"{split}_{seed}.json")
    if split == "test":
        require(evidence["opened"] >= opened, "premature test access")
    targets = []
    for i, day in enumerate(p.SPLITS[split]):
        a, marker = cached_scene(cache(), job, seed, split, day, create=False)
        require(evidence["scenes"][i] == marker, day)
        key = (job["frequency"], split, seed, day)
        checks = marker["checks"]
        require(checks["max_abs"] == 0 and checks["conservation_max"] == 0 and checks["windows"] == W, checks)
        shared = {k:checks[k] for k in ("x_common","x_raw_common","y","y_raw","time_sha256")}
        require(previous.setdefault(key,shared) == shared, ("shared values",key))
        require(previous.setdefault((day,"target"),checks["y_raw"]) == checks["y_raw"], day)
        if job["input_type"] == "all_sp_c":
            six = (checks["x"],checks["x_raw"])
            require(previous.setdefault(key+("six",),six) == six, ("six inputs",key))
        else:
            six, _ = cached_scene(cache(), dict(job,input_type="all_sp_c"), seed, split, day, create=False)
            for field in ("x","x_raw","y","y_raw"):
                exact(a[field], six[field][...,:4], (key,field))
        targets.append(a["y_raw"])
    return np.concatenate(targets)


def run_audit(job, state, previous, rows):
    d = final(job)
    require(ar.verify(state["receipt"]) == d and read(d/"resolved_config.json") == job, job["run_id"])
    main, history, opened = verify_selection(job,d)
    freq, arm = job["frequency"], job["arm"]
    if job["model_name"] == "MSTT":
        common = read(d/"initialization.json")["common_sha256"]
        pair = (common, [row["order_sha256"] for row in history])
        require(previous.setdefault((freq,"pair"),pair) == pair, "paired initial values or shuffles")
    check_inputs(job,d,previous,"train",42,opened)
    residual, delta = 0., 0.
    for split in ("validation","test"):
        official = read(d/(split+"_sampling_metrics.json"))
        require(official["sampling_seeds"] == p.SEEDS and len(official["per_seed"]) == 5, "draw count")
        for seed in p.SEEDS:
            expected = check_inputs(job,d,previous,split,seed,opened)
            with np.load(d/"predictions"/f"seed_{seed}"/(split+".npz"), allow_pickle=False) as z:
                slots = np.tile(p.START+11, 2)
                p.match(z, dict(source="shrp2",run_id=job["run_id"],dataset_id=job["dataset_id"],
                        split=split,sampling_seed=seed,scene=np.repeat(p.SPLITS[split],W),
                        target_slot=slots,window_start_slot=slots-11,day_index=np.full(2*W,-1),
                        epoch=main["epoch"], checkpoint_sha256=main["sha256"], channels=p.STATES,
                        sample_index=np.arange(2*W),edge_ids=p.IDS), (arm,split,seed))
                pred, y = z["pred_raw"], z["y_raw"]
                require(pred.shape == y.shape == (378,1,4805,4), (arm,split,seed))
                exact(y, expected, (arm,split,seed,"truth"))
                if job["model_name"] == "MSTT":
                    err = pred[...,3].astype(np.float64)-pred[...,2]-pred[...,0]+pred[...,1]
                    residual = max(residual, float(abs(err).max()))
                    require(residual < 1e-3 and np.isfinite(z["raw_pred_physical"]).all(), residual)
                full = metrics(pred,y)
                ref = official["per_seed"][str(seed)]
                require(ref["points"] == full["points"] == 1816290 and ref["sample_count"] == 378, seed)
                for k in ("mae","inflow_rmse","inflow_wape",*(s+"_mae" for s in p.STATES)):
                    delta = max(delta, abs(full[k]-ref[k]))
                require(delta < 1e-9, ("metric mismatch",arm,seed,delta))
                if split == "validation":
                    val = history[main["epoch"]]["validation"]["per_seed"][str(seed)]
                    require(abs(val[job["selection"]]-full[job["selection"]]) < 1e-6, "validation reload")
                key = dict(frequency=freq, arm=arm, split=split, seed=seed, run=job["run_id"])
                rows.append(dict(**key, scene="all", **full))
                for i,day in enumerate(p.SPLITS[split]):
                    s = slice(i*W, (i+1)*W)
                    rows.append(dict(**key, scene=day, **metrics(pred[s],y[s])))
    meta = read(d/"run_metadata.json")
    return dict(arm=arm, frequency=freq, run=job["run_id"], best=main["epoch_no"], epochs=len(history),
                weight=main["sha256"], metric_max_delta=delta, projected_residual_max=residual,
                seconds=(datetime.fromisoformat(meta["finished"])-datetime.fromisoformat(meta["started"])).total_seconds(),
                peak_mib=meta["peak_mib"], code=meta["code"])


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    by_key = {(r["frequency"],r["arm"],r["split"],r["scene"],r["seed"]):r["inflow_mae"] for r in rows}
    require(len(by_key) == len(rows) == 240, "duplicate or missing scores")
    stats = []
    for split in ("test","validation"):
        for scene in ("all", *p.SPLITS[split]):
            for freq in (*FREQ,"equal"):
                values = {}
                for arm in ARMS:
                    draws = [[by_key[f,arm,split,scene,s] for s in p.SEEDS] for f in (FREQ if freq == "equal" else [freq])]
                    values[arm] = np.mean(draws,axis=0)
                for arm in ARMS:
                    x = values[arm]
                    diff = x-values["TimeE-6"]
                    stats.append(dict(split=split,scene=scene,frequency=freq,arm=arm,
                            **{f"seed_{s}":float(v) for s,v in zip(p.SEEDS,x)},
                            mean=float(x.mean()), sd=float(x.std(ddof=1)), difference=float(diff.mean()),
                            percent=100*float(diff.mean()/x.mean()), wins=int((diff>0).sum()),
                            **{f"diff_{s}":float(v) for s,v in zip(p.SEEDS,diff)}))
    return stats


def generate(folder, plan, states):
    started = idx.timestamp()
    folder.mkdir(parents=True, exist_ok=True)
    jobs = plan["jobs"]
    require(len(jobs) == len(states) == 8 and len({j["run_id"] for j in jobs}) == 8, "eight runs")
    logs = folder/"execution"
    logs.mkdir(exist_ok=True)
    for src in control().iterdir():
        if src.is_file() and src.suffix in (".json",".jsonl",".log"):
            shutil.copy2(src, logs/src.name)
    events = [json.loads(line) for line in (logs/"events.jsonl").read_text().splitlines()]
    starts = {e["token"]:e for e in events if e["event"] == "gpu_start"}
    before = ""
    previous, rows, results = {}, [], []
    for job, state in zip(jobs,states):
        require(state["phase"] == "verified" and state["run"] == job["run_id"], state)
        for a in state["attempts"]:
            require(a["reserved"] > before and a["card"]["uuid"] == plan["gpu"] and a["lock"] == plan["lock"], a)
            before = a["exit"]
            if a["returncode"] == 0:
                e = starts[a["token"]]
                require(e["card"]["pids"] == [a["pid"]] and e["card"]["uuid"] == plan["gpu"]
                        and a["reserved"] < e["time"] < a["exit"], e)
        results.append(run_audit(job,state,previous,rows))
        print(idx.timestamp(), "audit", results[-1], flush=True)
    for freq in FREQ:
        for day in p.SPLITS["validation"]+p.SPLITS["test"]:
            require(len({previous[freq,p.SPLIT[day],s,day]["x_raw_common"] for s in p.SEEDS}) == 5, day)
    stats = summarize(rows)
    table(folder/"draws.csv",rows)
    table(folder/"paired.csv",stats)
    table(folder/"runs.csv",results)
    record(folder/"sources.json", {s["receipt"]["path"]:s["receipt"] for s in states})
    qc = dict(status="complete", started=started, finished=idx.timestamp(), code=idx.head(),
              tests=40, validations=40, rows=len(rows), gpu=plan["gpu"], overlap=False,
              missing=0, duplicates=0, nonfinite=0, first_difference=None, max_abs_input=0,
              wait_events=sum(e["event"]=="wait" for e in events),
              failures=[e for e in events if e["event"]=="failure"], results=results)
    from .report import narrative
    record(folder/"qc.json",qc)
    record(folder/"summary.json",stats)
    (folder/"report.md").write_text(narrative(stats, qc, states),encoding="utf-8")
    files = ar.snapshot(folder)
    files.pop("manifest.json",None)
    record(folder/"manifest.json",dict(files=files,batch=BATCH,generation=GEN,code=idx.head()))


def deliver(plan, states):
    folder = runtime.task_dir(BATCH)/"paired"/GEN
    target = audit_path()
    if not (folder/"manifest.json").exists():
        generate(folder,plan,states)
    files = ar.snapshot(folder)
    files.pop("manifest.json")
    require(files == read(folder/"manifest.json")["files"], "audit manifest")
    item = idx.event("audit",str(target),BATCH)
    qc = read(folder/"qc.json")
    sources = read(folder/"sources.json")
    require(qc["status"] == "complete" and sources == {s["receipt"]["path"]:s["receipt"] for s in states}, "audit sources")
    identity = dict(module=MODULE,source="shrp2",batch=BATCH,generation=GEN,runs=sources)
    receipt = ar.archive(folder,target,identity)
    require(ar.verify(receipt) == dr.output_root()/target, target)
    item.update(archive=receipt, module=MODULE, generation=GEN, identity=f"SHRP2 Chicago / {MODULE} / {GEN}",
                code=qc["code"],time=qc["finished"],destination=f"analysis/shrp2/{BATCH}",
                conditions="shrp2_interval_v1 · shrp2_completed_speed_v1 · p5_p15 · 30min、day · 模型、日程、拟合、训练抽样 42 · 评估 42–46",
                runs="8/8 · sources.json 逐个关联训练清单与回执",
                scope=f"40 组验证、40 组测试 · {qc['started']} 开始 · manifest.json · {receipt['bytes']} B · SHA-256 {receipt['sha256']}")
    item = delivery.report_delivery(item,["report.md"],False)
    for job in plan["jobs"]:
        training = delivery.training_event(job["result_rel"])
        training["linked_audit_status"] = f"{MODULE}/{BATCH}/{GEN} · {target} · {receipt['receipt']}"
        training["reports"] = item["reports"]
        idx.update(training)
        require(delivery.accepted(training), "training verification")
    require(delivery.accepted(item), "audit verification")
    return receipt
