"""Independent, chunked reconciliation of the sealed training leaves and paired GPU4 comparison."""
import csv
import json
from pathlib import Path
import shutil

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import read, record, require, sha
from ..audit import verify_selection
from ..inputs import KEY, N, W, cached_scene, exact, p, scales
from .protocol import (ARMS, BATCH, CAP, FREQ, GEN, MODULE, REPORT, SINGLE, audit_path, cache,
                       final, journal, scratch)

PANELS = {**{f:(f,) for f in FREQ}, "四频等权":FREQ, "去 day 三频等权":FREQ[:-1]}


def table(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def metrics(pred, true, channels):
    require(pred.shape == true.shape and pred.shape[1:] == (1,N,len(channels)), pred.shape)
    absolute = np.zeros(len(channels),np.float64)
    sq = denom = 0.
    zeros = negative = 0
    for start in range(0,len(pred),16):
        y = true[start:start+16].astype(np.float64)
        x = pred[start:start+16].astype(np.float64)
        require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite")
        err = x-y
        absolute += np.abs(err).sum(axis=(0,1,2))
        sq += float(np.square(err[...,0]).sum())
        denom += float(np.abs(y[...,0]).sum())
        negative += int((x[...,0]<0).sum())
        zeros += int((y[...,0]==0).sum())
    n = len(pred)*N
    return dict(points=n, zero_inflow=zeros, negative_inflow=negative,
                mae=float(absolute.mean()/n), inflow_rmse=float(np.sqrt(sq/n)),
                inflow_wape=float(100*absolute[0]/denom) if denom else None,
                zero_denominator=not denom, absolute_truth=denom, absolute_error=float(absolute[0]),
                **{name+"_mae":float(absolute[i]/n) for i,name in enumerate(channels)})


def check_scenes(job, d, split, seed, opened):
    source = read(d/"data_qc"/f"{split}_{seed}.json")
    if split == "test":
        require(source["opened"] >= opened, "premature test access")
    days = p.SPLITS[split]
    require(len(source["scenes"]) == len(days),split)
    grids = []
    for day,meta in zip(days,source["scenes"]):
        data, marker = cached_scene(cache(),job,seed,split,day,create=False)
        checks = marker["checks"]
        require(meta == marker and checks["max_abs"] == checks["conservation_max"] == 0
                and checks["slots"] == [11,105,199] and checks["windows"] == W,day)
        grids.append(data)
    return grids


def update_max(qc,key,diff,position):
    require(np.isfinite(diff),position)
    if key not in qc or diff > qc[key]["max"]:
        qc[key] = dict(max=float(diff),at=position)


def inspect_run(job, receipt, folder):
    d = final(job)
    require(ar.verify(receipt) == d and read(d/"resolved_config.json") == job,job["run_id"])
    main, history, opened = verify_selection(job,d)
    first = read(d/"first_batch.json")
    channels = job["target_channels"]
    width = len(channels)
    b = job["batch_size"]
    require(first["shapes"]["x"] == first["shapes"]["x_raw"] == [b,12,N,len(job["input_channels"])]
            and first["shapes"]["y"] == first["shapes"]["y_raw"] == [b,1,N,width]
            and first["output"] == [job.get("train_microbatch",b),1,N,width]
            and np.isfinite(first["first_loss"]) and first["updated"], "first batch")
    if width == 1:
        require(first["projected_from"] == [b,12,N,3] and first["physical"] == first["output"]
                and first["checked"] == b and first["projection_check"]["max_abs"] == 0
                and first["projection_weight"][1] == (3 if job["arm"]=="STAEformer" else 36), "I2I projection")
    else:
        require(first["residual_replay"]["bitwise_equal"],"TimeE recomputation")
    tail = 378%job["eval_batch_size"] or job["eval_batch_size"]
    require(all(v["tail"] == tail and (width==4 or v["inflow_mae"] == v["mae"])
                for h in history for v in h["validation"]["per_seed"].values()), "tail or width")
    check_scenes(job,d,"train",42,opened)
    _, target = scales(dr.shrp2_training_root()/"datasets"/job["dataset_id"], KEY)
    mu, sd = (v[:width].astype(np.float32) for v in target)
    qc, rows = {}, []
    for split in ("validation","test"):
        official = read(d/(split+"_sampling_metrics.json"))
        require(official["sampling_seeds"] == p.SEEDS and len(official["per_seed"]) == 5, "five draws")
        for seed in p.SEEDS:
            label = [job["run_id"],split,seed]
            grids = check_scenes(job,d,split,seed,opened)
            path = d/"predictions"/f"seed_{seed}"/(split+".npz")
            with np.load(path,allow_pickle=False) as z:
                slots = np.tile(p.START+11,2)
                p.match(z,dict(source="shrp2",run_id=job["run_id"],dataset_id=job["dataset_id"],
                        split=split,sampling_seed=seed,scene=np.repeat(p.SPLITS[split],W),
                        target_slot=slots,window_start_slot=slots-11,day_index=np.full(2*W,-1),
                        epoch=main["epoch"],checkpoint_sha256=main["sha256"],channels=channels,
                        sample_index=np.arange(2*W),edge_ids=p.IDS),label)
                x, y = z["pred_raw"], z["y_raw"]
                normalized = z["y_pred_normalized"]
                require(x.shape == y.shape == normalized.shape == (378,1,4805,width),label)
                exact(y,np.concatenate([g["y_raw"] for g in grids]),label+["truth"])
                exact(z["y"],np.concatenate([g["y"] for g in grids]),label+["normalized"])
                inverse = np.abs(normalized*sd+mu-x)
                require(np.isfinite(inverse).all() and np.all(inverse <= 2e-5+2e-6*np.abs(x)),label)
                update_max(qc,"inverse",inverse.max(),label+list(map(int,np.unravel_index(inverse.argmax(),x.shape))))
                if width == 4:
                    require(np.isfinite(z["raw_pred_physical"]).all() and
                            np.isfinite(z["correction_weights"]).all(),label)
                    residual = abs(x[...,3].astype(np.float64)-x[...,2]-x[...,0]+x[...,1])
                    i,_,road = np.unravel_index(residual.argmax(),residual.shape)
                    require(residual.max()<1e-3,label)
                    update_max(qc,"conservation",residual.max(),
                               label+[p.SPLITS[split][i//W],int(slots[i]),str(p.IDS[road])])
                else:
                    require(not {"raw_pred_physical","correction_weights"}.intersection(z.files),label)
                full = metrics(x,y,channels)
                ref = official["per_seed"][str(seed)]
                require(ref["points"]==full["points"]==1816290 and ref["sample_count"]==378 and ref["tail"]==tail,label)
                for k in ("mae","inflow_rmse","inflow_wape",*(s+"_mae" for s in channels)):
                    if full[k] is None:
                        require(not np.isfinite(ref[k]),label)
                        continue
                    update_max(qc,"native",abs(full[k]-ref[k]),label+[k])
                if split=="validation":
                    val = history[main["epoch"]]["validation"]["per_seed"][str(seed)]
                    for key in ("inflow_mae","mae","objective_loss"):
                        update_max(qc,"reload",abs(val[key]-ref[key]),label+[key])
                    update_max(qc,"reload",abs(val["inflow_mae"]-full["inflow_mae"]),label+["independent"])
                key = dict(frequency=job["frequency"],arm=job["arm"],split=split,seed=seed,run=job["run_id"])
                rows.append(dict(**key,scene="all",**full))
                for i,day in enumerate(p.SPLITS[split]):
                    part = slice(i*W,(i+1)*W)
                    rows.append(dict(**key,scene=day,**metrics(x[part],y[part],channels)))
    require(qc["native"]["max"]<1e-9 and qc["reload"]["max"]<1e-6,qc)
    meta = read(d/"run_metadata.json")
    record(folder/"draws.json",rows)
    table(folder/"draws.csv",rows)
    record(folder/"qc.json",dict(status="complete",finished=idx.timestamp(),code=idx.head(),
           frequency=job["frequency"],arm=job["arm"],run=job["run_id"],main=main,epochs=len(history),
           train_code=meta["code"],started=meta["started"],trained=meta["finished"],peak_mib=meta["peak_mib"],
           train_tail=history[-1]["tail"],eval_tail=tail,validations=5,tests=5,checks=qc,
           missing=0,duplicates=0,nonfinite=0,misaligned=0))

def seal(folder,sources):
    record(folder/"sources.json",sources)
    record(folder/"manifest.json",dict(files=ar.snapshot(folder),batch=BATCH,generation=GEN,code=idx.head()))


def archive(folder,target,module,sources):
    files = ar.snapshot(folder)
    files.pop("manifest.json")
    qc = read(folder/"qc.json")
    require(files == read(folder/"manifest.json")["files"] and read(folder/"sources.json")==sources
            and qc["status"]=="complete",folder)
    receipt = ar.archive(folder,target,dict(module=module,source="shrp2",batch=BATCH,generation=GEN,runs=sources))
    require(ar.verify(receipt)==dr.output_root()/target,target)
    item = idx.event("audit",str(target),BATCH)
    item.update(archive=receipt,module=module,generation=GEN,identity=f"SHRP2 Chicago / {module} / {GEN}",
                code=qc["code"],time=qc["finished"],destination=REPORT,
                conditions="shrp2_interval_v1 · shrp2_completed_speed_v1 · shrp2_chicago_variable_v1 · p5_p15 · "
                           "模型、日程、拟合、训练抽样 42 · 评估 42–46",
                scope=f"{qc['validations']} 组验证、{qc['tests']} 组测试 · manifest.json · "
                      f"{receipt['bytes']} B · 回执 SHA-256 {receipt['sha256']}")
    return item


def individual(job,receipt):
    folder = scratch()/"audit"/job["run_id"]/GEN
    target = audit_path(job)
    sources = {receipt["path"]:receipt}
    if not (folder/"manifest.json").exists():
        folder.mkdir(parents=True,exist_ok=True)
        inspect_run(job,receipt,folder)
        seal(folder,sources)
    item = archive(folder,target,SINGLE,sources)
    item.update(runs=receipt["path"],identity=item["identity"]+" / "+job["run_id"])
    item["conditions"] += f" · {job['frequency']} · {job['model_name']} · {job['task']}"
    idx.update(item)
    training = delivery.training_event(job["result_rel"])
    training["linked_audit_status"] = f"{target} · {item['archive']['receipt']}"
    idx.update(training)
    require(delivery.accepted(item) and delivery.accepted(training),job["run_id"])
    return item["archive"]


def pair(jobs):
    """Match the raw and normalized inflow by source, dataset, split, draw, scene, slot and AMS road."""
    comparisons = []
    for freq in FREQ:
        group = [j for j in jobs if j["frequency"]==freq]
        require([j["arm"] for j in group] == list(ARMS),freq)
        for split,days in p.SPLITS.items():
            for day in days:
                unique = set()
                for seed in ([42] if split=="train" else p.SEEDS):
                    label = [freq,split,seed,day]
                    a,ma = cached_scene(cache(),group[0],seed,split,day,create=False)
                    unique.add(ma["checks"]["x_raw_common"])
                    refs = ma["checks"]["references"]
                    members = str(p.paths(dr.shrp2_training_root(),group[0]["dataset_id"],seed,day)[0]
                                  .relative_to(dr.shrp2_training_root()))
                    for j in group[1:]:
                        b,mb = cached_scene(cache(),j,seed,split,day,create=False)
                        require(mb["checks"]["references"][members]==refs[members] and
                                ma["identity"]["schedule"]==mb["identity"]["schedule"]==j["schedule_sha256"],label)
                        for name in p.time_index():
                            exact(a[name],b[name],label+[name])
                        for name in ("x","x_raw","y","y_raw"):
                            for start in range(0,len(b[name]),16):
                                exact(a[name][start:start+16,...,:1],b[name][start:start+16],label+[name,start])
                    comparisons.append(dict(frequency=freq,split=split,seed=seed,day=day,
                        schedule=ma["identity"]["schedule"],vehicles=refs[members],boundaries=ma["checks"]["boundaries"],
                        points=W*N,windows=W,first_difference=None,max_abs=0))
                require(len(unique)==(1 if split=="train" else 5),(freq,day))
    require(len(comparisons)==96,"scene comparisons")
    return comparisons


def summarize(rows):
    by_key = {(r["frequency"],r["arm"],r["split"],r["scene"],r["seed"]):r for r in rows}
    require(len(by_key)==len(rows)==360,"score coverage")
    for split in ("validation","test"):
        all_draws = [r for r in rows if r["scene"]=="all" and r["split"]==split]
        require(len(all_draws)==60 and sum(r["points"] for r in all_draws)==108977400,split)
    stats = []
    for split in ("test","validation"):
        for scene in ("all",*p.SPLITS[split]):
            for name,frequencies in PANELS.items():
                values = {}
                for arm in ARMS:
                    keys = ["inflow_mae","inflow_rmse","inflow_wape"]
                    if arm == ARMS[0]:
                        keys.extend(["mae",*(s+"_mae" for s in p.STATES[1:])])
                    means = {}
                    for k in keys:
                        raw = [[by_key[f,arm,split,scene,s][k] for s in p.SEEDS] for f in frequencies]
                        if k=="inflow_wape" and any(v is None for group in raw for v in group):
                            means[k] = None
                            continue
                        draws = np.mean(raw,axis=0)
                        require(np.isfinite(draws).all(),(arm,k))
                        means[k] = float(draws.mean())
                        if k=="inflow_mae":
                            values[arm] = draws
                    x = values[arm]
                    diff = x-values[ARMS[0]]
                    stats.append(dict(split=split,scene=scene,frequency=name,arm=arm,**means,
                        **{f"seed_{s}":float(v) for s,v in zip(p.SEEDS,x)},
                        sd=float(x.std(ddof=1)),difference=float(diff.mean()),
                        percent=float(100*(x.mean()-values[ARMS[0]].mean())/x.mean()) if x.mean() else None,
                        wins=int((diff>0).sum()),ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                        **{f"diff_{s}":float(v) for s,v in zip(p.SEEDS,diff)}))
    return stats


def timeline(plan, states):
    events = [json.loads(x) for x in (journal()/"events.jsonl").read_text().splitlines()]
    periods, attempts = [], []
    for run,state in states.items():
        require(state["phase"]=="verified" and state["run"]==run and state["attempts"],run)
        for a in state["attempts"]:
            uid = a["uuid"]
            require(a["run"]==run and plan["locks"][uid]==a["lock"] and a["reserved"]<a["exit"],run)
            if a["returncode"]==0 or "start" in a:
                st = a["start"]
                w = a["worker"]
                require(st["uuid"]==uid and st["worker"]==w and st["lock"]==a["lock"]
                        and st["card"]["ticks"][str(w["pid"])]==w["ticks"]
                        and a["reserved"]<=st["time"]<=a["exit"],a["token"])
            periods.extend([(a["reserved"],1,uid,run),(a["exit"],-1,uid,run)])
            attempts.append(a)
    peak, held = 0, {}
    history = []
    for t,change,uid,run in sorted(periods):
        if change==1:
            require(uid not in held and run not in held.values(),(uid,run))
            held[uid]=run
        else:
            require(held.pop(uid)==run,run)
        peak = max(peak,len(held))
        history.append(dict(time=t,uuid=uid,run=run,change=change,concurrency=len(held)))
    require(not held and 0<peak<=plan["cap"]==CAP,peak)
    return dict(peak=peak,attempts=len(attempts),timeline=history,
                sharing=[a["token"] for a in attempts if "start" in a and a["policy"]["shared"]],
                retreats=[a["token"] for a in attempts if a["returncode"]==75],
                retries=[a["token"] for s in states.values() for a in s["attempts"][1:]],
                contention=sum(e["event"]=="contention" for e in events),
                waits=sum(e["event"] in ("busy_recheck","wait") for e in events),
                failures=[e for e in events if e["event"]=="failure"])

def joint(plan,states):
    from .report import narrative
    jobs = plan["jobs"]
    folder = scratch()/"paired"/GEN
    target = audit_path()
    sources = {}
    singles = {}
    runs,rows = [],[]
    for j in jobs:
        s = states[j["run_id"]]
        require(ar.verify(s["receipt"])==final(j),j["run_id"])
        sources[j["result_rel"]] = s["receipt"]
        dest = ar.verify(s["audit"])
        singles[j["run_id"]] = s["audit"]
        require(dest==dr.output_root()/audit_path(j) and
                read(dest/"sources.json")=={j["result_rel"]:s["receipt"]},dest)
        qc = read(dest/"qc.json")
        require(qc["run"]==j["run_id"] and qc["status"]=="complete",dest)
        runs.append(qc)
        rows.extend(read(dest/"draws.json"))
    require(len(sources)==len(runs)==len(states)==12,"run coverage")
    if not (folder/"manifest.json").exists():
        folder.mkdir(parents=True,exist_ok=True)
        started = idx.timestamp()
        comparisons = pair(jobs)
        stats = summarize(rows)
        gpu = timeline(plan,states)
        shutil.copytree(journal(),folder/"execution",dirs_exist_ok=True,ignore=shutil.ignore_patterns("*.lock"))
        table(folder/"draws.csv",rows)
        table(folder/"paired.csv",stats)
        table(folder/"runs.csv",runs)
        table(folder/"timeline.csv",gpu["timeline"])
        record(folder/"individual.json",singles)
        record(folder/"pairs.json",comparisons)
        record(folder/"summary.json",stats)
        qc = dict(status="complete",started=started,finished=idx.timestamp(),code=idx.head(),
                  tests=60,validations=60,points_per_split=108977400,runs=runs,gpu=gpu,
                  missing=0,duplicates=0,nonfinite=0,misaligned=0,max_abs_input=0,first_difference=None)
        record(folder/"qc.json",qc)
        (folder/"report.md").write_text(narrative(stats,qc,states),encoding="utf-8")
        seal(folder,sources)
    require(read(folder/"individual.json")==singles, "changed individual sources")
    item = archive(folder,target,MODULE,sources)
    item.update(runs="12/12 · sources.json 关联训练，individual.json 关联逐项审计",
                conditions=item["conditions"]+" · 30min、1h、2h、day · TimeE-6 与两条 I2I")
    item = delivery.report_delivery(item,["report.md"],False)
    for j in jobs:
        training = delivery.training_event(j["result_rel"])
        single = idx.event("audit",str(audit_path(j)),BATCH)
        training["linked_audit_status"] = (f"{audit_path(j)} · {single['archive']['receipt']} · "
                                           f"{target} · {item['archive']['receipt']}")
        for event in (training,single):
            event["reports"] = item["reports"]
            idx.update(event)
            require(delivery.accepted(event),event["key"])
    require(delivery.accepted(item),"joint delivery")
    return item["archive"]
