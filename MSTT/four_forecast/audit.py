"""Independently verify all native draws, then pair by calendar day and physical target slot."""
from pathlib import Path
import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from MSTT import forecast_layer as layer, forecast_fusion as fusion, run_contract as contract
from MSTT.data import base_h1 as h1, four_h1 as paired
from MSTT.data.dataset import time_features
from MSTT.reconstruction import bundle, protocol as rp, scheduler
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields, immutable
from MSTT.time_tables import shapes
from .plan import control, marker, work, member, event, configuration, MODULE, KEY, P_BATCH

POINTS = dict(validation=1490360,test=1862950)


def history(plan,job,root,cfg):
    from MSTT.trainer import assert_model_checkpoint_matches, model_config
    from MSTT.config import task_spec
    expected = configuration(plan,job)
    fields = (set(read(rp.PARENT))-{"output_root"}) | {"batch_id","forecast_code","forecast_data","run_id",
              "forecast_supervision","schedule_sha256","normalization_sha256","result_rel","dataset_id"}
    check_fields(cfg,{k:expected[k] for k in fields},root)
    check_fields(cfg,dict(task=paired.TASK,smoke=False,input_type="all",target_type="all",input_channels=4,
                 output_channels=4,forecast_sample_counts=paired.COUNTS),root)
    require(contract.assess_run(root)["phase"] == "complete" and contract.monitoring_ok(root,cfg,job["run_id"])[0]
            and read(root/"config_diff_vs_reference.json")["reference_sha256"] == plan["parent"],root)
    check_fields(read(root/"run_metadata.json"),dict(**h1.completion_metadata(cfg), status="completed",
                 sample_counts=paired.COUNTS, epochs_in_history=100, parameter_count=h1.parameter_count(cfg)),root)
    init, step = read(root/"forecast_init.json"), read(root/"time_first_step.json")
    info = h1.manifest(job["binding"])
    check_fields(init,dict(parameter_count=698312, supervised_roads=1406, from_scratch=True,
                 train_data=identifier(cfg["forecast_data"]), identity_init_seed=42,model_seed=42),root)
    check_fields(step,dict(run_id=job["run_id"],optimizer_step_completed=True,time_layout="tod_jointhour",
                 calendar_sha256=info["calendar_sha"],day_type_sha256=paired.labels(info),
                 data_file_sha256=identifier(cfg["forecast_data"])),root)
    require(step["gpu_uuid"] == step["cuda_visible_devices"] and step["gpu_uuid"] in plan["devices"],root)
    for k, shape in shapes("tod_jointhour").items():
        entry = step["tables"][k]
        require(tuple(entry["shape"]) == shape and entry["requires_grad"] and entry["max_abs_update"] > 0,entry)
    rows = contract.history_rows(root)
    require(len(rows) == 100 and contract.continuous(rows),root)
    # Recover sampler order from its dedicated stream, including the DataLoader iterator seed draw.
    generator = torch.Generator().manual_seed(42)
    sampler = torch.utils.data.RandomSampler(range(5300),generator=generator)
    for r in rows:
        torch.empty((),dtype=torch.int64).random_(generator=generator)
        order = list(sampler)
        check_fields(r,dict(train_samples=5300,train_batches=332,train_inflow_count=5300*1406,
                     order_sha256=digest(np.asarray(order,dtype="<i8")),selection_value=r["val_inflow_mae"]),root)
        require(abs(r["val_objective_loss"]-r["val_objective_final"]-.5*r["val_objective_raw"])<fusion.TOL
                and np.isfinite(r["grad_norm_max"])
                and all(r[f"validation_seed_{s}_supervised_inflow_count"]==POINTS["validation"] for s in h1.SEEDS),root)
        h1.check_validation({str(s):{k:r[f"validation_seed_{s}_{k}"] for k in
                             ("inflow_mae","objective_loss","sample_count")} for s in h1.SEEDS},r,paired.COUNTS)
        if r["epoch"] == 0:
            first = read(root/"first_batch.json")["records"]
            require([v["sample_index"] for v in first] == order[:16] and
                    sorted(v["sample"]["sample_index"] for v in read(root/"paired_trace.json")["records"])
                    == sorted(order[:16]), "first batch")
    selection = read(root/"forecast_selection.json")
    opening = paired.verify_selection(root,cfg,selection,opened=True)
    gate = read(root/"paired_opening.json")
    dispatch = read(control(plan["batch"])/"dispatch.json")
    attempts = [a for a in dispatch["exits"] if a["frequency"] == job["frequency"]]
    require(any(a["stage"]=="open" and a["started"] <= gate["time"] <= a["ended"] for a in attempts)
            and all(a["ended"] <= gate["time"] for a in attempts if a["stage"]=="train")
            and all(a["reserved"] >= gate["time"] for a in attempts
                    if a["stage"] in ("test","release","finish","finish_cpu","publish")), "test chronology")
    replay = read(root/"paired_replay.json")
    for role, name, field in (("inflow",contract.BEST,"selection_value"),("by_loss",contract.LOSS,"val_objective_loss")):
        winner = min(rows,key=lambda r:(r[field],r["epoch"]))
        payload = contract._torch_load(root/name)
        h1.check_checkpoint(payload,cfg)
        assert_model_checkpoint_matches(payload,model_config(expected,task_spec(paired.TASK)).to_dict())
        check_fields(payload,dict(graph_sha256=info["graph_sha"],epoch=winner["epoch"],selection_metric_value=winner[field]),name)
        require(selection[name] == replay[role]["weights"] and selection[name]["epoch"] == winner["epoch"],role)
        for seed in h1.SEEDS:
            v = replay[role]["seeds"][str(seed)]
            require(v["sample_count"] == 1060 and all(abs(v[k]-winner[f"validation_seed_{seed}_{k}"])<fusion.TOL
                    for k in ("inflow_mae","objective_loss")),role)
    return dict(order=identifier([r["order_sha256"] for r in rows]), selection=selection, opening=opening,
                opened_at=gate["time"], attempts=[a["attempt"] for a in attempts if a["stage"]=="train"],
                initialization=identifier(init["parameters"]), step=step, epochs=len(rows),
                first=sha(root/"paired_trace.json"),monitor=sha(root/"monitoring/summary.json"))


def probe(cfg,root,info):
    binding = cfg["forecast_data"]
    ready = dict(binding["learning"],test=read(root/"paired_test.json"))
    view = dict(info,four=binding["four"],releases=binding["learning"],directory=root,cfg=cfg)
    sampling = dr.resolve_xuancheng_dataset(dataset_id=cfg["dataset_id"])["sampling_root"]
    proofs = []
    for split,dates in h1.DAYS.items():
        folder = ar.verify(ready[split])
        meta = read(folder/"ready.json")
        original = paired.open_split(dr.sampling_window_root(sampling,42),split,view)
        for seed in ([42] if split=="train" else h1.SEEDS):
            ds = original if seed==42 else original.reopen(dr.sampling_window_root(sampling,seed))
            require(ds.seed == seed and ds.day_type.tolist() == ds.base.day_type.tolist(),seed)
            for span in ds.spans:
                date = span["date"]
                start = span["start"]
                row = meta["days"][f"{split}_{seed}_{date}"]
                interval = info["segment_seconds"]//300
                indices = {0,264}
                for width in (12,interval):
                    for boundary in range(width,288,width):
                        indices.update(j for j in (boundary-23,boundary-22,boundary-11) if 0<=j<265)
                with np.load(folder/(row["key"]["name"]+".npz")) as z:
                    q = z["Q"]
                    require(digest(q) == row["four_Q"] == ds.content[dates.index(date)],date)
                    u = z["target_slot"]
                    require(np.array_equal(u,np.arange(23,288)) and np.array_equal(z["last_observation"],u-1)
                            and np.array_equal(z["first_observation"],u-23),date)
                for i in sorted(indices):
                    item = ds[start+i]
                    slots,_ = time_features({k:v.unsqueeze(0) for k,v in item.items()},12)
                    require(np.array_equal(item["x_raw"].numpy(),q[i:i+12].astype("f4"))
                            and np.array_equal(slots[0].numpy(),np.arange(i+11,i+23))
                            and int(item["target_slot"])==i+23 and int(item["day_type"]) ==
                            info["calendar"][date]["arranged_rest"],(date,i))
                proofs.append(dict(split=split,seed=seed,date=date,indices=sorted(indices),q=row["content"],
                             negative=row["negative"],residual=row["max_residual"],formula_gap=row["gap"]))
        del original, ds
    require(len(proofs)==65 and len({p["q"] for p in proofs})==65,"day block coverage")
    return dict(releases=ready,days=proofs)


def old_sources(plan,job):
    ds = job["dataset_id"]
    summary = read(member(plan["P"],"summary.json"))
    original = summary["plan"]
    require(original["batch"] == P_BATCH and original["cases"][ds]["binding"] == job["binding"],ds)
    proof = read(member(plan["P"],ds+"/replay.json"))
    lock = read(member(plan["P"],ds+"/coefficients.json"))
    check_fields(proof,dict(plan=identifier(original),dataset=ds,coefficients=job["coefficients"],
                 inputs=identifier(lock["inputs"]),masks=sha(member(plan["P"],ds+"/masks.json"))),ds)
    masks = read(member(plan["P"],ds+"/masks.json"))
    require(masks == original["masks"],ds)
    models = {}
    for role,key in original["cases"][ds]["roles"].items():
        m = summary["models"][key]
        expected = job["A"]["path"] if role=="T" else job["P_experts"][role]
        require(m["receipt"]["path"] == expected and m["selection"][contract.BEST] == lock["inputs"]["weights"][role]
                and m["job"]["dataset_id"] == ds and m["job"]["role"] == role, key)
        folder = ar.verify(m["receipt"])
        check_fields(read(folder/"resolved_config.json"),dict(**h1.MODE,forecast_data=job["binding"],
                     dataset_id=ds,run_id=m["job"]["run_id"],task="AllSpC2All",forecast_sample_counts=h1.COUNTS,
                     experiment_id=h1.EXPERIMENTS[role]),key)
        require(sha(folder/contract.BEST) == m["selection"][contract.BEST]["sha256"]
                and read(folder/"forecast_selection.json")==m["selection"]
                and m["mask"]==masks[role] and m["epochs"] == 100, key)
        if role=="T":
            epoch,checksum = layer.PINS[job["frequency"]]
            require(m["receipt"] == job["A"] and m["selection"][contract.BEST]["epoch"] == epoch-1
                    and checksum == sha(folder/contract.BEST),key)
        models[role] = m
    return lock, models, proof


def predictions(root,split,seed,axes,y,scaler):
    cfg = read(root/"resolved_config.json")
    weight = read(root/"forecast_selection.json")[contract.BEST]
    identity = dict(run_id=cfg["run_id"],checkpoint_sha256=weight["sha256"],checkpoint_role="inflow",
                    split=split,seed=seed,sample_count=len(y),forecast_sha256=identifier(cfg["forecast_data"]))
    mask = cfg.get("forecast_supervision")
    if mask:
        identity.update(role=mask["role"],supervision_sha256=identifier(mask),
                        dataset_id=cfg["dataset_id"],observation_key=KEY)
    metrics = read(root/(split+"_sampling_metrics.json"))["per_seed"][str(seed)]
    if split=="validation":
        row = contract.history_rows(root)[weight["epoch"]]
        for field in ("inflow_mae","objective_loss"):
            require(abs(row[f"validation_seed_{seed}_{field}"]-metrics[field]) < fusion.TOL,root)
    return fusion.read_prediction(root/f"predictions/seed_{seed}/{split}.npz",identity,axes,y,scaler,
                                  mask or dict(indices=list(range(1406))),metrics)


def compare(plan, job, root, info, folder, split, lock, models, proof):
    ds = job["dataset_id"]
    p = plan["P"]
    manifest = proof["validation"] if split=="validation" else read(member(p,ds+"/test_manifest.json"))
    prior = read(member(p,f"{ds}/{split}/scores.json"))
    require(prior["lock"] == identifier(lock) and prior["inputs"]["weights"] == lock["inputs"]["weights"]
            and prior["inputs"]["data"] == job["binding"] and prior["inputs"]["seeds"]==h1.SEEDS,ds)
    dates = h1.DAYS[split]
    result = []
    for i,seed in enumerate(h1.SEEDS):
        days = [h1.read_day(h1.root(info["version_id"]), info,r) for r in info["rows"]
                if r["split"]==split and r["seed"]==seed]
        axes = {k:np.concatenate([d[k] for d in days]) for k in fusion.AXES}
        y = np.concatenate([d["y_raw"] for d in days])
        old = {}
        for role,m in models.items():
            value, review = predictions(dr.output_root()/m["job"]["result_rel"],split,seed,axes,y,info["target_scaler"])
            require(review["sha256"] == prior["inputs"]["predictions"][role][i],role)
            old[role] = value
        filename = f"seed_{seed}.npz"
        path = member(p,f"{ds}/{split}/{filename}")
        old_row = prior["rows"][i]
        require(sha(path)==old_row["prediction"]==manifest[filename]["sha256"] and old_row["seed"]==seed,path)
        with np.load(path) as z:
            require(z["sampling_seed"].item()==seed and z["dataset_id"].item()==ds and z["split"].item()==split
                    and z["lock_sha256"].item()==identifier(lock) and z["channels"].tolist()==list(info["outputs"])
                    and z["edge_ids"].tolist()==info["edges"] and np.array_equal(z["y_raw"],y)
                    and np.array_equal(z["date"],np.repeat(dates,276))
                    and all(np.array_equal(z[k],v) for k,v in axes.items()),path)
            fused = z["pred_raw"][:,0]
        for role in "HL":
            ix = models[role]["mask"]["indices"]
            a = lock["fits"][role]["weight"]
            t,m = old["T"][:,ix],old[role][:,ix]
            require(0<=a<=1 and np.array_equal(fused[:,ix],m if a==1 else t+a*(m-t)),role)
        for name,value in (("T",old["T"]),("P",fused)):
            score = fusion.metrics(value,y[:,0].astype("f8"))
            require(score["points"]==fusion.POINTS[split] and
                    abs(score["inflow_mae"]-old_row[name]["inflow_mae"])<1e-12, ds)
        date_axis = np.repeat(dates,276)
        keep = np.concatenate([np.flatnonzero((date_axis==day)&(axes["target_slot"]>=23)
                              &(axes["target_slot"]<=287)) for day in dates])
        wanted = [paired.axes(info,split,day) for day in dates]
        new = {k:np.concatenate([d[k] for d in wanted]) for k in fusion.AXES}
        require(np.array_equal(keep,np.concatenate([d["base_sample_index"] for d in wanted]))
                and all(np.array_equal(axes[k][keep],new[k]) for k in new if k!="sample_index")
                and np.array_equal(date_axis[keep],np.repeat(dates,265)),ds)
        pred, qc = predictions(root,split,seed,new,y[keep],info["target_scaler"])
        truth = y[keep,0].astype("f8")
        paths = dict(A=old["T"][keep],P=fused[keep],B=pred)
        metrics = {k:fusion.metrics(v,truth) for k,v in paths.items()}
        require(all(v["points"]==POINTS[split] for v in metrics.values()) and qc["full"]==metrics["B"],ds)
        daily = {}
        for day in dates:
            where = date_axis[keep]==day
            daily[day] = {k:fusion.metrics(v[where],truth[where]) for k,v in paths.items()}
        joint = work(plan["batch"])/"joint"/ds/split/filename
        checksum = fusion.save_prediction(joint, **paths, truth=truth, **new, date=date_axis[keep],
                     base_sample_index=keep, edge_ids=np.array(info["edges"]), channels=np.array(info["outputs"]),
                     sampling_seed=seed, split=split, dataset_id=ds)
        result.append(dict(seed=seed,metrics=metrics,daily=daily,qc=qc,points=checksum,
                           A=prior["inputs"]["predictions"]["T"][i],P=old_row["prediction"],truth=digest(truth)))
    immutable(folder/(split+".json"),[r["qc"] for r in result])
    return result


def source_info(receipt):
    """Keep the original legacy/training identity and verified receipt of each contributing run."""
    parsed = dr.parse_canonical_run(receipt["path"])
    parsed.pop("results_root", None)
    identity = layer.read_receipt(receipt)["identity"]
    check_fields(identity, {k:v for k,v in parsed.items() if k != "layout"}, receipt["path"])
    return {**identity, **parsed, **receipt}


def single(plan,job):
    training = read(marker(plan,job,"published"))
    root = ar.verify(training)
    require(root==dr.output_root()/job["result_rel"],root)
    cfg = read(root/"resolved_config.json")
    checked = history(plan,job,root,cfg)
    info = h1.manifest(job["binding"])
    blocks = probe(cfg,root,info)
    folder = work(plan["batch"])/"native"/job["frequency"]
    immutable(folder/"history.json",checked)
    immutable(folder/"inputs.json",blocks)
    lock,models,proof = old_sources(plan,job)
    scores = {s:compare(plan,job,root,info,folder,s,lock,models,proof) for s in POINTS}
    joint = work(plan["batch"])/"joint"/job["dataset_id"]
    immutable(joint/"scores.json",dict(**scores,opening=checked["opening"],coefficients=job["coefficients"],
              sources={k:m["receipt"] for k,m in models.items()}))
    target = dr.audit_generation_dir(Path(job["result_rel"]).parents[2],MODULE+"_native",plan["batch"],"v1")
    receipt = ar.archive(folder,target,dict(plan=identifier(plan),runs={training["path"]:source_info(training)}))
    ar.verify(receipt)
    item = delivery.training_event(training["path"], plan["batch"])
    require(item["archive"] == training, training)
    item["audit_status"] = f"已核验 {receipt['path']}（{receipt['files']} 件） · {receipt['receipt']}"
    idx.update(item)
    return receipt


def resources(plan):
    dispatch = read(control(plan["batch"])/"dispatch.json")
    require(not dispatch["active"] and dispatch["max_cards"]<=4 and dispatch["plan"]==identifier(plan), "active jobs")
    gpu = [e for e in dispatch["exits"] if e["uuid"]]
    for e in gpu:
        cards = [a["uuid"] for a in gpu if a["reserved"]<=e["reserved"]<a["ended"]]
        require(len(cards)==len(set(cards))<=4 and e["uuid"] in plan["devices"]
                and e["lock"]==str(Path(plan["lock_dir"])/(e["uuid"]+".lock")),cards)
        if e.get("process"):
            require(scheduler.process(e["process"]["pid"]) != e["process"],"worker still running")
        if e["exit"]==0:
            require(e["policy"]["ok"] and e["policy"]["free"]>=e["policy"]["required"] and "peak" in e,e["stage"])
    for f in h1.FREQUENCIES:
        for stage in ("base","replay","cache","train","open","test"):
            require(any(e["ran"] and e["stage"]==stage and e["frequency"]==f for e in gpu),(stage,f))
    peaks = [e["peak"]["driver_self"] for e in gpu if "peak" in e]
    changes = []
    for i,e in enumerate(gpu):
        if e["exit"] != 75:
            continue
        record = read(work(plan["batch"])/"attempts"/e["attempt"]/"retreat.json")
        peaks.append(record.get("peak",{}).get("driver_self",0))
        retry = next((v for v in gpu[i+1:] if v["frequency"]==e["frequency"] and v["stage"]==e["stage"]),None)
        changes.append(dict(frequency=e["frequency"], stage=e["stage"], reason=record["reason"], old=e["index"],
                            new=retry["index"] if retry else None, attempt=e["attempt"]))
    return dict(max_cards=dispatch["max_cards"], shared=sum(e["policy"]["shared"] for e in gpu),
                driver=max(peaks), changes=changes,
                reserved=max(e["peak"]["reserved"] for e in gpu if "peak" in e),
                retreats=sum(e["exit"]==75 for e in gpu), failures=[e["attempt"] for e in dispatch["exits"]
                                                                   if e["exit"] not in (0,75)])


def index_sources(plan, upstream, joint):
    """Attach the verified product to the existing phase rows without losing provenance or timestamps."""
    up = plan["upstream"]
    batch = plan["batch"]
    item = idx.event(MODULE, ["plan","all"], batch)
    item.update(archive=joint, code=plan["code"], time=plan["created"],
                scope=f"清单 {identifier(plan)} · 复用 16 个角色，新训 4 项，旧对照零训练，最多四卡")
    idx.update(item)
    stages = {"prepare":"validation", "weights":"seal", "base":"validation", "calibrate":"validation",
              "replay":"validation", "validate":"validation", "accept_validation":"validation",
              "opening":"test", "deployment":"test"}
    for case in up["cases"].values():
        for role in case["jobs"]:
            stages[f"reuse_{case['key']}_{role}"] = "seal"
    for stage, product in stages.items():
        item = idx.event("audit",[rp.MODULE,up["generation"],stage],batch)
        if item["index"] != "written":
            continue
        item["archive"] = upstream[product]
        if stage.startswith("reuse_"):
            case, role = stage.removeprefix("reuse_").rsplit("_",1)
            original = up["cases"][case]["jobs"][role]
            item["runs"] = original["result_rel"]
            item["scope"] = f"复用 {role} · 主权重 {original['checkpoint_pin']} · 原回执 {original['receipt_pin']}"
        if stage in ("opening","deployment"):
            item["scope"] = "部署开放记录，仅含 opening.json。下游各频单独锁定双权重并回放后开放测试。"
        idx.update(item)


def deliver(plan):
    import shutil
    from .report import summarize
    batch = plan["batch"]
    base, scratch = control(batch), work(batch)
    joint = scratch/"joint"
    dispatch = read(base/"dispatch.json")
    qc = resources(plan)
    upstream = {s:read(rp.control(batch)/(s+"_archive.json")) for s in ("seal","validation","test")}
    require(bundle.verify_opening(plan["upstream"]), "upstream opening")
    runs, reviews, scores = {}, {}, {}
    for f in h1.FREQUENCIES:
        job = plan["jobs"][f]
        ds = job["dataset_id"]
        training = read(marker(plan,job,"published"))
        runs[training["path"]] = training
        receipt = read(marker(plan,job,"audit"))
        native = ar.verify(receipt)
        history_info = read(native/"history.json")
        blocks = read(native/"inputs.json")
        reviews[f] = dict(training=training, audit=receipt, history=history_info, releases=blocks["releases"],
                          residual=max(b["residual"] for b in blocks["days"]),
                          formula_gap=max(b["formula_gap"] for b in blocks["days"]))
        scores[f] = read(joint/ds/"scores.json")
        for model in scores[f]["sources"].values():
            runs[model["path"]] = model
        for r in "THLR":
            model = read(bundle.package(plan["upstream"],plan["upstream"]["cases"][job["case"]])/(r+".json"))
            runs[model["job"]["result_rel"]] = model["receipt"]
        for split in POINTS:
            rows = scores[f][split]
            require([r["seed"] for r in rows]==h1.SEEDS
                    and read(native/(split+".json"))==[r["qc"] for r in rows],(ds,split))
            for row in rows:
                require(row["points"]==sha(joint/ds/split/f"seed_{row['seed']}.npz"),(ds,split))
    require(len(runs)==32 and all(len({r["history"][field] for r in reviews.values()})==1
                                 for field in ("order","initialization")), "source count or reproducibility")
    immutable(joint/"dispatch.json",dispatch)
    immutable(joint/"plan.json",plan)
    immutable(joint/"inputs.json",dict(upstream=upstream,reviews=reviews,plan=identifier(plan)))
    immutable(joint/"gpu.json",qc)
    for name in ("logs","attempts","failures","controllers"):
        if (scratch/name).exists() and not (joint/"REPORT.md").exists():
            shutil.copytree(scratch/name,joint/name,dirs_exist_ok=True)
    if not (joint/"admission.jsonl").exists():
        shutil.copyfile(scratch/"admission.jsonl",joint/"admission.jsonl")
    if not (joint/"REPORT.md").exists():
        text = summarize(joint,plan,scores,reviews,qc)
        ar.atomic(joint/"REPORT.md",text.encode())
    rel = ar.RESULTS/"audits"/MODULE/batch/"products/report/all/v1"
    if not (joint/"delivery.json").exists():
        immutable(joint/"delivery.json",dict(code=idx.head(),time=idx.timestamp()))
    delivery_info = read(joint/"delivery.json")
    receipt = ar.archive(joint,rel,dict(module=MODULE,batch=batch,generation="v1",
                                       runs={path:source_info(r) for path,r in runs.items()},
                                       upstream=upstream,plan=identifier(plan)))
    item = idx.event("audit",[MODULE,"joint","v1"],batch)
    item.update(**delivery_info,archive=receipt,identity=MODULE+" / v1",destination=f"analysis/{MODULE}/report/{batch}/v1",
                generation="v1",module=MODULE,inputs=sorted(runs),source=str(joint),
                conditions="四频 p5_p15 · independent_fcd_v1 · MSTT All2All · paired_h1 · 42 / 42–46",
                runs="32 个来源见 identity.runs", scope="16 个冻结角色、260 个日块、四项 100 轮训练、验证测试各 20 份和两组同窗对照通过")
    item = delivery.report_delivery(item,["REPORT.md"])
    index_sources(plan, upstream, receipt)
    for f,job in plan["jobs"].items():
        event(plan,"progress",job,reviews[f]["audit"],f"已完成 · {job['case']} · {job['run_id']} · {receipt['receipt']}")
    for e in dispatch["exits"]:
        if e["exit"] not in (0,75):
            event(plan,"failure_"+e["attempt"],plan["jobs"][e["frequency"]],receipt,
                  f"已恢复 · {e['stage']} · {e['log']} · {e['code']}")
    for failure in (scratch/"failures").glob("*.json"):
        event(plan,"controller_"+failure.stem,receipt=receipt,detail="历史故障已恢复，见 "+failure.name)
    return dict(key=item["key"],reports=item["reports"],archive=receipt,upstream=upstream,qc=qc,
                jobs={f:{k:r[k] for k in ("training","audit","releases")} for f,r in reviews.items()})


def verify(plan,result):
    require(resources(plan)==result["qc"], "GPU accounting")
    item = read(idx.control()/(result["key"]+".json"))
    require(delivery.accepted(item) and item["archive"]==result["archive"], "index/report")
    receipts = [result["archive"],*result["upstream"].values()]
    for job in result["jobs"].values():
        receipts.extend([job["training"],job["audit"],*job["releases"].values()])
    require(len(receipts)==len({r["path"] for r in receipts})==24, "archive count")
    for receipt in receipts:
        ar.verify(receipt)
        files = layer.read_receipt(receipt)["files"]
        require(receipt["files"] == len(files) and receipt["bytes"] == sum(v["bytes"] for v in files.values()),
                receipt["path"])
