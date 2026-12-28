"""Independent raw-unit checks on every primary prediction and both validation winners."""
from pathlib import Path

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from MSTT import run_contract, forecast_fusion as fusion
from MSTT.data import base_h1 as base
from MSTT.four_forecast.audit import predictions, source_info
from MSTT.h1_same_window import PRIMARY, SEEDS, score
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields, immutable
from MSTT.time_tables import shapes
from . import baselines, data
from .plan import MODULE, configuration, control, event, flag, q, work
from .stages import gate


def timee(plan,job,cfg,root,history):
    from MSTT.config import task_spec
    from MSTT.trainer import assert_model_checkpoint_matches, model_config
    from MSTT.reconstruction.checkpoints import recovery_record
    from MSTT.reconstruction.protocol import PARENT
    expected = configuration(plan,job)
    keys = (set(read(PARENT))-{"output_root"}) | {"batch_id","forecast_code","forecast_data","run_id",
            "forecast_supervision","schedule_sha256","normalization_sha256","result_rel","dataset_id"}
    check_fields(cfg,{k:expected[k] for k in keys},root)
    require(run_contract.assess_run(root)["phase"]=="complete" and len(history)==100
            and run_contract.monitoring_ok(root,cfg,job["run_id"])[0]
            and read(root/"config_diff_vs_reference.json")["reference_sha256"]==plan["parent"],root)
    init = read(root/"forecast_init.json")
    mask = plan["masks"][job["role"]]
    check_fields(init,dict(parameter_count=698312,supervised_roads=703,forward_roads=1406,supervision=mask,
                 train_data=identifier(cfg["forecast_data"]),identity_init_seed=42,model_seed=42,from_scratch=True),root)
    check_fields(read(root/"run_metadata.json"),dict(**base.completion_metadata(cfg),status="completed",
                 sample_counts=q.COUNTS,epochs_in_history=100,parameter_count=698312),root)
    step = read(root/"time_first_step.json")
    check_fields(step,dict(run_id=job["run_id"],optimizer_step_completed=True,time_layout="tod_jointhour",
                 calendar_sha256=cfg["calendar_sha256"],day_type_sha256=cfg["day_type_sha256"],
                 data_file_sha256=identifier(cfg["forecast_data"])),root)
    for k,shape in shapes("tod_jointhour").items():
        table = step["tables"][k]
        require(table["requires_grad"] and tuple(table["shape"])==shape and table["max_abs_update"]>0,k)
    for row in history:
        check_fields(row,dict(train_inflow_count=5300*703,selection_value=row["val_inflow_mae"]),root)
        require(np.isfinite(row["grad_norm_max"]) and all(row[f"validation_seed_{s}_supervised_inflow_count"]
                ==1060*703 for s in SEEDS) and abs(row["val_objective_loss"]-row["val_objective_final"]
                -.5*row["val_objective_raw"])<fusion.TOL,root)
        base.check_validation({str(s):{k:row[f"validation_seed_{s}_{k}"] for k in
                              ("inflow_mae","objective_loss","sample_count")} for s in SEEDS},row,q.COUNTS)
    selection = read(root/"forecast_selection.json")
    require(selection["recovery"]==recovery_record(root,cfg,history),root)
    replay = read(root/"paired_replay.json")
    gaps = {}
    for name,field,role in ((run_contract.BEST,"selection_value","inflow"),
                            (run_contract.LOSS,"val_objective_loss","by_loss")):
        winner = min(history,key=lambda r:(r[field],r["epoch"]))
        payload = run_contract._torch_load(root/name)
        base.check_checkpoint(payload,cfg)
        assert_model_checkpoint_matches(payload,model_config(expected,task_spec(q.TASK)).to_dict())
        check_fields(payload,dict(epoch=winner["epoch"],selection_metric_value=winner[field]),root)
        require(selection[name]==replay[role]["weights"] and selection[name]["epoch"]==winner["epoch"],name)
        for s in SEEDS:
            v = replay[role]["seeds"][str(s)]
            require(v["sample_count"]==1060 and v["supervised_inflow_count"]==1060*703,role)
            for k in ("inflow_mae","objective_loss"):
                gaps[f"{role}/{s}/{k}"] = abs(v[k]-winner[f"validation_seed_{s}_{k}"])
    require(np.isfinite(list(gaps.values())).all() and max(gaps.values())<fusion.TOL,gaps)
    return dict(primary=selection[run_contract.BEST],native=selection[run_contract.LOSS],replay=gaps,
                initialization=identifier(init["parameters"]),parameters=698312,step=step)


def first(plan,job,root,cfg):
    ds = data.Panel(plan,job,"train",42)
    ix = next(baselines.order_stream())[0][:job["batch_size"]]
    info = read(root/"first_batch.json")
    if job["model"]=="MSTT":
        require([r["sample_index"] for r in info["records"]]==ix.tolist(),root)
        for r,i in zip(info["records"],ix):
            day,start = divmod(int(i),265)
            date = base.DAYS["train"][day]
            slots = list(range(start+11,start+23))
            rest = ds.info["calendar"][date]["arranged_rest"]
            check_fields(r,dict(date=date,history=slots,target=start+23,day_type=rest,
                         jointhour=[24*rest+t//12 for t in slots],x=digest(ds.normal[day][start:start+12]),
                         x_raw=digest(ds.raw[day][start:start+12].astype("f4")),y=digest(ds.axes["y"][i]),
                         y_raw=digest(ds.axes["y_raw"][i])),root)
    else:
        require(info["samples"]==ix.tolist() and info["optimizer_step_completed"]
                and info["sha256"]==sha(root/"first_batch.npz"),root)
        original = [ds[int(i)] for i in ix]
        batch = {k:torch.stack([r[k] for r in original]) for k in original[0]}
        assembled = baselines.assemble(batch,cfg)
        with np.load(root/"first_batch.npz",allow_pickle=False) as z:
            require(all(np.array_equal(z[k],v.numpy()) for k,v in assembled.items())
                    and all(np.array_equal(z[k],ds.axes[k][ix]) for k in (*data.FIELDS,"y_raw"))
                    and np.array_equal(z["x_raw"],np.stack([ds.raw[i//265][i%265:i%265+12] for i in ix])),root)
    return sha(root/"first_batch.json")


def history_check(plan,job,root,cfg):
    history = read(root/"training_history.json")
    orders = baselines.order_stream()
    batch = job["batch_size"]
    for e,row in enumerate(history):
        check_fields(row,dict(epoch=e,order_sha256=digest(next(orders)[0]),train_samples=5300,
                     train_batches=(5300+batch-1)//batch),root)
    if job["model"]=="MSTT":
        proof = timee(plan,job,cfg,root,history)
    else:
        require(configuration(plan,job)==cfg,root)
        lock,_ = baselines.selection(root,cfg)
        init = read(root/"initialization.json")
        replay = read(root/"paired_replay.json")
        gaps = {}
        for k in baselines.METRICS:
            w = lock[k]
            require(replay[k]["weight"]==w and w["epoch"]==min(range(len(history)),key=lambda e:history[e][k]),k)
            for s,row in history[w["epoch"]]["validation"].items():
                gaps.update(score.compare(replay[k]["panel"]["per_seed"][s],row,("inflow_mae","mae"),k+"/"+s))
        proof = dict(primary=lock[PRIMARY],native=lock[baselines.NATIVE],parameters=init["count"],
                     initialization=init["parameters"],replay=gaps)
    opening = gate(job,cfg)
    access = read(root/"test_access.json")
    require(access["opening"]==sha(root/"paired_opening.json") and opening["time"]<=access["at"],root)
    timeline = read(control(plan["batch"])/"dispatch.json")["exits"]
    attempts = [x for x in timeline if x["key"]==job["key"] and x.get("started")]
    require(any(x["stage"]=="open" and x["started"]<=opening["time"]<=x["ended"] for x in attempts)
            and all(x["ended"]<=opening["time"] for x in attempts if x["stage"]=="train")
            and all(x["reserved"]>=access["at"] for x in attempts if x["stage"]=="finish"),"test timing")
    return dict(**proof,first=first(plan,job,root,cfg),opening=opening,access=access,epochs=len(history),
                history_sha256=sha(root/"training_history.json"),order=identifier([r["order_sha256"] for r in history]),
                attempts=[x["attempt"] for x in attempts],config=sha(root/"resolved_config.json"))


def panel(root,cfg,info,split,seed,weight):
    expected = data.axes(info,split,seed)
    y = expected["y_raw"]
    path = root/"predictions"/f"seed_{seed}"/(split+".npz")
    sidecar = read(path.with_suffix(".identity.json"))
    native = read(root/(split+"_sampling_metrics.json"))["per_seed"][str(seed)]
    with np.load(path,allow_pickle=False) as z:
        require(all(np.array_equal(z[k],expected[k]) for k in data.FIELDS)
                and z["channels"].tolist()==info["outputs"] and z["edge_ids"].tolist()==info["edges"]
                and np.array_equal(z["y_raw"],y),path)
        raw,norm = score.arrays(z,("pred_raw","y_pred_normalized"),y.shape,np.float32,path)
        mean,std = np.asarray(info["target_scaler"],np.float32)
        gap = np.abs(norm*std+mean-raw)
        require(np.allclose(norm*std+mean,raw,rtol=1e-6,atol=1e-5),path)
        if cfg["model_name"]!="MSTT":
            fields = baselines.identity(cfg,split,seed,weight)
            check_fields(sidecar,dict(**fields,metrics=native,prediction_sha256=sha(path)),path)
            require(all(z[k].item()==v for k,v in fields.items()) and np.array_equal(z["y_true_normalized"],expected["y"])
                    and gap.max()<fusion.TOL,path)
    if cfg["model_name"]=="MSTT":
        pred,proof = predictions(root,split,seed,{k:expected[k] for k in fusion.AXES},y,info["target_scaler"])
        require(proof["identity"]["checkpoint_sha256"]==weight["sha256"]
                and proof["responsibility"]["points"]==len(y)*703 and np.array_equal(pred,raw[:,0]),path)
    else:
        pred = raw[:,0].astype("f8")
        actual = score.metrics(pred,y[:,0])
        gaps = score.compare(actual,native,score.NATIVE,str(path))
        proof = dict(identity=fields,sha256=sha(path),full=actual,native_gaps=gaps,missing=0,duplicate=0,
                     misaligned=0,nonfinite=0,target_max_gap=0)
    require(proof["full"]["points"]=={"validation":1490360,"test":1862950}[split],path)
    proof.update(normalized_max_gap=float(gap.max()),normalized_position=list(map(int,np.unravel_index(gap.argmax(),gap.shape))),
                 max_metric=max(proof["native_gaps"],key=proof["native_gaps"].get),target=digest(y),prediction=digest(pred))
    return proof


def single(plan,job):
    key = job["key"]
    training = read(flag(plan,key,"published"))
    root = ar.verify(training)
    require(root==dr.output_root()/job["result_rel"],root)
    cfg = read(root/"resolved_config.json")
    info = base.manifest(plan["cases"][job["frequency"]]["base"])
    folder = work(plan["batch"])/"native"/key
    review = history_check(plan,job,root,cfg)
    immutable(folder/"history.json",review)
    panels = {}
    for split in ("validation","test"):
        rows = [panel(root,cfg,info,split,s,review["primary"]) for s in SEEDS]
        require(len({r["target"] for r in rows})==1 and len({r["sha256"] for r in rows})==5,split)
        panels[split] = immutable(folder/(split+".json"),rows)
    immutable(folder/"qc.json",dict(status="passed",plan=identifier(plan),panels=panels,tolerance=fusion.TOL,
              normalization=dict(rtol=1e-6,atol=1e-5),training=training,job=job))
    target = dr.audit_generation_dir(Path(job["result_rel"]).parents[2],MODULE+"_native",plan["batch"],"v1")
    receipt = ar.archive(folder,target,dict(plan=identifier(plan),runs={training["path"]:source_info(training)}))
    ar.verify(receipt)
    item = delivery.training_event(training["path"],plan["batch"])
    require(item["archive"]==training,training)
    item["audit_status"] = f"已核验 {receipt['path']}（{receipt['files']} 件） · {receipt['receipt']}"
    idx.update(item)
    event(plan,"audit",key,"双选轮、首批、历史、验证与测试各五份逐点核验通过",receipt)
    immutable(flag(plan,key,"audit"),receipt)
