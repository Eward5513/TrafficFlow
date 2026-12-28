"""STAEformer H1 and STID H1. Native adapters, losses and optimizers, unshifted H1 targets."""
import os
import random
import time

import numpy as np
import torch

import experiment_index as idx
from experiment_archive import identifier, read, record, require, sha
from MSTT.h1_same_window import KEY, PRIMARY, SEEDS
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields, immutable, mark_forward
from reimplementation.common.data.r_only_npz_dataset import build_dataloader, invert_target
from reimplementation.common.evaluation import compute_raw_metrics
from reimplementation.common.sampling_evaluation import aggregate_sampling_metrics
from reimplementation.common.utils.atomic_io import atomic_write_npz
from reimplementation.common.utils.checkpoint import load_checkpoint, save_checkpoint
from reimplementation.common.utils.reproducibility import seed_everything
from reimplementation.staeformer import engine as stae
from reimplementation.staeformer.losses import HuberRawLoss
from reimplementation.stid import engine as stid
from reimplementation.stid.losses import MAERawLoss
from .data import Panel, FIELDS, q

NATIVE = "mean_validation_mae"
METRICS = {PRIMARY:"inflow_mae", NATIVE:"mae"}


def assemble(batch,cfg):
    start,end,u = [batch[k] for k in ("window_start_slot","history_end_slot","target_slot")]
    require(torch.equal(start+11,end) and torch.equal(end+1,u) and int(u.min())>=23 and int(u.max())<288,"axis")
    # The legacy adapters use target_slot for the last *input* slot. Keep u on the original batch.
    history_batch = dict(batch,target_slot=end)
    options = dict(day_of_week_source=cfg["day_of_week_source"],weekday_mapping=None,all_days=None)
    slots = start[:,None]+torch.arange(12)
    dow = batch["day_index"]%7
    if cfg["model_name"]=="stid":
        x = stid.assemble_batch_history(history_batch,cfg,**options)
        indices = stid.identity_kwargs(history_batch,cfg,options)
        require(torch.equal(indices["time_of_day_index"],end)
                and torch.equal(indices["day_of_week_index"],dow),"STID identities")
        week = dow.float()/7
    else:
        indices = stae.assemble_batch_payload(history_batch,cfg,**options)
        x = indices.pop("history")
        require(torch.equal(indices["time_of_day_index"],slots)
                and torch.equal(indices["day_of_week_index"],dow[:,None].expand(-1,12)),"STAE identities")
        week = dow.float()
    require(x.shape[1:]==(12,1406,cfg["input_dim"]) and torch.equal(x[...,:-2],batch["x"])
            and torch.equal(x[...,-2],(slots.float()/288)[:,:,None].expand(-1,-1,1406))
            and torch.equal(x[...,-1],week[:,None,None].expand(-1,12,1406)),"time channels")
    return dict(history=x,**indices)


class Features:
    """Run the native assembler once on each history and retain only non-overlapping rows."""
    def __init__(self,ds,cfg):
        self.ds = ds
        self.histories = []
        ids = {}
        for d,values in enumerate(ds.normal):
            section = slice(d*265,(d+1)*265)
            x = torch.from_numpy(values[:276]).unfold(0,12,1).movedim(-1,1)
            payload = assemble(dict(x=x,**{k:torch.from_numpy(ds.axes[k][section]) for k in
                                 ("day_index","window_start_slot","history_end_slot","target_slot")}),cfg)
            history = payload.pop("history")
            require(torch.equal(history[1:,:-1],history[:-1,1:]), "history overlap")
            self.histories.append(torch.cat((history[0],history[1:,-1])))
            for name,v in payload.items():
                ids.setdefault(name,[]).append(v)
        self.ids = {k:torch.cat(v) for k,v in ids.items()}
        self.y = torch.from_numpy(ds.axes["y_raw"])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self,i):
        d,j = divmod(i,265)
        return dict(history=self.histories[d][j:j+12],y_raw=self.y[i],sample_index=torch.tensor(i),
                    **{k:v[i] for k,v in self.ids.items()})


def loader(plan,job,cfg,split,seed,opening=None):
    ds = Features(Panel(plan,job,split,seed,opening),cfg)
    return build_dataloader(ds,batch_size=cfg["batch_size"],shuffle=split=="train",seed=42)


def forward(model,batch):
    ids = {k:batch[k].cuda() for k in ("time_of_day_index","day_of_week_index")}
    pred = model(batch["history"].cuda(),**ids)
    require(pred.shape==batch["y_raw"].shape==(len(batch["history"]),1,1406,4),pred.shape)
    mark_forward(pred.device)
    return pred


def order_stream():
    rng = torch.Generator().manual_seed(42)
    sampler = torch.utils.data.RandomSampler(range(5300),generator=rng)
    while True:
        torch.empty((),dtype=torch.int64).random_(generator=rng)
        yield np.asarray(list(sampler),dtype="<i8"),rng.get_state()


def check_history(root,cfg,history,complete=True):
    winners = {}
    orders = order_stream()
    require(0<len(history)<=cfg["epochs"],"epoch budget")
    patience = cfg.get("early_stop")
    for epoch,row in enumerate(history):
        order, state = next(orders)
        count = cfg["batch_size"]
        check_fields(row,dict(epoch=epoch,train_samples=5300,train_batches=(5300+count-1)//count,
                     tail=5300%count,order_sha256=digest(order)),epoch)
        require(set(row["validation"])==set(map(str,SEEDS)) and np.isfinite(row["train_loss"]),epoch)
        for field,metric in METRICS.items():
            values = list(row["validation"].values())
            require(all(v["sample_count"]==1060 for v in values)
                    and np.mean([v[metric] for v in values])==row[field],(epoch,field))
            if field not in winners or row[field]<winners[field]["value"]:
                winners[field] = dict(epoch=epoch,value=row[field],**row["weight"])
        wait = epoch-winners[NATIVE]["epoch"]
        require(wait==row["wait"] and (not patience or wait<patience or epoch==len(history)-1),epoch)
    if complete:
        require(len(history)==cfg["epochs"] or wait==patience,"unfinished training")
    for w in winners.values():
        require(w["sha256"]==sha(root/w["path"]),w)
    return winners,state


def bound(path,cfg):
    state = load_checkpoint(path)
    check_fields(state,dict(config=cfg,seed=42,penetration_rate=KEY,checkpoint_selection=PRIMARY,
                 data_file_sha256=identifier(cfg["forecast_data"]),normalization_sha256=cfg["normalization_sha256"]),path)
    require(state["optimizer_state_dict"]["state"] and state["scheduler_state_dict"]["last_epoch"]==state["epoch"]+1
            and all(int(v["step"])==(state["epoch"]+1)*((5300+cfg["batch_size"]-1)//cfg["batch_size"])
                    for v in state["optimizer_state_dict"]["state"].values()),path)
    return state


def first(root,ds,batch,cfg,pred,init,loss,updated):
    rows = batch["sample_index"].tolist()
    data = [ds[i] for i in rows]
    original = {k:torch.stack([r[k] for r in data]) for k in data[0]}
    check = assemble(original,cfg)
    require(all(torch.equal(batch[k],v) for k,v in check.items()) and updated!=init["parameters"],"first update")
    raw = np.stack([ds.raw[i//265][i%265:i%265+12] for i in rows])
    path = root/"first_batch.npz"
    atomic_write_npz(path,x_raw=raw,prediction=pred.detach().cpu().numpy(),
                     **{k:v.numpy() for k,v in batch.items()},**{k:ds.axes[k][rows] for k in FIELDS if k!="sample_index"})
    record(root/"first_batch.json",dict(samples=rows,initialization=init,updated=updated,loss=loss,
           source=cfg["input_kind"],uuid=os.environ["CUDA_VISIBLE_DEVICES"],optimizer_step_completed=True,
           sha256=sha(path),output_shape=list(pred.shape)))


def identity(cfg,split,seed,weight):
    return dict(run_id=cfg["run_id"],dataset_id=cfg["dataset_id"],sampling_seed=seed,split=split,
                sample_count=q.COUNTS[split],checkpoint_sha256=weight["sha256"],epoch=weight["epoch"],
                forecast_sha256=identifier(cfg["forecast_data"]),forecast_input_source=cfg["forecast_input_source"],
                role=cfg["role"],target_mode=cfg["target_mode"],forecast_horizon=1,checkpoint_selection=PRIMARY)


@torch.inference_mode()
def evaluate(model,cfg,panel,root=None,weight=None):
    model.eval()
    results = {}
    for seed,ld in panel.items():
        ds = ld.dataset.ds
        split = ds.split
        require(ds.seed==seed and (split=="validation" or (root and weight)),split)
        outputs,order = [],[]
        for batch in ld:
            outputs.append(forward(model,batch).cpu())
            order.extend(batch["sample_index"].tolist())
        require(order==list(range(q.COUNTS[split])),split)
        normalized = torch.cat(outputs)
        raw = invert_target(normalized,*cfg["target_scaler"]).numpy()
        truth = ds.axes["y_raw"]
        scores = compute_raw_metrics(raw,truth)
        scores["sample_count"] = len(ds)
        if cfg["model_name"]=="staeformer":
            scores["huber"] = float(torch.nn.functional.huber_loss(torch.from_numpy(raw),torch.from_numpy(truth),
                                    delta=cfg["huber_delta"]))
        results[str(seed)] = scores
        if root:
            path = root/"predictions"/f"seed_{seed}"/(split+".npz")
            fields = identity(cfg,split,seed,weight)
            atomic_write_npz(path,**fields,**{k:ds.axes[k] for k in FIELDS},edge_ids=np.array(ds.info["edges"]),
                             channels=np.array(ds.info["outputs"]),pred_raw=raw,y_raw=truth,
                             y_pred_normalized=normalized.numpy(),y_true_normalized=ds.axes["y"])
            record(path.with_suffix(".identity.json"),dict(**fields,prediction_sha256=sha(path),metrics=scores,
                   days=ds.proofs))
    report = aggregate_sampling_metrics(results)
    if root:
        record(root/(split+"_sampling_metrics.json"),report)
        record(root/(split+"_metrics.json"),report["mean"])
    return report


def train(root,plan,job,cfg,engine,model,init):
    training = loader(plan,job,cfg,"train",42)
    panel = {s:loader(plan,job,cfg,"validation",s) for s in SEEDS}
    optimizer = engine.build_optimizer(model,cfg)
    scheduler = engine.build_scheduler(optimizer,cfg)
    criterion = (HuberRawLoss(*cfg["target_scaler"],delta=cfg["huber_delta"]) if engine is stae
                 else MAERawLoss(*cfg["target_scaler"]))
    last = root/"last_checkpoint.pt"
    history,best,wait = [],{},0
    if last.exists():
        saved = bound(last,cfg)
        history,best,wait = saved["history"],saved["best"],saved["wait"]
        winners,shuffle = check_history(root,cfg,history,False)
        rng = saved["rng"]
        require(saved["init"]==init and history[-1]["wait"]==wait and saved["epoch"]==len(history)-1
                and winners==best and torch.equal(rng["shuffle"],shuffle),last)
        model.load_state_dict(saved["model_state_dict"],strict=True)
        require(engine.parameter_sha256(model)==saved["parameters"],last)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
        training.generator.set_state(rng["shuffle"])
        print("resuming",len(history),flush=True)
    else:
        require(not (root/"training_history.json").exists(),"lost last checkpoint")
    for epoch in range(len(history),cfg["epochs"]):
        if engine is stae and wait>=cfg["early_stop"]:
            break
        start = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        losses,order = [],[]
        for step,batch in enumerate(training,1):
            pred = forward(model,batch)
            loss = criterion(pred,batch["y_raw"].cuda())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if engine is stid:
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["max_grad_norm"],error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            order.extend(batch["sample_index"].tolist())
            if epoch==0 and step==1:
                first(root, training.dataset.ds,batch,cfg,pred,init,losses[-1],engine.parameter_sha256(model))
            if step==1 or step%100==0:
                print(idx.timestamp(),epoch,step,len(training),losses[-1],torch.cuda.max_memory_reserved(),flush=True)
        require(sorted(order)==list(range(5300)) and np.isfinite(losses).all(),"train coverage")
        scheduler.step()
        report = evaluate(model,cfg,panel)
        row = dict(epoch=epoch,lr=lr,train_loss=float(np.mean(losses)),train_samples=len(order),train_batches=len(losses),
                   tail=len(batch["history"]),order_sha256=digest(np.asarray(order,dtype="<i8")),
                   validation={s:{k:v[k] for k in (*METRICS.values(),"sample_count")} for s,v in report["per_seed"].items()},
                   seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),code=idx.head())
        row.update({field:report["mean"][metric] for field,metric in METRICS.items()})
        if engine is stae:
            row["val_huber"] = report["mean"]["huber"]
        improved = [k for k in METRICS if k not in best or row[k]<best[k]["value"]]
        wait = row["wait"] = 0 if NATIVE in improved else wait+1
        state = dict(model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict(),epoch=epoch,config=cfg,seed=42,init=init,
                     parameters=engine.parameter_sha256(model),code_version=row["code"],model_parameter_count=init["count"],
                     data_file_sha256=identifier(cfg["forecast_data"]),graph_sha256="",penetration_rate=KEY,
                     normalization_sha256=cfg["normalization_sha256"],checkpoint_selection=PRIMARY,
                     best_metric=min(row[PRIMARY],best.get(PRIMARY,{}).get("value",float("inf"))))
        if improved:
            name = f"weights/epoch_{epoch:03}.pt"
            save_checkpoint(root/name,dict(**state,roles=improved))
            row["weight"] = dict(path=name,sha256=sha(root/name),parameters=state["parameters"])
            for k in improved:
                best[k] = dict(epoch=epoch,value=row[k],**row["weight"])
        history.append(row)
        rng = dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(),shuffle=training.generator.get_state())
        save_checkpoint(last,dict(**state,rng=rng,history=history,best=best,wait=wait))
        record(root/"training_history.json",history)
        print(idx.timestamp(),"epoch",epoch+1,row[PRIMARY],row[NATIVE],wait,row["seconds"],flush=True)
    record(root/"training_history.json",history)
    require(check_history(root,cfg,history)[0]==best,"winners")
    immutable(root/"selection.json",dict(**best,epochs=len(history),last=sha(last),history=sha(root/"training_history.json"),
              config=sha(root/"resolved_config.json"),first=sha(root/"first_batch.json"),
              stop="patience" if wait==cfg.get("early_stop") else "epochs"))


def selection(root,cfg):
    lock = read(root/"selection.json")
    history = read(root/"training_history.json")
    winners,shuffle = check_history(root,cfg,history)
    check_fields(lock,dict(**winners,epochs=len(history),last=sha(root/"last_checkpoint.pt"),
                 history=sha(root/"training_history.json"),config=sha(root/"resolved_config.json"),
                 first=sha(root/"first_batch.json")),root)
    last = bound(root/"last_checkpoint.pt",cfg)
    require(last["history"]==history and last["best"]==winners and torch.equal(last["rng"]["shuffle"],shuffle),root)
    return lock,history


def opening(root,cfg):
    gate = read(root/"paired_opening.json")
    check_fields(gate,dict(passed=True,run_id=cfg["run_id"],selection=sha(root/"selection.json"),
                 replay=sha(root/"paired_replay.json"),metrics=sha(root/"validation_sampling_metrics.json")),root)
    return gate


def run(root,plan,job,cfg,stage):
    engine = stid if job["model"]=="stid" else stae
    seed_everything(42)
    immutable(root/"resolved_config.json",cfg)
    model = engine.build_model(cfg).cuda()
    if engine is stae:
        model.checkpoint_spatial = cfg["checkpoint_spatial"]
    require(model.parameter_count()==model.expected_parameter_count(),"parameters")
    init = dict(parameters=engine.parameter_sha256(model),count=model.parameter_count(),seed=42,from_scratch=True)
    immutable(root/"initialization.json",init)
    if stage=="train":
        return train(root,plan,job,cfg,engine,model,init)
    lock,history = selection(root,cfg)
    def restore(field):
        w = lock[field]
        payload = bound(root/w["path"],cfg)
        model.load_state_dict(payload["model_state_dict"],strict=True)
        require(payload["epoch"]==w["epoch"] and field in payload["roles"]
                and engine.parameter_sha256(model)==w["parameters"]==payload["parameters"],field)
        return w
    model.requires_grad_(False)
    if stage=="open":
        panel = {s:loader(plan,job,cfg,"validation",s) for s in SEEDS}
        proof = {}
        for field in (NATIVE,PRIMARY):
            w = restore(field)
            scores = evaluate(model,cfg,panel,root if field==PRIMARY else None,w)
            gaps = {f"{s}/{k}":abs(scores["per_seed"][s][k]-row[k])
                    for s,row in history[w["epoch"]]["validation"].items() for k in METRICS.values()}
            require(max(gaps.values())<2e-5 and np.isfinite(list(gaps.values())).all(),gaps)
            proof[field] = dict(weight=w,gaps=gaps,panel=scores)
        immutable(root/"paired_replay.json",proof)
        immutable(root/"paired_opening.json",dict(passed=True,run_id=job["run_id"],time=time.time(),code=idx.head(),
                  selection=sha(root/"selection.json"),replay=sha(root/"paired_replay.json"),
                  metrics=sha(root/"validation_sampling_metrics.json")))
    else:
        gate = opening(root,cfg)
        w = restore(PRIMARY)
        panel = {s:loader(plan,job,cfg,"test",s,gate) for s in SEEDS}
        evaluate(model,cfg,panel,root,w)
        require(engine.parameter_sha256(model)==w["parameters"],"weight drift")
        record(root/"run_metadata.json",dict(status="completed",run_id=job["run_id"],code=idx.head(),config=cfg,
               sample_counts=q.COUNTS,selection=lock,opening=gate,parameter_count=init["count"],
               epochs_in_history=len(history),checkpoint=w,torch=str(torch.__version__),cuda=torch.version.cuda,
               gpu_name=torch.cuda.get_device_name(),time=idx.timestamp()))
