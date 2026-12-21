"""Longitudinal eval probes and isolated class gradients on strict training snapshots."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from MSTT.loo_training import ROUTE_COLUMNS, route_summary, frozen_digest
from MSTT.softmix_evidence import EARLY
from MSTT.run_contract import sha256_file
from analysis.mstt_timee_loo_ffn_softmix.common import TARGETS, periods
from analysis.mstt_timee_loo_ffn_softmix.replay import batch,dates
from .files import MODELS, arrays, read, require, table, write
from .replay import models, candidates, Reassembly


def gradient(run,model,b,meta,rows,conflicts):
    block = model.blocks[0]
    modules = {**{f"F{i}":m for i,m in enumerate(block.ffn.experts)},
               **{f"head{i}":m for i,m in enumerate(model.head)},
               "T":block.temporal,"S":block.spatial,"projection":model.projection}
    groups = {k:list(m.parameters()) for k,m in modules.items()}
    params = sum(groups.values(),[])
    from MSTT.trainer import predict_with_aux
    from MSTT.loo_training import errors
    out = predict_with_aux(model,b,device=run.device,amp="none")
    post,raw = errors(run.criterion,out,b["y_raw"])
    j = (post+.5*raw).mean(-1)
    vectors = {}
    for cls in range(4):
        loss = j[:,:,block.ffn.class_ids==cls].sum()/j.numel()
        grads = torch.autograd.grad(loss,params,allow_unused=True,retain_graph=cls<3)
        start = 0
        for name,group in groups.items():
            part = grads[start:start+len(group)]
            start += len(group)
            missing = sum(g is None for g in part)
            pieces = [g.flatten() for g in part if g is not None]
            v = torch.cat(pieces) if pieces else None
            norm = float(v.norm()) if pieces else None
            masked = name in (f"F{cls}",f"head{cls}")
            require(not masked or norm in (0,None),(meta,name,cls,norm))
            status = ("masked" if masked else "unconnected" if missing else "nonfinite" if not np.isfinite(norm)
                      else "zero" if not norm else "ok")
            rows.append(dict(**meta,cls=cls,group=name,l2=norm,missing=missing,status=status))
            if status=="ok":
                vectors[cls,name] = v
    for name in ("T","S","projection"):
        valid = (3,name) in vectors and (0,name) in vectors
        cosine = float(torch.nn.functional.cosine_similarity(vectors[3,name],vectors[0,name],dim=0)) if valid else None
        conflicts.append(dict(**meta,group=name,valid=int(valid),cosine=cosine))


def online(role,folder,root,out,winners,slots):
    history = read(folder/"training_history.json")
    table(out/"history.csv",history)
    steps, cells, epochs = [],[],[]
    meta = read(root/"manifest.json")
    for i,row in enumerate(history,1):
        z = arrays(root/f"online/epoch_{i:03d}.npz")
        require(np.array_equal(z["target_slot"],slots[z["sample_index"]]),(role,i))
        n = z["batch_size"]
        if role!="Joint":
            for j,size in enumerate(n):
                rec = dict(epoch=i,step=j,size=size,lr=z["lr"][j],I=z["I"][j],J=z["J"][j],
                           spread=z["spread"][j],clip=z["clip_scale"][j])
                for k,group in enumerate(meta["groups"]):
                    for field in ("gradient","postclip","change"):
                        rec[field+"_"+group] = z[field][j,k]
                if role!="S1":
                    for c,(i_sum,post,raw) in enumerate(z["class_sums"][j]):
                        count = z["n"][j,c].max()
                        rec[f"I_C{c}"] = i_sum/count
                        rec[f"J_C{c}"] = (post+.5*raw)/count
                steps.append(rec)
            epochs.append(dict(epoch=i,I=np.average(z["I"],weights=n),J=np.average(z["J"],weights=n),
                               validation_I=row["selection_value"],validation_J=row["val_objective_loss"],
                               **{f"{field}_{group}":z[field][:,k].mean() for k,group in enumerate(meta["groups"])
                                  for field in ("gradient","postclip","change")}))
        for c in range(4):
            for e in range(4):
                if c==e:
                    continue
                count = int(z["n"][:,c,e].sum())
                record = dict(epoch=i,cls=c,expert=e,n=count)
                if role=="S1":
                    inflow,post,pre = z["candidate_sums"][:,c,e-int(c<e)].sum(0)
                    record.update(I=inflow/count,J=(post+.5*pre)/count)
                else:
                    mass,_,entropy,top,zeros,gt95,gt99 = z["cell"][:,c,e].sum(0)
                    record.update(weight=mass/count,top1=top/count,entropy_part=entropy/count,
                                  lt01=z["hist"][:,c,e,:2].sum()/count,gt95=gt95/count,gt99=gt99/count,
                                  max_weight=z["decision"][:,c,1].sum()/count)
                    if role!="Joint":
                        route, = z["routing"][(z["routing"][:,0]==c)&(z["routing"][:,1]==e)]
                        record.update(dict(zip(ROUTE_COLUMNS,route)))
                cells.append(record)
    if steps:
        table(out/"steps.csv",steps)
        table(out/"epochs.csv",epochs)
    table(out/"online.csv",cells)
    write(out/"winners.json",winners)


def trajectory(records,out,winners):
    timeline = []
    for split in ("train","validation"):
        for c in range(4):
            streak = Counter()
            prev = {}
            for i in range(1,101):
                choices = [r for r in records if r["split"]==split and r["cls"]==c and r["snapshot"]==f"epoch_{i:03d}"]
                # Preserve the representative Top-1 row, but never award a streak to a tie.
                record = dict(max(choices,key=lambda r:r["top1"]))
                for k,duration in (("weight","weight_dominant"),("top1","dominant")):
                    peak = max(r[k] for r in choices)
                    leaders = [int(r["expert"]) for r in choices if r[k]==peak]
                    record[k+"_leaders"] = ",".join(map(str,leaders))
                    if k=="weight":
                        record["leading_weight"] = peak
                    leader = leaders[0] if len(leaders)==1 else None
                    same = leader is not None and leader==prev.get(k)
                    streak[duration] = streak[duration]+1 if same else int(leader is not None)
                    for t in (90,95,99):
                        field = f"{k}_{t}"
                        if leader is None or peak<t/100:
                            streak[field] = 0
                        else:
                            streak[field] = streak[field]+1 if same else 1
                    prev[k] = leader
                timeline.append(dict(**record,epoch_no=i,main=i==winners["main"]["epoch"],
                                     loss=i==winners["loss"]["epoch"],**streak))
    table(out/"dominance.csv",timeline)


def panel(state,freq,dest):
    net = arrays(Path(state["audit"])/freq/"network.npz")
    runs,winners = models(state,freq,("train","validation"),net)
    run = runs["S1"][0]
    order = torch.as_tensor(net["eligible"],device=run.device)
    windows = []
    for split,ds in run.datasets.items():
        days = dates(run,split,ds)
        for date in dict.fromkeys(days):
            choices = np.flatnonzero(days==date)
            for slot in TARGETS:
                i, = choices[ds.target_slot[choices]==slot]
                windows.append(dict(split=split,date=date,seed=42,sample_index=i,slot=slot,
                                    rest=ds.day_type[i],period=int(periods(slot))))
    table(dest/"windows.csv",windows)
    matrix,cosines = [],[]
    for role in MODELS:
        r,m,root = runs[role]
        out = dest/role
        online(role,r.run_dir,root,out,winners[role],r.datasets["train"].target_slot)
        curve, routing, qc = [],[],[]
        manifest = read(root/"manifest.json")
        snapshots = ["init",*(f"step_{i:03d}" for i in EARLY),*(f"epoch_{i:03d}" for i in range(1,101))]
        for label in snapshots:
            key = f"snapshots/{label}.pt"
            require(sha256_file(root/key)==manifest["files"][key]["sha256"],root/key)
            sd = torch.load(root/key,map_location="cpu",weights_only=True)
            m.load_state_dict(sd,strict=True)
            if role in ("R","S2"):
                require(frozen_digest(sd)==r.config["loo_identity"]["parent"]["frozen"],key)
            epoch = int(label[-3:]) if label.startswith("epoch") else 0
            for split,ds in r.datasets.items():
                selected = [w for w in windows if w["split"]==split]
                ids = np.array([w["sample_index"] for w in selected])
                control = Reassembly(f"{role}/{label}/{split}")
                ws = []
                with torch.no_grad():
                    for offset in range(0,len(ids),16):
                        idx = ids[offset:offset+16]
                        c = candidates(role,r,m,batch(ds,idx,r.device),order)
                        control.observe(c,idx)
                        if role!="S1":
                            ws.append(c.w.cpu().numpy())
                            if role!="Joint" and label=="init":
                                require((c.w-1/3).abs().max() <= 1e-6,role)
                        err = (c.pair-c.truth[:,:,None,None,:]).abs()
                        fused = c.objective(c.original)
                        for cls in range(4):
                            mask = net["cls"]==cls
                            eligible = net["eligible"][mask][0]
                            data = err[:,mask]
                            gap = c.pair[:,mask,:,0,0]
                            extent = (gap.amax(2)-gap.amin(2)).mean(1)
                            stats = torch.cat((data[...,0,0].mean(1),
                                (data[...,0,:]+.5*data[...,1,:]).mean((1,3)),
                                extent[:,None],fused[:,mask].mean(1,keepdim=True)),1).cpu().numpy()
                            for j,w in enumerate(selected[offset:offset+len(idx)]):
                                for k,e in enumerate(eligible):
                                    curve.append(dict(**w,snapshot=label,cls=cls,expert=e,I=stats[j,k],
                                                      J=stats[j,3+k],spread=stats[j,6],reference_J=stats[j,7]))
                qc.append(control.result(len(ids)))
                if ws:
                    full = np.zeros((len(ids),1406,4),np.float32)
                    np.put_along_axis(full,net["eligible"][None],np.concatenate(ws),axis=2)
                    routing.extend(dict(snapshot=label,split=split,**dict(zip(ROUTE_COLUMNS,row)))
                                   for row in route_summary(full,net["cls"]))
                if role=="S1" and split=="train" and epoch in (1,5,20,50,100):
                    for w in selected:
                        gradient(r,m,batch(ds,[w["sample_index"]],r.device),dict(**w,epoch=epoch),matrix,cosines)
        table(out/"curve.csv",curve)
        write(out/"qc.json",qc)
        if routing:
            table(out/"routing.csv",routing)
            trajectory(routing,out,winners[role])
    table(dest/"gradient.csv",matrix)
    table(dest/"conflict.csv",cosines)
    require(not any(r["status"] in ("nonfinite","unconnected") for r in matrix),"invalid direct gradient")
