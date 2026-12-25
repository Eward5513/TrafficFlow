"""CPU accounting on immutable physical predictions. One cell per role/split/draw."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import experiment_archive as ar
from MSTT.flow_stock_protocol import (OUT, PAIRS, SEEDS, generation, group, product, read, require, seal, write)
from MSTT.run_contract import history_rows
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from ..audit import validate_dataset
from ..signed_projection.replay import checked
from .sources import ROLES, SPLITS, arrays, locate, task

CHANNELS = ("I","O","N0","N1")
STAGES = ("raw","final")


def errors(pred, y):
    p = pred.astype("f8")
    err = p-y
    r = p[...,3]-p[...,2]-p[...,0]+p[...,1]
    m = {"residual_mean":r.mean(),"residual_abs":abs(r).mean(),"residual_max":abs(r).max(),
         "residual_over":(abs(r)>1e-4).mean()}
    for name, values in (("mae",abs(err)),("bias",err),("under",err<0)):
        m[name+"_four"] = values.mean()
        for j,c in enumerate(CHANNELS):
            m[name+"_"+c] = values[...,j].mean()
    for name,values in (("net",err[...,3]-err[...,2]),("common",(err[...,3]+err[...,2])*.5)):
        m["mae_"+name] = abs(values).mean()
        m["bias_"+name] = values.mean()
    return m


def panels(z, w, final, y, groups, days, ident, tables):
    per = {}
    for g,indices in groups.items():
        raw, pred, truth = (v[:,indices] for v in (z,final,y))
        info = dict(**ident,group=g)
        current = {}
        for stage, values in zip(STAGES,(raw,pred)):
            metrics = errors(values,truth)
            metrics["contribution"] = metrics["mae_I"]*truth.shape[1]/1406
            current[stage] = metrics
            tables["metrics"].append(dict(**info,stage=stage,**metrics))
        per[g] = current
        delta = pred.astype("f8")-raw
        move = {}
        for j,c in enumerate(CHANNELS):
            move["abs_"+c] = abs(delta[...,j]).mean()
            move["signed_"+c] = delta[...,j].mean()
            move["cost_"+c] = current["final"]["mae_"+c]-current["raw"]["mae_"+c]
        tables["corrections"].append(dict(**info,**move))
    for stage,values in zip(STAGES,(z,final)):
        e = np.abs(values.astype("f8")-y).reshape(len(days),277,1406,4)
        for day,mae in zip(days,e.mean((1,2))):
            tables["daily"].append(dict(**ident,stage=stage,day=day,**dict(zip(CHANNELS,mae))))
        for g1,g2 in (("S","Z"),("top","rest")):
            require(abs(per[g1][stage]["contribution"]+per[g2][stage]["contribution"]
                        -per["network"][stage]["mae_I"])<1e-10,ident)
        target = y[:,groups["Z"],0]
        pred = values[:,groups["Z"],0].astype("f8")
        for kind,keep in (("zero",target==0),("positive",target>0)):
            err = (pred-target)[keep]
            tables["reactivation"].append(dict(**ident,stage=stage,truth=kind,n=len(err),
                total=target[keep].sum(dtype="f8"),prediction=pred[keep].sum(),bias=err.mean() if len(err) else None,
                mae=abs(err).mean() if len(err) else None,false_positive=np.maximum(err,0).sum() if kind=="zero" else 0.,
                missed=np.maximum(-err,0).sum() if kind=="positive" else 0.))
    return per


def gradient_summary(probes,path):
    data = []
    groups = defaultdict(list)
    for arm in "ABCD":
        seen = set()
        for line in (probes/(arm+".jsonl")).read_text().splitlines():
            row = json.loads(line)
            point = (row["split"],row["date"],row["slot"])
            require(point not in seen,point)
            seen.add(point)
            for stage,mods in row["stages"].items():
                for layer,measures in mods.items():
                    for slot in ("all",str(row["slot"])):
                        groups[arm,row["split"],slot,stage,layer].append(measures)
        require(len(seen)==96 and (arm=="A" or seen==reference),arm)
        reference = seen
    for (arm,split,slot,stage,layer),values in groups.items():
        m = dict(arm=arm,split=split,slot=slot,stage=stage,layer=layer,windows=len(values))
        for field in values[0]:
            col = [v[field] for v in values if v[field] is not None]
            m[field] = float(np.median(col)) if col else None
            if field=="cos":
                m["zero_norm"] = len(values)-len(col)
            if field in ("R_F","R_N","dot"):
                good = [v[field] for v in values if v[field] is not None and (field!="dot" or v["cos"] is not None)]
                m[field+"_negative"] = float(np.mean(np.asarray(good)<0)) if good else None
        data.append(m)
    pd.DataFrame(data).to_csv(path/"gradients.csv",index=False)


def deltas(df,keys,values):
    result = []
    for a,b in PAIRS:
        left,right = (df.loc[df.arm==v].set_index(keys).sort_index()[values] for v in (a,b))
        require(left.index.is_unique and left.index.equals(right.index),(a,b))
        result.append((left-right).reset_index().assign(pair=a+"−"+b))
    return pd.concat(result,ignore_index=True)


def finish(tables, path, locks, days):
    frames = {key:pd.DataFrame(rows) for key,rows in tables.items()}
    metrics = frames["metrics"]
    fields = ["role","split","seed","stage","group"]
    values = [k for k in metrics.columns if k not in fields+["arm"]]
    frames["paired"] = deltas(metrics,fields,values)
    for key,arm in (("metrics","arm"),("paired","pair")):
        g = frames[key].groupby(["role","split","stage","group",arm])
        require((g.size()==5).all(),key)
        frames[key+"_mean"] = g[values].mean().reset_index()
        frames[key+"_std"] = g[values].std(ddof=1).reset_index()
    day = frames["paired_daily"] = deltas(frames["daily"],["role","split","seed","stage","day"],list(CHANNELS))
    daily = frames["daily_mean"] = day.groupby(["role","split","stage","pair","day"])[list(CHANNELS)].mean().reset_index()
    daily["delete_day"] = daily.groupby(["role","split","stage","pair"])["I"].transform(
        lambda x:(x.sum()-x)/(len(x)-1))
    for key,df in frames.items():
        df.to_csv(path/(key+".csv"),index=False)
    for (role,split,stage,pair),g in day.groupby(["role","split","stage","pair"]):
        require(len(g)==5*len(days[split]) and len(g.day.unique())==len(days[split]),pair)
    a = metrics.loc[(metrics.role=="inflow") & (metrics.arm=="A") & (metrics.split=="validation")
                    & (metrics.stage=="final") & (metrics.group=="Z")].set_index("seed").mae_I
    curve = []
    for row in history_rows(OUT/locks["D"]["path"]):
        draws = {str(s):(1152*row[f"validation_seed_{s}_active_inflow_mae"]+254*a[s])/1406 for s in SEEDS}
        curve.append(dict(epoch=row["epoch"],native=row["val_inflow_mae"],S=row["selection_value"],
                          by_loss=row["val_objective_loss"],star=np.mean(list(draws.values())),**draws))
    require(len(curve)==100 and min(curve,key=lambda r:r["star"])["epoch"]==locks["D"]["inflow"]["epoch"],"D* curve")
    pd.DataFrame(curve).to_csv(path/"selection.csv",index=False)
    return frames["metrics_mean"],curve


def run(batch,f,req):
    jobs,data,mask = group(batch,f),batch["data"][f],batch["mask"]
    path = generation(req)
    parent = product("seal_probe",f)["archive"]
    probes = ar.verify(parent)
    frozen = read(probes/"freeze.json")
    locks = frozen["locks"]
    require(frozen["mask"]==mask["sha256"] and len({x["train_sha"] for x in locks.values()})==1,f)
    gradient_summary(probes,path)
    r = task(jobs["E0"],"cpu",("train",*SPLITS))
    groups = {k:np.asarray(mask[k]) for k in ("S","Z","top")}
    groups.update(network=slice(None),rest=np.setdiff1d(np.arange(1406),groups["top"]))
    require(len(groups["top"])==422 and len(groups["rest"])==984,f)
    write(path/"roads.json",mask)
    mean,std = [torch.as_tensor(v,dtype=torch.float32) for v in data["scales"][2:]]
    tables = defaultdict(list)
    qc = dict(train=validate_dataset(r.datasets["train"],data,"train"))
    identifiers = []
    recovered = {}
    sources = {}
    for split in SPLITS:
        days = data["days"][split]
        for seed,loader in iter_sampling_loaders(r.loaders[split]):
            d = loader.dataset
            tag = f"{split}_{seed}"
            qc[tag] = validate_dataset(d,data,split)
            y = d.y_raw[:,0]
            require(qc[tag]["truth"]==qc[f"{split}_42"]["truth"] and
                    np.array_equal(d.target_slot,d.window_start_slot+11),tag)
            if seed==42:
                yy = y[:,groups["Z"],0]
                pos = yy>0
                recovered[split] = dict(roads=int(pos.any(0).sum()),windows=int(pos.sum()),slots=int(pos.any(1).sum()),
                                        inflow=float(yy.sum(dtype="f8")),ids=np.array(mask["zero_ids"])[pos.any(0)].tolist())
                np.savez(path/(split+"_truth.npz"),y=y,day_type=d.day_type,days=days,weekday=d.day_index,
                         slots=d.target_slot,edges=data["edges"],channels=CHANNELS)
            for role in ROLES:
                parts = {}
                stats = {}
                for arm in ("A","B","C","D","D*"):
                    ident = dict(role=role,split=split,seed=seed,arm=arm)
                    cell = f"{role}_{tag}_{arm.replace('*','star')}"
                    if arm!="D*":
                        lock = locks[arm]
                        file = locate(lock,role,split,seed,len(d))
                        if file is None:
                            key = f"{'inflow' if lock['same'] else role}_{tag}"
                            require(arm=="A" and key in frozen["replays"],cell)
                            file = probes/(key+".npz")
                        sources[cell] = dict(source=str(file.relative_to(OUT)),sha256=ar.sha(file),**lock[role])
                        z,w,final = arrays(file,d)
                        if arm in ("A","D"):
                            parts[arm] = (z,w,final)
                    else:
                        combo = []
                        for a,v in zip(parts["A"],parts["D"]):
                            x = v.copy()
                            x[:,groups["Z"]] = a[:,groups["Z"]]
                            require(np.array_equal(x[:,groups["Z"]],a[:,groups["Z"]]) and
                                    np.array_equal(x[:,groups["S"]],v[:,groups["S"]]),cell)
                            combo.append(x)
                        z,w,final = combo
                        np.savez(path/(cell+".npz"),raw=z,weights=w,final=final)
                    qc[cell] = checked(z,w,final,y,mean,std,False,path/(cell+"_failure.npz"))
                    stats[arm] = panels(z,w,final,y,groups,days,ident,tables)
                    if arm!="D*":
                        root = OUT/locks[arm]["path"]
                        metrics = read((root if role=="inflow" else root/"by_loss")/(split+"_sampling_metrics.json"))
                        original = metrics["per_seed"][str(seed)]
                        current = stats[arm]["network"]["final"]["mae_I"]
                        require(abs(current-original["inflow_mae"])<1e-5,(cell,current,original["inflow_mae"]))
                    identifiers.append(cell)
                for stage in STAGES:
                    for k in ("mae_I","mae_O","mae_N0","mae_N1","mae_four"):
                        def diff(a,g):
                            return stats[a][g][stage][k]-stats["A"][g][stage][k]
                        active = diff("D","S")*1152/1406
                        require(abs(diff("D*","network")-active)<1e-10 and
                                abs(diff("D","network")-active-diff("D","Z")*254/1406)<1e-10,cell)
                print("aligned",f,tag,role,flush=True)
    require(len(set(identifiers))==len(identifiers)==100 and len(sources)==80,f)
    scores,curve = finish(tables,path,locks,data["days"])
    v = scores[(scores.split=="validation") & (scores.role=="inflow") & (scores.stage=="final")]
    for a,lock in locks.items():
        row = v[(v.arm==a) & (v.group==("S" if a=="D" else "network"))]
        require(len(row)==1 and abs(row.mae_I.iloc[0]-lock["inflow"]["value"])<1e-5,a)
        objective = scores[(scores.split=="validation") & (scores.role=="by_loss") &
                           (scores.arm==a) & (scores.group==("S" if a=="D" else "network"))].set_index("stage")
        require(abs(objective.mae_four["final"]+.5*objective.mae_four["raw"]-lock["by_loss"]["value"])<1e-5,a)
    star = v[(v.arm=="D*") & (v.group=="network")].mae_I.iloc[0]
    require(abs(star-min(row["star"] for row in curve))<1e-5,f)
    parent_config = read(OUT/locks["A"]["path"]/"resolved_config.json")
    for a in "BCD":
        actual = read(OUT/locks[a]["path"]/"resolved_config.json")
        write(path/f"{a}_vs_A.json",{k:[parent_config.get(k),actual.get(k)] for k in sorted(set(parent_config)|set(actual))
                                    if actual.get(k)!=parent_config.get(k)})
    write(path/"qc.json",dict(checks=qc,source=sources,probe=parent,request=req,entries=identifiers,
                              recovered=recovered,derived=20,replays=frozen["replays"]))
    return dict(archive=seal(path,jobs.values(),f"{f} · 80 个原生评分单元及 20 个 D* · 逐点和贡献还原通过"),
                replays=frozen["replays"],recovered=recovered,cells=identifiers)
