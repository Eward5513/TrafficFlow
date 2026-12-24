"""Validation-only fitting, immutable cohort opening, joint comparisons and independent reread."""
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from MSTT.coop.delivery import verify_pair
from MSTT.coop.protocol import (DAYS, SEEDS, inputs, opened, product, progress, read, receipt, record,
                                require, scratch, settings, sha, windows, work)
from MSTT.frozen.protocol import digest
from MSTT.data.road_flow_classes import resolve_softmix_classes
from MSTT.time_calendar import load_calendar
from analysis.mstt_timee_as_fusion4 import sources as old, calibrate
from analysis.mstt_timee_as_fusion4.protocol import SLOTS, keys, maximum, pack
from analysis.mstt_timee_loo_decoupled.kalman_effects import PARAMETERS
from .metrics import summarize, independent, ARMS


def as_seal(s):
    p = ar.cpu_root()/ar.RESULTS/"audits/mstt_timee_as_fusion4"/s["plan"]["as_seal"]
    require(sha(p/"freeze.json")==s["plan"]["as_sha256"],p)
    return p


def prepare_test(s):
    opened(s)
    ident = inputs(s)
    for seed in SEEDS:
        progress("all", phase="post-opening cache", seed=seed)
        windows(s,settings(s,"D"),ident,"test",seed)


def load(s,split,reread=False):
    z = opened(s) if split=="test" else None
    require(split=="validation" or z,split)
    ident = inputs(s)
    base = dr.output_root()
    table = resolve_softmix_classes(dict(dataset_id=s["plan"]["dataset_id"]))
    cls = table["road_class_id"]
    roads = np.array(table["road_ids"])
    cal = load_calendar()
    require(roads.dtype.kind=="U" and len(set(roads))==1406 and digest(cls>=2)==ident["high_mask"], "roads")
    oldref = ident["refs"]["S_validation" if split=="validation" else "S_replay"]
    root = ar.verify(oldref)
    blocks,truth,qc = {},{},{}
    selections = {}
    folders = {}
    for g,j in s["jobs"].items():
        name = g+"_"+split
        folder = folders[g] = ar.verify(receipt(name))
        proof = read(folder/"manifest.json")
        sel = selections[g] = proof["selection"]
        require(folder==product(s,name) and proof["job"]==j and proof["split"]==split
                and proof["parents"]==ident["parents"] and (not z or sel==z["selected"][g]),name)
        with np.load(folder/"network.npz") as a:
            require(np.array_equal(a["road_id"],roads) and np.array_equal(a["cls"],cls),g)
    for seed in SEEDS:
        baseline = {}
        for k,ref in ident["parents"].items():
            folder = base/ref["path"]
            rel = f"predictions/seed_{seed}/{split}.npz"
            rec = ident["refs"]["E" if k=="T" else "S_training"]
            require(sha(base/rec["receipt"])==rec["sha256"] and
                    sha(folder/rel)==read(base/rec["receipt"])["files"][rel]["sha256"],rel)
            baseline[k] = old.raw_seed(folder,ref["checkpoint"],split,seed)
        direct = {}
        if reread:
            for g in "ABCDE":
                p = product(s,g+"_training")
                require(read(p/"selection.json")==selections[g],g)
                with np.load(p/"predictions"/split/f"seed_{seed}.npz") as a:
                    require(str(a["checkpoint"])==selections[g]["checkpoints"]["I"] and
                            np.array_equal(a["road_id"],roads),g)
                    direct[g] = {k:a[k] for k in ("T","S","x","y","sample","slot","dow","rest")}
        for i,day in enumerate(DAYS[split]):
            pos = (day,seed)
            sl = slice(277*i,277*i+277)
            with np.load(root/split/str(seed)/(day+".npz")) as a:
                require(str(a["day"])==day and int(a["seed"])==seed and str(a["split"])==split
                        and str(a["run"])==s["plan"]["S"][1] and np.array_equal(a["slot"],SLOTS)
                        and np.array_equal(a["sample"],np.arange(sl.start,sl.stop))
                        and np.all(a["rest"]==int(cal[day]["arranged_rest"]))
                        and np.all(a["dow"]%7==int(cal[day]["dow"])),pos)
                common = {k:a[k] for k in ("x","y","sample","slot","dow","rest")}
                x,y = common["x"],common["y"]
                require(x.shape==(277,1406) and y.shape==(277,1406,4) and np.all((x>=0)&(x<=y[...,0]))
                        and np.isfinite(y).all() and np.isfinite(x).all() and np.all(x==np.floor(x))
                        and truth.setdefault(day,digest(y))==digest(y),pos)
                v = dict(x=x.astype(float),y=y)
                checks = {}
                for k,name in (("T","E"),("S","F")):
                    pair,target,dow = baseline[k]
                    require(np.array_equal(target[sl],y) and np.array_equal(dow[sl],common["dow"]),pos)
                    checks[k] = maximum(pair[sl].astype(float)-a[name],2e-4,name)
                    v[k+"0"] = pair[sl]
                v["E"] = v["T0"]
            for g,folder in folders.items():
                with np.load(folder/str(seed)/(day+".npz")) as a:
                    require(len(a.files)==len(set(a.files)) and str(a["run"])==s["jobs"][g]["run_id"]
                            and str(a["day"])==day and int(a["seed"])==seed and str(a["split"])==split
                            and int(a["epoch"])==selections[g]["epochs"]["I"]
                            and str(a["checkpoint"])==selections[g]["checkpoints"]["I"]
                            and all(np.array_equal(a[k],u) for k,u in common.items()),(g,pos))
                    if reread:
                        require(all(np.array_equal(a[k],u[sl]) for k,u in direct[g].items()),(pos,g))
                    for k in "TS":
                        p = v[k+g] = a[k]
                        require(p.shape==(277,1406,2,4) and np.isfinite(p).all(), (g,pos))
            checks["B"] = maximum(v["TB"].astype(float)-v["T0"],2e-4,"B")
            require(pos not in blocks,pos)
            blocks[pos] = v
            qc[day+"_"+str(seed)] = dict(checks=checks, x=digest(x), y=digest(y), first=sl.start, last=sl.stop-1)
        progress("all",phase="pairs",split=split,reread=reread,seed=seed)
    require(set(blocks)==set(keys(split)) and len(qc)==len(keys(split)),split)
    return blocks,cls,roads,qc


def matched(s):
    from MSTT.coop.training import saved
    import torch
    paths = {g:work(j) for g,j in s["jobs"].items()}
    rows = {g:[read(p/"epoch_zero.json"),*read(p/"training_history.json")] for g,p in paths.items()}
    same = {}
    for e in range(11):
        if e:
            for k,groups in (("order","ABCDE"),("rng","ACDE")):
                require(all(rows[g][e][k]==rows["A"][e][k] for g in groups),(e,k))
            require(rows["B"][e]["rng"]["S"]==rows["A"][e]["rng"]["S"],e)
        vectors = {}
        for g in "ADE":
            if not e:
                p = inputs(s)["parents"]["T"]["file"]
                params = saved(p)["model_state_dict"]
            else:
                params = saved(paths[g]/f"epochs/pair_{e}.pt")["models"]["T"]
            names = inputs(s)["parameters"]
            vectors[g] = torch.cat([params[k].flatten().double() for k in sorted(names)])
        metrics = {g:np.mean([a["metrics"]["T"]["I"] for a in rows[g][e]["draws"]]) for g in "ADE"}
        diffs = {}
        for a,b in ("AE","AD","DE"):
            delta = vectors[a]-vectors[b]
            diffs[a+b] = dict(relative=float(delta.norm()/vectors[a].norm()),max=float(delta.abs().max()),
                              exact=torch.equal(vectors[a],vectors[b]))
        same[str(e)] = dict(T=metrics,parameters=diffs,displacement={g:rows[g][e].get("displacement",{}) for g in "ADE"})
        if e not in {0,1,5,10,read(paths["E"]/"selection.json")["epochs"]["I"]}:
            continue
        distances,splice = [],[]
        high = resolve_softmix_classes(dict(dataset_id=s["plan"]["dataset_id"]))["road_class_id"]>=2
        for seed in SEEDS:
            values = {}
            for g in "ADE":
                name = f"monitoring/epoch_{e:02d}/seed_{seed}.npz"
                require(sha(paths[g]/name)==rows[g][e]["files"][name],name)
                with np.load(paths[g]/name) as v:
                    values[g] = v["T"].astype(float)
                    if g=="E":
                        expert = v["S"].astype(float)
            with np.load(paths["E"]/f"predictions/validation/seed_{seed}.npz") as v:
                y = v["y"][...,0]
            distances.append([abs(values[a]-values[b]).mean() for a,b in ("AE","AD","DE")])
            def mix(g):
                p = values[g].copy()
                p[:,high] = .5*(p[:,high]+expert[:,high])
                return p
            a,b = mix("A"),mix("E")
            splice.append([abs(p-y).mean() for p in (a,b)]+[abs(a-b).mean(),abs(a-b).max()])
        same[str(e)].update(distance=np.mean(distances,0).tolist(),splice=np.mean(splice,0).tolist(),
                            splice_draws=splice)
        require(abs(same[str(e)]["splice"][1]-rows["E"][e]["I"])<1e-10,e)
    return same


def seal(s,out):
    ident = inputs(s)
    selected = {g:verify_pair(work(j),j) for g,j in s["jobs"].items()}
    matched_rows = matched(s)
    record(out/"matched.json",matched_rows)
    record(out/"inputs.json",ident)
    blocks,cls,roads,qc = load(s,"validation")
    pack(out/"network.npz",road_id=roads,cls=cls)
    fits = {}
    kernel = calibrate.kernel(scratch(s))
    for g in ARMS:
        pairs = {key:dict(E=v["T"+g],S=v["S"+g],y=v["y"]) for key,v in blocks.items()}
        fits[g] = calibrate.fit_scope("aH",calibrate.domain(pairs,cls,"aH"))
        require(fits[g]["full"]["n"]==3894620,g)
        progress("all",phase="validation fit",group=g,alpha=fits[g]["full"]["t"])
    params = old.parameters()
    coeff = list(PARAMETERS["30min"][:3])
    origin = read(as_seal(s)/"freeze.json")
    require(params==origin["parameters"] and coeff==params["kalman"]["30min"]
            and abs(fits["0"]["full"]["t"]-.422079333)<2e-5, "prior")
    beta = [origin["fits"]["30min"][f"b{k}"]["full"]["t"] for k in (0,1)]
    require(beta==[0.,.9315751050991276],beta)
    align = old.priors("30min","validation",blocks,cls,roads)
    trial = calibrate.shrinkage(blocks,cls)
    maximum([trial["b"+str(i)]["full"]["t"]-b for i,b in enumerate(beta)])
    record(out/"sources.json",dict(params=params,align=align,qc=qc,beta_recheck=trial))
    design = dict(batch=s["batch"],jobs=s["jobs"],plan=s["plan"],generation=s["generation"],code=s["code"],
                  selected=selected,validation={g:receipt(g+"_validation") for g in selected},parents=ident["parents"],
                  input_sha=s["input_sha"],sources=sha(out/"sources.json"),matched=sha(out/"matched.json"),
                  dates=DAYS,seeds=SEEDS,lr=s["lr"],fits=fits,kernel=kernel,kalman=coeff,beta=beta,
                  report="EQ direct and EQ K R2 vs 0 and A. FIX sensitivity. Swaps on H. No test ranking.",
                  files={str(p.relative_to(dr.code_root())):sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    scores = summarize(blocks,cls,roads,"validation",design,out)
    for g in selected:
        require(abs(scores[g+".EQ.direct"]-read(work(s["jobs"][g])/"validation.json")["I"])<2e-5,g)
    ranking = sorted(ARMS,key=lambda g:(scores[g+".EQ.direct"],g))
    design.update(ranking=ranking,reason="仅按完整验证等权直接流入 MAE 从小到大排序，原点可回退",
                  means=scores,stats=sha(out/"stats.json"),utc=idx.timestamp())
    record(out/"freeze.json",design)
    z = read(out/"freeze.json")
    require(z["ranking"]==ranking and z["selected"]==selected and z["fits"]==fits and z["jobs"]==s["jobs"]
            and z["stats"]==sha(out/"stats.json") and z["sources"]==sha(out/"sources.json")
            and z["input_sha"]==sha(out/"inputs.json") and z["beta"]==beta and z["kalman"]==coeff,"seal reread")
    record(out/"opening.json",dict(batch=s["batch"],utc=idx.timestamp(),sha256=sha(out/"freeze.json")))


def score(s,out):
    z = opened(s)
    blocks,cls,roads,qc = load(s,"test")
    align = old.priors("30min","test",blocks,cls,roads,seal=as_seal(s))
    values = summarize(blocks,cls,roads,"test",z,out)
    for g in s["jobs"]:
        require(abs(values[g+".EQ.direct"]-read(product(s,g+"_training")/"test.json")["I"])<2e-5,g)
    original = {"T.direct":2.443383252,"T.K":2.405509202,"EQ.direct":2.40822707,"EQ.K":2.38672179,
                "FIX.direct":2.409797553,"FIX.K":2.387951471,"FIX.R2":2.380516586}
    residuals = {k:values["0."+k]-v for k,v in original.items()}
    maximum(list(residuals.values()),2e-5)
    record(out/"qc.json",dict(passed=True,keys=qc,prior=align,reference=residuals,
           inferred_difference=values["0.EQ.R2"]-2.37928691,stats=sha(out/"stats.json"),means=values))


def review(s,out):
    z = opened(s)
    results = {}
    for split,name in (("validation","seal"),("test","score")):
        blocks,cls,roads,qc = load(s,split,True)
        align = old.priors("30min",split,blocks,cls,roads,seal=as_seal(s),review=True)
        results[split] = independent(blocks,cls,z,split,product(s,name))
        record(out/(split+".json"),dict(checks=qc,prior=align,algebra=results[split]))
        del blocks
    require(s["observed"]<=s["peak"]<=3 and s["first_exit"] and s["observed"]>0,"GPU count")
    for g in s["jobs"]:
        root = product(s,g+"_training")
        require(verify_pair(root,s["jobs"][g])==z["selected"][g] and
                read(dr.output_root()/receipt(g+"_training")["receipt"])["files"]==
                read(scratch(s)/"manifests"/(s["jobs"][g]["run_id"]+".json")),g)
    record(out/"acceptance.json",dict(passed=True,updates=5*3470,selected=z["selected"],checks=results,
           ranking=z["ranking"],observed=s["observed"],reserved=s["peak"],first_exit=s["first_exit"]))
