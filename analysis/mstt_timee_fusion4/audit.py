"""Train-only calibration, predeclared validation contrasts and closed-cohort test."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from MSTT.fusion4.protocol import (DAYS, GROUPS, PLAN, ROLES, SEEDS, digest, initial_values, inputs,
                                   mapped_check, opened, product, progress, read, receipt, record,
                                   require, scratch, settings, sha, windows)
from analysis.mstt_timee_as_fusion4 import calibrate, sources
from analysis.mstt_timee_as_fusion4.protocol import maximum, pack
from analysis.mstt_timee_loo_decoupled.kalman_effects import PARAMETERS
from .calibration import solve, certificate
from .metrics import ARMS, NETWORK, details

FOLDS = ("full",*DAYS["validation"])
OLD = list(PARAMETERS["30min"][:3])
TIE = 1e-10


def initial(s,out):
    old_parameters = list(PARAMETERS[s.get("frequency","30min")][:3])
    ident = inputs(s)
    data = windows(s,settings(s,"A"),ident,"train",42)
    record(out/"inputs.json",ident)
    arrays = {}
    for k in ROLES:
        p = scratch(s)/"parents"/(k+".npz")
        qc = read(p.with_suffix(".json"))
        require(sha(p)==qc["sha"],p)
        with np.load(p) as v:
            require(str(v["checkpoint"])==ident["parents"][k]["checkpoint"] and
                    np.array_equal(v["slot"],data.target_slot) and np.array_equal(v["sample"],np.arange(5540))
                    and np.array_equal(v["y"],data.y_raw[:,0]) and np.array_equal(v["x"],data.x_raw[:,-1,:,0])
                    and v["days"].tolist()==DAYS["train"] and int(v["seed"])==42 and
                    digest(v["cls"]>=2)==ident["high_mask"],p)
            if not arrays:
                roads,high = v["road_id"],v["cls"]>=2
            require(np.array_equal(v["road_id"],roads),k)
            arrays[k] = v[k][...,0,0].astype(float)
        for path in (p,p.with_suffix(".json")):
            shutil.copyfile(path,out/path.name)
            require(sha(path)==sha(out/path.name),path)
    x,y = data.x_raw[:,-1,:,0].astype(float),data.y_raw[:,0,:,0].astype(float)
    require(y.sum()>0 and x.size==7789240 and np.all((x>=0)&(x<=y)),"c denominator")
    c = float((y-x).sum()/y.sum())
    all_x,all_y = 0.,0.
    for i,day in enumerate(DAYS["train"]):
        with np.load(dr.sequence_targets_dir()/"train"/(day+".npz")) as a:
            full = a["full_raw"][...,0].astype(float)
            require(np.array_equal(full[11:],y[i*277:(i+1)*277]),day)
            all_y += full.sum()
        all_x += data.x_raw[277*i,:11,:,0].sum(dtype=float)+x[i*277:(i+1)*277].sum()
    p = (arrays["T"]+np.where(high,arrays["H"],arrays["L"]))/2
    r = arrays["R"]
    kernel = calibrate.kernel(scratch(s))
    progress("all",phase="training LAD",c=c)
    fit = solve(p,r,x,y,c,certify=True)
    # Old parameters are read only after the training-only solution is fixed.
    original_c,k,w = old_parameters
    old = [float(abs((1-w)*p+w*(r+k*(x-(1-v)*r))-y).mean()) for v in (original_c,c)]
    require(fit["mae"]<=old[1]+TIE,"old feasible")
    pack(out/"calibration.npz",P=p,R=r,X=x,Y=y,high=high,road_id=roads)
    record(out/"initial.json",dict(batch=s["batch"],input_sha=s["input_sha"],parents=ident["parents"],
           n=x.size,dates=DAYS["train"],slots=[11,287],seed=42,numerator=(y-x).sum(),denominator=y.sum(),c=c,
           all_slots=dict(c=1-all_x/all_y,X=all_x,Y=all_y),old=old_parameters,old_mae=old,c_delta=c-original_c,fit=fit,
           fp32=np.float32(fit["gains"]).tolist(),cast_error=(np.float32(fit["gains"])-np.array(fit["gains"])).tolist(),
           kernel=kernel,utc=idx.timestamp()))


def prepare_test(s):
    opened(s)
    record(scratch(s)/"test_mapping.json",mapped_check(s,inputs(s),"test"))


def old_coefficients(freq="30min"):
    plan = read(PLAN.with_name("timee_high703_coop.json"))
    path = ar.cpu_root()/ar.RESULTS/"audits/mstt_timee_as_fusion4"/plan["as_seal"]
    params = sources.parameters()
    old = list(PARAMETERS[freq][:3])
    require(sha(path/"freeze.json")==plan["as_sha256"]==read(path/"opening.json")["sha256"]
            and read(path/"freeze.json")["parameters"]==params and params["kalman"][freq]==old,"old pins")
    fits = read(path/"freeze.json")["fits"][freq]
    beta = [fits[f"b{i}"]["full"]["t"] for i in (0,1)]
    require(beta[0]==0. and abs(beta[1]-{"30min":.9315751050991276,"1h":.989096912,
            "2h":1.,"day":1.}[freq])<1e-9 and 0<=fits["aH"]["full"]["t"]<=1,"R2")
    return dict(alpha=fits["aH"]["full"]["t"],beta=beta,kalman=old,path=str(path.relative_to(ar.cpu_root())),
                sha256=plan["as_sha256"],prior=params)


def matched(s,out):
    from MSTT.coop.training import saved
    roots = {g:product(s,g+"_training") for g in GROUPS}
    histories = {g:[read(p/"epoch_zero.json"),*read(p/"training_history.json")] for g,p in roots.items()}
    checks = {}
    for e in range(11):
        rows = {g:h[e] for g,h in histories.items()}
        row = dict(metrics={g:[r["I"],r["J"],r["gains"]] for g,r in rows.items()})
        if not e:
            require(len({r["I"] for r in rows.values()})==1,"origin across groups")
        else:
            require(len({r["order"] for r in rows.values()})==1 and all(
                len({rows[g]["rng"][k] for g in groups})==1 for k,groups in
                (("T","CD"),("R","CD"),("L",GROUPS),("H",GROUPS))),"random streams")
            ck = [saved(roots[g]/f"epochs/joint_{e}.pt") for g in "CD"]
            for k in "TR":
                row[k] = dict(max_weight=max(float(abs(v.double()-ck[1]["models"][k][name].double()).max())
                               for name,v in ck[0]["models"][k].items() if v.numel()),
                               same=rows["C"]["states"][k]==rows["D"]["states"][k],prediction=0.)
            if e==1:
                probes = {g:read(p/"monitoring/probe_1.json") for g,p in roots.items()}
                for k in "HL":
                    for field in ("P","Q","component_hash"):
                        require(len({ar.identifier(v["modules"][k][field]) for v in probes.values()})==1,(k,field))
                require(len({ar.identifier([v["loss"]["scalar"],v["loss"]["F"]]) for v in probes.values()})==1,"step 1")
                row["first"] = probes["A"]["loss"]["scalar"]
        for seed in SEEDS:
            ref = {}
            for g in ("CD" if e else GROUPS):
                with np.load(roots[g]/f"epochs/{e:02d}/seed_{seed}.npz") as data:
                    for k in ("TR" if e else ROLES):
                        val = data[k]
                        dist = float(abs(val-ref.setdefault(k,val)).max())
                        if e:
                            row[k]["prediction"] = max(row[k]["prediction"],dist)
                        require(dist==0.,(g,e,k,dist))
        if e:
            require(all(row[k]["same"] and row[k]["max_weight"]==0 for k in "TR"),row)
        checks[e] = row
        record(out/"matched.json",checks)
        progress("all",phase="matched",epoch=e)
    return histories


def load(s,split,arms=ARMS):
    if split=="test":
        opened(s)
    ident = inputs(s)
    cfg = settings(s,"A")
    sets = [windows(s,cfg,ident,split,i) for i in SEEDS]
    x = np.concatenate([d.x_raw[:,-1,:,0] for d in sets]).astype(float)
    y4 = np.concatenate([d.y_raw[:,0] for d in sets])
    y = y4[...,0].astype(float)
    slots = np.concatenate([d.target_slot for d in sets])
    require(all(np.array_equal(sets[0].y_raw,d.y_raw) for d in sets),"five draws share truth")
    data,proof = {},{}
    for g in arms:
        root = product(s,(g if g!="0" else "A")+"_training")
        epoch = read(root/"selection.json")["epochs"]["I"] if g!="0" else 0
        if split=="validation":
            folder = root/f"epochs/{epoch:02d}"
        else:
            folder = product(s,g+"_test" if g!="0" else "origin")
        pieces = []
        for seed,d in zip(SEEDS,sets):
            with np.load(folder/f"seed_{seed}.npz") as v:
                if not pieces and not data:
                    cls,roads = v["cls"],v["road_id"]
                    from MSTT.data.road_flow_classes import resolve_softmix_classes
                    t = resolve_softmix_classes(cfg.copy())
                    require(t["road_ids"]==roads.tolist() and np.array_equal(t["road_class_id"],cls)
                            and len(set(roads))==1406,"UID")
                require(int(v["epoch"])==epoch and int(v["seed"])==seed and str(v["batch"])==s.get("source_batch",s["batch"])
                        and str(v["split"])==split and v["days"].tolist()==DAYS[split] and
                        np.array_equal(v["sample"],np.arange(len(d))) and np.array_equal(v["cls"],cls)
                        and np.array_equal(v["road_id"],roads) and np.array_equal(v["slot"],d.target_slot)
                        and np.array_equal(v["x"],d.x_raw[:,-1,:,0]) and np.array_equal(v["y"],d.y_raw[:,0])
                        and np.array_equal(v["dow"],d.day_index) and np.array_equal(v["rest"],d.day_type),folder)
                a = {k:v[k] for k in ROLES}
                require(all(t.shape==(len(d),1406,2,4) and np.isfinite(t).all() for t in a.values()),g)
                pieces.append(a)
                proof[g+str(seed)] = dict(seed=seed,epoch=epoch,X=digest(v["x"]),Y=digest(v["y"]),
                                         road=digest(roads),slots=digest(d.target_slot),gains=v["gains"].tolist())
                if g=="0":
                    for k in ROLES:
                        ref = ident["parents"][k]
                        pair,target,dow = sources.raw_seed(Path(ref["file"]).parent,ref["checkpoint"],split,seed)
                        require(np.array_equal(target,v["y"]) and np.array_equal(dow,d.day_index),k)
                        proof[g+str(seed)][k] = maximum(pair.astype(float)-a[k],2e-4,k)
        data[g] = {k:np.concatenate([a[k] for a in pieces]) for k in ROLES}
        progress("all",phase="aligned",split=split,group=g)
    return data,x,y,cls,roads,slots,proof


def endpoints(state,high,omit=False,alpha=.5):
    t,r,h,l = (state[k][...,0,0].astype(float) for k in ROLES)
    p = t+alpha*(np.where(high,h,t if omit else l)-t)
    return p,r


def validate_fits(s,out,data,x,y,cls,c,*,models="03ABCD",scopes=NETWORK,threads=10):
    calibrate.kernel(scratch(s))
    high = cls>=2
    days = np.tile(np.repeat(DAYS["validation"],277),len(SEEDS))
    fits = {}
    for g in models:
        p,r = endpoints(data["0" if g=="3" else g],high,g=="3")
        def fit_one(label):
            scope,fold = label
            axis = {"U":slice(None),"H":high,"L":~high}[scope]
            ix = days!=fold
            z = solve(*(v[ix][:,axis] for v in (p,r,x,y)),c,certify=fold=="full")
            z.update(dates=[d for d in DAYS["validation"] if d!=fold],fold=fold,scope=scope,seeds=SEEDS)
            if fold!="full":
                K,w = z["gains"]
                a,b,u,t = (v[~ix][:,axis] for v in (p,r,x,y))
                z["held"] = float(abs((1-w)*a+w*(b+K*(u-(1-c)*b))-t).mean())
            return z
        labels = [(scope,fold) for scope in scopes for fold in FOLDS]
        fits[g] = {k:{} for k in scopes}
        with ThreadPoolExecutor(max_workers=threads) as pool:
            for (scope,fold),row in zip(labels,pool.map(fit_one,labels)):
                fits[g][scope][fold] = row
                progress("all",phase="LAD",group=g,scope=scope,fold=fold,gains=row["gains"])
        record(out/("fit_"+g+".json"),fits[g])
    return fits


def variants(z):
    # name, model, parent substitutions, no low expert, scalar source, first-stage weight
    yield "T_old","0","",True,"old",0.
    yield "old","0","",False,"old",.5
    yield "3_old","0","",True,"old",.5
    yield "3_alpha","0","",True,"old",z["historical"]["alpha"]
    for g in "03ABCD":
        model = "0" if g=="3" else g
        yield g,model,"",g=="3",model,.5
        for tag in ("cal","split"):
            yield g+"_"+tag,model,"",g=="3",tag+g,.5
        if g in GROUPS:
            yield g+"_init",g,"",False,"0",.5
            yield g+"_parent","0","",False,g,.5
            yield g+"_omit",g,"",True,g,.5
            for fields in ("T","R","H","L","TR","HL"):
                yield g+"_back"+fields,g,fields,False,g,.5


def gains(z,source,high):
    if source=="old":
        return OLD
    if source in ARMS:
        return z["c"],*z["gains"][source]
    fits = z["fits"][source[-1]]
    if source.startswith("cal"):
        return z["c"],*fits["U"]["full"]["gains"]
    return z["c"],*(np.where(high,b,a) for a,b in zip(fits["L"]["full"]["gains"],fits["H"]["full"]["gains"]))


def block_values(err,split):
    a = abs(err).reshape(5,len(DAYS[split]),277,1406)
    return a.mean((2,3)).T


def analyze(s,out,split,z,loaded):
    data,x,y,cls,roads,slots,proof = loaded
    high = cls>=2
    beta = z["historical"]["beta"]
    shrink = np.where((x==0)&~high,np.take(beta,np.minimum(cls,1)),1.)
    record(out/"alignment.json",proof)
    pack(out/"axes.npz",x=x,y=y,cls=cls,road_id=roads,slot=slots,days=DAYS[split],seeds=SEEDS)
    blocks,scope,metrics = {},{},{}
    for g in ARMS:
        require(all(proof[g+str(i)]["gains"]==z["gains"][g] for i in SEEDS),g)
        progress("all",phase="slices",group=g,split=split)
        metrics[g] = details(out,g,data[g],z["gains"][g],x,y,cls,slots,z["c"],beta)
        record(out/(g+"_metrics.json"),metrics[g])
        for k,a in data[g].items():
            blocks[g+"_"+k] = block_values(a[...,0,0]-y,split)
    for name,g,swap,omit,src,alpha in variants(z):
        a = {k:data["0" if k in swap else g][k] for k in ROLES}
        p,r = endpoints(a,high,omit,alpha)
        c,K,w = gains(z,src,high)
        h = r+K*(x-(1-c)*r)
        q = (1-w)*p+w*h
        if name in ARMS or name=="3":
            blocks[name+"_P"] = block_values(p-y,split)
            blocks[name+"_corr"] = block_values(h-y,split)
        for postfix,pred in (("",q),("_R2",q*shrink),("_bound",np.maximum(x,q*shrink)),("_Qbound",np.maximum(x,q))):
            key = name+postfix
            err = pred-y
            blocks[key] = block_values(err,split)
            scope[key] = [float(abs(err[:,ix]).mean()) for ix in (~high,high)]
            require(abs(np.mean(scope[key])-blocks[key].mean())<TIE,key)
            if name in ARMS and postfix in ("","_R2","_bound"):
                method = {"":"Q","_R2":"R2","_bound":"bound"}[postfix]
                require(abs(metrics[name]["metrics"][method]["U"]["mae"]-blocks[key].mean())<TIE,key)
        if name in ARMS:
            progress("all",phase="counterfactuals",split=split,group=name)
    anchors = ({"0_T":2.11649028,"0_R":2.29228,"0_P":2.08892067,"T_old":2.09726837,"old":2.08497339}
               if split=="validation" else {"0_T":2.44338325,"0_R":2.61902,"0_P":2.40114174,"T_old":2.40550920,
               "old":2.38235455,"3_P":2.40822707,"3_old":2.38672179,"3_old_R2":2.37928690,"3_alpha_R2":2.38051659})
    for key,ref in anchors.items():
        require(abs(blocks[key].mean()-ref)<2e-5,(key,blocks[key].mean(),ref))
    for g in ARMS:
        if split=="validation":
            p = product(s,(g if g!="0" else "A")+"_training")/("validation.json" if g!="0" else "epoch_zero.json")
        else:
            p = product(s,g+"_test" if g!="0" else "origin")/"test.json"
        require(abs(blocks[g].mean()-read(p)["I"])<TIE and
                abs(blocks[g].mean(0).std(ddof=1)-read(p)["I_std"])<TIE,p)
    pack(out/"blocks.npz",**blocks)
    record(out/"scope.json",scope)
    record(out/"anchors.json",anchors)
    record(out/"pairs.json",pairs(blocks,split))
    return {k:float(v.mean()) for k,v in blocks.items()}


def paired(a,b,split):
    delta = a-b
    worst = np.unravel_index(delta.argmin(),delta.shape)
    vals = [np.delete(delta,i,axis=0).mean() for i in range(len(delta))]
    ans = dict(mean=delta.mean(),relative=delta.mean()/a.mean() if a.mean()!=0 else None,
               count=[int(t.sum()) for t in (delta>TIE,abs(delta)<=TIE,delta<-TIE)],
               worst=[DAYS[split][worst[0]],SEEDS[worst[1]],delta.min()],days=delta.mean(1).tolist(),
               draws=delta.mean(0).tolist(),loo=vals,span=[min(vals),max(vals)])
    if split=="test":
        ans.update(drop28=vals[2],drop2829=delta[[0,1,4]].mean())
    return ans


def pairs(blocks,split):
    results = {}
    for suffix in ("","_R2","_bound","_Qbound"):
        a,b,c,d = [blocks[k+suffix] for k in GROUPS]
        comparisons = [("base",(a+b)/2,(c+d)/2),("supervision",(a+c)/2,(b+d)/2),
                       ("interaction",(a+d),(b+c))]
        contrasts = [("A","C"),("B","D"),("A","B"),("C","D"),("0","0_cal"),("3_cal","0_cal"),
                     ("3_old","0"),("3_old","3_cal"),("3_alpha","0_cal")]
        for g in ARMS:
            contrasts += [(g+"_cal",g+"_split"),(g,g+"_cal")]
            if g!="0":
                contrasts.extend((h,g) for h in ("0","0_cal","3_old","3_alpha","3_cal",g+"_init",g+"_parent",
                                 g+"_omit",*(g+"_back"+k for k in ("T","R","L","H","TR","HL"))))
        comparisons.extend((u+"-"+v,blocks[u+suffix],blocks[v+suffix]) for u,v in contrasts)
        for label,u,v in comparisons:
            results[label+suffix] = paired(u,v,split)
    return results

def seal(s,out):
    init = initial_values(s)
    hist = matched(s,out)
    selected = {g:read(product(s,g+"_training")/"selection.json") for g in GROUPS}
    gain = {g:hist[g][v["epochs"]["I"]]["gains"] for g,v in selected.items()}
    gain["0"] = init["fp32"]
    loaded = load(s,"validation")
    data,x,y,cls = loaded[:4]
    fits = validate_fits(s,out,data,x,y,cls,init["c"])
    z = dict(batch=s["batch"],jobs=s["jobs"],plan=s["plan"],code=s["code"],input_sha=s["input_sha"],
             initial=receipt("initial"),gains=gain,c=init["c"],fits=fits,historical=old_coefficients(),
             selected=selected,verified={k:receipt(k) for g in GROUPS for k in (g+"_training",g+"_validation")},
             comparison="reference minus candidate on all day x seed blocks; lower bound symmetric; tie 1e-10",
             dates=DAYS,seeds=SEEDS,matched=sha(out/"matched.json"))
    z["methods"] = list(variants(z))
    z["validation"] = val = analyze(s,out,"validation",z,loaded)
    z["rank"] = sorted(GROUPS,key=lambda g:(val[g],g))
    z["fallback"] = sorted(ARMS,key=lambda g:(val[g],g))
    z["simple"] = {suffix:min(("3_old","3_cal","3_alpha","3","3_split"),key=lambda k:val[k+suffix])
                   for suffix in ("","_R2")}
    z.update(utc=idx.timestamp(),pairs=sha(out/"pairs.json"),blocks=sha(out/"blocks.npz"))
    record(out/"freeze.json",z)
    frozen = read(out/"freeze.json")
    require(frozen["selected"]==selected and frozen["rank"]==z["rank"] and len(frozen["fits"])==6
            and frozen["matched"]==sha(out/"matched.json") and frozen["blocks"]==sha(out/"blocks.npz"),"freeze")
    record(out/"opening.json",dict(batch=s["batch"],utc=idx.timestamp(),sha256=sha(out/"freeze.json")))


def score(s,out):
    z = opened(s)
    require([list(v) for v in variants(z)]==z["methods"],"methods drift")
    record(out/"test_mapping.json",read(scratch(s)/"test_mapping.json"))
    results = analyze(s,out,"test",z,load(s,"test"))
    record(out/"results.json",results)


def replay_fits(z,p,r,x,y,cls,group,scopes=NETWORK):
    days = np.tile(np.repeat(DAYS["validation"],277),5)
    result = {}
    for key,axis in zip(NETWORK,(slice(None),cls<2,cls>=2)):
        if key not in scopes:
            continue
        for fold,fit in z["fits"][group][key].items():
            k,w = fit["gains"]
            ix = days!=fold
            pred = p+w*(r-p)+w*k*(x-(1-z["c"])*r)
            err = abs(pred-y)[:,axis]
            require(fit["n"]==err[ix].size and abs(err[ix].mean()-fit["mae"])<TIE and
                    (fold=="full" or abs(err[~ix].mean()-fit["held"])<TIE),"fold held")
            # Independent optimality check from affine sign lower bounds.
            proof = certificate(*(v[ix][:,axis].ravel() for v in (p,r,x,y)),z["c"],[k,w])
            require(-TIE<=proof["gap"]<=TIE,(group,key,fold,proof["gap"]))
            result[key+fold] = proof
    return result


def review(s,out):
    """Reread the official point arrays. Do not call the training or analysis fusion path."""
    z = opened(s)
    init = initial_values(s)
    with np.load(product(s,"initial")/"calibration.npz") as v:
        x,y = v["X"],v["Y"]
        c = 1-x.sum()/y.sum()
        require(abs(c-z["c"])<TIE,"coverage")
        parent = {}
        for k in ROLES:
            with np.load(product(s,"initial")/(k+".npz")) as a:
                parent[k] = a[k][...,0,0].astype(float)
        t = parent["T"]
        p = t+(np.where(v["high"],parent["H"],parent["L"])-t)*.5
        r = parent["R"]
        K,w = init["fit"]["gains"]
        require(np.array_equal(p,v["P"]) and np.array_equal(r,v["R"]) and
                abs(abs((1-w)*p+w*r+w*K*(x-(1-c)*r)-y).mean()-init["fit"]["mae"])<TIE,"training fit")
        proof = certificate(p,r,x,y,c,[K,w])
        require(abs(proof["gap"])<=TIE,"train dual")
        record(out/"training_dual.json",proof)
    summary = {}
    for split,stage in (("validation","seal"),("test","score")):
        path = product(s,stage)
        data,x,y,cls,roads,slots,keys = load(s,split)
        with np.load(path/"blocks.npz") as b:
            blocks = {k:b[k] for k in b.files}
        require(keys==read(path/"alignment.json"),"identity reread")
        scope = read(path/"scope.json")
        checked = {}
        simple = np.zeros_like(x)
        for i in (0,1):
            simple[(cls==i)&(x==0)] = 1-z["historical"]["beta"][i]
        def verify(key,p):
            point = abs(p-y)
            mat = np.array([[a.mean() for a in np.split(seed,len(DAYS[split]))] for seed in np.split(point,5)]).T
            err = float(abs(mat-blocks[key]).max())
            require(err<TIE and abs(mat.mean()-point.mean())<TIE,key)
            if key in scope:
                require(max(abs(a-point[:,axis].mean()) for a,axis in zip(scope[key],(cls<2,cls>=2)))<TIE,key)
            checked[key] = err
        for g in ARMS:
            for k in ROLES:
                verify(g+"_"+k,data[g][k][...,0,0].astype(float))
        for name,g,swap,omit,src,alpha in z["methods"]:
            t,r,h,l = [data["0" if k in swap else g][k][...,0,0].astype(float) for k in "TRHL"]
            p = (1-alpha)*t+alpha*np.where(cls<2,t if omit else l,h)
            if src=="old":
                c,k,w = z["historical"]["kalman"]
            elif src in ARMS:
                c,k,w = z["c"],*z["gains"][src]
            else:
                c = z["c"]
                f = z["fits"][src[-1]]
                if src.startswith("split"):
                    k,w = [np.select([cls<2,cls>=2],[a,b]) for a,b in
                           zip(f["L"]["full"]["gains"],f["H"]["full"]["gains"])]
                else:
                    k,w = f["U"]["full"]["gains"]
            prior = (1-k*(1-c))*r+k*x
            q = p+w*(r-p)+w*k*(x-(1-c)*r)
            require(abs(q-((1-w)*p+w*prior)).max()<TIE,name)
            r2 = q-simple*q
            for suffix,a in (("",q),("_R2",r2),("_bound",np.where(r2<x,x,r2)),("_Qbound",np.where(q<x,x,q))):
                verify(name+suffix,a)
            if name in "03ABCD":
                verify(name+"_P",p)
                verify(name+"_corr",prior)
                if split=="validation":
                    record(out/("dual_"+name+".json"),replay_fits(z,p,r,x,y,cls,name))
                progress("all",phase="independent",split=split,group=name)
            if name in ARMS:
                tables = read(path/(name+"_metrics.json"))
                for method,a in (("T",t),("R",r),("P",p),("Q",q),("R2",r2),("corr",prior),("bound",np.maximum(x,r2))):
                    cells = tables["metrics"][method]
                    for i in range(4):
                        mask = cls==i
                        cell = cells["C"+str(i)]
                        residual = (a-y)[:,mask]
                        require(residual.size==cell["n"] and abs(residual.mean()-cell["bias"])<TIE and
                                abs(abs(residual).sum()/y.size-cell["contribution"])<TIE,(name,method,i))
        require(set(checked)==set(blocks),"unverified block")
        expected = z["validation"] if split=="validation" else read(path/"results.json")
        require(all(abs(blocks[k].mean()-v)<TIE for k,v in expected.items()),split)
        summary[split] = dict(n=y.size,blocks=len(DAYS[split])*5,methods=len(checked),max=max(checked.values()),
                              checks=checked)
    record(out/"acceptance.json",summary)
