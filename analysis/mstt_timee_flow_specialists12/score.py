"""Paired physical sums. Reconstruct mixtures from verified pairs and frozen scalars."""
import numpy as np

import experiment_archive as ar
from MSTT.flow_specialists.delivery import check_replay
from MSTT.flow_specialists.protocol import (COUNTS_G, DAYS, FREQ, SEEDS, heartbeat, joint, opening, read,
                                           replay, require, scores, sha, stable, update)
from MSTT.frozen.evaluation import check, pack
from .calibration import K, history, pool
from .design import PARTS, RULES, FOUR
from .points import days, prior

N = 277*1406
SIDES = ("full","oof","test")
GEO = ("n left right left2 right2 product distance under over strict_cover error_E error_T error_P "
       "accuracy cancellation better_n better_gain worse_n worse_gain").split()
CROSS = "n E FIX BK transfer same_q erased_n erased_loss recovered_n recovered_gain".split()
LABELS = "absolute bias negative below gap residual".split()


def weight(freeze,f,name,fold,target):
    cfg = freeze["plan"]["design"][f]
    result = []
    for key in cfg["methods"][name]:
        if key is None:
            result.append(0.)
        elif key=="Aold":
            result.append(freeze["references"]["comparison"][f"{f}/{target}/{key}/{fold}"]["t"])
        else:
            result.append(freeze["fits"][f][target][key][fold]["t"])
    return np.array(result)


def geometry(base, expert, p, y, alpha):
    u,v = base-y,expert-y
    a,b,c = abs(u),abs(v),abs(p-y)
    gain = a-c
    accuracy = alpha*(a-b)
    cancel = (1-alpha)*a+alpha*b-c
    check(gain-accuracy-cancel,1e-10)
    require(cancel.min()>=-1e-10,"linear decomposition")
    fields = (np.ones_like(a),u,v,u*u,v*v,u*v,abs(u-v),(u<0)&(v<0),(u>0)&(v>0),u*v<0,
              a,b,c,accuracy,cancel,gain>0,np.maximum(gain,0),gain<0,np.minimum(gain,0))
    return [x.sum(dtype=float) for x in fields]


def evaluate_class(e,t,y4,x,b,h,lam,a,k,g,covered):
    # Only the last-step inflow is adjusted. Other states remain the corresponding uncorrected mixture.
    y = y4[...,0]
    u,v = e[...,0,0],t[...,0,0]
    step = (1-lam)*(v-u)
    rates = (0,1,.5,a,0,1,.5,a,k)
    rows = []
    channels, residuals, tails, roads, hours = [], [], [], [], []
    parts, predictions, checks = [], [], []
    bins = ([y==0,(y>0)&(x==0),x>0] if g<2 else [x<5,x>=5])
    counts = [int(mask.sum()) for mask in bins]
    require(sum(counts)==y.size==277*COUNTS_G[g], "slice coverage")
    for i,rate in enumerate(rates):
        pair = e+rate*(t-e)
        states = pair[...,0,:]
        residual = states[...,3]-states[...,2]-states[...,0]+states[...,1]
        checks.append(check(residual,1e-3))
        p = states[...,0] if i<4 else b+rate*step
        if i>=4:
            check(p-((1-lam)*states[...,0]+lam*h),1e-10)
        if not covered:
            require(np.array_equal(p,u if i<4 else b), "uncovered road changed")
        predictions.append(p)
        channels.append(abs(pair-y4[...,None,:]).sum((0,1)))
        residuals.append([abs(residual).sum(),abs(residual).max()])
        gap = np.maximum(x-p,0)
        error = abs(p-y)
        check(error-abs(np.maximum(p,x)-y)-gap,1e-10)
        stats = []
        for z in (p,np.maximum(p,x)):
            vals = (abs(z-y),z-y,z<0,z<x,np.maximum(x-z,0),abs(residual+states[...,0]-z))
            stats.append([val.sum(dtype=float) for val in vals])
        rows.append(stats)
        parts.append([[error[m].sum(),(p[m]-y[m]).sum(),(p[m]>y[m]).sum(),(p[m]<y[m]).sum(),
                       abs(np.maximum(x[m],p[m])-y[m]).sum()] for m in bins])
        if i in (0,3,4,7):
            hours.append(np.bincount(np.arange(11,288)//12,weights=error.sum(1),minlength=24))
            roads.append(error.sum(0))
            tails.append(error)
    geo = [geometry(predictions[i],predictions[j],predictions[z],y,rate)
           for i,j,z,rate in ((0,1,3,a),(4,5,7,a),(4,5,8,k))]
    ae,ap,ab,ak = [abs(predictions[i]-y) for i in (0,3,4,7)]
    aq = abs(u+a*step-y)
    erased,recovered = (ae>ab)&(ak>ab),(ae<ab)&(ak<ab)
    cross = [y.size,ae.sum(),ap.sum(),ab.sum(),ak.sum(),aq.sum(),erased.sum(),
             (ak-ab)[erased].sum(),recovered.sum(),(ab-ak)[recovered].sum()]
    return dict(metrics=rows, channels=channels, residuals=residuals, geometry=geo, cross=cross, hours=hours,
                parts=parts, counts=counts, roads=roads, tails=np.stack(tails), checks=checks)


def block(freeze,f,cls,values,h,b,fold,diagnostics):
    cfg = freeze["plan"]["design"][f]
    lam = K[f][2]
    cache, combined, proofs, tails = {},[],{},[]
    # One calculation per endpoint, class and coefficient. Combinations only concatenate disjoint results.
    for name in sorted(cfg["methods"]):
        a,k = [weight(freeze,f,name,fold,t) for t in ("I","K")]
        rows = []
        for g,group in enumerate(cfg["methods"][name]):
            key = (group,g)
            if key not in cache:
                label = cfg["groups"][group][g] if group else "E"
                cut = cls==g
                e,t,y,x = (values[field][:,cut].astype(float) for field in ("E",label,"y","x"))
                result = evaluate_class(e,t,y,x,b[:,cut],h[:,cut],lam,a[g],k[g],g,group is not None)
                proofs[f"{group}/{g}"]=result.pop("checks")
                cache[key]=result
            rows.append(cache[key])
        sums = {key:np.asarray([r[key] for r in rows]) for key in ("metrics","channels","residuals","geometry","cross","hours")}
        sums.update(parts=np.concatenate([r["parts"] for r in rows],axis=1),
                    counts=np.concatenate([r["counts"] for r in rows]),
                    roads=np.concatenate([r["roads"] for r in rows],axis=1))
        combined.append(sums)
        if diagnostics:
            tails.append(np.concatenate([r["tails"] for r in rows],axis=-1))
    table = {key:np.stack([r[key] for r in combined]) for key in combined[0]}
    err = table["metrics"][...,0]
    check((err.sum(1)-table["parts"][...,[0,4]].sum(2))/N,1e-10)
    if f=="30min":
        a,b2,c,d = [err[sorted(cfg["methods"]).index(name)].sum(0)/N for name in FOUR]
        check((a-d)-(a-c)-(c-d),1e-10)
        check((a-d)-(a-b2)-(b2-d),1e-10)
    return table,proofs,tails


def score_frequency(state,f):
    root = scores(state)
    freeze = read(joint(state)/"freeze.json")
    folder = root/"tables"/f
    with np.load(replay(state["jobs"]["Low703-"+f])/"network.npz") as n:
        cls,road=n["cls"],n["road_id"]
    order = np.argsort(cls,kind="stable")
    pack(folder/"network.npz",dict(index=order,road_id=road[order],cls=cls[order]))
    for split in ("validation","test"):
        qc, tables, tails, extras = {}, {}, [], {}
        dest = joint(state) if split=="validation" else root
        aligned = {r["name"]:r["file"] for r in read(dest/(split+"_aligned.json"))}
        for day,seed,v in days(state,f,split,qc):
            heartbeat(f,stage=split,day=day,seed=seed)
            require(sha(dest/"prior"/f/split/str(seed)/(day+".npz"))==aligned[f"{f}/{split}_{day}_{seed}.npz"],day)
            h,b = prior(dest,f,split,day,seed,cls,road,v["x"],v["E"][...,0,0].astype(float),K[f])
            key = (day,seed)
            for side in (("full","oof") if split=="validation" else ("test",)):
                data,checks,tail = block(freeze,f,cls,v,h,b,day if side=="oof" else "full",side=="test")
                tables.setdefault(side,{})[key] = data
                stable(folder/"checks"/side/str(seed)/(day+".json"),checks)
                if side=="test":
                    tails.append(np.asarray(tail))
            extras[key] = {label:np.stack([abs(pair[:,cls==g].astype(float)-v["y"][:,cls==g,None,:]).sum((0,1))
                                           for g in range(4)]) for label,pair in v.items() if label not in ("x","y")}
        stable(folder/(split+"_pairing.json"),qc)
        keys = [(day,seed) for day in DAYS[split] for seed in SEEDS]
        require(len(keys)==len(extras)==len(qc), split)
        if split=="validation":
            require(qc==read(joint(state)/"paired"/(f+".json")), "changed validation")
        names = sorted(freeze["plan"]["design"][f]["methods"])
        for side, rows in tables.items():
            fields = rows[keys[0]]
            arrays = {}
            for field in fields:
                v = np.stack([rows[k][field] for k in keys])
                require(np.isfinite(v).all(),field)
                arrays[field] = v.reshape(len(DAYS[split]),5,*v.shape[1:])
            arrays.update(method=names, rules=RULES, days=DAYS[split], seeds=SEEDS,
                          pure=sorted(extras[keys[0]]),
                          pure_errors=np.array([[extras[k][a] for a in sorted(extras[k])] for k in keys]))
            if side=="test":
                # Exact pooled tails. Each entry uses all 25 blocks.
                bounds = np.cumsum([0,*COUNTS_G])
                slices = [slice(0,1406)]+[slice(bounds[i],bounds[i+1]) for i in range(4)]
                arrays["tails"]=np.array([[np.quantile(np.concatenate([t[m,i,:,sl].ravel() for t in tails]),[.90,.99])
                                             for sl in slices] for m in range(len(names)) for i in range(4)]).reshape(len(names),4,5,2)
            pack(folder/(side+".npz"),arrays)
    return f


def score(state):
    token = opening(state)
    root = scores(state)
    for job in state["jobs"].values():
        check_replay(job,"test")
    alignment = history(state,"test",root)
    require(pool(lambda f:score_frequency(state,f),FREQ)==list(FREQ), "four frequencies")
    values = []
    for f in FREQ:
        with np.load(root/"tables"/f/"test.npz") as z:
            s = z["metrics"][:,:,z["method"].tolist().index("S"),:,:,0,0].sum(2).mean((0,1))/N
            values.append(s[[0,4,3,7]])
    ref = np.mean(values,axis=0)
    anchor = check(ref-[2.411892,2.375751,2.387564,2.364248],2e-5)
    stable(root/"schema.json",dict(block_axes=["day","seed","method"], class_axis="C0..C3 in network.npz order",
        metrics=["class","rule","continuous or max(X,p)",LABELS], unit="physical vehicles / road / 5min, sums",
        geometry=["class","direct transfer recal",GEO], cross=["class",CROSS],
        channels=["class","rule before inflow correction","final/raw","in/out/start/end absolute sum"],
        residuals=["class","rule before inflow correction","absolute sum and maximum"],
        parts=["rule",list(PARTS),"abs,bias,over count,under count,floored abs"], counts=list(PARTS),
        hours="class x E,FIX,BK,transfer x natural hour", roads="E,FIX,BK,transfer x sorted road",
        tails="method x E,FIX,BK,transfer x all,C0..C3 x p90,p99",
        pure_errors="day-major block x pure x class x final/raw x state",
        raw_sources="validation_rel or audit_rel / split / seed / day.npz: x,y,slot,rest,sample,E,arm,Ec,arm+c",
        old_sources="freeze.inputs[f].legacy: S,A,B,C -> F, Fc; expert/predictions/I pair for frozen models",
        formula="P=E+a(T-E); H=A_hist+K(X-(1-c)A_hist); BK=(1-lambda)E+lambda H; PK=BK+(1-lambda)a(T-E)",
        weight="freeze.fits[f][I or K][design.methods[name][class]][full or held day].t; Aold uses references.comparison",
        none="uncovered classes stay at E or BK; lower bound changes inflow only"))
    stable(root/"qc.json",dict(passed=True,freeze=token["sha256"],jobs=len(state["jobs"]),alignment=alignment,
                                test_blocks=100,special_blocks=25,anchor=anchor,means=ref.tolist()))
    update(state,"joint","100 个四频测试块、30min 同点 25 块及旧锚点通过")
