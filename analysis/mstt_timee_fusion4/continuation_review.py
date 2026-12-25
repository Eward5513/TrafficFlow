"""Second FP64 path. Reopen native projections, labels and sealed coefficients."""
import numpy as np

from MSTT.fusion4.protocol import (DAYS, ROLES, SEEDS, digest, inputs, product, progress, read,
                                   record, require, sha)
from .audit import TIE, load, replay_fits
from .calibration import certificate
from .continuation_points import CORE, POST


def training(s,out,z):
    root = product(s,"initial")
    init = read(root/"initial.json")
    ident = inputs(s)
    parent = {}
    with np.load(root/"calibration.npz") as v:
        x,y = v["X"],v["Y"]
        c = 1-x.sum()/y.sum()
        require(x.size==7789240 and np.all((x>=0)&(x<=y)) and abs(c-z["c"])<TIE
                and init["numerator"]==y.sum()-x.sum() and init["denominator"]==y.sum()
                and init["c"]==z["c"] and init["parents"]==ident["parents"],"training totals")
        for k in ROLES:
            with np.load(root/(k+".npz")) as a:
                require(np.array_equal(a["x"],x) and np.array_equal(a["y"][...,0],y)
                        and np.array_equal(a["cls"]>=2,v["high"]) and np.array_equal(a["road_id"],v["road_id"])
                        and np.array_equal(a["slot"],np.tile(np.arange(11,288),20))
                        and str(a["checkpoint"])==ident["parents"][k]["checkpoint"],k)
                parent[k] = a[k][...,0,0].astype(float)
        p = parent["T"]*.5+np.where(v["high"],parent["H"],parent["L"])*.5
        r = parent["R"]
        k,w = init["fit"]["gains"]
        require(0<=k<=8 and 0<=w<=1 and np.array_equal(p,v["P"]) and np.array_equal(r,v["R"])
                and np.float32([k,w]).tolist()==init["fp32"]==z["gains"]["0"]
                and abs(abs((1-w)*p+w*r+w*k*(x-(1-c)*r)-y).mean()-init["fit"]["mae"])<TIE,"initial fit")
        proof = certificate(p,r,x,y,z["c"],[k,w])
        require(abs(proof["gap"])<=TIE,"training bound")
        record(out/"training_dual.json",proof)
    return proof["gap"]


def scope(key,x,y,cls,split):
    if key in DAYS[split] or key.endswith("_C3"):
        i = DAYS[split].index(key.removesuffix("_C3"))
        days = np.tile(np.repeat(np.arange(len(DAYS[split])),277),5)
        return (days==i)[:,None]&((cls==3) if key.endswith("_C3") else (cls>=0))
    if key.startswith("C3") and len(key)>2:
        return (cls==3)&((x>=5) if key=="C3large" else (x<5))
    tag,_,label = key.rpartition("_")
    stage = label if label in ("U","L","H","C0","C1","C2","C3") else tag
    road = cls==int(stage[1]) if stage.startswith("C") else cls<=1 if stage=="L" else cls>1 if stage=="H" else cls>=0
    if label=="positive":
        return (y>0)&road
    if label=="zero":
        return (y==0)&road
    if label=="miss":
        return (y>0)&(x==0)&road
    if label=="seen":
        return (x>0)&road
    return np.broadcast_to(road,x.shape)


def verify(s,z,split,path,out):
    data,x,y,cls,roads,slots,proof = load(s,split,arms="0A")
    require(proof==read(path/"alignment.json"),"point provenance")
    with np.load(path/"axes.npz") as ax:
        require(all(np.array_equal(ax[k],v) for k,v in dict(x=x,y=y,cls=cls,road_id=roads,slot=slots,
                days=DAYS[split],seeds=SEEDS).items()),path)
    with np.load(path/"blocks.npz") as b:
        blocks = {k:b[k] for k in b.files}
    statistics = read(path/"statistics.json")
    metrics = statistics["cells"]
    checked,point_error,cell_error,dual = {},{}, {},{}
    selected = z["selected"]["A"]
    require(selected==read(product(s,"A_training")/"selection.json")
            and selected["epochs"]["I"]==read(product(s,"A_training")/"validation.json")["epoch"],"main")
    masks = {k:scope(k,x,y,cls,split) for k in metrics["A"]}
    def check(name,a,axis=None):
        e = a-y
        err = abs(e) if axis is None else abs(e[:,axis])
        mat = np.array([[d.sum()/d.size for d in np.split(row,len(DAYS[split]))] for row in np.split(err,5)]).T
        delta = float(abs(mat-blocks[name]).max())
        require(delta<TIE and abs(mat.mean()-err.mean())<TIE,(name,delta))
        checked[name] = delta
        if name in metrics:
            diffs = []
            for key,val in metrics[name].items():
                mask = masks[key] if axis is None else masks[key]&axis
                diff = e[mask]
                require(diff.size==val["n"] and abs(val["share"]-diff.size/y.size)<TIE,(name,key))
                total = abs(diff).sum()
                diffs.extend((abs(diff.mean()-val["bias"]),abs(total/diff.size-val["mae"]),
                              abs(total/y.size-val["contribution"])))
            require(max(diffs)<TIE,(name,max(diffs)))
            cell_error[name] = max(diffs)
    for g in "0A":
        for k in ROLES:
            check(g+"_"+k,data[g][k][...,0,0].astype(float),cls>=2 if k=="H" else cls<2 if k=="L" else None)
    low = cls<=1
    loss = np.zeros_like(x)
    for i,beta in enumerate(z["historical"]["beta"]):
        require(0<=beta<=1,"retention")
        loss[(cls==i)&(x==0)] = 1-beta
    names = {"0","0_cal","A","A_cal","A_parent","A_init","A_backH","A_backL","A_backHL",
             "A_omit","3_cal","3_old","3_alpha","old","T_old"}
    require(set(z["methods"])==names,"method census")
    for name,m in z["methods"].items():
        group = "A" if name.startswith("A") and name!="A_parent" else "0"
        t,r = (data[group][k][...,0,0].astype(float) for k in "TR")
        h = data["0" if name in ("A_backH","A_backHL") else group]["H"][...,0,0].astype(float)
        l = data["0" if name in ("A_backL","A_backHL") else group]["L"][...,0,0].astype(float)
        alpha = z["historical"]["alpha"] if name=="3_alpha" else 0 if name=="T_old" else .5
        if name.startswith("3") or name in ("A_omit","T_old"):
            l = t
        p = (1-alpha)*t+alpha*np.where(low,l,h)
        c = z["c"]
        if name in ("T_old","old","3_old","3_alpha"):
            c,k,w = z["historical"]["kalman"]
        elif name.endswith("_cal"):
            k,w = z["fits"][name[0]]["U"]["full"]["gains"]
        else:
            k,w = z["gains"]["0" if name in ("0","A_init") else "A"]
        require([c,k,w,alpha]==[m["c"],m["K"],m["lam"],m["alpha"]] and 0<=w<=1 and 0<=k<=8
                and abs((1-w)*(1-alpha)+(1-w)*alpha+w-1)<TIE,name)
        prior = (1-k*(1-c))*r+k*x
        q = p+w*(r-p)+w*k*(x-(1-c)*r)
        require(abs(q-((1-w)*p+w*prior)).max()<TIE,name)
        r2 = q-loss*q
        for suffix,a in zip(POST,(q,r2,np.where(q<x,x,q),np.where(r2<x,x,r2))):
            check(name+suffix,a)
        if name in CORE:
            progress("all",phase="independent",split=split,method=name)
            check(name+"_P",p)
            check(name+"_Z",prior)
            with np.load(path/(name+".npz")) as raw:
                require(str(raw["frequency"])==s["frequency"] and str(raw["split"])==split
                        and raw["seed"].tolist()==SEEDS and int(raw["epoch"])==
                        (selected["epochs"]["I"] if group=="A" else 0),name)
                for key,a in zip(("P","Z","Q","R2"),(p,prior,q,r2)):
                    error = float(abs(a-raw[key]).max())
                    require(error<TIE,(name,key,error))
                    point_error[name+"_"+key] = error
        if split=="validation" and name in ("0_cal","A_cal","3_cal"):
            for fold,fit in z["fits"][name[0]]["U"].items():
                gain,weight = fit["gains"]
                require(0<=gain<=8 and 0<=weight<=1 and fit["fold"]==fold and fit["scope"]=="U"
                        and fit["dates"]==[d for d in DAYS[split] if d!=fold] and fit["seeds"]==SEEDS
                        and abs(fit["a"]-weight)<TIE and abs(fit["b"]-weight*gain)<TIE,(name,fold))
            proofs = replay_fits(z,p,r,x,y,cls,name[0],scopes=("U",))
            require(len(proofs)==5,name)
            record(out/("dual_"+name+".json"),proofs)
            dual[name] = {fold:row["gap"] for fold,row in proofs.items()}
    require(set(checked)==set(blocks)==set(read(path/"results.json")) and set(metrics)==set(cell_error),"coverage")
    pairs = read(path/"pairs.json")
    for l,r in s["plan"]["primary"]+s["plan"]["secondary"]:
        for suffix in ("","_R2"):
            key = l+"-"+r+suffix
            a,b = blocks[l if l=="0_T" else l+suffix],blocks[r+suffix]
            v = pairs[key]
            require(abs(a.mean()-b.mean()-v["mean"])<TIE and abs(v["relative"]*a.mean()-v["mean"])<TIE
                    and sum(v["count"])==a.size and np.max(abs(v["days"]-(a-b).mean(1)))<TIE,key)
    return dict(blocks=len(DAYS[split])*5,n=y.size,checks=checked,point=point_error,cells=cell_error,
                maximum=max(*checked.values(),*point_error.values(),*cell_error.values()),dual=dual,
                y=digest(y),road=digest(roads),slots=digest(slots),axis=sha(path/"axes.npz"))
