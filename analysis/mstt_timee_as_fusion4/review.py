"""Independent verification using official pairs, stable CDFs and convex combinations."""
import numpy as np

import experiment_archive as ar
from .protocol import (ALPHA, BETA, CELLS, DAYS, FOLDS, FREQ, METHODS, N, PAIRS, ROOTS, SEEDS, SPLITS,
                       TIE, TOL, gate, keys, maximum, read, require, win)
from .sources import K, priors, samples


def audit_fit(blocks,cls,fits):
    require(set(blocks)==set(keys("validation")) and set(fits)==set(ALPHA|BETA),"validation only")
    results = {}
    for name,groups in (ALPHA|BETA).items():
        beta = name in BETA
        data = {}
        for day in DAYS["validation"]:
            truth, direction = [], []
            for seed in SEEDS:
                v = blocks[day,seed]
                y = v["y"][...,0].astype(float)
                if beta:
                    use = (cls==groups[0])&(v["x"]==0)
                    truth.append(y[use])
                    direction.append(v["BK"][use])
                else:
                    for g in groups:
                        m = cls==g
                        e = v["E"][...,0,0].astype(float)
                        t = v["A" if g<2 else "S"][...,0,0].astype(float)
                        truth.append((y-e)[:,m].ravel())
                        direction.append((t-e)[:,m].ravel())
            data[day] = np.concatenate(truth),np.concatenate(direction)
        for fold in FOLDS:
            row = fits[name][fold]
            dates = [d for d in data if d!=fold]
            y,d = [np.concatenate([data[day][i] for day in dates]) for i in range(2)]
            mask = d!=0
            weight = abs(d[mask])
            mass = weight.sum()
            require(row["n"]==len(y) and row["used"]==mask.sum() and row["zero"]==(~mask).sum()
                    and row["identifiable"]==bool(mask.any()) and row["dates"]==dates and row["seeds"]==SEEDS
                    and row["classes"]==groups and row["fold"]==fold and row["scope"]==name, name)
            lower,upper = 0.,1.
            if mask.any():
                cuts = y[mask]/d[mask]
                order = np.argsort(cuts,kind="stable")
                cdf = weight[order].cumsum()
                indices = [np.searchsorted(cdf,cdf[-1]*.5,side=s) for s in ("left","right")]
                lower,upper = np.clip(cuts[order[indices]],0,1)
            t = upper if beta else lower
            diff = dict(coef=t-row["t"],lower=lower-row["interval"][0],upper=upper-row["interval"][1],
                        relative_mass=(mass-row["mass"])/max(1.,mass))
            # Test the one-sided derivatives of the constrained MAE at both interval ends.
            slopes = []
            for candidate in (lower,upper):
                error = candidate*d-y
                tied = abs(error)<=8*np.finfo(float).eps*(abs(candidate*d)+abs(y))
                slope = (np.sign(error[~tied])*d[~tied]).sum()
                radius = abs(d[tied]).sum()
                a,b = (slope-radius)/max(len(d),1),(slope+radius)/max(len(d),1)
                require((candidate==0 or a<=TIE) and (candidate==1 or b>=-TIE),(name,fold,a,b))
                slopes.append([float(a),float(b)])
            if len(y):
                for field, val in (("left",0.),("right",1.),("equal",.5),("mae",t)):
                    diff[field] = abs(y-d*val).mean()-row[field]
                require(row["mae"]<=min(row["left"],row["right"])+TIE,name)
            else:
                require(row["mae"] is None and not row["identifiable"],name)
            if fold!="full":
                ry,rd = data[fold]
                require(len(ry)==row["held_n"],name)
                if len(ry):
                    diff["held"] = abs(ry-rd*t).mean()-row["held"]
                else:
                    require(row["held"] is None,name)
            results[name+"/"+fold] = dict(coef=float(t),interval=[float(lower),float(upper)],n=len(y),
                    slopes=slopes,fields=list(diff),errors=maximum(list(diff.values()),label=(name,fold)),passed=True)
    require(len(results)==40,"fit records")
    return results


def no_a_replay(e,s,x,hist,cls,params,aH,b0,b1):
    c,k,lam = params
    w = np.where(cls<2,0.,aH)
    p = (1-w)*e+w*s
    h = (1-k*(1-c))*hist+k*x
    b = e+lam*(h-e)
    nk = (1-lam)*p+lam*h
    nk[:,cls<2] = b[:,cls<2]
    factor = np.choose(cls,[b0,b1,1.,1.])
    trigger = (x==0)&np.isin(cls,[0,1])
    final = np.where(trigger,b*factor,nk)
    return p,b,nk,final,trigger


def replay(v, cls, params, scalars, point, target):
    e,s = [v[k].astype(float) for k in "ES"]
    x,y = v["x"],v["y"][...,0].astype(float)
    c,k,lam = params
    high = scalars["aH"]
    n,b,nk,r,mask = no_a_replay(e[...,0,0],s[...,0,0],x,v["hist"],cls,params,
                                high,scalars["b0"],scalars["b1"])
    # Verify the no-A path before reading any A component in this reconstruction.
    with np.load(point) as data:
        saved = data["p"]
        require(np.array_equal(mask,data["mask"]) and np.array_equal(saved[7][~mask],saved[12][~mask]),point)
        checks = {"without_A":maximum(np.stack([n,b,nk,r,nk-r])-np.stack(
            [saved[1],saved[6],saved[7],saved[12],data["shrink"]]),label=point)}
        weights = [[0,0,high,high], [scalars["aL"]]*2+[high]*2,
                   [scalars["a0"],scalars["a1"],high,high],
                   [scalars["a"+str(g)] for g in range(4)], [1.,1.,.5,.5]]
        mixed,corrected = [e[...,0,0]],[b]
        channel = [abs(e-v["y"][...,None,:]).sum((0,1))]
        for i,values in enumerate(weights):
            pair = e.copy()
            for g,a in enumerate(values):
                if a==0:
                    continue
                sel = cls==g
                t = v["A"][:,sel].astype(float) if g<2 else s[:,sel]
                pair[:,sel] = (1-a)*e[:,sel]+a*t
            if i in (1,3,4):
                checks[METHODS[i+1]] = maximum(pair-data[METHODS[i+1]])
            channel.append(abs(pair-v["y"][...,None,:]).sum((0,1)))
            u = pair[...,0,0].copy()
            mixed.append(u)
            corrected.append((1-lam)*u+lam*v["H"])
    checks["states"] = maximum((channel-target["channels"])/N)
    pred = np.stack(mixed+corrected+[r])
    checks["prediction"] = maximum(pred-saved)
    require(np.array_equal(saved[7:, :,cls>=2][[0,1,2,5]],np.broadcast_to(saved[7,:, :][:,cls>=2],
            (4,277,int((cls>=2).sum())))),point)
    errors = np.stack([abs(pred-y),abs(np.maximum(pred,x)-y)],axis=1)
    mae = errors.mean((2,3))
    by_class = np.stack([errors[:,:,:,cls==g].sum((2,3))/N for g in range(4)],axis=-1)
    checks["classes"] = maximum(by_class-target["sums"][:,:,3:7,1]/N)
    checks["block"] = maximum(mae-target["mae"])
    # Rebuild mutually exclusive slices by an integer code independent of the primary mask list.
    code = np.where(cls<2,cls*3+np.where(y==0,0,np.where(x==0,1,2)),6+2*(cls-2)+(x>=5))
    slices = np.array([[np.bincount(code.ravel(),weights=u.ravel(),minlength=10) for u in row] for row in errors])
    require(np.array_equal(np.bincount(code.ravel(),minlength=10),target["sums"][0,0,7:17,0]),point)
    checks["cells"] = maximum((slices-target["sums"][:,:,7:17,1])/N)
    both = np.stack([by_class[METHODS.index(u)]-by_class[METHODS.index(w)] for u,w in PAIRS])
    checks["contribution"] = maximum(both-target["gains"][:,:,3:7,2:].sum(-1)/N)
    require(all(np.array_equal(target["triggered"][g],[(mask&(cls==g)).sum(),
                ((cls==g)&(saved[7]!=saved[12])).sum()]) for g in range(2)),point)
    return mae,checks


def regression(f,side,table,seal):
    gate(seal)
    path = ar.cpu_root()/ROOTS["score"]
    schema = read(path/"schema.json")
    require(schema["metrics"][:3]==["class","rule","continuous or max(X,p)"]
            and schema["metrics"][3][0]=="absolute" and schema["class_axis"]=="C0..C3 in network.npz order",
            "old table schema")
    with np.load(path/"tables"/f/(side+".npz")) as v:
        require(v["days"].tolist()==DAYS[SPLITS[side]] and v["seeds"].tolist()==SEEDS,side)
        methods,rules = v["method"].tolist(),v["rules"].tolist()
        old = v["metrics"][...,0]/N
    def row(m,r):
        return old[:,:,methods.index(m),:,rules.index(r),:]
    results = {}
    for offset,base,rule,a,s in ((0,"E","FIX","END","EQ"), (6,"BK","transfer","END-K","EQ-K")):
        for num,expected in ((0,row("E",base)),(1,row("S",rule)),(2,row("AS",rule)),
                             (5,row("A",a)+row("S",s)-row("E",base))):
            observed = table["sums"][:,:,num+offset,:,3:7,1].swapaxes(-2,-1)/N
            results[METHODS[num+offset]] = maximum(observed-expected,label=(side,num+offset))
    return results


def frequency(f,source,seal,score,log):
    frozen = gate(seal)
    fits = frozen["fits"][f]
    with np.load(source/f/"network.npz") as v:
        cls,road = v["cls"],v["road_id"]
    path = ar.cpu_root()/ROOTS["score"]/"tables"/f/"network.npz"
    with np.load(path) as v:
        ix = v["index"]
        require(np.array_equal(np.sort(ix),np.arange(1406)) and np.array_equal(v["road_id"],road[ix])
                and np.array_equal(v["cls"],cls[ix]),path)
    qc, legacy, scores = {},{},{}
    for split in ("validation","test"):
        blocks, pairing = samples(f,split,log,seal,True)
        folder = (seal if split=="validation" else score)/f
        require(pairing==read(folder/"pairing.json"),f)
        priors(f,split,blocks,cls,road,seal,True)
        if split=="validation":
            solutions = audit_fit(blocks,cls,fits)
            log(f,"validated medians",len(solutions))
        for side in (("full","oof") if split=="validation" else ("test",)):
            with np.load(folder/(side+".npz")) as data:
                require(data["methods"].tolist()==METHODS and data["cells"].tolist()==CELLS
                        and data["days"].tolist()==DAYS[split] and data["seeds"].tolist()==SEEDS,side)
                table = {k:data[k] for k in ("sums","mae","channels","triggered","gains")}
            legacy[side] = regression(f,side,table,seal)
            scores[side] = []
            for day,seed in keys(split):
                i,j = DAYS[split].index(day), SEEDS.index(seed)
                fold = day if side=="oof" else "full"
                coef = {key:vals[fold]["t"] for key,vals in fits.items()}
                point = folder/side/f"{day}_{seed}.npz"
                mae,checks = replay(blocks[day,seed],cls,K[f],coef,point,{k:v[i,j] for k,v in table.items()})
                scores[side].append(mae)
                qc[f"{side}/{day}/{seed}"] = checks
                if seed==46:
                    log(f,"recomputed",side,len(scores[side]))
            scores[side] = np.array(scores[side]).reshape(len(DAYS[split]),5,len(METHODS),2)
        del blocks
    require(len(qc)==65 and len(legacy)==3,f)
    return dict(fits=solutions,blocks=qc,legacy=legacy,expected=[40,65,24],actual=[len(solutions),len(qc),
                sum(map(len,legacy.values()))],passed=True),scores


def check_pairs(mae,path):
    with np.load(path) as saved:
        result = {}
        a = np.stack([mae[:,:,:,METHODS.index(u)] for u,_ in PAIRS],axis=-2)
        b = np.stack([mae[:,:,:,METHODS.index(v)] for _,v in PAIRS],axis=-2)
        d = a-b
        expected = dict(left=a,right=b,gain=d,mean=a.mean((0,1,2))-b.mean((0,1,2)),
                        relative=1-b.mean((0,1,2))/a.mean((0,1,2)),daily=d.mean((0,2)),
                        draws=d.mean((0,1)),synchronized=d.mean(0),
                        omit_day=np.stack([np.delete(d,i,axis=1).mean((0,1,2)) for i in range(d.shape[1])]))
        if len(mae)>1:
            expected["omit_freq"] = np.stack([np.delete(d,i,axis=0).mean((0,1,2)) for i in range(len(d))])
        require(set(saved.files)==set(expected),path)
        for key,v in expected.items():
            result[key] = maximum(saved[key]-v,label=(path,key))
        for k in ("gain","synchronized"):
            actual = saved[k]
            for i,j in np.ndindex(len(PAIRS),2):
                require(win(expected[k][...,i,j])==win(actual[...,i,j]),(k,i,j))
        return result


def joint(test):
    # Rounded published anchors only enter post-opening review.
    ref = [[2.44338325,2.40550920,2.39637724,2.38014575,2.37921884,2.38795147],
           [2.43995529,2.41967254,2.42376475,2.41497448,2.41734263,2.41958488],
           [2.40941370,2.38255331,2.38138167,2.36682815,2.36689041,2.36838824],
           [2.35481498,2.29526717,2.32415760,2.28011853,2.27975929,2.28106775]]
    actual = test.mean((1,2))[:,[0,6,2,8,11,7],0]
    avg = test.mean((0,1,2))
    wins = [win(test[:,:,:,m,0]-test[:,:,:,8,0]) for m in (6,0,7)]
    require(wins==[[89,0,11],[100,0,0],[95,0,5]],wins)
    return dict(anchors=maximum(actual-ref,TOL["metric"]),wins=wins,frequencies=list(FREQ),
                checks=maximum([avg[1,0]-2.38756442,avg[7,1]-2.36201659,avg[8,1]-2.35928691,
                                avg[7,0]-avg[8,0]-.00373136,actual[1,1]-actual[1,-1]-.00008766],TOL["metric"]))
