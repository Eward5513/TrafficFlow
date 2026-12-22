"""Point-paired frozen comparisons. All differences are left MAE minus right MAE."""
from collections import defaultdict
from itertools import product as cartesian
import json
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
from MSTT.count_protocol import MODE, SEEDS, product, read, require, write
from MSTT.model.count_projection import project, TIE, WEIGHT_FLOOR
from MSTT.model.conservation import conservation_residual
from .calibrate import correct
from .replay import COLS, SIZE, readouts, shard, tensors, jobs, joint, deliver_part
from .search import sample, selected

PAIRS = [
    ("A/E","A/N"), ("A/N","B/N"), ("A/E","B/E"), ("A/E","A/R0"), ("B/N","B/R+"),
    ("B/J2","C/J2"), ("B/N","C/N"), ("B/E","C/E"), ("A/R0","A/J2"), ("C/R0","C/J2"),
    ("A/J2","C/J2"), ("A/R0","C/R0"), ("A/E","C/E"), ("C/E","D/E"), ("C/N","D/N"),
    ("C/J2","C/J4"), ("D/J2","D/J4"), ("C/J2","D/J2"), ("C/J4","D/J4"), ("C/J2","D/J4"),
    *[(f"{a}/R+",f"{a}/{p}") for a in "ABCD" for p in ("J2","J4")],
    *[(a,b) for a in ("A/E","A/R0","A/R+","B/N") for b in ("C/J2","D/J4")],
]
NAMES = ("I","O","start","end")


def pack(**kw):
    vector = torch.stack([v.double() for v in kw.values()]).tolist()
    require(np.isfinite(vector).all(), list(kw))
    return dict(zip(kw,vector))


def score_one(x, y, key, expected, edges, anomalies):
    x = x.double()
    err = x-y[:,:x.shape[-1]]
    sums = dict(sse=err[:,0].square().sum(), bias=err[:,0].sum(),
                **{name:err[:,j].abs().sum() for j,name in enumerate(NAMES[:x.shape[-1]])})
    neg = (-x.amin(-1)).clamp_min(0)
    rounding = (x-x.round()).abs()
    sums.update(neg=(neg>0).sum(), max_negative=neg.amax(), flow_fractional=(rounding[:,0]>0).sum(),
                max_fractional_I=rounding[:,0].max())
    invalid = ~x.isfinite().all(-1)
    if expected in ("J2","J4","N","R+"):
        invalid |= neg>0
    if expected == "R0":
        invalid |= rounding[:,0]>0
    if x.shape[-1]==4:
        res = conservation_residual(x).abs()
        frac = rounding[:,:2].amax(-1)
        sums.update(residual=res.sum(),max_residual=res.max(),violations=(res>1e-4).sum(),
                    fractional_pair=(frac>0).sum(), fractional_state=(rounding.amax(-1)>0).sum(),
                    max_pair=frac.max(), max_state=rounding.max(), net=(x[:,0]-x[:,1]).sum())
        if expected in ("E","N","R+","J2","J4"):
            invalid |= res>1e-4
        if expected in ("J2","J4","R+"):
            invalid |= frac>0
        if expected == "J4":
            invalid |= rounding.amax(-1)>0
    stats = pack(**sums)
    if stats["neg"] and key not in anomalies:
        i = int((neg>0).nonzero()[0])
        anomalies[key] = dict(road=edges[i%1406],slot=11+i//1406,x=x[i].tolist())
    if invalid.any():
        i = int(invalid.nonzero()[0])
        raise ValueError((key,edges[i%1406],11+i//1406,x[i].tolist()))
    return stats


def diagnostic(pred, info, y, z, w):
    c,d,r = (pred[k].double() for k in ("J2","J4","R+"))
    q = selected(info["J2"])[:,2].round()
    rounded = torch.stack((c[:,0],c[:,1],q,q+c[:,0]-c[:,1]),1)
    require(torch.equal(rounded[:,:2],c[:,:2]) and not conservation_residual(rounded).any(), "fixed J2 flow")
    diff = d[:,:2]-c[:,:2]
    result = pack(flip=(diff!=0).any(-1).sum(), net=(diff[:,0]-diff[:,1]).sum(),
                  net_abs=(diff[:,0]-diff[:,1]).abs().sum(), fixed_mae=(rounded-y).abs().mean(1).sum(),
                  floor_hits=(w<WEIGHT_FLOOR).sum(), near=(conservation_residual(z).abs()<=1e-3).sum(),
                  boundary=(pred["N"]==0).any(-1).sum())
    saved = {}
    for mode, aux in info.items():
        valid, p, cost = aux["valid"], aux["probability"], aux["cost"]
        h = aux["choice"][:,None]
        n = valid.sum(-1)
        require(valid.gather(1,h).all() and (aux["nearest"].sum(-1)==1).all() and not p[~valid].any()
                and (cost.gather(1,h).flatten() <= cost.amin(1)+TIE).all(), mode)
        candidates = aux["candidates"]
        require((candidates>=0).all() and conservation_residual(candidates).abs().max()<1e-8
                and torch.equal(candidates[:,:,:2],candidates[:,:,:2].round())
                and (mode!="J4" or torch.equal(candidates,candidates.round())), mode)
        e = (candidates-y[:,None,:]).abs()
        x = selected(aux)
        require(torch.equal(x.float(),pred[mode]), "hard choice")
        values = dict(ties=(aux["ties"]>1).sum(), **{f"n{k}":(n==k).sum() for k in range(1,5)})
        for stat, matrix, actual in (("flow",e[...,0],(x[:,0]-y[:,0]).abs()),
                                     ("all",e.mean(-1),(x-y).abs().mean(-1))):
            oracle = matrix.masked_fill(~valid,torch.inf).amin(1)
            values[stat+"_oracle"] = oracle.sum()
            values[stat+"_regret"] = (actual-oracle).sum()
            values[stat+"_unsupported"] = (oracle>1e-5).sum()
            values[stat+"_missed"] = (actual>oracle+1e-5).sum()
        for j, k in enumerate("IO"):
            delta = (r[:,j]-y[:,j]).abs()-(x[:,j]-y[:,j]).abs()
            moved = (r[:,j]!=x[:,j])
            adjacent = (r[:,j]-x[:,j]).abs()==1
            values[k+"_change"] = moved.sum()
            values[k+"_gain"] = delta.sum()
            values[k+"_win"] = (delta>0).sum()
            values[k+"_loss"] = (delta<0).sum()
            values[k+"_tie"] = ((delta==0)&moved).sum()
            values[k+"_far"] = (moved&~adjacent).sum()
            require(delta[adjacent].sum() == 2*(delta[adjacent]>0).sum()-adjacent.sum(), k)
        result.update({mode+"_"+k:v for k,v in pack(**values).items()})
        saved[mode+"_cost"] = cost.cpu().numpy()
        saved[mode+"_choice"] = h.byte().cpu().numpy()
        saved[mode+"_stocks"] = candidates[:,:,2].cpu().numpy()
    saved.update(valid=valid.cpu().numpy(), pairs=candidates[:,:,:2].int().cpu().numpy())
    return result,saved


def replace(x, inflow):
    return torch.cat((inflow[:,None],x[:,1:].double()),1)


def actions(pred, w, adjust):
    s = pred["E"].double()
    gs = replace(s,adjust(s[:,0]))
    yield "round_G_E",gs[:,:1].round(),s,gs,"R0"
    for p in ("J2","J4"):
        x = pred[p].double()
        gx = replace(x,adjust(x[:,0]))
        yield "G_"+p,gx,x,gx,None
        for label,src,center in ((p+"_G_E",s,gs),(p+"_G_"+p,x,gx)):
            final,_ = project(center,w,p)
            yield label,final,src,center,p


def bins(values, cuts=(0,4,19)):
    return torch.bucketize(values.contiguous(),values.new_tensor(cuts))


def paired(errors, fields, key, folder):
    groups, offset, ids = {}, 0, []
    for name, (labels, count) in fields.items():
        ids.append(labels+offset)
        groups[name] = (offset,offset+count)
        offset += count
    index = torch.cat(ids)
    counts = torch.bincount(index,minlength=offset).tolist()
    rows, layers = {}, {}
    for left,right in PAIRS:
        name = left+" − "+right
        gain = errors[left]-errors[right]
        rows[name] = pack(net=gain.sum(), better=(gain>0).sum(), worse=(gain<0).sum(),
                          benefit=gain.clamp_min(0).sum(), harm=(-gain).clamp_min(0).sum())
        if key == "U":
            sums = torch.bincount(index,weights=gain.repeat(len(ids)),minlength=offset).tolist()
            layers[name] = {group:list(zip(counts[i:j],sums[i:j])) for group,(i,j) in groups.items()}
            for v in layers[name].values():
                require(sum(n for n,g in v)==SIZE and abs(sum(g for n,g in v)-rows[name]["net"])<1e-5,name)
    return rows,layers


def combinations(errors, cell, version):
    # Paths from A/E via the raw method, then calibration of that same cell.
    first = errors["U"]["A/E"] - errors["U"][cell]
    second = errors["U"][cell] - errors[version][cell]
    out = {}
    for name, mask in dict(both=(first>0)&(second>0), method=(first>0)&(second<0),
                           calibration=(first<0)&(second>0), harmed=(first<0)&(second<0),
                           tied=(first==0)|(second==0)).items():
        out[name] = mask.sum()
        out[name+"_net"] = ((first+second)*mask).sum()
    return pack(**out)


def block(source, arrays, lock, data, road, split, seed, day, dst, wide):
    date = data["days"][split][day]
    sl = slice(day*277,(day+1)*277)
    def flat(v):
        return v[sl].reshape(SIZE,-1)
    y,x = flat(arrays["y"]).double(),flat(arrays["x"]).double()
    h = flat(arrays["H"][2])[:,0].double()
    innovation = x[:,0]-(1-lock["c"])*h
    fixed = lock["cells"]["A/E"]
    def adjust(t):
        return correct(t,h,innovation,fixed)
    mean,std = [torch.tensor(v,device="cuda",dtype=torch.float32) for v in data["scales"][2:]]
    slots = arrays["slots"][sl].reshape(-1,1).expand(-1,1406).reshape(-1)
    bands = bins(y[:,0])
    fields = dict(truth=(bands,4), observed=(bins(x[:,0],(0,1,4)),4), time=(slots//48,6),
                  road=(bins(road.repeat(277),(1,5,20)),4))
    scores, extras, errors = {},{}, {k:{} for k in "UFV"}
    qc, choices, physical = {}, {}, {}
    mat = {}
    for key in source["models"]:
        if key == "H":
            continue
        z,w,native = map(flat,arrays[key])
        pred, info = readouts(z,w,mean,std)
        a = key[0]
        require(torch.equal(pred[MODE[a]],native), (date,seed,key,"native replay"))
        for k,v in {"Head":z,**pred}.items():
            name = key+"/"+k
            row = score_one(v,y,name,k,data["edges"],qc)
            if len(key)>1 or k=="Head":
                extras[name] = row
            else:
                scores["U/"+name] = row
        if key!=a:
            continue
        if a=="C":
            fields.update(residual=(bins(conservation_residual(z).abs(),(1e-3,.1,1)),4),
                          candidates=(info["J2"]["valid"].sum(-1)-1,4))
        choices[a],saved = diagnostic(pred,info,y,z,w)
        np.savez(dst/f"{a}_{split}_{seed}_{date}.npz",**saved,**{k:v.cpu().numpy() for k,v in pred.items()})
        if split=="validation":
            sample(wide,dict(date=date,seed=seed,arm=a),z,w,y,pred,info,bands,data["edges"])
        for k in COLS:
            name = a+"/"+k
            v = pred[k].double()
            t = v[:,0]
            u = adjust(t)
            if name=="A/E":
                base, calibrated = t,u
            delta = ((u-calibrated)-(1-fixed["alpha"])*(t-base)).abs().max()
            require(delta<1e-10, name)
            physical[name] = float(delta)
            errors["U"][name] = (t-y[:,0]).abs()
            for version,g in (("F",u),("V",correct(t,h,innovation,lock["cells"][name]))):
                errors[version][name] = (g-y[:,0]).abs()
                scores[version+"/"+name] = score_one(replace(v,g),y,version+"/"+name,None,data["edges"],qc)
        for label,result,src,center,expected in actions(pred,w,adjust):
            k = a+"/"+label
            row = score_one(result,y,k,expected,data["edges"],qc)
            shock = center[:,0]-src[:,0]
            effect = result[:,0]-src[:,0]
            row.update(pack(requested=shock.abs().sum(), retained=(effect*shock.sign()).sum(),
                            undone=((shock!=0)&(effect==0)).sum(), nonzero=(shock!=0).sum(),
                            reversed=(effect*shock<0).sum(), removed=(effect-shock).abs().sum()))
            if result.shape[1]==4:
                row["net_shift"] = float((effect-result[:,1]+src[:,1]).sum())
            mat[k] = row
    require(len(scores)==72 and len(mat)==28 and scores["F/A/E"]==scores["V/A/E"], "coverage")
    pairs, layers, overlaps = {},{},{}
    for v in "UFV":
        pairs[v], parts = paired(errors[v],fields,v,dst)
        if v=="U":
            layers = parts
        else:
            overlaps[v] = {k:combinations(errors,k,v) for k in errors[v]}
    return dict(seed=seed,date=date,n=SIZE,scores=scores,extras=extras,pairs=pairs,layers=layers,choices=choices,
                order=mat,overlaps=overlaps,anomalies=qc,fixed_identity_max=physical)


def reduce_rows(rows, field):
    out = {}
    for k in rows[0][field]:
        values = [r[field][k] for r in rows]
        out[k] = {label:(max if label.startswith("max_") else sum)(v[label] for v in values) for label in values[0]}
    return out


def inferential(days):
    x = np.asarray(days)
    all_means = x[np.array(list(cartesian(range(len(days)),repeat=len(days))))].mean(1)
    return dict(daily=days, leave_one=((x.sum()-x)/(len(days)-1)).tolist(),
                interval=np.quantile(all_means,[.025,.975]).tolist())


def summary(rows, days, lock, split):
    require([(r["seed"],r["date"]) for r in rows] == list(cartesian(SEEDS,days)), split)
    n = len(rows)*SIZE
    main = {}
    for name,total in reduce_rows(rows,"scores").items():
        seed = [sum(r["scores"][name]["I"] for r in rows if r["seed"]==s)/(SIZE*len(days)) for s in SEEDS]
        result = main[name] = dict(mae=total["I"]/n, std=float(np.std(seed,ddof=1)), seed=seed,
                                   rmse=(total["sse"]/n)**.5, sums=total)
        result["daily"] = [sum(r["scores"][name]["I"] for r in rows if r["date"]==d)/(SIZE*len(SEEDS))
                           for d in days]
        require(abs(np.mean(result["daily"])-result["mae"])<1e-10 and
                abs(np.mean(seed)-result["mae"])<1e-10, name)
        if "O" in total:
            result["four"] = sum(total[k] for k in NAMES)/(4*n)
        if split=="validation" and name.startswith("V/"):
            require(abs(result["mae"]-lock["cells"][name[2:]]["objective"])<1e-9,name)
    for name,r in main.items():
        cell = name[2:]
        r["vs_base"] = main[name[0]+"/A/E"]["mae"]-r["mae"]
        r["vs_U"] = main["U/"+cell]["mae"]-r["mae"]
        r["vs_F"] = main["F/"+cell]["mae"]-r["mae"]
        r["interaction"] = r["vs_base"]-(main["U/A/E"]["mae"]-main["U/"+cell]["mae"])
    comparisons = {}
    for v in "UFV":
        for left,right in PAIRS:
            k = left+" − "+right
            name = v+"/"+k
            diff = np.array([r["pairs"][v][k]["net"]/SIZE for r in rows]).reshape(5,-1)
            a,b = main[v+"/"+left],main[v+"/"+right]
            require(abs(diff.mean()-(a["mae"]-b["mae"])) < 1e-10, name)
            comparisons[name] = dict(gain=float(diff.mean()), relative=float(diff.mean()/a["mae"]),
                                     per_seed=diff.mean(1).tolist(), std=float(diff.mean(1).std(ddof=1)),
                                     **inferential(diff.mean(0).tolist()),
                                     **{j:sum(r["pairs"][v][k][j] for r in rows)/n for j in ("better","worse","benefit","harm")})
    decomposition = {}
    for v in "UFV":
        def gain(k):
            return comparisons[v+"/"+k]["gain"]
        x = gain("C/J2 − C/J4")
        y = gain("C/J4 − D/J4")
        u = gain("C/J2 − D/J2")
        t = gain("D/J2 − D/J4")
        total = gain("C/J2 − D/J4")
        require(max(abs(total-x-y),abs(total-u-t)) < 1e-10,v)
        decomposition[v] = dict(total=total,via_C4=[x,y],via_D2=[u,t],interaction=t-x)
    layers = {k:{field:np.sum([r["layers"][k][field] for r in rows],axis=0).tolist() for field in spec}
              for k,spec in rows[0]["layers"].items()}
    overlaps = {v:reduce_rows([r["overlaps"] for r in rows],v) for v in "FV"}
    for v, cells in overlaps.items():
        for cell, counts in cells.items():
            parts = ("both","method","calibration","harmed","tied")
            require(sum(counts[k] for k in parts)==n and
                    abs(sum(counts[k+"_net"] for k in parts)/n -
                        (main["U/A/E"]["mae"]-main[v+"/"+cell]["mae"]))<1e-10, cell)
    examples = {}
    for row in rows:
        for k,v in row["anomalies"].items():
            examples.setdefault(k,dict(v,date=row["date"],seed=row["seed"]))
    identity = max(max(r["fixed_identity_max"].values()) for r in rows)
    return dict(main=main,n=n,days=days,pairs=comparisons,paths=decomposition,layers=layers,overlaps=overlaps,
                fixed_identity_max=identity,anomalies=examples,
                **{k:reduce_rows(rows,k) for k in ("extras","choices","order")})


@torch.inference_mode()
def score(batch, f, req):
    data = batch["data"][f]
    folder = joint(req,f)
    lock = read(ar.verify(product("lock",f)["archive"])/"lock.json")
    require(lock["locked"] and lock["frequency"] == f, f)
    result, wide, inputs = {}, [], {}
    for split in ("validation","test"):
        source = product(split,f)
        inputs[split] = source["archives"]
        for receipt in inputs[split]:
            ar.verify(receipt)
        path = Path(source["shared"])
        if split=="validation":
            road = tensors(path/"train42.npz")["road_mean"]
        rows = []
        for seed in SEEDS:
            arrays = tensors(path/f"{seed}.npz")
            arrays.update({k:shard(source,seed,k) for k in source["models"]})
            for day,date in enumerate(data["days"][split]):
                row = block(source,arrays,lock,data,road,split,seed,day,folder,wide)
                write(folder/f"{split}_{seed}_{date}.json",row)
                rows.append(row)
                print("scored",f,split,seed,date,flush=True)
            del arrays
        result[split] = summary(rows,data["days"][split],lock,split)
        write(folder/(split+".json"),result[split])
    require(len(wide)>0, "empty wider search")
    with (folder/"search.jsonl").open("w") as stream:
        for row in wide:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    search = {}
    for a,p in cartesian("ABCD",("J2","J4")):
        sub = [r for r in wide if r["arm"]==a and r["mode"]==p]
        search[a+"/"+p] = dict(n=len(sub),miss=sum(r["missed"] for r in sub),
            flip=sum(r["changed"] for r in sub),max_gap=max(r["gap"] for r in sub),
            mean_gap=float(np.mean([r["gap"] for r in sub])),gain=float(np.mean([r["gain"] for r in sub])),
            example=max(sub,key=lambda r:r["gap"]))
    write(folder/"qc.json",dict(search=search,inputs=inputs,request=req,lock=product("lock",f)["archive"],
                                tolerance=TIE,weight_floor=WEIGHT_FLOOR,points={k:v["n"] for k,v in result.items()}))
    runs = [job["relative_path"] for job in jobs(batch,f).values()]
    return dict(archive=deliver_part(folder,runs,f"{f} 验证及测试各 72 格、28 条顺序路径和宽搜索通过"))
