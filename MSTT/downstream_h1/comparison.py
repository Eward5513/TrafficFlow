"""FP64 validation-only LAD calibration, locked replay and independent matched scoring."""
import time

import numpy as np

from experiment_archive import identifier, read, require, sha
from MSTT.data import base_h1 as base
from MSTT.forecast_fusion import save_prediction
from MSTT.four_forecast.plan import member
from MSTT.h1_same_window import SEEDS, dataset, score, sources
from MSTT.reconstruction.calibration import direct
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields, immutable
from . import data
from .plan import event, flag, joint


def folder(plan,f):
    return joint(plan)/dataset(f)


def new(plan,f,role):
    key = f+"_"+role
    training = read(flag(plan,key,"published"))
    audit = read(flag(plan,key,"audit"))
    proof = read(member(audit,"history.json"))
    require(training["path"]==plan["jobs"][key]["result_rel"] and
            read(member(audit,"qc.json"))["training"]==training, key)
    return dict(training=training,audit=audit,weight=proof["primary"],opening=proof["opening"])


def values(plan,f,role,split,seed,y):
    m = new(plan,f,role)
    i = SEEDS.index(seed)
    rec = read(member(m["audit"],split+".json"))[i]
    path = member(m["training"],f"predictions/seed_{seed}/{split}.npz")
    require(sha(path)==rec["sha256"] and rec["target"]==digest(y)
            and rec["identity"]["checkpoint_sha256"]==m["weight"]["sha256"],path)
    with np.load(path,allow_pickle=False) as z:
        require(np.array_equal(z["y_raw"],y),path)
        v = z["pred_raw"][:,0].astype("f8")
    require(digest(v)==rec["prediction"],path)
    return v,rec["sha256"]


def aligned(plan,f,split,seed,all_methods):
    case = plan["cases"][f]
    ds = dataset(f)
    info = base.manifest(case["base"])
    receipt = plan["references"]["B"]
    review = read(member(receipt,ds+"/scores.json"))[split][SEEDS.index(seed)]
    a = data.axes(info,split,seed)
    truth = a["y_raw"][:,0].astype("f8")
    path = member(receipt,f"{ds}/{split}/seed_{seed}.npz")
    require(sha(path)==review["points"] and digest(truth)==review["truth"] and review["seed"]==seed,path)
    roles = "APB" if all_methods else "B"
    with np.load(path,allow_pickle=False) as z:
        require(z["dataset_id"].item()==ds and z["split"].item()==split and z["sampling_seed"].item()==seed
                and z["edge_ids"].tolist()==info["edges"] and z["channels"].tolist()==info["outputs"]
                and all(np.array_equal(z[k],a[k]) for k in data.FIELDS) and np.array_equal(z["truth"],truth),path)
        panels = dict(zip(roles,score.arrays(z,roles,truth.shape,np.float64,path)))
    checks = {}
    for role,v in panels.items():
        actual = score.metrics(v,truth)
        archived = review["metrics"][role]
        checks.update(score.compare(actual,archived,archived.keys(),role,1e-12))
    b = case["B"]
    file = f"predictions/seed_{seed}/{split}"
    primary = case["weights"]["B"]
    side = read(member(b,file+".identity.json"))
    require(side==review["qc"]["identity"] and side["checkpoint_sha256"]==primary["sha256"]
            and side["role"]=="B" and side["seed"]==seed and side["split"]==split and
            side["forecast_sha256"]==identifier(case["binding"]),file)
    native_path = member(b,file+".npz")
    with np.load(native_path,allow_pickle=False) as z:
        require(sha(native_path)==review["qc"]["sha256"] and np.array_equal(z["pred_raw"][:,0],panels["B"])
                and np.array_equal(z["y_raw"],a["y_raw"]) and
                all(np.array_equal(z[k],a[k]) for k in data.AXES),file)
    native = read(member(b,split+"_sampling_metrics.json"))["per_seed"][str(seed)]
    checks.update(score.compare(score.metrics(panels["B"],truth),native,(*score.STATES,*score.METRICS[1:]),"B_native"))
    hashes = dict(B=review["qc"]["sha256"],joint=review["points"],truth=review["truth"])
    for r in ("HL" if not all_methods else ("H","L","O4","O6","Q","E")):
        panels[r],hashes[r] = values(plan,f,r,split,seed,a["y_raw"])
    axes = {k:a[k] for k in data.FIELDS}
    axes.update(dataset_id=ds,split=split,sampling_seed=seed,channels=np.array(info["outputs"]),edge_ids=np.array(info["edges"]))
    return panels,truth,axes,hashes,checks


def inputs(plan,f):
    case = plan["cases"][f]
    experts = {r:new(plan,f,r) for r in "HL"}
    for r,m in experts.items():
        cfg = read(member(m["training"],"resolved_config.json"))
        check_fields(cfg["forecast_data"],case["binding"],f)
        require(cfg["forecast_supervision"]==plan["masks"][r] and m["opening"]["passed"]
                and sha(member(m["training"],"best_checkpoint.pt"))==m["weight"]["sha256"],r)
    return dict(dataset=dataset(f),split="validation",seeds=SEEDS,masks=plan["masks"],
                producer=identifier(case["binding"]),B_opening=case["historical_opening"],
                B=case["weights"]["B"],experts=experts)


def validation(plan,f):
    info = inputs(plan,f)
    panel = [aligned(plan,f,"validation",s,False) for s in SEEDS]
    info["predictions"] = [p[3] for p in panel]
    require(len(set(p[3]["truth"] for p in panel))==1,"validation labels")
    return info,panel


def fit(panel,masks):
    fits = {}
    for r in "HL":
        ix = masks[r]["indices"]
        b = np.stack([p[0]["B"][:,ix,0] for p in panel])
        m = np.stack([p[0][r][:,ix,0] for p in panel])
        y = np.stack([p[1][:,ix,0] for p in panel])
        require(b.shape==m.shape==y.shape==(5,1060,703) and b.dtype==m.dtype==y.dtype==np.float64,r)
        out = direct(y-b,m-b)
        alpha = out["weight"]
        objectives = [float(np.abs(b+a*(m-b)-y).mean()) for a in (0.,.5,1.,alpha)]
        require(out["count"]==3725900 and out["votes"]==int(np.count_nonzero(m-b)) and 0<=alpha<=1
                and (out["votes"] or alpha==0) and objectives[-1]<=min(objectives[:3])+1e-10
                and np.allclose(objectives,out["endpoints_0_half_1"]+[out["objective"]],atol=1e-10,rtol=0),r)
        fits[r] = dict(out,boundary=alpha in (0.,1.),original=objectives)
    return fits


def formula(p,lock):
    b = p["B"]
    result = np.full_like(b,np.nan)
    for r in "HL":
        ix = lock["inputs"]["masks"][r]["indices"]
        result[:,ix] = b[:,ix]+lock["fits"][r]["weight"]*(p[r][:,ix]-b[:,ix])
    require(np.isfinite(result).all(),"incomplete fusion")
    return result


def write_panel(plan,f,split,panel,lock):
    rows = []
    for s,(p,y,axes,hashes,checks) in zip(SEEDS,panel,strict=True):
        pred = formula(p,lock)
        path = folder(plan,f)/split/f"seed_{s}.npz"
        checksum = save_prediction(path,**axes,pred_raw=pred[:,None],y_raw=y[:,None],lock_sha256=identifier(lock))
        rows.append(dict(seed=s,sha256=checksum,inputs=hashes,metrics=score.metrics(pred,y),
                         halves={r:score.metrics(pred[:,m["indices"]],y[:,m["indices"]])
                                 for r,m in plan["masks"].items()}))
    if split=="validation":
        for r in "HL":
            require(abs(np.mean([a["halves"][r]["inflow_mae"] for a in rows])-lock["fits"][r]["objective"])<1e-10,r)
    return immutable(folder(plan,f)/split/"scores.json",dict(lock=identifier(lock),rows=rows))


def seal(plan,f):
    root = folder(plan,f)
    path = root/"coefficients.json"
    info,panel = validation(plan,f)
    if not path.exists():
        immutable(path,dict(inputs=info,fits=fit(panel,info["masks"]),at=time.time()))
    lock = read(path)
    require(lock["inputs"]==info,f)
    manifest = write_panel(plan,f,"validation",panel,lock)
    del panel
    # Freshly load the same primary validation points and the sealed coefficients.
    current,replay = validation(plan,f)
    restored = read(path)
    require(restored==lock and current==info and write_panel(plan,f,"validation",replay,restored)==manifest,f)
    proof = dict(validation=manifest,inputs=identifier(info),coefficients=sha(path),passed=True)
    immutable(root/"replay.json",proof)
    immutable(flag(plan,f,"sealed"),dict(proof,replay=sha(root/"replay.json"),at=time.time()))
    event(plan,"seal",f,"两半区 FP64 系数封存、验证重载回放通过")


def locked(plan,f):
    root = folder(plan,f)
    proof = read(flag(plan,f,"sealed"))
    require(proof["passed"] and proof["replay"]==sha(root/"replay.json")
            and proof["coefficients"]==sha(root/"coefficients.json")
            and proof["validation"]==sha(root/"validation/scores.json"),f)
    check_fields(proof,read(root/"replay.json"),f)
    lock = read(root/"coefficients.json")
    require(identifier(lock["inputs"])==proof["inputs"],f)
    return lock


def fuse(plan,f):
    lock = locked(plan,f)
    gate = folder(plan,f)/"test_opening.json"
    if not gate.exists():
        immutable(gate,dict(sealed=sha(flag(plan,f,"sealed")),at=time.time()))
    require(read(gate)["sealed"]==sha(flag(plan,f,"sealed"))
            and read(gate)["at"]>=read(flag(plan,f,"sealed"))["at"],gate)
    panel = [aligned(plan,f,"test",s,False) for s in SEEDS]
    result = write_panel(plan,f,"test",panel,lock)
    immutable(flag(plan,f,"fused"),dict(scores=result,opening=sha(gate)))
    event(plan,"fusion",f,"固定双系数五采样融合测试完成")


def old_stae(plan,f,split):
    case = plan["cases"][f]
    link = case["S"]
    run = sources.Evidence(link["path"],identifier(link["path"]))
    require(run.receipt==link,link)
    run.cfg,run.weight = run.json("resolved_config.json"),case["weights"]["S"]
    run.native = run.json(split+"_sampling_metrics.json")
    summary = read(member(plan["references"]["S"],"summary.json"))["results"][dataset(f)]
    run.scores = [r for r in summary["rows"] if r["split"]==split]
    require([r["seed"] for r in run.scores]==SEEDS,f)
    return run


def paired_row(plan,f,split,s,run,lock,sb):
    p,y,axes,hashes,checks = aligned(plan,f,split,s,True)
    (v,t,sa),_,gaps,old = score.original_s(f,s,run,base.manifest(plan["cases"][f]["base"]),split)
    keep = axes["base_sample_index"]
    require(np.array_equal(np.flatnonzero(sa["slot"]>=23),keep) and np.array_equal(sa["date"][keep],axes["date"])
            and np.array_equal(sa["slot"][keep],axes["target_slot"]) and np.array_equal(t[keep],y),f)
    p["S"] = v[keep].astype("f8")
    hashes["S"] = run.sha(f"predictions/seed_{s}/{split}.npz")
    root = folder(plan,f)/split
    expected = read(root/"scores.json")
    row = expected["rows"][SEEDS.index(s)]
    path = root/f"seed_{s}.npz"
    require(row["seed"]==s and sha(path)==row["sha256"] and expected["lock"]==identifier(lock),path)
    check_fields(hashes,row["inputs"],path)
    with np.load(path,allow_pickle=False) as z:
        require(all(np.array_equal(z[k],v) for k,v in axes.items()) and np.array_equal(z["y_raw"][:,0],y)
                and z["lock_sha256"].item()==identifier(lock),path)
        p["F"] = z["pred_raw"][:,0]
    hashes["F"] = row["sha256"]
    # Verify the saved four-channel formula independently, using one coefficient per original road.
    high = np.zeros(1406,bool)
    high[plan["masks"]["H"]["indices"]] = True
    alpha = np.where(high,lock["fits"]["H"]["weight"],lock["fits"]["L"]["weight"])[None,:,None]
    expert = np.where(high[None,:,None],p["H"],p["L"])
    require(np.array_equal(p["F"],p["B"]+alpha*(expert-p["B"])),path)
    full = {k:score.metrics(v,y) for k,v in p.items()}
    require(full["F"]==row["metrics"] and len(full)==11 and all(v["points"]==len(y)*1406 for v in full.values()),path)
    if split=="test":
        for k in ("S","B"):
            prior = sb[f"{f}/{s}"]["full"][k]
            checks.update(score.compare(full[k],prior,prior.keys(),k+"_SB",1e-12))
    halves,contributions = {},{}
    for r,mask in plan["masks"].items():
        ix = mask["indices"]
        halves[r] = {k:score.metrics(p[k][:,ix],y[:,ix]) for k in ("A","P","B",r,"F")}
        for a,b in (("B","F"),("A","P"),("P","F")):
            contributions.setdefault(a+b,{})[r] = (halves[r][a]["inflow_mae"]-halves[r][b]["inflow_mae"])*len(ix)/1406
    for (a,b),c in contributions.items():
        require(abs(sum(c.values())-full[a]["inflow_mae"]+full[b]["inflow_mae"])<1e-12,(a,b))
    days = {}
    for day in base.DAYS[split]:
        take = axes["date"]==day
        require(take.sum()==265,day)
        days[day] = {k:float(np.abs(v[take,:,0]-y[take,:,0]).mean()) for k,v in p.items()}
    return dict(seed=s,full=full,halves=halves,contributions=contributions,days=days,checks={**checks,**gaps,**old},
                hashes=hashes,missing=0,duplicate=0,nonfinite=0,misaligned=0,truth_gap=0,formula_gap=0)


def pair(plan,f):
    lock = locked(plan,f)
    root = folder(plan,f)
    require(read(flag(plan,f,"fused"))["scores"]==sha(root/"test/scores.json"),root)
    case = plan["cases"][f]
    sb = read(member(plan["references"]["SB"],"pairs.json"))
    results = {}
    for split in ("validation","test"):
        s = old_stae(plan,f,split)
        results[split] = [paired_row(plan,f,split,seed,s,lock,sb) for seed in SEEDS]
    pins = {"30min":("2.696022","2.709861","2.645202","2.658272"),
            "1h":("2.745392","2.669269","2.657820","2.670377"),
            "2h":("2.719327","2.673918","2.663463","2.628539"),
            "day":("2.921759","2.626986","2.594561","2.547823")}
    require(tuple(f"{np.mean([v['full'][k]['inflow_mae'] for v in results['test']]):.6f}" for k in "SAPB")==pins[f],f)
    checksum = immutable(root/"paired.json",results)
    immutable(flag(plan,f,"paired"),dict(sha256=checksum))
    event(plan,"pair",f,"历史 S 逐日裁切，A/P/B 原样复用，十一组输出同窗复算通过")
