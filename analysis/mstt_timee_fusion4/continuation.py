"""CPU stages in the single-A continuation. Old predictions are opened only after the joint seal."""
import numpy as np

import experiment_archive as ar
import experiment_index as idx
from MSTT.fusion4.extension import ALL, FREQ, PRE, barrier, history_paths, view
from MSTT.fusion4.protocol import (DAYS, SEEDS, ROLES, PROJECT, digest, inputs, initial_values, mapped_check,
                                   product, progress, read, receipt, record, require, scratch, sealed, sha)
from analysis.mstt_timee_as_fusion4.protocol import pack
from . import audit, continuation_review as independent
from .continuation_points import CORE, TIE, analyze, compare, methods


def initial(s,out):
    audit.initial(s,out)
    init = read(out/"initial.json")
    require(init["input_sha"]==s["input_sha"] and init["fit"]["n"]==7789240
            and init["seed"]==42 and init["dates"]==DAYS["train"] and init["slots"]==[11,287],"train-only")
    return dict(runs=inputs(s)["refs"],fit=sha(out/"initial.json"))


def audit_epochs(s,out):
    from MSTT.coop.training import saved
    root = product(s,"A_training")
    ident = inputs(s)
    h = [read(root/"epoch_zero.json"),*read(root/"training_history.json")]
    sel = read(root/"selection.json")
    meta = read(root/"run_metadata.json")
    require(meta["updates"]==3470 and len(h)==11 and meta["selection"]==sel
            and sel["epochs"]["I"]==min(range(1,11),key=lambda i:h[i]["I"])
            and sel["fallback"]==min(range(11),key=lambda i:h[i]["I"]),"validation choice")
    proofs = []
    for e,row in enumerate(h):
        require([d["seed"] for d in row["draws"]]==SEEDS and len(row["files"])==5
                and row["n"]==7789240 and row["epoch"]==e and row["J"]==row["I"]
                and row["panel"]["current_max"]==0 and min(row["panel"]["history_mae"])>0,e)
        if not e:
            continue
        progress("all",phase="verify joint state",epoch=e)
        ck = saved(root/f"epochs/joint_{e}.pt")
        require(ck["job"]==s["jobs"]["A"] and ck["input_sha"]==s["input_sha"] and ck["epoch"]==e
                and ck["history"]==h[1:e+1] and ck["global_step"]==347*e and ck["partial"] is None
                and ck["gains"].tolist()==row["gains"] and set(ck["optim"])==set(ck["lr"])==set("HL")
                and int(ck["adam"]["state"][0]["step"])==347*e and ck["config_sha"]==sel["config"]
                and ck["c"]==initial_values(s)["c"] and all(v["last_epoch"]==e-1 for v in ck["lr"].values())
                and all(int(v["step"])==347*e for opt in ck["optim"].values() for v in opt["state"].values())
                and all(digest(v.numpy())==row["rng"][k] for k,v in ck["branch_rng"].items()),e)
        for k in ROLES:
            fingerprints = {key:digest(t.numpy()) for key,t in ck["models"][k].items()}
            require(fingerprints==row["states"][k],(k,e))
            if k in "TR":
                require(fingerprints==ident["parents"][k]["state"] and row["displacement"][k]==0
                        and all(d["drift"][k]==0 for d in row["draws"]),k)
        rows = read(root/f"monitoring/steps_{e}.json")
        require(len(rows)==347 and [r["n"] for r in rows]==[16]*346+[4]
                and rows[0]["scalar"]["start"]==h[e-1]["gains"] and rows[-1]["scalar"]["end"]==row["gains"]
                and all(a["scalar"]["end"]==b["scalar"]["start"] for a,b in zip(rows,rows[1:]))
                and all(abs(r["loss"]-r["F"])<2e-5 and set(r["branches"])==set("HL")
                        and 0<=r["scalar"]["end"][0]<=8 and 0<=r["scalar"]["end"][1]<=1 for r in rows),e)
        if e in (1,5,10):
            modules = read(root/f"monitoring/probe_{e}.json")["modules"]
            require(set(modules)==set("HL") and all(m["terms"]==["F"] and m["base_detached"]
                    and m["post"]<=5.0001 and m["component_hash"]["F"]==m["total_hash"]
                    for m in modules.values()),("probe",e))
        proofs.append(dict(epoch=e,order=row["order"],rng=row["rng"],updates=ck["global_step"],
                       clipped={k:sum(r["branches"][k]["pre"]>5 for r in rows) for k in "HL"},
                       scalar_max=max(r["scalar"]["check"]["max"] for r in rows)))
    record(out/"evidence.json",proofs)
    return sel,h


def calibration(s,out):
    init = initial_values(s)
    sel,h = audit_epochs(s,out)
    data = audit.load(s,"validation",arms="0A")
    fits = audit.validate_fits(s,out,*data[:4],init["c"],models="03A",scopes=("U",),threads=3)
    z = dict(batch=s["batch"],code=s["code"],job=s["jobs"]["A"],plan=s["plan"],input_sha=s["input_sha"],
             c=init["c"],gains={"0":init["fp32"],"A":h[sel["epochs"]["I"]]["gains"]},selected={"A":sel},
             fits=fits,historical=audit.old_coefficients(s["frequency"]),dates=DAYS,seeds=SEEDS,
             references={k:receipt(k,s) for k in PRE[:-1]})
    z["methods"] = methods(z)
    z["validation"] = analyze(s,out,"validation",z,data)
    for g in "03A":
        require(abs(z["validation"][g+"_cal"]-fits[g]["U"]["full"]["mae"])<TIE,g)
    z.update(utc=idx.timestamp(),blocks=sha(out/"blocks.npz"),stats=sha(out/"statistics.json"))
    record(out/"parameters.json",z)
    return dict(runs={s["frequency"]:z["references"]},parameters=sha(out/"parameters.json"))


def seal(s,out):
    frozen,verified,orders = {},{},{}
    for f in FREQ:
        local = view(s,f)
        z = frozen[f] = sealed(local,"calibration","parameters.json")
        verified[f] = {k:receipt(k,local) for k in PRE}
        require(all(z["references"][key]==verified[f][key] for key in PRE[:-1])
                and z["input_sha"]==s["input_sha"][f] and z["job"]==s["jobs"][f]
                and z["plan"]==local["plan"] and z["methods"]==methods(z)
                and z["historical"]==audit.old_coefficients(f) and z["dates"]==DAYS and z["seeds"]==SEEDS
                and z["blocks"]==sha(product(local,"calibration")/"blocks.npz"),f)
        rows = sealed(local,"calibration","evidence.json")
        orders[f] = [(r["order"],r["rng"]) for r in rows]
    require(orders["1h"]==orders["2h"]==orders["day"] and len(set(s["input_sha"].values()))==3,"streams")
    policy = dict(averages=[FREQ,ALL],weights="equal frequency, date and draw",
                  sign="left minus right, relative to left mean",tie=TIE,
                  conditions="zero, missed positive, seen positive, half, class, C3 by observation, date, road, hour",
                  full_solutions_only=True,test_epochs=["0","A"],core=CORE,
                  lower_bound="max(X,Q) or max(X,R2(Q)), inflow only",r2="X=0 C0,C1 once signed",
                  recommendations="compare fixed networks across all frequencies, no test routing",
                  reuse="read archived 30min blocks and projections with original parameters, no refit")
    body = dict(cohort=view(s,"1h")["cohort"],verified=verified,frozen=frozen,policy=policy,
                utc=idx.timestamp(),branch=idx.ref(),code=s["code"])
    record(out/"freeze.json",body)
    check = read(out/"freeze.json")
    require(check["frozen"]==frozen and check["verified"]==verified and check["cohort"]==body["cohort"],"readback")
    record(out/"opening.json",dict(batch=s["batch"],utc=idx.timestamp(),sha256=sha(out/"freeze.json")))
    return dict(runs=verified,opening=sha(out/"opening.json"))


def prepare_test(s):
    audit.prepare_test(s)


def score(s,out):
    z = barrier(s)
    mapping = read(scratch(s)/"test_mapping.json")
    require(len(mapping)==25,s["frequency"])
    record(out/"test_mapping.json",mapping)
    analyze(s,out,"test",z,audit.load(s,"test",arms="0A"))
    return dict(runs={k:receipt(k,s) for k in (*PRE,"seal","origin","A_test")})


def review(s,out):
    z = barrier(s)
    require(z["methods"]==methods(z) and z["historical"]==audit.old_coefficients(s["frequency"]),"frozen")
    result = dict(training=independent.training(s,out,z))
    for split,k in (("validation","calibration"),("test","score")):
        result[split] = independent.verify(s,z,split,product(s,k),out)
    record(out/"acceptance.json",result)
    return dict(runs={k:receipt(k,s) for k in (*PRE,"seal","origin","A_test","score")})


def reuse(s,out):
    barrier(s)
    old = s["plan"]["reuse"]
    paths = history_paths(s["plan"])
    refs = {}
    index = (PROJECT/idx.INDEX).read_text().splitlines()
    for name,rel in paths.items():
        marker = ar.REGISTRY/"objects"/ar.identifier(rel)/"verified.json"
        item = dict(path=rel,receipt=str(marker),sha256=old["receipt_sha256"][name])
        progress("all",phase="read-only CPU2",object=name)
        require(ar.verify(item)==ar.cpu_root()/rel and any(rel in line and str(marker) in line
                and old["batch"] in line for line in index),name)
        files = read(ar.cpu_root()/marker)["files"]
        refs[name] = dict(item,files=len(files),bytes=sum(v["bytes"] for v in files.values()))
    root = {k:ar.cpu_root()/v for k,v in paths.items()}
    origin = read(root["seal"]/"freeze.json")
    review_meta = read(root["review"]/"manifest.json")
    require(origin["batch"]==old["batch"] and origin["selected"]["A"]["epochs"]["I"]==1
            and origin["code"].startswith("07ce97aa") and review_meta["code"].startswith("7f2ac20c")
            and sha(root["seal"]/"freeze.json")==read(root["seal"]/"opening.json")["sha256"]
            and all(refs[k]==review_meta[k] for k in ("score","origin","seal"))
            and origin["initial"]==refs["initial"] and all(origin["verified"][k]==refs[k]
            for k in ("A_training","A_validation")) and origin["historical"]==audit.old_coefficients("30min"),"prior")
    ar.atomic(scratch(s)/"inputs.json",(root["initial"]/"inputs.json").read_bytes())
    local = dict(s,input_sha=origin["input_sha"],source_batch=old["batch"],
                 paths={**s["paths"],**{k:v for k,v in paths.items() if k!="seal"}})
    z = dict(c=origin["c"],historical=origin["historical"],gains={k:origin["gains"][k] for k in "0A"},
             fits={k:{"U":origin["fits"][k]["U"]} for k in "03A"},selected={"A":origin["selected"]["A"]})
    z["methods"] = methods(z)
    record(out/"parameters.json",z)
    checked = dict(training=independent.training(local,out,z))
    for split,key in (("validation","seal"),("test","score")):
        record(out/(split+"_mapping.json"),mapped_check(local,inputs(local),split))
        analyze(local,out/split,split,z,audit.load(local,split,arms="0A"),root[key])
        checked[split] = independent.verify(local,z,split,out/split,out)
    record(out/"acceptance.json",checked)
    record(out/"historical.json",refs)
    return dict(runs=refs,seal=receipt("seal"),historical_input=origin["input_sha"],source_batch=old["batch"])


def evidence(s,f,split):
    if f=="30min":
        return product(s,"30min_reuse")/split
    return product(s,f+("_calibration" if split=="validation" else "_score"))


def summarize(s,out,split):
    blocks = {}
    for f in ALL:
        path = evidence(s,f,split)
        with np.load(path/"blocks.npz") as arrays:
            blocks[f] = {k:arrays[k] for k in arrays.files}
        require(all(v.shape==(len(DAYS[split]),5) and np.isfinite(v).all() for v in blocks[f].values()),f)
        require(compare(s["plan"],blocks[f],split)==read(path/"pairs.json"),f)
    table = {}
    for label,group in (("new",FREQ),("all",ALL)):
        cube = {k:np.stack([blocks[f][k] for f in group]) for k in blocks["1h"]}
        means = {k:a.mean(0) for k,a in cube.items()}
        pack(out/(label+"_"+split+".npz"),frequency=group,days=DAYS[split],seeds=SEEDS,**cube)
        pairs = compare(s["plan"],means,split)
        for left,right in s["plan"]["primary"]+s["plan"]["secondary"]:
            for post in ("","_R2"):
                a,b = cube[left if left=="0_T" else left+post],cube[right+post]
                d = a-b
                v = pairs[left+"-"+right+post]
                require(abs(v["mean"]-d.mean((1,2)).mean())<TIE and
                        abs(v["relative"]-d.mean()/a.mean())<TIE,"macro pairing")
                i,j,k = np.unravel_index(d.argmin(),d.shape)
                v.update(raw=[int(m.sum()) for m in (d>TIE,abs(d)<=TIE,d< -TIE)],
                         raw_worst=[group[i],DAYS[split][j],SEEDS[k],d.min()],
                         drop_freq={f:np.delete(d,h,0).mean() for h,f in enumerate(group)})
        table[label] = dict(pairs=pairs,means={k:b.mean() for k,b in means.items()},freq=group,
                            draws={k:b.mean(0).tolist() for k,b in means.items()})
    record(out/(split+".json"),table)


def summary(s,out):
    from .continuation_tables import chart
    accepted = {f:read(product(s,f+("_reuse" if f=="30min" else "_review"))/"acceptance.json") for f in ALL}
    for split,count in (("validation",7789240),("test",9736550)):
        require(all(len({accepted[f][split][k] for f in ALL})==1 for k in ("y","road","slots"))
                and all(accepted[f][split]["n"]==count and accepted[f][split]["maximum"]<TIE for f in ALL),
                "cross-frequency truth, order or replay")
        summarize(s,out,split)
    training = {f:read(product(s,f+"_A_training")/"run_metadata.json") for f in FREQ}
    verify = {k:receipt(k) for k in s["paths"] if k!="summary"}
    for name,rec in verify.items():
        require(rec["path"]==s["paths"][name] and sha(ar.cpu_root()/rec["receipt"])==rec["sha256"],name)
    stats = dict(steps=sum(v["updates"] for v in training.values()),validation=sum(
            len(read(product(s,f+"_A_validation")/"trajectory.json"))*5 for f in FREQ),
            test=sum(len(read(product(s,f+"_"+k)/"test.json")["files"]) for f in FREQ for k in ("origin","A_test")))
    require(stats==dict(steps=10410,validation=165,test=30) and len(verify)+1==len(s["paths"]),"census")
    record(out/"acceptance.json",dict(counts=stats,review=accepted,verified=verify))
    chart(s,out)
    return dict(runs=verify,counts=stats,seal=receipt("seal"))
