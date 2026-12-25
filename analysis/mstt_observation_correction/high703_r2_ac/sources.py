"""Receipt-first provenance. The other checkout is never imported or executed."""
import ast
import csv
import hashlib

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from experiment_delivery import training_info
from MSTT.data.road_flow_classes import default_class_path, load_road_classes
from ..dual_kalman_fusion import sources as parent
from ..kalman_io_bounds.sources import old, window
from ..kalman_io_bounds.science import digest, residual
from . import (BARE, BASE, DATES, FREQ, N, PARENTS, PROTOCOL, REVIEW, ROUTING,
               SEEDS, SOURCE_TOL, TOL, TRAIN)

SLOTS = np.arange(11,288)


def ticket(rel):
    key = ar.REGISTRY/"objects"/identifier(str(rel))/"verified.json"
    file = ar.safe(ar.cpu_root(), key)
    data = read(file)
    entries = data["files"]
    require(data["path"] == str(rel) and entries, file)
    return dict(path=str(rel), receipt=str(key), sha256=sha(file), files=len(entries),
                bytes=sum(v["bytes"] for v in entries.values()))


def routing():
    text = idx.blob_at(ROUTING, idx.INDEX).decode()
    refs, reports = {}, {}
    for label,(module,batch,gen,stages) in PARENTS.items():
        module = "mstt_timee_"+module
        root = ar.RESULTS/"audits"/module/batch/"products/report/all"
        suffixes = ["30min/"] if label=="coop" else ["",*(f+"/" for f in FREQ)]
        docs = b""
        for sub in suffixes:
            file = f"analysis/{module}/report/{batch}/{sub}REPORT.md"
            raw = idx.blob_at(ROUTING,file)
            require(raw and file[9:] in text,file)
            reports[file] = hashlib.sha256(raw).hexdigest()
            docs += raw
        for stage in stages:
            p = root/(gen if (label,stage)==("flow","score") else gen+"_"+stage)
            ref = refs[label+"_"+stage] = ticket(p)
            lines = [r for r in text.splitlines() if ref["receipt"] in r and str(p) in r]
            require(lines and (ref["sha256"] in "".join(lines) or ref["sha256"].encode() in docs),p)
    return refs, reports


def root(plan, key):
    return ar.safe(dr.output_root(), plan["routes"][key]["path"])


def prepare():
    plan = parent.parents()
    refs, reports = routing()
    plan.update(routes=refs, reports=reports, routing=ROUTING, initial=BASE, protocol=PROTOCOL)
    prior = read(dr.tmp_root()/"trafficflow/tasks"/BARE/"delivery.json")
    path = old.verify(prior["archive"])
    acc = read(path/"acceptance.json")
    index = idx.blob_at(BASE,idx.INDEX).decode()
    require(path.name==REVIEW and prior["commit"]==BASE and prior["index_verified"]
            and prior["archive"]["receipt"] in index and acc["scientific"] and acc["archived"]
            and acc["checked_days"]==180 and len(prior["reports"])==5, path)
    for name,h in prior["reports"].items():
        require(h==sha(dr.code_root()/name)==sha(path/name.split("/"+REVIEW+"/")[1])
                and idx.blob_at(BASE,name)==(dr.code_root()/name).read_bytes(),name)
    plan["bare"] = dict(review=prior["archive"], points=acc["points"], summaries=acc["summaries"],
                        locks=acc["fits"], acceptance=sha(path/"acceptance.json"))
    return plan


def seal_check(plan, label):
    path = root(plan,label+"_seal")
    token = read(path/"opening.json")
    z = read(path/"freeze.json")
    require(sha(path/"freeze.json")==token["sha256"] and z["batch"]==PARENTS[label][1]
            and token["utc"]>z["utc"], path)
    if label!="flow":
        require(read(root(plan,label+"_review")/"acceptance.json")["passed"],label)
    return z


def authenticate(plan):
    z, flow, coop = [seal_check(plan,k) for k in ("as","flow","coop")]
    require(z["plan"]["tolerance"]==SOURCE_TOL and z["flow12"]==sha(root(plan,"flow_seal")/"freeze.json")
            and flow["seeds"]==SEEDS and flow["dates"]==dict(train=TRAIN,**DATES),"AS freeze")
    for name in PARENTS["as"][-1]:
        path = root(plan,"as_"+name)
        cfg = read(path/"manifest.json")
        rec = read(dr.output_root()/plan["routes"]["as_"+name]["receipt"])
        require(cfg==rec["identity"] and cfg["generation"]==path.name and cfg["code"]==z["code"],path)
        for k,pr in cfg["parents"].items():
            require(pr==plan["routes"]["as_"+k], (name,k))
        for f in FREQ:
            require(sha(path/f/"members.json")==cfg["members"][f] and
                    all(rec["files"][f+"/"+k]==v for k,v in read(path/f/"members.json").items()),(path,f))
    hfile = root(plan,"flow_seal")/"history.json"
    history = read(hfile)
    ref = history["receipt"]
    prior = ticket(ref["path"])
    require(all(prior[k]==v for k,v in ref.items()) and ref==z["parameters"]["source"],ref)
    origin = read(old.verify(prior)/"freeze.json")
    supplied = idx.blob_at(ROUTING,"analysis/mstt_timee_loo_decoupled/kalman_effects.py")
    constants = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(supplied).body
                 if isinstance(n,ast.Assign) and getattr(n.targets[0],"id","") in ("PARAMETERS","PARAMETERS_SHA256")}
    require(sha(hfile)==flow["history"]==z["parameters"]["history"] and
            sha(dr.output_root()/ref["path"]/"freeze.json")==history["freeze"]["sha256"]
            and constants["PARAMETERS_SHA256"]==origin["supplied_parameters_sha256"]==z["parameters"]["parameter_sha"]
            and origin["coef"]=={f:list(v) for f,v in constants["PARAMETERS"].items()}
            and z["parameters"]["kalman"]==history["kalman"]==flow["kalman"]==
            {f:origin["coef"][f][:3] for f in FREQ},"historical parameters")
    plan["history"] = prior
    plan["locks"] = {}
    plan["aligned"] = {}
    for s in DATES:
        base = root(plan,"flow_"+("seal" if s=="validation" else "score"))
        p = base/(s+"_aligned.json")
        rows = read(p)
        require(sha(p)==(flow["alignment"] if s=="validation" else read(base/"qc.json")["alignment"])
                and len(rows)==len(DATES[s])*20,p)
        plan["aligned"].update({row["name"]:row for row in rows})
    require(len(plan["aligned"])==180,"history keys")
    calendar = dr.code_root()/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"
    with calendar.open(encoding="utf-8") as fp:
        plan["calendar"] = {r["date"]:r for r in csv.DictReader(fp)}
    shared = dr.xuancheng26_training_3s_root()
    split = read(shared/"shared/split_manifest.json")
    require(all(split[k]==v for k,v in dict(train=TRAIN,**DATES).items())
            and split["n_his"]==12 and split["num_nodes"]==1406,"calendar")
    for f in FREQ:
        info = plan["frequencies"][f]
        src = read(root(plan,"as_sources")/f/"result.json")
        prev = flow["inputs"][f]
        refs = src["refs"]
        t = info["models"]["E0"]
        require(src==z["sources"][f] and t["archive"]==refs["E"] and t["path"]==prev["path"]
                and t["sha"]==prev["checkpoint"] and t["epoch"]==prev["epoch_zero_based"]
                and src["calendar"]==sha(calendar) and src["graph"]==info["graph_sha"]
                and src["dataset"]==prev["manifest"] and src["dataset"]["schedule_seed"]==42
                and src["classes"]["train_dates"]==TRAIN and src["classes"]["definition"]=="road_inflow_decile4_v1"
                and src["anchor"]==flow["jobs"]["Low703-"+f],f)
        net = load_road_classes(default_class_path(),expected_sha256=src["classes"]["npz_sha256"])
        with np.load(root(plan,"as_sources")/f/"network.npz") as v:
            cls = v["cls"]
            require(v["road_id"].dtype.kind=="U" and v["road_id"].tolist()==info["edges"]==list(net["road_ids"])
                    and np.array_equal(cls,net["road_class_id"]) and np.array_equal(v["decile"],net["flow_decile"])
                    and np.array_equal(v["train_mean"],net["train_mean_inflow"]) and
                    np.array_equal(v["index"],np.arange(1406)) and np.bincount(cls).tolist()==[421,282,281,422],f)
        info["cls"] = cls.tolist()
        spec = prev["legacy"]["S"]
        job = spec["job"]
        sr = refs["S_training"]
        run = src["runs"][sr["path"]]
        require(job["result_rel"]==sr["path"] and run["run_id"]==job["run_id"]=="20261223T193422_d60fcbb4_high703_"+f
                and run["checkpoint"]==spec["sha256"] and run["epoch"]==spec["epoch"]
                and run["experiment_id"]=="timee_high703_full_v1"
                and all(refs["S_"+k]==v for k,v in spec["refs"].items()),f)
        info["models"]["S"] = dict(run=job["run_id"], experiment=run["experiment_id"], epoch=run["epoch"]-1,
            sha=run["checkpoint"], path=sr["path"],archive=sr)
        info["replays"] = {k:refs[k] for k in ("anchor_validation","anchor_replay","S_validation","S_replay")}
        info["anchor"] = src["anchor"]["run_id"]
        require(info["schedule"]==prev["sources"]["schedule"],f)
        a,b0,b1 = (z["fits"][f][k]["full"]["t"] for k in ("aH","b0","b1"))
        c,k,lam = z["parameters"]["kalman"][f]
        bare = plan["checked"][f+"_lock"]
        require(c==bare["c"] and abs((1-c)-info["train"]["X"]/info["train"]["Y"])<=1e-15
                and all(0<=v<=1 for v in (a,b0,b1,lam)),f)
        plan["locks"][f] = dict(c=c,K=k,lam=lam,FIX=a,EQ=.5,beta=[b0,b1],bare=bare)
        if f=="30min":
            for name,model in (("T","E0"),("S","S")):
                rec, pin = coop["parents"][name],info["models"][model]
                require(rec["checkpoint"]==pin["sha"] and rec["epoch_zero_based"]==pin["epoch"]
                        and rec["path"]==pin["path"] and rec["run"]==pin["run"],name)
            require(coop["kalman"]==[c,k,lam] and coop["beta"]==[b0,b1],f)
            plan["coop_weight"] = coop["fits"]["0"]["full"]["t"]


def specialist(info):
    pin = info["models"]["S"]
    path = old.verify(pin["archive"])
    expected = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(),"all_sp_c","all","p5_p15",42,
        dataset_id=info["dataset"],physical_version="independent_fcd_v1",model_name="MSTT",
        experiment_id=pin["experiment"],run_id=pin["run"],result_rel=pin["path"])
    require(path==expected and [p for p in dr.training_candidates(path) if p.is_dir()]==[path]
            and training_info(path)==read(dr.output_root()/pin["archive"]["receipt"])["identity"],path)
    cfg,sel,init,history = [read(path/(k+".json")) for k in
                            ("resolved_config","selection","initialization","training_history")]
    require(init["from_scratch"] and init["supervised"]==np.flatnonzero(np.array(info["cls"])>=2).tolist()
            and sel["initial"]==sha(path/"initialization.json") and sel["history"]==sha(path/"training_history.json")
            and len(history)==100 and min(history,key=lambda v:v["selection_value"])["epoch"]==sel["epochs"]["I"]==pin["epoch"]
            and pin["sha"]==sel["winners"]["I"]==sha(path/"best_checkpoint.pt")
            and cfg["schedule_sha256"]==info["schedule"] and cfg["task"]=="AllSpC2All"
            and cfg["train_sampling_seed"]==cfg["model_seed"]==42 and cfg["evaluation_sampling_seeds"]==SEEDS
            and cfg["physical_definition_version"]=="independent_fcd_v1" and cfg["dataset_id"]==info["dataset"],path)
    for key,ref in info["replays"].items():
        folder = old.verify(ref)
        s = "validation" if key.endswith("validation") else "test"
        rec = read(folder/(s+".json"))
        require(not rec["missing"] and rec["seeds"]==SEEDS and rec["job"]["run_id"]==
                (pin["run"] if key.startswith("S") else info["anchor"]),folder)
        if key.startswith("S"):
            require(rec["selection"]==sel,folder)
        files = read(dr.output_root()/ref["receipt"])["files"]
        rows = {p:h for row in rec["rows"] for p,h in row["points"].items()}
        require(set(rows)=={f"{s}/{seed}/{day}.npz" for seed in SEEDS for day in DATES[s]}
                and all(h==files[p]["sha256"] for p,h in rows.items()),folder)
        if s=="validation":
            with np.load(folder/"network.npz") as v:
                require(v["road_id"].tolist()==info["edges"] and v["cls"].tolist()==info["cls"],folder)
    return pin["sha"]


def point(key, edges, j):
    return [*key, 11+j//1406, edges[j%1406]]


class Check:
    def __init__(self, key, edges):
        self.key, self.edges, self.rows = key, edges, {}

    def __call__(self, name, diff, tol=TOL):
        v = np.abs(diff).reshape(-1,N)
        peak = v.max(0)
        j = int(peak.argmax())
        first = int((peak>0).argmax()) if peak[j]>0 else None
        row = dict(max=float(peak[j]),at=point(self.key,self.edges,j),component=int(v[:,j].argmax()),
                   first=None if first is None else point(self.key,self.edges,first),tol=tol)
        self.rows[name] = row
        require(row["max"]<=tol,(name,row))


def states(a):
    require(a.shape==(277,1406,4) and np.isfinite(a).all(),a.shape)
    return a.reshape(N,4).T.astype("f8",order="C")


def published(info,s,seed,sl,cal,y):
    values = {}
    for role,pin in info["models"].items():
        p = dr.output_root()/pin["path"]/"predictions"/f"seed_{seed}"/(s+".npz")
        n = 277*len(DATES[s])
        require(read(p.with_suffix(".identity.json"))==dict(checkpoint_role="inflow",run_id=pin["run"],
            checkpoint_sha256=pin["sha"],sample_count=n,seed=seed,split=s),p)
        v = old.members(p,["pred_raw","y_raw","sample_index","target_slot","window_start_slot","day_index"])
        require(np.array_equal(v["sample_index"],np.arange(n)) and np.array_equal(v["target_slot"][sl],SLOTS)
                and np.array_equal(v["window_start_slot"][sl],SLOTS-11) and np.all(v["day_index"][sl]==int(cal["dow"]))
                and np.array_equal(states(v["y_raw"][sl,0]),y),p)
        values[role] = states(v["pred_raw"][sl,0])
    return values


def inputs(plan,key,check,reread=False):
    f,s,seed,date = key
    info,lock = plan["frequencies"][f], plan["locks"][f]
    rel = f"{s}/{seed}/{date}"
    entry = plan["days"][f][rel]
    require(entry["key"]==key,key)
    (u,h,x,y,F,delta),_ = parent.arrays(entry)
    day = DATES[s].index(date)
    cal = plan["calendar"][date]
    require(cal["split"]==s and (x>=0).all() and (x<=y).all() and
            all(np.array_equal(a,np.rint(a)) and not np.any(residual(a)) for a in (x,y)),key)
    sl = slice(day*277,(day+1)*277)
    if not reread:
        shared, span, truth, observed = old.inputs(info,s,seed,day)
        require(span==sl and np.array_equal(y,truth.T) and np.array_equal(observed,x[0])
                and np.array_equal(window(info,s,seed,date,shared,sl).T,x),key)
    official = published(info,s,seed,sl,cal,y)
    check("U_official",u-official["E0"],0)
    check("H_official",h-official["H"],0)
    for role in ("anchor","S"):
        ref = info["replays"][role+("_validation" if s=="validation" else "_replay")]
        path = dr.output_root()/ref["path"]/(rel+".npz")
        with np.load(path) as a:
            require(len(set(a.files))==len(a.files) and str(a["run"])==
                    (info["anchor"] if role=="anchor" else info["models"]["S"]["run"])
                    and str(a["day"])==date and str(a["split"])==s and str(a["dataset"])==info["dataset"]
                    and int(a["seed"])==seed and np.array_equal(a["slot"],SLOTS)
                    and np.array_equal(a["sample"],np.arange(sl.start,sl.stop))
                    and (a["rest"]==int(cal["arranged_rest"])).all() and (a["dow"]==int(cal["dow"])).all()
                    and np.array_equal(states(a["y"]),y) and np.array_equal(a["x"].ravel(),x[0]),path)
            if role=="anchor":
                t = states(a["E"][...,0,:])
                check("AS_official",t-u,SOURCE_TOL["prediction"])
            else:
                check("S_E_AS",states(a["E"][...,0,:])-t,SOURCE_TOL["prediction"])
                check("F_official",states(a["F"][...,0,:])-official["S"],0)
    spec = official["S"]
    if reread:
        return t,spec,official["H"],x,y
    stage = "seal" if s=="validation" else "score"
    row = plan["aligned"][f"{f}/{s}_{date}_{seed}.npz"]
    prior = root(plan,"flow_"+stage)/"prior"/f/(rel+".npz")
    raw = ar.safe(dr.output_root(),row["location"])
    require(row["missing"]==row["duplicates"]==0 and row["order"]==
            hashlib.sha256(("\n".join(info["edges"])+"\n").encode()).hexdigest()
            and sha(prior)==row["file"] and raw.stat().st_size==row["size"] and sha(raw)==row["sha256"],raw)
    with np.load(prior) as v, np.load(raw) as a:
        order = np.array(row["permutation"])
        require(np.array_equal(np.sort(order),np.arange(1406)) and a["edge_id"][order].tolist()==info["edges"]
                and v["road_id"].tolist()==info["edges"] and v["cls"].tolist()==info["cls"]
                and str(v["dataset"])==info["dataset"] and str(v["day"])==date and str(v["split"])==s
                and int(v["seed"])==seed and np.array_equal(v["slots"],SLOTS) and np.array_equal(a["target_slot"],SLOTS)
                and np.array_equal(a["X"][:,order].ravel(),x[0]) and np.array_equal(a["Y"][:,order].ravel(),y[0])
                and np.array_equal(a["A"][:,order],v["A_hist"]),prior)
        hist = v["A_hist"].ravel().astype(float)
        check("history_E",t[0]-a["T"][:,order].ravel(),SOURCE_TOL["prediction"])
        check("history_H",hist-h[0],SOURCE_TOL["prediction"])
        j = hist+lock["K"]*(x[0]-(1-lock["c"])*hist)
        bk = (1-lock["lam"])*t[0]+lock["lam"]*j
        check("prior_J",j-v["H"].ravel(),SOURCE_TOL["identity"])
        check("prior_BK",bk-v["B_K"].ravel(),SOURCE_TOL["identity"])
    bare = lock["bare"]
    inc = bare["alpha"]*(h[:2]-u[:2])+bare["beta"]*(x[:2]-bare["p"]*h[:2])
    check("bare_I",inc[0]-delta)
    check("bare_F",F-u[0]-delta,0)
    folder = dr.output_root()/plan["bare"]["points"][f]["path"]/rel
    with np.load(folder/"points.npz") as data:
        check("bare_O",inc[1]-data["B"],0)
        dc = (inc[1]+delta)/2
        check("bare_C",dc-data["C"],0)
    scores = {k+suffix:float(abs((np.maximum(v,x[0]) if suffix else v)-y[0]).mean())
              for k,v in (("A",F),("C",u[0]+dc)) for suffix in ("","-X4")}
    return t,spec,h,x,y,dict(hist=hist,official=u,bare=scores,bk=bk)


def historical(plan,key,check,values,extra,t,spec,x,y,cls):
    f,split,seed,date = key
    phase,side = ("seal","full") if split=="validation" else ("score","test")
    folder = root(plan,"as_"+phase)/f
    file = folder/side/f"{date}_{seed}.npz"
    lock = plan["locks"][f]
    high = cls>=2
    day,draw = DATES[split].index(date),SEEDS.index(seed)
    with np.load(folder/(side+".npz")) as a:
        require(a["days"].tolist()==DATES[split] and a["seeds"].tolist()==SEEDS
                and a["methods"].tolist()[5:8]==["D0","BK","NK"] and a["methods"].tolist()[11:]==["D0K","R2K"]
                and a["cells"].tolist()[:3]==["all","low","high"],folder)
        sums = a["sums"][day,draw]
        mae = a["mae"][day,draw]
    v = old.members(file,["p","A2","D0"])
    p = v["p"].reshape(-1,N)
    result = {}
    for w,name in (("FIX","A2"),("EQ","D0")):
        direct = values[w+".P"]
        check(w+"_high_final",(direct-states(v[name][...,0,:]))*high,0)
        result[w] = {}
        for step,i,j in (("P",1,5),("QA",7,11),("RA",12,11),("ZA",12,11)):
            bound = int(step=="ZA")
            ref = p[i] if w=="FIX" else np.where(high,p[j],p[i])
            if bound:
                ref = np.maximum(ref,x[0])
            check(w+"_AS_"+step,values[w+"."+step][0]-ref,SOURCE_TOL["identity"])
            expected = mae[i,bound] if w=="FIX" else (sums[i,bound,1,1]+sums[j,bound,2,1])/N
            score = float(abs(ref-y[0]).mean())
            require(abs(score-expected)<=SOURCE_TOL["identity"],(file,w,step,score,expected))
            result[w][step] = score
    if f=="30min":
        base = root(plan,"coop_"+phase)
        path = base/"points"/date/f"{seed}.npz"
        stats = read(base/"stats.json")["summary"]
        with np.load(path) as a:
            labels = a["methods"].tolist()
            require(a["road"].tolist()==plan["frequencies"][f]["edges"] and np.array_equal(a["slot"],SLOTS)
                    and np.array_equal(a["cls"],cls[:1406]) and str(a["day"])==date and int(a["seed"])==seed
                    and np.array_equal(a["prior"].ravel(),extra["hist"]) and np.array_equal(a["x"].ravel(),x[0])
                    and np.array_equal(states(a["y"]),y),path)
        points = old.members(path,["p"])["p"]
        u = extra["official"][0]
        hist = extra["hist"]
        ji = hist+lock["K"]*(x[0]-(1-lock["c"])*hist)
        r = values["r"]
        for w,weight in (("EQ",.5),("FIX",plan["coop_weight"])):
            base_i = u+weight*high*(spec[0]-u)
            q = (1-lock["lam"])*base_i+lock["lam"]*ji
            for stage,step,pred in zip(("direct","K","R2","floor"),("P","QA","RA","ZA"),
                                       (base_i,q,r*q,np.maximum(r*q,x[0])),strict=True):
                label = "0."+w+"."+stage
                ref = points[labels.index(label)].ravel()
                check("coop_"+label,pred-ref,SOURCE_TOL["identity"])
                check("AS_coop_"+label,values[w+"."+step][0]-ref,SOURCE_TOL["prediction"])
                score = float(abs(ref-y[0]).mean())
                require(abs(score-stats[label]["blocks"][day][draw])<=SOURCE_TOL["identity"],label)
                result[label] = score
    return result
