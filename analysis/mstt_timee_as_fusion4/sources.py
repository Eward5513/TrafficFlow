"""Authenticate published CPU2 objects. Never call a historical job or its control directory."""
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from MSTT.data.road_flow_classes import resolve_softmix_classes
from MSTT.frozen.protocol import BASE, PLAN as PARENTS, RATE, TASK, digest, path_for
from MSTT.time_calendar import load_calendar, calendar_sha256
from analysis.mstt_timee_high703.calibration import K
from analysis.mstt_timee_loo_decoupled.kalman_effects import PARAMETERS, PARAMETERS_SHA256
from analysis.mstt_timee_loo_decoupled.kalman_sources import GROUPS, group_digest, id_hash
from .protocol import (CONFIG, DAYS, FREQ, GEN, PARENT, PIN, ROOTS, SEEDS, SLOTS, TOL, WIDTH,
                       keys, maximum, pack, read, require, sha)

EPOCHS = [(78,90,41), (88,90,27), (82,85,79), (88,44,77)]
EXPERIMENTS = ("state_aux_gate_tod8_jointhour8_projected_all",
               "timee_frozen_all1_gate_v1", "timee_high703_full_v1")


def ticket(rel, expected=None):
    root = ar.cpu_root()
    ref = ar.REGISTRY/"objects"/ar.identifier(str(rel))/"verified.json"
    data = read(ar.safe(root, ref))
    entries = data["files"]
    rec = dict(path=str(rel), receipt=str(ref), sha256=sha(root/ref), files=len(entries),
               bytes=sum(v["bytes"] for v in entries.values()))
    require(data["path"] == str(rel) and (expected is None or rec == expected), (rel, rec, expected))
    ar.verify(rec)
    return rec


def old_seal():
    return read(ar.cpu_root()/ROOTS["seal"]/"freeze.json")


def previous():
    base = ar.cpu_root()
    refs = {k:ticket(p) for k,p in ROOTS.items()}
    text = (dr.code_root()/idx.INDEX).read_text(encoding="utf-8")
    report = (dr.code_root()/"analysis/mstt_timee_flow_specialists12/report"/PARENT/"REPORT.md").read_text()
    for name, rec in refs.items():
        require(rec["sha256"] in report and any(rec["receipt"] in line and rec["path"] in line
                                                for line in text.splitlines()), name)
    sealed = base/ROOTS["seal"]
    opening = read(sealed/"opening.json")
    z = old_seal()
    cfg = read(dr.code_root()/CONFIG)
    require(z["batch"] == PARENT and opening["sha256"] == PIN == sha(sealed/"freeze.json")
            and z["utc"] < opening["utc"] and z["dates"] == DAYS and z["seeds"] == SEEDS
            and all(z["plan"][k] == v for k,v in cfg.items()) and cfg["tolerance"] == TOL
            and z["plan"]["parents"] == read(PARENTS)["parents"], "Flow12 pin")
    for k, rel in ROOTS.items():
        meta = read(base/rel/"manifest.json")
        require(read(base/refs[k]["receipt"])["identity"] == meta and meta["batch"] == PARENT, rel)
    m = read(base/ROOTS["score"]/"manifest.json")
    require(m["generation"] == GEN and m["jobs"] == z["jobs"] and m["freeze"] == PIN and
            m["seal"] == refs["seal"] and read(base/ROOTS["review"]/"manifest.json")["source"] == refs["score"],
            "joint receipt chain")
    return refs


def official(f, arm, path, run, ck, epoch, src, rec):
    base = ar.cpu_root()
    ds = f"variable_{f}_p5_p15"
    number = "EAS".index(arm)
    folder = path_for(ds, EXPERIMENTS[number], run, path)
    rt.metadata_complete(folder)
    info = delivery.training_info(folder)
    require(info == read(base/rec["receipt"])["identity"] and info["run_id"] == run
            and epoch == EPOCHS[FREQ.index(f)][number], (path,epoch))
    cfg = read(folder/"resolved_config.json")
    require(cfg["train_sampling_seed"] == cfg["model_seed"] == 42 and cfg["evaluation_sampling_seeds"] == SEEDS
            and cfg["physical_definition_version"] == "independent_fcd_v1" and cfg["dataset_id"] == ds
            and cfg["task"] == TASK and cfg["penetration"] == RATE
            and cfg["schedule_sha256"] == src["sources"]["schedule"], (arm, f, "config"))
    stage = folder/"expert" if arm=="A" else folder
    rows = read(stage/"training_history.json")
    key = "I" if arm=="A" else "selection_value"
    require(len(rows)==100 and min(rows,key=lambda r:r[key])["epoch"]+int(arm!="A")==epoch and
            sha(stage/"best_checkpoint.pt")==ck, (path, "I"))
    if arm=="E":
        meta = read(folder/"run_metadata.json")
        require(src["experiment"] == read(BASE)["experiment_id"] == EXPERIMENTS[0]
                and sha(folder/"resolved_config.json") == src["config"]
                and sha(folder/"run_metadata.json") == src["metadata"]
                and meta["best_epoch"]+1 == epoch and meta["epochs_executed"]==100 and not meta["smoke"]
                and meta["data_file_sha256"] == src["train_sha256"]
                and all(cfg[k]==v for k,v in read(BASE).items() if k!="output_root")
                and cfg["calendar_sha256"]==calendar_sha256()==src["sources"]["calendar"], path)
        members = read(base/rec["receipt"])["files"]
        require(len(src["parent_predictions"])==10 and all(members[k]==v for k,v in
                src["parent_predictions"].items()), path)
    elif arm=="A":
        proof = read(stage/"accepted.json")
        require(proof["identity"]["job"]==src["legacy"][arm]["job"] and
                proof["identity"]["dependency"]==src["checkpoint"] and proof["frozen"]==proof["frozen_after"]
                and proof["winners"]["I"]["sha256"]==ck and proof["winners"]["I"]["epoch"]==epoch
                and proof["history"]==sha(stage/"training_history.json")
                and sha(stage/"accepted.json")==src["legacy"][arm]["accepted"], path)
    else:
        proof = read(folder/"selection.json")
        init = read(folder/"initialization.json")
        require(proof["job"]==src["legacy"][arm]["job"] and proof["epochs"]["I"]+1==epoch
                and proof["winners"]["I"]==ck and proof["history"]==sha(folder/"training_history.json")
                and proof["initial"]==sha(folder/"initialization.json") and init["from_scratch"]
                and cfg["high703"]["mask"]==src["high_mask"] and cfg["learning_rate"]==.001, path)
    return dict(**info, epoch=epoch, checkpoint=ck, receipt=rec["receipt"], sha256=rec["sha256"])


def authenticate(f, out, log):
    cpu = ar.cpu_root()
    z = old_seal()
    src = z["inputs"][f]
    ds = f"variable_{f}_p5_p15"
    dataset = dr.resolve_xuancheng_dataset(dataset_id=ds)
    manifest = read(dataset["manifest_path"])
    require(manifest == src["manifest"] and manifest["schedule_seed"]==manifest["fit_sampling_seed"]==42
            and manifest["mode"]==f and manifest["dataset_status"]=="ready"
            and manifest["observation_keys"]==[RATE] and manifest["sampling_seeds"]==SEEDS, ds)
    cfg = dict(dataset_id=ds)
    table = resolve_softmix_classes(cfg)
    cls, road = table["road_class_id"], np.array(table["road_ids"])
    shared = dr.xuancheng26_training_3s_root()
    split = read(shared/"shared/split_manifest.json")
    require(all(split[k]==v for k,v in DAYS.items()) and split["n_his"]==12 and split["num_nodes"]==1406
            and sha(shared/"graph/r_graph.npz")==src["sources"]["graph"]
            and cfg["road_class_identity"]==src["sources"]["classes"]
            and len(set(road))==1406 and digest(cls>=2)==src["high_mask"]
            and np.bincount(cls).tolist()==WIDTH, ds)
    pack(out/"network.npz", road_id=road, cls=cls, decile=table["flow_decile"],
         index=np.arange(1406), train_mean=table["train_mean_inflow"])
    refs, runs = {}, {}
    require([src["run"],src["epoch_zero_based"]+1,src["checkpoint"]]==z["plan"]["parents"][f], f)
    rec = refs["E"] = ticket(src["path"])
    runs[src["path"]] = official(f,"E",src["path"],src["run"],src["checkpoint"],src["epoch_zero_based"]+1,src,rec)
    l = z["jobs"]["Low703-"+f]
    anchors = read(cpu/ROOTS["score"]/"manifest.json")["runs"][l["key"]]
    require(l["dataset_id"]==ds and l["arm"]=="L" and z["validation_receipts"][l["key"]]==anchors["validation"]
            and read(cpu/l["validation_rel"]/"manifest.json")["source"]==src, f)
    for name, field in (("validation","validation_rel"), ("replay","audit_rel")):
        refs["anchor_"+name]=ticket(l[field],anchors[name])
    for arm, family in (("A","frozen"),("S","S")):
        entry = src["legacy"][arm]
        job = entry["job"]
        for name,ref in entry["refs"].items():
            require(ref["sha256"]==z["plan"]["receipt_sha256"][family][job["key"]+"_"+name]
                    and z["plan"]["sources"][family] in ref["path"], ref)
            field = dict(training="result_rel", replay="audit_rel", validation="validation_rel")[name]
            refs[arm+"_"+name]=ticket(job[field],ref)
        path = job["result_rel"]
        runs[path] = official(f,arm,path,job["run_id"],entry["sha256"],entry["epoch"],src,entry["refs"]["training"])
        require(job["freq"]==f and job["dataset_id"]==ds, job)
        if arm=="S":
            require(read(cpu/path/"initialization.json")["supervised"]==np.flatnonzero(cls>=2).tolist(), path)
        else:
            require(job["group"]=="A" and job["experts"]==1, job)
    for key in ("anchor_validation","S_validation","A_replay"):
        p = cpu/refs[key]["path"]/"network.npz"
        with np.load(p) as n:
            require(n["road_id"].dtype.kind=="U" and np.array_equal(n["road_id"],road)
                    and np.array_equal(n["decile"],table["flow_decile"]) and np.array_equal(n["cls"],cls)
                    and (np.all(n["owner"]==0) if key=="A_replay" else np.array_equal(n["high"],cls>=2)),p)
        if key=="anchor_validation":
            require(sha(p)==z["networks"][l["key"]] and
                    sha(p.parent/"validation.json")==z["validation"][l["key"]], p)
    log(f,"authenticated training & replay", len(refs))
    # Remap the locked GPU1 window suffixes, hash opaque files, never read test arrays here.
    windows = {}
    for split_name in ("validation","test"):
        for day,seed in keys(split_name):
            for field in ("all","all_sp_c"):
                path = dr.sampling_window_root(dataset["sampling_root"],seed)/RATE/split_name/day/(field+".npz")
                rel = str(path.relative_to(dr.data_root()))
                expected = [h for k,h in src["windows"].items() if k.endswith("/"+rel)]
                require(len(expected)==1 and sha(path)==expected[0], path)
                windows[rel] = dict(bytes=path.stat().st_size,sha256=expected[0])
    return dict(dataset=manifest, classes=cfg["road_class_identity"], graph=src["sources"]["graph"],
                runs=runs, refs=refs, windows=windows, calendar=calendar_sha256(), anchor=l)


def raw_seed(folder, ck, split, seed):
    path = folder/"predictions"/f"seed_{seed}"/(split+".npz")
    count = 277*len(DAYS[split])
    require(read(path.with_suffix(".identity.json"))==dict(run_id=folder.name,checkpoint_sha256=ck,
            checkpoint_role="inflow",split=split,seed=seed,sample_count=count), path)
    with np.load(path) as v:
        require(len(v.files)==len(set(v.files)) and np.array_equal(v["sample_index"],np.arange(count))
                and np.array_equal(v["target_slot"],np.tile(SLOTS,len(DAYS[split])))
                and np.array_equal(v["window_start_slot"],v["target_slot"]-11),path)
        return np.stack([v["pred_raw"][:,0],v["raw_pred_physical"][:,0]],axis=-2), v["y_raw"][:,0], v["day_index"]


def samples(f, split, log, seal=None, review=False):
    """The second pass takes A and S from the training predictions, not the replay F."""
    if split=="test":
        from .protocol import gate
        gate(seal)
    base = ar.cpu_root()
    z = old_seal()
    src = z["inputs"][f]
    a,s = [src["legacy"][arm] for arm in "AS"]
    jobs = [z["jobs"]["Low703-"+f],a["job"],s["job"]]
    ds = jobs[0]["dataset_id"]
    roots = [base/job["validation_rel" if split=="validation" and "validation_rel" in job else "audit_rel"]
             for job in jobs]
    proofs = [read(folder/(split+".json")) for folder in roots]
    points = []
    for job, proof in zip(jobs,proofs,strict=True):
        require(proof["job"]==job and proof["seeds"]==SEEDS and not proof["missing"],job["key"])
        files = {p:h for row in proof["rows"] for p,h in row["points"].items()}
        require(set(files)=={f"{split}/{seed}/{day}.npz" for day,seed in keys(split)},job["key"])
        points.append(files)
    require(proofs[0]["selection"]==z["checkpoints"][jobs[0]["key"]] and
            proofs[1]["accepted"]["expert"]==read(base/jobs[1]["result_rel"]/"expert/accepted.json")
            and proofs[2]["selection"]==read(base/jobs[2]["result_rel"]/"selection.json"), f)
    cal = load_calendar()
    dataset = dr.resolve_xuancheng_dataset(dataset_id=ds)
    blocks, qc = {}, {}
    for seed in SEEDS:
        e0,y0,dow = raw_seed(base/src["path"],src["checkpoint"],split,seed)
        s0,ys,dsow = raw_seed(base/jobs[2]["result_rel"],s["sha256"],split,seed)
        require(np.array_equal(y0,ys) and np.array_equal(dow,dsow),seed)
        file = base/jobs[1]["result_rel"]/"expert/predictions/I"/split/f"seed_{seed}.npz"
        with np.load(file) as v:
            require(len(v.files)==len(set(v.files)) and str(v["checkpoint"])==a["sha256"]
                    and str(v["run"])==jobs[1]["run_id"] and int(v["seed"])==seed and str(v["split"])==split
                    and v["dates"].tolist()==DAYS[split] and np.array_equal(v["sample"],np.arange(len(y0)))
                    and np.array_equal(v["slot"],np.tile(SLOTS,len(DAYS[split])))
                    and np.array_equal(v["day_index"],dow), file)
            a0, rest = v["pair"], v["rest"]
        for i,day in enumerate(DAYS[split]):
            rel = f"{split}/{seed}/{day}.npz"
            sl = slice(277*i,277*(i+1))
            checks, block = {}, {}
            y = y0[sl]
            require(np.all(rest[sl]==int(cal[day]["arranged_rest"])) and
                    np.all(dow[sl]%7==int(cal[day]["dow"])),rel)
            if not review:
                p = dr.sampling_window_root(dataset["sampling_root"],seed)/RATE/split/day/"all.npz"
                with np.load(p) as w:
                    x = w["x_raw"][:,-1,:,0].copy()
                    require(np.array_equal(w["y_raw"][:,0],y) and np.array_equal(w["day_index"],dow[sl])
                            and np.array_equal(w["target_slot"],SLOTS) and
                            np.array_equal(w["window_start_slot"],SLOTS-11),p)
            for j, (job,folder) in enumerate(zip(jobs,roots,strict=True)):
                path = folder/rel
                require(sha(path)==points[j][rel], path)
                with np.load(path) as v:
                    require(len(v.files)==len(set(v.files)) and str(v["run"])==job["run_id"]
                            and str(v["dataset"])==ds and int(v["seed"])==seed and str(v["day"])==day
                            and str(v["split"])==split and np.array_equal(v["slot"],SLOTS)
                            and np.array_equal(v["sample"],np.arange(sl.start,sl.stop))
                            and np.array_equal(v["rest"],rest[sl]) and np.array_equal(v["y"],y)
                            and (j==1 or np.array_equal(v["dow"],dow[sl])), path)
                    if review and j==0:
                        x = v["x"]
                    require(np.array_equal(v["x"],x),path)
                    e = v["E"]
                    if j==0:
                        block["E"] = e
                        checks["official_E"] = maximum(e.astype(float)-e0[sl],TOL["prediction"],rel)
                    else:
                        arm = "AS"[j-1]
                        checks[arm+"_E"] = maximum(e.astype(float)-block["E"],TOL["prediction"],rel)
                        pure = v["F"]
                        ref = (a0 if j==1 else s0)[sl]
                        require(np.array_equal(pure,ref),path)
                        block[arm] = ref.copy() if review else pure
            require(all(t.shape==(277,1406,2,4) and np.isfinite(t).all() for t in block.values())
                    and y.shape==(277,1406,4) and np.isfinite(y).all() and x.shape==(277,1406)
                    and np.all((x>=0)&(x<=y[...,0])) and np.equal(x,np.floor(x)).all(),rel)
            blocks[day,seed] = dict(block, x=x.astype(float), y=y)
            qc[rel] = dict(checks=checks,truth=digest(y),observed=digest(x),first=sl.start,last=sl.stop-1,
                           rest=int(rest[sl.start]),pure_equal=["A","S"])
        log(f,split,"reread" if review else "paired",len(blocks))
    require(set(blocks)==set(keys(split)),f)
    return blocks, qc


def parameters():
    folder = ar.cpu_root()/ROOTS["seal"]
    z = old_seal()
    history = read(folder/"history.json")
    rec = history["receipt"]
    marker = ar.safe(ar.cpu_root(), rec["receipt"])
    origin = ar.safe(ar.cpu_root(),rec["path"])/"freeze.json"
    require(sha(folder/"history.json")==z["history"] and sha(marker)==rec["sha256"] and
            read(marker)["path"]==rec["path"] and read(marker)["files"]["freeze.json"]==history["freeze"]
            and sha(origin)==history["freeze"]["sha256"],origin)
    ref = read(origin)
    require(ref["supplied_parameters_sha256"]==PARAMETERS_SHA256 and
            ref["coef"]=={f:list(v) for f,v in PARAMETERS.items()} and
            K==history["kalman"]==z["kalman"]=={f:ref["coef"][f][:3] for f in FREQ},"c K lambda")
    for f in FREQ:
        require(all(z["inputs"][f][k]==v for k,v in history["source"]["runs"][f]["E"].items()), f)
    return dict(kalman=K, source=rec, parameter_sha=PARAMETERS_SHA256, history=z["history"])


def priors(f, split, blocks, cls, road, seal=None, review=False):
    if split=="test":
        from .protocol import gate
        gate(seal)
    cpu = ar.cpu_root()
    root = cpu/ROOTS["seal" if split=="validation" else "score"]
    aligned = root/(split+"_aligned.json")
    rows = read(aligned)
    expected = old_seal()["alignment"] if split=="validation" else read(root/"qc.json")["alignment"]
    require(sha(aligned)==expected and len(rows)==len(keys(split))*4 and
            group_digest([(r["name"],r["sha256"]) for r in rows])==GROUPS[split],aligned)
    by_name = {row["name"]:row for row in rows}
    c,k,lam = K[f]
    result = {}
    for (day,seed), v in blocks.items():
        name = f"{f}/{split}_{day}_{seed}.npz"
        row = by_name[name]
        p = root/"prior"/f/split/str(seed)/(day+".npz")
        require(row["truth"]==digest(v["y"]) and row["order"]==id_hash(road)
                and row["missing"]==row["duplicates"]==0 and sha(p)==row["file"],name)
        with np.load(p) as a:
            require(len(set(a.files))==len(a.files) and np.array_equal(a["road_id"],road)
                    and np.array_equal(a["cls"],cls) and np.array_equal(a["slots"],SLOTS)
                    and str(a["dataset"])==f"variable_{f}_p5_p15" and str(a["day"])==day
                    and int(a["seed"])==seed and str(a["split"])==split, p)
            hist = a["A_hist"]
            x, e = v["x"], v["E"][...,0,0].astype(float)
            require(hist.shape==x.shape and np.isfinite(hist).all(),p)
            h = (1-k*(1-c))*hist+k*x if review else hist+k*(x-(1-c)*hist)
            b = e+lam*(h-e) if review else (1-lam)*e+lam*h
            checks = dict(H=maximum(h-a["H"]),BK=maximum(b-a["B_K"]))
        if not review:
            raw = ar.safe(cpu,row["location"])
            require(raw.stat().st_size==row["size"] and sha(raw)==row["sha256"],raw)
            with np.load(raw) as a:
                order = np.asarray(row["permutation"])
                require(np.array_equal(np.sort(order),np.arange(1406)) and np.array_equal(a["edge_id"][order],road)
                        and np.array_equal(a["target_slot"],SLOTS) and np.array_equal(a["A"][:,order],hist)
                        and np.array_equal(a["X"][:,order],x) and np.array_equal(a["Y"][:,order],v["y"][...,0]), name)
                checks["history_E"] = maximum(e-a["T"][:,order],TOL["prediction"],name)
        v.update(hist=hist, H=h, BK=b)
        result[name] = dict(prior=row["file"], source=row["sha256"], checks=checks)
    return result
