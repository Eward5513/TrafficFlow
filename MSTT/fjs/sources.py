"""Authenticate each cohort and build one read-only cache per split, in draw/day/slot order."""
from pathlib import Path
import numpy as np

import data_root as dr
import experiment_archive as ar
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import configuration, COUNTS, DAYS, SEEDS, RATE, digest, stable
from MSTT.fusion4 import protocol as p
from MSTT.data.mapped_windows import open_mapped_split
from MSTT.data.dataset import input_scaler
from MSTT.config import task_spec
from MSTT.time_calendar import attach, load_calendar
from MSTT.data.road_flow_classes import resolve_softmix_classes
from analysis.mstt_timee_as_fusion4.sources import raw_seed
from analysis.mstt_timee_fusion4.audit import old_coefficients
from .protocol import OLD, local, prior, old, job, name, opened, archive


def windows(s,f,split,seed):
    cfg = configuration(job(s,f,"J1"))
    root = local(s,f)
    identity = read(root/"inputs.json")
    if split!="test":
        return p.windows(dict(scratch=str(root)),cfg,identity,split,seed)
    opened(s)
    source = dr.sampling_window_root(cfg["sampling_root"],seed)
    d = open_mapped_split(source,RATE,split,input_type="all_sp_c",target_type="all",n_his=12,num_nodes=1406,
                          output_steps=1,expected_count=COUNTS[split],cache_dir=root/"mapped")
    files = {str(source/RATE/split/day/(k+".npz")) for day in DAYS[split] for k in ("all_sp_c","all")}
    require(d.manifest["days"]==DAYS[split] and seed in SEEDS and
            {r["path"]:r["sha256"] for r in d.manifest["sources"]}=={v:identity["windows"][v] for v in files}
            and np.array_equal(d.target_slot,np.tile(np.arange(11,288),5))
            and np.array_equal(d.window_start_slot,d.target_slot-11),split)
    return attach(d,split)


def source_parameters(s,f):
    path = prior(s,f,"seal")
    freeze = read(path/"freeze.json")
    token = read(path/"opening.json")
    cohort = freeze if f=="30min" else freeze["cohort"]
    require(token["sha256"]==sha(path/"freeze.json") and token["utc"]>freeze["utc"]
            and token["batch"]==cohort["batch"]==s["plan"]["batches"][int(f!="30min")],path)
    z = freeze if f=="30min" else freeze["frozen"][f]
    if f!="30min":
        require(z["batch"]==cohort["batch"] and z["job"]==cohort["jobs"][f]
                and z==read(prior(s,f,"calibration")/"parameters.json"),f)
    require(z["selected"]["A"]==read(prior(s,f,"A_training")/"selection.json")
            and z["historical"]==old_coefficients(f),f)
    return dict(epoch=z["selected"]["A"]["epochs"]["I"],A=z["gains"]["A"],
                A_cal=z["fits"]["A"]["U"]["full"]["gains"],origin=z["fits"]["0"]["U"]["full"]["gains"],
                c=z["c"],historical=z["historical"])


def cache(s,f,split,folder):
    test = split=="test"
    if test:
        opened(s)
    cfg = configuration(job(s,f,"J1"))
    table = resolve_softmix_classes(cfg.copy())
    identity = read(local(s,f)/"inputs.json")
    mu,std = input_scaler(Path(cfg["data_root"]),RATE,task_spec("AllSpC2All"))
    init = prior(s,f,"initial")
    a = prior(s,f,"A_training")
    ref = source_parameters(s,f)
    days = DAYS[split]
    seeds = [42] if split=="train" else SEEDS
    proof,truth,parts = {},{},{}
    for seed in seeds:
        p.progress(f,phase="source",split=split,seed=seed)
        d = windows(s,f,split,seed)
        x,y = d.x_raw[:,-1,:,0],d.y_raw[:,0]
        require(len(d)==len(days)*277 and np.all((x>=0)&(x<=y[...,0])) and np.isfinite(y).all()
                and np.equal(x%1,0).all() and np.equal(y[...,0]%1,0).all(),f)
        proof[str(seed)] = row = dict(events={},files={},replay={})
        for i,day in enumerate(days):
            sl = slice(277*i,277*(i+1))
            path = dr.sampling_window_root(cfg["sampling_root"],seed)/RATE/split/day/"day_identity.json"
            meta = read(path)
            cal = load_calendar()[day]
            require((meta["date"],meta["sampling_seed"],meta["dataset_id"],meta["observation_key"],
                     meta["split"],meta["definition_sha256"])==(day,seed,cfg["dataset_id"],RATE,split,cfg["definition_sha256"])
                    and truth.setdefault(day,digest(y[sl]))==digest(y[sl])
                    and np.all(d.day_type[sl]==int(cal["arranged_rest"])) and np.all(d.day_index[sl]%7==int(cal["dow"]))
                    and np.array_equal(d.x_raw[sl][1:,:11],d.x_raw[sl][:-1,1:])
                    and np.array_equal(d.x[sl][1:,:11],d.x[sl][:-1,1:]),day)
            raw = np.concatenate((d.x_raw[sl.start,:11],d.x_raw[sl,-1]))
            scaled = np.concatenate((d.x[sl.start,:11],d.x[sl,-1]))
            delta = float(abs(scaled*std+mu-raw).max())
            require(delta<1e-3,path)
            row["events"][day] = dict(event=meta,sha256=sha(path),x=digest(x[sl]),y=truth[day],
                                     normalized_max=delta)
        data = dict(x=x,y=y[...,0],slot=d.target_slot,dow=d.day_index,rest=d.day_type)
        if split=="train":
            sources = [(init/(k+".npz"),k,None) for k in "TRHL"]
        else:
            sources = [((prior(s,f,key) if test else a/f"epochs/{e:02d}")/f"seed_{seed}.npz",key,e)
                       for key,e in (("origin",0),("A_test",ref["epoch"]))]
        for path,key,epoch in sources:
            row["files"][key] = sha(path)
            with np.load(path) as v:
                require(str(v["split"])==split and int(v["seed"])==seed and v["days"].tolist()==days
                        and np.array_equal(v["slot"],d.target_slot) and np.array_equal(v["sample"],np.arange(len(d)))
                        and np.array_equal(v["x"],x) and np.array_equal(v["y"],y)
                        and np.array_equal(v["rest"],d.day_type) and np.array_equal(v["dow"],d.day_index)
                        and v["road_id"].tolist()==table["road_ids"] and len(set(v["road_id"]))==1406
                        and np.array_equal(v["cls"],table["road_class_id"]),path)
                roads,cls = v["road_id"],v["cls"]
                if epoch is None:
                    require(str(v["checkpoint"])==identity["parents"][key]["checkpoint"] and
                            read(path.with_suffix(".json"))["sha"]==row["files"][key],path)
                else:
                    require(int(v["epoch"])==epoch and str(v["batch"])==s["plan"]["batches"][int(f!="30min")]
                            and (epoch==0 or v["gains"].tolist()==ref["A"]),path)
                for k in (key if epoch is None else "TRHL"):
                    pair = v[k]
                    require(pair.shape==(len(d),1406,2,4) and np.isfinite(pair).all(),path)
                    u = pair[...,0,:].astype(float)
                    require(abs(u[...,3]-u[...,2]-u[...,0]+u[...,1]).max()<1e-3,k)
                    if epoch==0:
                        source = identity["parents"][k]
                        raw,target,dow = raw_seed(Path(source["file"]).parent,source["checkpoint"],split,seed)
                        row["replay"][k] = float(abs(raw.astype(float)-pair).max())
                        require(row["replay"][k]<=2e-4 and np.array_equal(target,y) and
                                np.array_equal(dow,d.day_index),k)
                    if epoch and k in "TR":
                        require(np.array_equal(data[k],pair),k)
                    else:
                        data[("A" if epoch else "")+k] = pair
        for k,v in data.items():
            parts.setdefault(k,[]).append(v)
    arrays = {k:np.concatenate(v) for k,v in parts.items()}
    arrays.update(cls=cls,roads=roads)
    directory = local(s,f)/"cache"/split
    directory.mkdir(exist_ok=True,parents=True)
    for k,v in arrays.items():
        np.save(directory/(k+".npy"),v,allow_pickle=False)
    x,y = arrays["x"].astype(float),arrays["y"].astype(float)
    require(x.size==(9736550 if test else 7789240) and y.sum()>0 and roads.dtype.kind=="U",split)
    info = dict(files=ar.snapshot(directory),proof=proof,n=x.size,numerator=(y-x).sum(),denominator=y.sum(),
                axis="seed, day, slot 11..287, road ID, [final,raw], [in,out,start,end]",seeds=seeds,days=days)
    if split=="train":
        z = read(init/"initial.json")
        require(z["parents"]==identity["parents"] and z["n"]==x.size and z["numerator"]==info["numerator"]
                and z["denominator"]==info["denominator"] and ref["c"]==z["c"]==(y-x).sum()/y.sum(),f)
    stable(folder/(split+".json"),info)
    return info


def load(s,f,split,verify=False):
    if split=="test":
        opened(s)
    root = local(s,f)
    path = root/"cache"/split
    manifest = read(root/("origin" if split=="test" else "reuse")/(split+".json"))
    if verify:
        require(ar.snapshot(path)==manifest["files"],path)
    return {Path(k).stem:np.load(path/k,mmap_mode="r") for k in manifest["files"]}


def prepare(s,f,test=False):
    if test:
        opened(s)
    root = local(s,f)
    stage = "origin" if test else "reuse"
    folder = root/stage
    folder.mkdir(exist_ok=True,parents=True)
    if not test:
        # Only the historical parent authenticator expects an A job. No new method aliases A.
        old_state = read(rt.control_dir()/OLD[int(f!="30min")]/"state.json")
        original = old_state["jobs"]["A" if f=="30min" else f]
        require(original["result_rel"]==old(s,f,"A_training")["path"],f)
        p.authenticate(dict(jobs={"A":original},plan=dict(parents=s["plan"]["parents"][f]),
                            scratch=str(root),frequency=f))
        ar.atomic(folder/"inputs.json",(root/"inputs.json").read_bytes())
    refs = ("origin","A_test","review") if test else tuple(k for k in s["old"][f] if k not in ("origin","A_test","review"))
    for k in refs:
        p.progress(f,phase="verify old receipts",source=k)
        require(ar.verify(old(s,f,k))==prior(s,f,k),k)
    ref = source_parameters(s,f)
    panel = read(prior(s,f,"initial")/"R.json")["panel"]
    require(panel["current_max"]==0 and len(panel["history_mae"])==2 and min(panel["history_mae"])>1e-4,panel)
    for split in (["test"] if test else ["train","validation"]):
        cache(s,f,split,folder)
    stable(folder/"source.json",dict(ref=ref,panel=panel,receipts={k:old(s,f,k) for k in refs}))
    archive(s,name(f,stage),folder,dict(sources={k:old(s,f,k) for k in refs},parents=read(root/"inputs.json")["refs"],
                                        input_sha=sha(root/"inputs.json"),opening=opened(s)["utc"] if test else None))
