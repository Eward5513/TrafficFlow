"""Pinned GPU1 cohort. Test windows and test predictions require the archived opening."""
import hashlib
import os
from contextvars import ContextVar
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import (BASE, BRANCH, COUNTS, DAYS, PROJECT, RATE, SEEDS, TASK,
                                  configuration, digest, path_for, stable)

MODULE = "mstt_timee_fusion4"
PLAN = PROJECT/"MSTT/configs/timee_fusion4.json"
GROUPS, ROLES = "ABCD", "TRHL"
DATASET = "variable_30min_p5_p15"
PICKS = {"I": "best_checkpoint.pt", "J": "best_by_loss_checkpoint.pt", "last": "last_checkpoint.pt"}
LIMIT = 4
CONTROLLER = ContextVar("fusion4_controller", default="timee_fusion4_30min_v1")


def control():
    return rt.scheduler_dir(CONTROLLER.get())


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def scratch(s):
    return Path(s["scratch"])


def progress(key, **data):
    if CONTROLLER.get() != "timee_fusion4_30min_v1":
        data["role"] = key
        key = os.environ["FUSION_WORK_KEY"]
    row = dict(time=idx.timestamp(), pid=os.getpid(), key=key, **data)
    record(control()/"progress"/(key+".json"), row)
    print(row, flush=True)


def design(batch, gen):
    p = read(PLAN)
    require(p["dataset_id"]==DATASET and p["max_devices"]==LIMIT and p["epochs"]==10
            and p["groups"]=={k:list(v) for k,v in zip(GROUPS,("F","FLH","FTR","FTRLH"))}
            and p["base_eval_detached"]==["T","R"] and p["philox_order"]==ROLES
            and p["task"]==TASK and p["model_seed"]==42 and p["observation_key"]==RATE
            and p["physical_definition_version"]==dr.PHYSICAL_DEFINITION_VERSION=="independent_fcd_v1"
            and p["learning_rate"]==1e-5 and p["gain_lr"]==.001 and p["gain_bounds"]==[[0,8],[0,1]], PLAN)
    old = read(PLAN.with_name("timee_high703_coop.json"))
    require(old["T"]==p["parents"]["T"][:4] and old["S"]==p["parents"]["H"][:4], "parent pins")
    jobs, paths = {}, {}
    for g in GROUPS:
        run = batch+"_fusion4_"+g+"_30min"
        exp = "timee_fusion4_"+g.lower()+"_v1"
        root = path_for(DATASET, exp, run)
        jobs[g] = dict(key=g, dataset_id=DATASET, run_id=run, experiment_id=exp, freq="30min",
                       result_rel=str(root.relative_to(dr.output_root())))
        paths[g+"_training"] = jobs[g]["result_rel"]
        for split in ("validation","test"):
            a = dr.audit_generation_dir(root.parents[2],"fusion4_"+split,batch,gen)
            paths[g+"_"+split] = jobs[g][split] = str(a.relative_to(dr.output_root()))
    joint = ar.RESULTS/"audits"/MODULE/batch/"products/report/all"/gen
    for name in ("initial","seal","origin","score","review"):
        paths[name] = str(joint.with_name(gen+"_"+name))
    require(len(set(paths.values()))==17,"duplicate destination")
    return p,jobs,paths


def settings(s,g):
    cfg = configuration(s["jobs"][g])
    cfg.update(epochs=10, task=TASK, penetration=RATE, schedule_seed=42, learning_rate=1e-5,
               warmup_prefix=True,t_initial=5,output_root=str(dr.output_root()),batch=s["batch"],
               source_digest=s["input_sha"],fusion=s["plan"],group=g,lr_table=s["lr"],revision=s["revision"])
    return cfg


def receipt_path(name,s=None):
    if s and s.get("frequency") and name!="seal":
        name = s["frequency"]+"_"+name
    return control()/"receipts"/(name+".json")


def receipt(name,s=None):
    return read(receipt_path(name,s))


def product(s, name):
    return dr.output_root()/s["paths"][name]


def sealed(s,name,member):
    p = product(s,name)/member
    rec = receipt(name,s)
    marker = ar.cpu_root()/rec["receipt"]
    require(rec["path"]==s["paths"][name] and sha(marker)==rec["sha256"]
            and read(marker)["files"][member]["sha256"]==sha(p),p)
    return read(p)


def initial_values(s):
    z = sealed(s,"initial","initial.json")
    require(z["input_sha"]==s["input_sha"] and z["batch"]==s["batch"] and
            z["parents"]==inputs(s)["parents"] and z["fit"]["n"]==7789240,z["batch"])
    return z


def opened(s):
    if "cohort" in s:
        from .extension import barrier
        return barrier(s)
    z = sealed(s,"seal","freeze.json")
    token = sealed(s,"seal","opening.json")
    require(token["sha256"]==sha(product(s,"seal")/"freeze.json") and token["utc"]>z["utc"]
            and z["jobs"]==s["jobs"] and z["batch"]==token["batch"]==s["batch"]
            and z["input_sha"]==s["input_sha"] and z["plan"]==s["plan"]
            and set(z["fits"])==set("03ABCD") and set(z["selected"])==set(GROUPS)
            and z["initial"]==receipt("initial") and all(z["verified"][k]==receipt(k)
            for g in GROUPS for k in (g+"_training",g+"_validation")), "test barrier")
    return z


def inputs(s):
    p = scratch(s)/"inputs.json"
    require(sha(p) == s["input_sha"], p)
    return read(p)


def windows(s, cfg, identity, split, seed):
    import numpy as np
    from MSTT.config import task_spec
    from MSTT.data.mapped_windows import open_mapped_split
    from MSTT.time_calendar import attach
    if split == "test":
        opened(s)
    require(split in COUNTS and seed in ([42] if split == "train" else SEEDS), split)
    root = dr.sampling_window_root(cfg["sampling_root"], seed)
    task = task_spec(TASK)
    d = open_mapped_split(root, RATE, split, input_type=task.input_type, target_type=task.target_type,
                          n_his=12, num_nodes=1406, output_steps=1, expected_count=COUNTS[split],
                          cache_dir=scratch(s)/"mapped")
    files = {str(root/RATE/split/day/(k+".npz")) for day in DAYS[split] for k in ("all_sp_c", "all")}
    require(len(d) == COUNTS[split] and d.manifest["days"] == DAYS[split]
            and {r["path"]:r["sha256"] for r in d.manifest["sources"]} == {p:identity["windows"][p] for p in files}
            and np.array_equal(d.target_slot, np.tile(np.arange(11,288), len(DAYS[split])))
            and np.array_equal(d.window_start_slot, d.target_slot-11), (split, seed))
    return attach(d, split)


def prior(cfg, graph, mean, std, ref):
    import torch
    from MSTT.config import task_spec
    from MSTT.trainer import model_config, assert_model_checkpoint_matches, assert_conservation_checkpoint
    from MSTT.model.mstt import MSTT
    require(sha(Path(ref["file"]))==ref["checkpoint"], "R")
    ck = torch.load(ref["file"],map_location="cpu",weights_only=False)
    c = ck["config"]
    mask = ck["model_state_dict"]["embedding.mask_last_value"]
    require(c["observation_mode"]==c["model_config"]["observation_mode"]=="prior"
            and c["run_id"]==ref["run"] and c["experiment_id"]==ref["experiment"]
            and ck["epoch"]==ref["epoch_zero_based"] and ck["graph_sha256"]==ref["sources"]["graph"]
            and ck["data_file_sha256"]==ref["train_sha256"] and mask.shape==(1,1,1,32)
            and mask.dtype==torch.float32 and not mask.count_nonzero(), "prior identity")
    spec = model_config(cfg,task_spec(TASK))
    assert_model_checkpoint_matches(ck,spec.to_dict())
    assert_conservation_checkpoint(ck,cfg,normalization_sha256=cfg["normalization_sha256"])
    net = MSTT(spec,graph,target_mean=mean,target_std=std)
    net.embedding.register_buffer("mask_last_value",torch.zeros_like(mask))
    for field in ("target_mean","target_std"):
        require(torch.equal(getattr(net.projection,field),ck["model_state_dict"]["projection."+field]),field)
    net.load_state_dict(ck["model_state_dict"],strict=True)
    return net.eval().requires_grad_(False)


def build(cfg, identity):
    from MSTT.config import task_spec
    from MSTT.data.graph import load_r_graph
    from MSTT.data.dataset import target_scaler
    from MSTT.data.road_flow_classes import resolve_softmix_classes
    from MSTT.frozen.protocol import teacher
    base = Path(cfg["data_root"])
    graph, info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                               window_node_mapping=base/"node_mapping.csv", expected_nodes=1406,
                               direction=cfg["spatial_direction"])
    table = resolve_softmix_classes(cfg.copy())
    require(info["node_ids"] == table["road_ids"] and info["graph_sha256"] == identity["sources"]["graph"]
            and digest(table["road_class_id"] >= 2) == identity["high_mask"]
            and digest(table["flow_decile"]) == identity["deciles_sha"], "graph or class")
    scale = target_scaler(base, task_spec(TASK))
    nets = {}
    for k, ref in identity["parents"].items():
        nets[k] = (prior if k=="R" else teacher)(cfg, graph, *scale, dict(ref, sources=identity["sources"],
                                                 train_sha256=identity["train_sha256"]))
    return nets, table, scale


def provenance(k,root,revision,freq="30min"):
    ops = ar.cpu_root()/ar.RESULTS/"operations"
    if k=="R":
        path = ops/f"mstt_observation_correction/timee_obs_correction_gpu4_v1/receipts/A_{freq}/train.json"
        req = read(path)["request"]
        sources = req["sources"]["training"]
        require(req["run_id"]==root.name and all(
            hashlib.sha256(idx.git("show",revision+":"+f)).hexdigest()==sources[f]
            for f in ("MSTT/model/mstt.py","MSTT/model/embedding.py","MSTT/trainer.py",
                      "MSTT/configs/observation_correction/matrix.json")), path)
        basis = "original source hashes"
    elif k=="T":
        path = ops/f"mstt_time_decomposition/receipts/E_{freq}_a2.json"
        require(root.name in read(path)["argv"] and read(path)["exit_code"]==0 and
                hashlib.sha256(idx.git("show",revision+":MSTT/configs/time_decomposition/tod_jointhour.json")
                               ).hexdigest()==sha(BASE),path)
        basis = "inferred from 2026-12-09 03:12 launch, configuration and Git timeline, no recorded HEAD"
        if freq!="30min":
            basis = "inferred from E queue, configuration and Git timeline, no recorded HEAD"
    else:
        path = root/"selection.json"
        require(read(path)["code"]==revision and read(root/"initialization.json")["from_scratch"], k)
        basis = "selection receipt"
    return dict(path=str(path.relative_to(ar.cpu_root())),sha256=sha(path),revision=revision,basis=basis)


def mapped_check(s,identity,split):
    import numpy as np
    from MSTT.data.dataset import input_scaler
    from MSTT.config import task_spec
    from MSTT.time_calendar import load_calendar
    cfg = configuration(s["jobs"]["A"])
    mu,std = input_scaler(Path(cfg["data_root"]),RATE,task_spec(TASK))
    result,truth = {},{}
    for seed in ([42] if split=="train" else SEEDS):
        progress("all",phase="mapped",split=split,seed=seed)
        d = windows(s,cfg,identity,split,seed)
        for i,day in enumerate(DAYS[split]):
            sl = slice(277*i,277*(i+1))
            path = dr.sampling_window_root(cfg["sampling_root"],seed)/RATE/split/day
            meta = read(path/"day_identity.json")
            x,y = d.x_raw[sl],d.y_raw[sl,0]
            cal = load_calendar()[day]
            require((meta["date"],meta["sampling_seed"],meta["dataset_id"],meta["observation_key"],
                     meta["split"],meta["definition_sha256"])==(day,seed,cfg["dataset_id"],RATE,split,cfg["definition_sha256"])
                    and np.all(d.day_type[sl]==int(cal["arranged_rest"])) and np.all(d.day_index[sl]%7==int(cal["dow"]))
                    and np.array_equal(x[1:,:11],x[:-1,1:]) and np.isfinite(y).all()
                    and truth.setdefault(day,digest(y))==digest(y) and (x[:,-1,:,0]>=0).all()
                    and (x[:,-1,:,0]<=y[...,0]).all() and np.equal(x[:,-1,:,0]%1,0).all(),path)
            slots = np.concatenate((x[0,:11],x[:,-1]))
            scaled = np.concatenate((d.x[sl.start,:11],d.x[sl,-1]))
            delta = float(np.max(abs(scaled*std+mu-slots)))
            require(delta<1e-3 and np.isfinite(slots).all() and
                    np.array_equal(d.x[sl][1:,:11],d.x[sl][:-1,1:]),path)
            result[day+"_"+str(seed)] = dict(event=meta,day_sha=sha(path/"day_identity.json"),
                observation=digest(slots),truth=truth[day],normalized_max=delta,first=sl.start,last=sl.stop-1)
    return result


def authenticate(s):
    import numpy as np
    from MSTT.frozen.protocol import inspect, history_identity
    from MSTT.high703.protocol import plan
    from MSTT.run_contract import history_rows, training_evidence
    from reimplementation.common.experiment_protocol import libcity_cosine_lr
    job = s["jobs"]["A"]
    cfg = configuration(job)
    progress("all",phase="authenticate four parents and opaque hashes")
    identity = inspect(job,plan(),defer_test=True)
    require(identity["high_mask"]=="063ea1a26439d15f1ad456545207271aff3c33c55db64e8e38b62b5f6291e486"
            and len(identity["windows"])==130,"axes")
    identity.update(parents={},refs={})
    cpu = ar.cpu_root()
    old = history_identity()["runs"][job["freq"]]
    for k,(exp,run,e,h,pin,revision) in s["plan"]["parents"].items():
        original = old[{"T":"E","R":"A"}[k]] if k in "TR" else None
        root = path_for(job["dataset_id"],exp,run,original["path"] if original else None)
        rel = str(root.relative_to(cpu))
        marker = ar.REGISTRY/"objects"/ar.identifier(rel)/"verified.json"
        rec = dict(path=rel,receipt=str(marker),sha256=pin)
        require(ar.verify(rec)==root,rel)
        files = read(cpu/marker)["files"]
        identity["refs"][k] = dict(rec,files=len(files),bytes=sum(v["bytes"] for v in files.values()))
        rt.metadata_complete(root)
        meta = read(root/"run_metadata.json")
        saved = read(root/"resolved_config.json")
        rows = history_rows(root)
        ok,msg = training_evidence(root,rows,100,run)
        require(ok,msg)
        if "frequency" in s:
            require(len(rows)==100 and min(rows,key=lambda r:r["selection_value"])["epoch"]==e-1
                    and saved["train_sampling_seed"]==saved["model_seed"]==42 and
                    saved["evaluation_sampling_seeds"]==SEEDS and meta["data_file_sha256"]==identity["train_sha256"]
                    and saved["run_id"]==run and saved["experiment_id"]==exp,(k,root))
            if original:
                require([original[x] for x in ("run","experiment","checkpoint","epoch_zero_based","config","metadata")]
                        ==[run,exp,h,e-1,files["resolved_config.json"]["sha256"],files["run_metadata.json"]["sha256"]],root)
            else:
                selection = read(root/"selection.json")
                require(selection["winners"]["I"]==h and selection["epochs"]["I"]==e-1
                        and selection["history"]==sha(root/"training_history.json")
                        and any(rel in line and str(marker) in line for line in
                                (PROJECT/idx.INDEX).read_text().splitlines()),root)
        require(files["best_checkpoint.pt"]["sha256"]==h==read(root/"archive_acceptance.json")["checkpoint_sha256"]
                and meta["best_epoch"]==e-1 and meta["epochs_executed"]==100 and not meta["smoke"]
                and meta["sample_counts"]==COUNTS and saved["task"]==TASK and saved["penetration"]==RATE
                and all(saved[f]==cfg[f] for f in ("dataset_id","normalization_sha256","definition_sha256",
                    "physical_definition_version","schedule_sha256","model_seed","evaluation_sampling_seeds"))
                and all(saved[f]==v for f,v in read(BASE).items() if f not in ("experiment_id","output_root"))
                and saved["calendar_sha256"]==identity["sources"]["calendar"],k)
        identity["parents"][k] = dict(file=str(root/"best_checkpoint.pt"),run=run,experiment=exp,
            epoch_zero_based=e-1,checkpoint=h,path=rel,config=files["resolved_config.json"]["sha256"],
            source=provenance(k,root,revision,job["freq"]))
        progress("all",phase="verified",parent=k,epoch=e,sha=h)
    nets,table,_ = build(cfg,identity)
    cls = table["road_class_id"]
    require(np.bincount(cls).tolist()==[421,282,281,422] and np.array_equal(cls>=2,table["flow_decile"]>5),
            "fixed classes")
    for k,n in nets.items():
        require(n.parameter_counts()==dict(total=699464,frozen=699464,trainable=0),k)
        if k in "LH":
            root = cpu/identity["parents"][k]["path"]
            require(read(root/"initialization.json")["supervised"]==np.flatnonzero((cls>=2)==(k=="H")).tolist(),k)
        identity["parents"][k]["state"] = {key:digest(t.detach().numpy()) for key,t in n.state_dict().items()}
    identity["lr"] = [libcity_cosine_lr(i,base_lr=1e-5,t_initial=5,lr_min=1e-6,warmup_t=5,
                       warmup_lr_init=1e-6,warmup_prefix=True) for i in range(10)]
    require(identity["lr"][5]==max(identity["lr"]) and abs(identity["lr"][5]-1e-5)<1e-16,"LR")
    identity["mapping"] = {split:mapped_check(s,identity,split) for split in ("train","validation")}
    stable(scratch(s)/"inputs.json",identity)
