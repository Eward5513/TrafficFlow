"""Replay paired networks on exactly the same batches, keeping nonlinear interventions intact."""
from pathlib import Path

import numpy as np
import torch

from data_root import parse_canonical_run, sampling_window_root
from MSTT.config import model_config_from_saved
from MSTT.loo_contract import verify_parameters
from MSTT.loo_protocol import COUNTS, DAYS, paths
from MSTT.loo_training import frozen_digest
from MSTT.model.conservation import conservation_residual
from MSTT.model.mstt import MSTT, MSTTConfig
from MSTT.model.road_independent import independent_forward
from MSTT.run_contract import BEST, LOSS, sha256_file
from MSTT.trainer import TaskRun, assert_road_class_checkpoint, assert_run_dir_matches, predict_with_aux
from analysis.mstt_timee_loo_ffn_softmix.common import PROTOCOL
from analysis.mstt_timee_loo_ffn_softmix.replay import batch, chunks, dates, archive
from analysis.mstt_timee_loo_ffn_softmix.routing import Candidates, Reassembly, embed, reference_weights
from .files import (MODELS, ROUTERS, STATIC, arrays, day, parts, read, require, save, table, write)
from .oracle import bounds


def models(state, freq, splits, net):
    source = state["inputs"][freq]
    dirs = {j["role"]:Path(j["spec"]["official_run"]) for j in state["jobs"] if j["frequency"]==freq}
    dirs["Joint"] = paths(source["joint"]["result_rel"])
    result, winners = {}, {}
    for role in MODELS:
        folder = dirs[role]
        cfg = read(folder/"resolved_config.json")
        run = TaskRun(dict(cfg,device="cuda:0"), task=cfg["task"], rate=cfg["penetration"],
                      output_root=Path(parse_canonical_run(folder)["results_root"]), splits=splits)
        require(run.run_dir == folder and run.device.type == "cuda" and run.package["days"] == DAYS
                and run.graph_info["node_ids"] == net["road_id"].tolist()
                and np.array_equal(run.road_class_ids,net["cls"])
                and run.config["calendar_sha256"] == cfg["calendar_sha256"],folder)
        assert_run_dir_matches(folder,run.config,run.task)
        for split in splits:
            if split != "test" or split in cfg["day_type_sha256"]:
                require(cfg["day_type_sha256"][split] == run.config["day_type_sha256"][split],split)
        model = run.build_model().eval()
        winners[role] = {}
        if role != "Joint":
            winners[role]["parameter_counts"] = verify_parameters(folder, cfg["loo_identity"], model)
        record = folder/"monitoring"/("softmix_v2" if role=="Joint" else "loo_v3")
        for key,filename in (("loss",LOSS),("main",BEST)):
            path = folder/filename
            ckpt = torch.load(path,map_location="cpu",weights_only=False)
            assert_road_class_checkpoint(ckpt,run)
            epoch = int(ckpt["epoch"])+1
            snap = torch.load(record/f"snapshots/epoch_{epoch:03d}.pt",map_location="cpu",weights_only=True)
            sd = ckpt["model_state_dict"]
            require(ckpt["data_file_sha256"] == source["train_sha256"] and snap.keys()==sd.keys()
                    and all(torch.equal(snap[k],v) for k,v in sd.items()),path)
            model.load_state_dict(sd,strict=True)
            winners[role][key] = dict(epoch=epoch,sha256=sha256_file(path))
        result[role] = (run,model,record)
    for a,b in (("Joint","R"),("S1","S2")):
        require(frozen_digest(result[a][1].state_dict()) == frozen_digest(result[b][1].state_dict()),(a,b))
        require(result[b][0].config["loo_identity"]["parent"]["sha256"] == winners[a]["main"]["sha256"], b)
    return result,winners


class Post:
    """Independently scatter four indexed outputs and reproject by branch for QC."""
    def __init__(self,run,model,b,order):
        trace = {}
        out = independent_forward(model,embed(model,b),b["x_raw"],probe=trace)
        self.truth = b["y_raw"][:, -1]
        physical = run.criterion.denormalize
        self.original = tuple(physical(out[k+"_pred"]) for k in ("final","raw"))
        ffn = model.blocks[0].ffn
        require(torch.equal(ffn.eligible,order),"candidate order")
        self.pair = self.truth.new_empty(len(self.truth),1406,3,2,4)
        self.coefficients = out["candidate_coefficients"]
        writes = []
        for e,(roads,_,h,p) in enumerate(trace["branches"]):
            slot = e-(ffn.class_ids[roads]<e).long()
            require((order[roads,slot]==e).all(),e)
            writes.append(3*roads+slot)
            branch = model.projection.project_aligned(h[:,-1],p,b["x_raw"][:,-1,roads,:4])
            self.pair[:,roads,slot] = torch.stack([physical(branch[k]) for k in ("final_pred","raw_pred")],-2)
            require(torch.equal(self.coefficients[:,roads,slot],branch["correction_weights"]),e)
        require(torch.equal(torch.cat(writes).sort().values,torch.arange(order.numel(),device=order.device)),order)
        for i,k in enumerate(("candidate_final","candidate_raw")):
            require(torch.equal(physical(out[k]),self.pair[...,i,:]),k)
        if "weights" in trace:
            w = trace["weights"]
            require(not w[:,~ffn.allowed].count_nonzero() and w.isfinite().all() and w.min() >= 0,"leak")
            index = order.expand(len(w),-1,-1)
            self.logits = trace["logits"].gather(2,index)
            self.w = w.gather(2,index)
            require(self.logits.isfinite().all() and torch.equal(out["slot_weights"],self.w),"router logits")
        else:
            self.w = self.truth.new_full(self.pair.shape[:3],1/3)
        self.error = (self.w.sum(-1)-1).abs().max()
        require(self.error <= 1e-6,"invalid mass")

    def mix(self,w):
        return tuple((self.pair*w[...,None,None]).sum(2).unbind(2))

    objective = Candidates.objective


def candidates(role, run, model, b, order):
    if role in ("S1","S2"):
        return Post(run,model,b,order)
    c = Candidates(run,model,b,order)
    c.pair = torch.stack([torch.stack(c.project(c.h[:,:,j],c.p[:,:,j]),-2) for j in range(3)],2)
    return c


def schemes(c, refs):
    weights = {"equal":torch.full_like(c.w,1/3),**refs}
    for name,w in weights.items():
        yield name,torch.stack(c.mix(w),-2)
    for name,delta in (("remove",0),("boost10",.1),("boost25",.25)):
        values = []
        for unit in torch.eye(3,device=c.w.device):
            w = ((1-delta)*c.w+delta*unit if delta else
                 c.logits.masked_fill(unit.bool(),-torch.inf).softmax(-1))
            values.append(torch.stack(c.mix(w),-2))
        yield name,torch.stack(values,2)


def references(out,split,ds,models,order,net):
    groups = {}
    for role in ROUTERS:
        run,m,_ = models[role]
        file = out/"main/train/42"/f"{role}_reference.npz"
        if split=="train":
            weights = torch.cat([reference_weights(m,batch(ds,idx,run.device),order).cpu()
                                 for idx in chunks(ds)]).numpy()
            road = weights.mean(0,dtype="d")
            codes = ds.day_type*24+ds.target_slot//12
            count = np.bincount(codes,minlength=48)
            classes = np.stack([road[net["cls"]==i].mean(0) for i in range(4)])
            schedule = np.stack([weights[codes==i].mean(0,dtype="d") if n else road for i,n in enumerate(count)])
            save(file,dict(road=road,classes=classes,schedule=schedule,counts=count))
        x = arrays(file)
        groups[role] = {k:torch.as_tensor(v,device=run.device,dtype=torch.float32) for k,v in
                        (("road",x["road"]),("class",x["classes"][net["cls"]]),("schedule",x["schedule"]))}
    return groups


def worst(qc,key,error,idx,limit):
    value,flat = error.reshape(-1).max(0)
    pos = np.unravel_index(int(flat),error.shape)
    location = [int(idx[pos[0]]),*map(int,pos[1:])]
    require(value <= limit,(key,location,float(value)))
    if key not in qc or value > qc[key]["max"]:
        qc[key] = dict(max=float(value),location=location)


def scores(post,raw,y):
    ae = abs(post-y)
    return np.array([ae[...,0].sum(dtype="d"), (ae.sum(dtype="d")+.5*abs(raw-y).sum(dtype="d"))/4])


def archive_delta(root,split,seed,value):
    """Compare both physical-scale scores against the same archived sampling seed."""
    path = root/f"{split}_sampling_metrics.json"
    per_seed = read(path).get("per_seed")
    require(isinstance(per_seed,dict),(path,"per_seed"))
    record = per_seed.get(str(seed))
    require(isinstance(record,dict),(path,"per_seed",seed))
    delta = []
    for field,actual in (("inflow_mae",value[0]),("objective_loss",value[1])):
        expected = record.get(field)
        require(type(expected) in (int,float) and np.isfinite(expected),(path,seed,field,expected))
        error = abs(float(actual)-expected)
        require(error<=PROTOCOL["metric_atol"],(path,seed,field,"replay",actual,"archive",expected,"delta",error))
        delta.append(error)
    return delta


def check_initialization(runs, b, idx, order, qc):
    # Separate instances keep the formal Joint and the trained routers untouched.
    run, joint, _ = runs["Joint"]
    original = candidates("Joint",run,joint,b,order)
    for role in ("R","S2"):
        r,_,root = runs[role]
        model = r.build_model().eval()
        if role=="R":
            parent = torch.load(run.run_dir/BEST,map_location="cpu",weights_only=False)
            model.load_state_dict(parent["model_state_dict"],strict=True)
            before = candidates(role,r,model,b,order)
            for field,left,right in zip(("final","raw"),before.original,original.original):
                worst(qc,"R_before_reset_"+field,abs(left-right),idx,2e-4)
            worst(qc,"R_before_reset_w",abs(before.w-original.w),idx,1e-6)
        init = torch.load(root/"snapshots/init.pt",map_location="cpu",weights_only=True)
        require(frozen_digest(init)==r.config["loo_identity"]["parent"]["frozen"],root)
        model.load_state_dict(init,strict=True)
        require(all(not p.count_nonzero() for p in model.blocks[0].ffn.router.parameters()),root)
        start = candidates(role,r,model,b,order)
        expected = original if role=="R" else candidates("S1",*runs["S1"][:2],b,order)
        require(torch.equal(expected.pair,start.pair),role)
        for field,left,right in zip(("final","raw"),start.original,expected.mix(torch.full_like(start.w,1/3))):
            worst(qc,role+"_init_equal_"+field,abs(left-right),idx,2e-4)


def matched_archive(folder,split,seed,ds,role):
    pred = archive(folder,split,seed,ds)
    if role in ("S1","S2","R"):
        path = folder/"predictions"/f"seed_{seed}"/f"{split}.npz"
        with np.load(path) as z:
            if role!="S1":
                pred["w"] = z["router_weights"]
            if role!="R":
                for key in ("candidate_final","candidate_raw","candidate_coefficients"):
                    pred[key] = z[key][:,0]
    return pred


def compare(saved,c,role,name,order,idx,qc):
    if saved is None:
        return
    fields = dict(zip(("pred_raw","raw_pred_physical"),c.original))
    if role in ("S1","S2"):
        fields.update(candidate_final=c.pair[...,0,:],candidate_raw=c.pair[...,1,:],
                      candidate_coefficients=c.coefficients)
    for k,x in fields.items():
        worst(qc,name+"_"+k,abs(x-torch.as_tensor(saved[k][idx],device=x.device)),idx,2e-4)
    if "w" in saved:
        w = c.w.new_zeros(len(idx),1406,4).scatter_(2,order.expand(len(idx),-1,-1),c.w)
        worst(qc,name+"_router",abs(w-torch.as_tensor(saved["w"][idx],device=w.device)),idx,1e-6)


def baseline(source,run,ds,split,seed):
    info = source["baseline"]
    if info["reason"]:
        return None,info["reason"],None
    root = Path(info["path"])
    try:
        checkpoint = torch.load(root/BEST,map_location="cpu",weights_only=False)
        require(sha256_file(root/BEST)==info["sha256"][BEST],root)
        cfg = MSTTConfig.from_mapping(model_config_from_saved(checkpoint["config"]))
        m = MSTT(cfg,run.graph,target_mean=run.mean_y,target_std=run.std_y).to(run.device).eval()
        m.load_state_dict(checkpoint["model_state_dict"],strict=True)
        pred = []
        for idx in chunks(ds):
            out = predict_with_aux(m,batch(ds,idx,run.device),amp="none",device=run.device)
            pred.append(torch.stack([run.criterion.denormalize(out[k][:,0]) for k in
                                     ("final_pred","raw_pred")],-2).cpu().numpy())
        pred = np.concatenate(pred)
        require(np.isfinite(pred).all(),root)
        delta = None
        if split!="train":
            for filename in (f"{split}_sampling_metrics.json",f"predictions/seed_{seed}/{split}.npz"):
                require(sha256_file(root/filename)==info["sha256"][filename],root/filename)
            stored = archive(root,split,seed,ds)
            require("pred_raw" in stored,(root,split,seed,"missing TimeE pred_raw"))
            for j,key in enumerate(("pred_raw","raw_pred_physical")):
                if key in stored:
                    require(abs(stored[key]-pred[...,j,:]).max() <= 2e-4,key)
            value = scores(pred[...,0,:],pred[...,1,:],ds.y_raw[:,0])/(len(ds)*1406)
            delta = archive_delta(root,split,seed,value)
        return pred,None,delta
    except (ValueError,KeyError,IndexError,OSError,RuntimeError,TypeError) as exc:
        return None,repr(exc),None


@torch.no_grad()
def replay(state,freq,split,seed,dest,scratch):
    out = Path(state["audit"])/freq
    net = arrays(out/"network.npz")
    runs,winners = models(state,freq,(split,),net)
    run = runs["Joint"][0]
    ds = run.datasets[split]
    if seed!=42:
        other = ds.reopen(sampling_window_root(Path(run.config["sampling_root"]),seed))
        for k in ("target_slot","window_start_slot","day_index","y_raw","day_type"):
            require(np.array_equal(getattr(ds,k),getattr(other,k)),(split,seed,k))
        ds = other
    days = dates(run,split,ds)
    require(len(ds)==COUNTS[split] and np.array_equal(days,np.repeat(DAYS[split],277))
            and np.array_equal(ds.target_slot,np.tile(np.arange(11,288),len(DAYS[split]))),split)
    table(dest/"windows.csv",(dict(sample_index=i,date=d,target_slot=ds.target_slot[i],
          dow=ds.day_index[i],rest=ds.day_type[i]) for i,d in enumerate(days)))
    order = torch.as_tensor(net["eligible"],device=run.device)
    refs = references(out,split,ds,runs,order,net)
    issue = state.get("baseline_issues",{}).get(freq)
    e,issue,e_delta = (None,issue,None) if issue else baseline(state["inputs"][freq],run,ds,split,seed)
    qc, totals, checks = {}, {}, {}
    variants = {}
    for role,(r,m,_) in runs.items():
        variants[role] = (role,r,m,r.run_dir)
        if split!="train" and winners[role]["main"]["epoch"] != winners[role]["loss"]["epoch"]:
            alt = r.build_model().eval()
            ckpt = torch.load(r.run_dir/LOSS,map_location="cpu",weights_only=False)
            alt.load_state_dict(ckpt["model_state_dict"],strict=True)
            variants["loss_"+role] = (role,r,alt,r.run_dir/"by_loss")
    saved = {}
    for name,(role,r,m,root) in variants.items():
        checks[name] = Reassembly(f"{freq}/{split}/{seed}/{name}")
        totals[name] = np.zeros(2)
        if split!="train":
            saved[name] = matched_archive(root,split,seed,ds,role)
    buffer, fixed = [], {k:np.zeros((4,3)) for k in ("S1","Joint")}
    for idx in chunks(ds):
        b = batch(ds,idx,run.device)
        y = b["y_raw"][:,-1]
        if idx[0]==0:
            check_initialization(runs,b,idx,order,qc)
        block = dict(y=y,obs=b["x_raw"][:,-1,:,[0,5]])
        for name,(role,r,m,_) in variants.items():
            c = candidates(role,r,m,b,order)
            checks[name].observe(c,idx)
            compare(saved.get(name),c,role,name,order,idx,qc)
            pair = torch.stack(c.original,-2)
            worst(qc,name+"_conservation",conservation_residual(pair[...,0,:]).abs(),idx,.001)
            worst(qc,name+"_candidate_conservation",conservation_residual(c.pair[...,0,:]).abs(),idx,.001)
            worst(qc,name+"_weight_mass",(c.w.sum(-1)-1).abs(),idx,1e-6)
            if role=="S2":
                post = c.pair[...,0,:]
                excess = torch.maximum(pair[...,0,:]-post.amax(2),post.amin(2)-pair[...,0,:])
                worst(qc,name+"_outside",excess.clamp_min(0),idx,2e-4)
            selected = c.pair if role=="S1" else pair
            truth = y.unsqueeze(-2) if role=="S1" else y
            ae = (selected-truth.unsqueeze(-2)).abs().double()
            totals[name] += np.array([float(ae[...,0,0].sum()),float((ae[...,0,:]+.5*ae[...,1,:]).sum()/4)])
            block[name] = pair
            if name.startswith("loss_"):
                if role=="S1":
                    block["loss_candidate_error"] = torch.stack((ae[...,0,0].mean(-1),
                        (ae[...,0,:]+.5*ae[...,1,:]).mean((-1,-2))),-1)
                continue
            family = "Joint" if role in ("R","Joint") else "S1"
            key = family+"_candidates"
            if role == family:
                block[key] = c.pair
                if role=="S1":
                    block["coefficients"] = c.coefficients
                if split=="train":
                    for cls in range(4):
                        mask = net["cls"]==cls
                        fixed[family][cls] += (c.pair[:,mask,:,0,0]-y[:,mask,None,0]).abs().double().sum((0,1)).cpu().numpy()
            else:
                require(torch.equal(block[key],c.pair),(name,"frozen outputs differ",idx[0]))
            if role=="S1":
                continue
            block[name+"_w"] = c.w
            codes = ds.day_type[idx]*24+ds.target_slot[idx]//12
            ref = dict(refs[role],schedule=refs[role]["schedule"][codes])
            for label,value in schemes(c,ref):
                block[name+"_"+label] = value
            if role!="S2":
                block[name+"_post_projection_counterfactual"] = (c.w[...,None,None]*c.pair).sum(2)
        for family,prefix in (("S1","oracle_"),("Joint","post_projection_counterfactual_")):
            oracle = bounds(block[family+"_candidates"],y,block["S2"] if family=="S1" else None)
            block.update({prefix+k:v for k,v in oracle.items()})
        data = {k:t.cpu().numpy() for k,t in block.items()}
        data.update(sample=idx,slot=ds.target_slot[idx],rest=ds.day_type[idx],dow=ds.day_index[idx])
        if e is not None:
            data["E"] = e[idx]
        for date in dict.fromkeys(days[idx]):
            mask = days[idx] == date
            buffer.append({k:x[mask] for k,x in data.items()})
            last = idx[mask][-1]
            if last+1==len(ds) or days[last+1]!=date:
                folder = scratch/date if split=="train" else dest/date
                parts(folder,{k:np.concatenate([b[k] for b in buffer]) for k in data})
                buffer.clear()
                day(folder,last-276)
    metrics = {}
    for name,(role,r,m,root) in variants.items():
        value = totals[name]/(len(ds)*(4218 if role=="S1" else 1406))
        metrics[name] = dict(I=value[0],J=value[1],reassembly=checks[name].result(len(ds)))
        if split!="train":
            fields = ["pred_raw","raw_pred_physical"]
            if role in ("S1","S2"):
                fields.extend(("candidate_final","candidate_raw","candidate_coefficients"))
            if role in ("S2","R"):
                fields.append("router")
            keys = [name+"_"+field for field in fields]
            require(all(k in qc for k in keys),(root,split,seed,"archive maxima",keys))
            metrics[name]["archive_maxima_keys"] = keys
            metrics[name]["archive_delta"] = archive_delta(root,split,seed,value)
    if split=="train":
        write(dest/"fixed.json",{k:dict(sums=x.tolist(),slots=x.argmin(1).tolist()) for k,x in fixed.items()})
    for item in qc.values():
        sample,road,*_ = item["location"]
        item.update(road_id=str(net["road_id"][road]),date=str(days[sample]),target_slot=int(ds.target_slot[sample]))
    write(dest/"replay.json",dict(metrics=metrics,windows=len(ds),points=len(ds)*1406,winners=winners,
          maxima=qc,E_issue=issue,E_archive_delta=e_delta,dates=DAYS[split],seed=seed,split=split,
          schedule_fallbacks={k:int((arrays(out/"main/train/42"/f"{k}_reference.npz")["counts"][
              ds.day_type*24+ds.target_slot//12]==0).sum()) for k in ROUTERS}))
