"""One logical update per full-road batch. Only H and L ever run in training mode."""
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from experiment_archive import atomic, read, record, require, sha
from MSTT.coop.objective import vector, norm, check_delta
from MSTT.coop.training import saved, store, state_hash, peak
from MSTT.frozen.protocol import configuration, digest, stable, SEEDS
from MSTT.frozen.windows import inputs as batch_inputs, slices
from MSTT.fusion4.objective import groups
from MSTT.fusion4.protocol import build, progress, work
from MSTT.fusion4.training import guard, infer, watch
from MSTT.high703.evaluation import forward
from MSTT.trainer import build_optimizer
from reimplementation.common.experiment_protocol import LibCityCosineLRScheduler
from analysis.mstt_timee_as_fusion4.protocol import pack
from .protocol import JOBS, PROBES, inputs, job, local, name, opened, prior, product
from .sources import windows, load


def stage_dir(s,f,g,target):
    return work(job(s,f,g))/target


def selected(s,f,g,target):
    path = stage_dir(s,f,g,target)
    row = read(path/"selection.json")
    require(row["digest"]==sha(path/row["file"]) and row["target"]==target and
            row["job"]==job(s,f,g) and row["input_sha"]==s["inputs"][f],path)
    return row


def mix(d,coef,c,experts=None,*,target="Q"):
    h,l,k,w = coef
    t = d["T"][...,0,0].astype(float)
    high = d["cls"]>=2
    if experts is None:
        experts = {a:d[a][...,0,0] for a in "HL"}
    p = t+np.where(high,h,l)*(np.where(high,experts["H"],experts["L"])-t)
    if target=="P":
        return p,None
    r = d["R"][...,0,0].astype(float)
    return p,p+w*(r+k*(d["x"]-(1-c)*r)-p)


def metrics(d,coef,c,target,experts=None):
    p,q = mix(d,coef,c,experts,target=target)
    high = d["cls"]>=2
    errors = abs((p if target=="P" else q)-d["y"])
    draws = errors.reshape(-1,1108,1406).mean((1,2)) if len(errors)==5540 else None
    return dict(mae=errors.mean(),low=errors[:,~high].mean(),high=errors[:,high].mean(),
                draws=draws.tolist() if draws is not None else None)


def network(s,f,g,train,identity):
    cfg = configuration(job(s,f,g))
    cfg.update(learning_rate=1e-5,epochs=10)
    require(cfg["amp"]=="none" and not cfg["allow_tf32"] and cfg["batch_size"]==16
            and cfg["eval_batch_size"]==32 and cfg["clip_grad_norm"]==5 and cfg["weight_decay"]==1e-4,g)
    nets,_,_ = build(cfg,identity)
    seen = set()
    for k in "TRHL":
        n = nets[k]
        require(state_hash(n)==identity["parents"][k]["state"] and not n.training,k)
        pointers = {v.untyped_storage().data_ptr() for v in (*n.parameters(),*n.buffers()) if v.numel()}
        require(seen.isdisjoint(pointers) and all(not v.requires_grad for v in n.parameters()),k)
        seen |= pointers
    # T and R are archived deterministic eval tensors, with no live model or optimizer.
    return cfg,{k:nets[k].cuda().requires_grad_(train) for k in "HL"}


def replay(s,f,g,nets,split,step):
    data = load(s,f,split)
    chunks = []
    cpu,cuda = torch.get_rng_state(),torch.cuda.get_rng_state()
    modes = {k:n.training for k,n in nets.items()}
    for seed in ([42] if split=="train" else SEEDS):
        d = windows(s,f,split,seed)
        chunks.append(infer(nets,d,g,step,seed,split))
    result = {k:np.concatenate([v[k] for v in chunks]) for k in nets}
    for k,v in result.items():
        n = nets[k]
        n.train(modes[k])
        u = v[...,0,:].astype(float)
        require(v.shape==(*data["x"].shape,2,4) and np.isfinite(v).all() and
                abs(u[...,3]-u[...,2]-u[...,0]+u[...,1]).max()<1e-3,k)
        if not step:
            require(abs(v-data[k]).max()<=2e-4,(f,k,"eval origin"))
    require(torch.equal(cpu,torch.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state()),"eval RNG")
    return result


def displacements(n,base,values):
    offsets = np.cumsum([0]+[p.numel() for p in n.parameters()])
    return {tag:norm(torch.cat([values[offsets[i]:offsets[i+1]]-base[offsets[i]:offsets[i+1]]
                          for i in ix])) for tag,ix in groups(n).items() if ix}


class Stage:
    def __init__(self,s,f,g,target):
        self.s,self.f,self.g,self.target = s,f,g,target
        self.gpu = g in JOBS and (target=="P" or g!="J3")
        self.device = "cuda" if self.gpu else "cpu"
        self.root = stage_dir(s,f,g,target)
        self.root.mkdir(exist_ok=True,parents=True)
        self.data = {k:load(s,f,k) for k in ("train","validation")}
        self.plan = s["plan"]
        self.ident = inputs(s,f)
        self.c = read(local(s,f)/"reuse/source.json")["ref"]["c"]
        self.high = torch.tensor(self.data["train"]["cls"]>=2,device=self.device)
        self.fixed = list(self.plan["neutral"])
        self.first = None
        self.experts = {}
        if target=="Q" and g.endswith("3"):
            self.first = selected(s,f,g,"P")
            self.fixed[:2] = self.first["coef"][:2]
            if g=="J3":
                for split in self.data:
                    path = self.root.parent/"P"/(split+".npz")
                    require(sha(path)==self.first["replay"][split],path)
                    with np.load(path) as v:
                        require(str(v["digest"])==self.first["digest"] and int(v["step"])==self.first["step"]
                                and v["coef"].tolist()==self.first["coef"],path)
                        self.experts[split] = {k:v[k][...,0,0].copy() for k in "HL"}
                        d = self.data[split]
                        require(np.array_equal(mix(d,self.fixed,self.c,self.experts[split])[0],v["P"]),path)
        self.active = self.plan["active"]["P" if target=="P" else g[1]]
        self.params = torch.nn.Parameter(torch.tensor([self.fixed[i] for i in self.active],
                                                       device=self.device,dtype=torch.float32))
        self.adam = torch.optim.Adam([self.params],lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        self.nets,self.optim,self.schedules,self.rng,self.start = {},{},{},{},{}
        if self.gpu:
            cfg,self.nets = network(s,f,g,True,self.ident)
            self.calls = watch(self.nets)
            self.train = windows(s,f,"train",42)
            for k,n in self.nets.items():
                self.start[k] = vector(n.parameters())
                opt = self.optim[k] = build_optimizer(n,cfg)
                self.schedules[k] = LibCityCosineLRScheduler(opt,t_initial=5,lr_min=1e-6,warmup_t=5,
                                                            warmup_lr_init=1e-6,warmup_prefix=True)
                params = [p for a in opt.param_groups for p in a["params"]]
                require(not opt.state and len(params)==len({id(p) for p in params})
                        and {id(p) for p in params}=={id(p) for p in n.parameters()}
                        and all(p.requires_grad and p.dtype==torch.float32 for p in params)
                        and sum(p.numel() for p in params)==699464,k)
                gen = torch.Generator(device="cuda").manual_seed(42)
                gen.set_offset("TRHL".index(k)<<52)
                self.rng[k] = gen.get_state()
        self.loader = torch.Generator().manual_seed(42)
        self.rows,self.steps,self.order,self.step = [],[],None,0
        self.t0 = time.monotonic()
        self.elapsed = 0.
        self.binding = dict(batch=s["batch"],job=job(s,f,g),target=target,active=self.active,
                            fixed=self.fixed,first=self.first,input_sha=s["inputs"][f],c=self.c,
                            trainable=list(self.nets),parents=self.ident["parents"],neutral=self.coef(),
                            rng={k:digest(v.numpy()) for k,v in self.rng.items()})
        stable(self.root/"initialization.json",self.binding)

    def coef(self):
        v = self.fixed.copy()
        for i,value in zip(self.active,self.params.tolist()):
            v[i] = value
        return v

    def save(self,path):
        store(path,dict(binding=self.binding,code=self.s["code"],step=self.step,rows=self.rows,steps=self.steps,
                        elapsed=self.elapsed+time.monotonic()-self.t0,order=self.order,coef=self.coef(),
                        param=self.params.detach(),adam=self.adam.state_dict(),loader=self.loader.get_state(),
                        models={k:n.state_dict() for k,n in self.nets.items()},
                        optim={k:o.state_dict() for k,o in self.optim.items()},
                        scheduler={k:v.state_dict() for k,v in self.schedules.items()},
                        rng=self.rng,python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state() if self.gpu else None))

    def restore(self,path):
        ck = saved(path)
        require(ck["binding"]==self.binding and set(ck["models"])==set(self.nets),path)
        self.step,self.rows,self.steps,self.order = (ck[k] for k in ("step","rows","steps","order"))
        self.elapsed,self.t0 = ck["elapsed"],time.monotonic()
        with torch.no_grad():
            self.params.copy_(ck["param"])
        self.adam.load_state_dict(ck["adam"])
        for k,n in self.nets.items():
            n.load_state_dict(ck["models"][k],strict=True)
            self.optim[k].load_state_dict(ck["optim"][k])
            self.schedules[k].load_state_dict(ck["scheduler"][k])
        self.rng = ck["rng"]
        self.loader.set_state(ck["loader"])
        random.setstate(ck["python"])
        np.random.set_state(ck["numpy"])
        torch.set_rng_state(ck["cpu"])
        if self.gpu:
            torch.cuda.set_rng_state(ck["cuda"])
        require(self.coef()==ck["coef"] and len(self.steps)==self.step%347,path)

    def branch(self,k,args,ids,t,r,x,y,inspect):
        i = "HL".index(k)
        axis = self.high if k=="H" else ~self.high
        if self.gpu:
            n = self.nets[k].train()
            torch.cuda.set_rng_state(self.rng[k])
            expert = forward(n,args)[0][...,0,0]
            self.rng[k] = torch.cuda.get_rng_state()
        else:
            src = self.experts["train"][k] if self.experts else self.data["train"][k][...,0,0]
            expert = torch.tensor(src[ids],requires_grad=inspect)
        a = list(self.fixed)
        for j,v in zip(self.active,self.params.unbind()):
            a[j] = v
        alpha,K,w = a[i],a[2],a[3]
        t,r,x,y = (v[:,axis] for v in (t,r,x,y))
        u = expert[:,axis]
        p = t+alpha*(u-t)
        q = p
        if self.target=="Q":
            innovation = x-(1-self.c)*r
            z = r+K*innovation
            q = p+w*(z-p)
        total = len(ids)*1406
        loss = (q-y).abs().sum()/total
        proof = {}
        if inspect:
            with torch.no_grad():
                sign = (q-y).sign()
                scale = 1-w if self.target=="Q" else 1.
                expected = sign*scale*alpha
                fields = {i:sign*scale*(u-t)}
                if self.target=="Q":
                    fields.update({2:sign*w*innovation,3:sign*(z-p)})
                expected_grad = torch.stack([fields[j].double().sum()/total if j in fields
                                             else sign.new_zeros((),dtype=torch.float64) for j in self.active])
                proof.update(zeros=int((sign==0).sum()),expected=expected_grad.tolist(),
                             source=digest(u.detach().cpu().numpy()),prediction=digest(p.detach().cpu().numpy()))
                if self.g=="J1" and self.step==0:
                    old = read(prior(self.s,self.f,"A_training")/"monitoring/probe_1.json")
                    kk,ww = self.params.new_tensor(old["loss"]["scalar"]["start"]).unbind()
                    oldp = .5*(u+t)
                    oldq = (1-ww)*oldp+ww*(r+kk*innovation)
                    proof.update(old_A_P=digest(oldp.cpu().numpy())==old["modules"][k]["P"],
                                 old_A_Q=digest(oldq.cpu().numpy())==old["modules"][k]["Q"],
                                 old_A_loss=float(abs(oldq-y).mean()),old_A_recorded=old["loss"]["branches"][k]["F"])
            # Independent per-point scalar leaves, with the exact forward arithmetic.
            leaves = [v.detach().expand_as(p).clone().requires_grad_() for v in self.params.unbind()]
            alt = list(self.fixed)
            for j,v in zip(self.active,leaves):
                alt[j] = v
            out = t+alt[i]*(u.detach()-t)
            if self.target=="Q":
                out = out+alt[3]*(r+alt[2]*innovation-out)
            grads = torch.autograd.grad(abs(out-y).sum(),leaves,allow_unused=True)
            proof["points"] = {str(j):check_delta(g,fields[j],k) for j,g in zip(self.active,grads) if j in fields}
            dx,dv = torch.autograd.grad(loss,(expert,self.params),retain_graph=True)
            require(not dx[:,~axis].count_nonzero(),k)
            proof.update(outside=0,input=check_delta(dx[:,axis]*total,expected,k),
                         gain=check_delta(dv.double(),expected_grad,k))
        loss.backward()
        with torch.no_grad():
            weight = float(alpha*(1-w) if self.target=="Q" else alpha)
        row = dict(loss=float(loss.detach()),weight=weight,probe=proof)
        if self.gpu:
            require(torch.equal(torch.cuda.get_rng_state(),self.rng[k]) and
                    all(v.grad is not None for v in n.parameters()),"training RNG or missing parameter gradient")
            if inspect:
                grad = vector(v.grad for v in n.parameters())
                proof["modules"] = displacements(n,torch.zeros_like(grad),grad)
            row["norm"] = float(torch.nn.utils.clip_grad_norm_(n.parameters(),5.,error_if_nonfinite=True))
            row["post"] = norm(vector(v.grad for v in n.parameters()))
            require(row["post"]<=5.0001,(k,row["post"]))
            if inspect:
                proof["post"] = row["post"]
        return row

    def update(self,ids):
        inspect = self.step in (0,346,1388,3123)
        for opt in [self.adam,*self.optim.values()]:
            opt.zero_grad(set_to_none=True)
        d = self.data["train"]
        args = batch_inputs(self.train,ids) if self.gpu else ()
        t,r = (torch.tensor(d[k][ids,:,0,0],device=self.device) for k in "TR")
        x,y = (torch.tensor(d[k][ids],device=self.device,dtype=torch.float32) for k in ("x","y"))
        branches = {k:self.branch(k,args,ids,t,r,x,y,inspect) for k in "HL"}
        grad = self.params.grad
        require(torch.isfinite(grad).all(),"nonfinite scalar gradient")
        row = dict(n=len(ids),branches=branches,start=self.coef(),grad=grad.tolist(),
                   loss=sum(v["loss"] for v in branches.values()))
        if inspect:
            expected = np.sum([v["probe"]["expected"] for v in branches.values()],0)
            row.update(ids=ids.tolist(),check=check_delta(grad.double(),grad.new_tensor(expected,dtype=torch.float64),
                                                        "shared scalar accumulation"))
        for opt in self.optim.values():
            opt.step()
        self.adam.step()
        row["proposed"] = self.coef()
        with torch.no_grad():
            for i,v in zip(self.active,self.params.unbind()):
                v.clamp_(0.,self.plan["upper"][i])
        row["end"] = self.coef()
        self.steps.append(row)
        self.step += 1

    def evaluate(self):
        d = self.data["validation"]
        experts = self.experts.get("validation")
        info = {}
        if self.gpu:
            pairs = replay(self.s,self.f,self.g,self.nets,"validation",self.step)
            experts = {k:v[...,0,0].copy() for k,v in pairs.items()}
            path = self.root/f"predictions/{self.step}.npz"
            pack(path,**experts)
            info.update(prediction=sha(path),peak=peak(),states={k:state_hash(n) for k,n in self.nets.items()},
                        rng={k:digest(v.numpy()) for k,v in self.rng.items()},
                        movement={k:displacements(n,self.start[k],vector(n.parameters())) for k,n in self.nets.items()})
        if experts:
            for k,v in experts.items():
                axis = (d["cls"]>=2)==(k=="H")
                info[k] = dict(mae=float(abs(v[:,axis].astype(float)-d["y"][:,axis]).mean()),
                               drift=float(abs(v[:,axis].astype(float)-d[k][:,axis,0,0]).mean()))
        values = metrics(d,self.coef(),self.c,self.target,experts)
        train = None
        if not self.gpu:
            data = self.data["train"]
            pq = mix(data,self.coef(),self.c,self.experts.get("train"),target=self.target)
            train = float(abs(pq[self.target=="Q"]-data["y"]).mean())
        n = sum(v["n"] for v in self.steps)
        row = dict(step=self.step,coef=self.coef(),val=values,seconds=self.elapsed+time.monotonic()-self.t0,
                   train_eval=train,online=sum(v["n"]*v["loss"] for v in self.steps)/n if n else None,
                   clips={k:sum(r["branches"][k]["norm"]>5 for r in self.steps) for k in self.nets},
                   boundaries=[sum(r["end"][i] in (0.,self.plan["upper"][i]) for r in self.steps)
                               for i in self.active],**info)
        self.rows.append(row)
        progress(self.g,phase=self.target,step=self.step,mae=values["mae"],coef=self.coef())

    def snapshot(self):
        path = self.root/f"snapshots/step_{self.step}.pt"
        self.save(path)
        atomic(self.root/"resume.pt",path.read_bytes())
        record(self.root/"trajectory.json",self.rows)

    def run(self):
        resume = self.root/"resume.pt"
        if resume.exists():
            self.restore(resume)
        else:
            self.evaluate()
            self.snapshot()
        while self.step<3470:
            epoch = self.step//347+1
            if self.order is None:
                batches = torch.utils.data.DataLoader(range(5540),batch_size=16,shuffle=True,generator=self.loader)
                self.order = torch.cat(list(batches)).numpy()
                require(np.array_equal(np.sort(self.order),np.arange(5540)),epoch)
                for k,schedule in self.schedules.items():
                    schedule.step(epoch-1)
                    require(all(v["lr"]==self.ident["lr"][epoch-1] for v in self.optim[k].param_groups),epoch)
            for i,sl in enumerate(slices(5540,16)):
                if i<len(self.steps):
                    continue
                if self.gpu and (i%10==0 or (Path(os.environ["FJS_CONTROL"])/"evacuate"/os.environ["FUSION_TOKEN"]).exists()):
                    guard()
                self.update(self.order[sl])
                if i%25==0:
                    progress(self.g,phase=self.target,step=self.step,loss=self.steps[-1]["loss"],coef=self.coef())
                if self.step in PROBES:
                    self.evaluate()
                    if i<346:
                        self.snapshot()
                elif i%100==99:
                    self.save(resume)
            require([v["n"] for v in self.steps]==[16]*346+[4] and all(
                int(v["step"])==self.step for o in [*self.optim.values(),self.adam] for v in o.state.values()),epoch)
            record(self.root/f"logs/epoch_{epoch}.json",dict(steps=self.steps,order=self.order.tolist(),
                   digest=digest(self.order),lr=self.ident["lr"][epoch-1] if self.gpu else None))
            self.order,self.steps = None,[]
            self.snapshot()
        require([r["step"] for r in self.rows]==PROBES,self.root)
        best = lambda rows:min(rows,key=lambda r:(r["val"]["mae"],r["step"]))
        choice = best(self.rows[6:])
        file = f"snapshots/step_{choice['step']}.pt"
        ck = saved(self.root/file)
        result = dict(target=self.target,job=job(self.s,self.f,self.g),step=choice["step"],epoch=choice["step"]//347,
                      input_sha=self.s["inputs"][self.f],file=file,digest=sha(self.root/file),coef=choice["coef"],
                      active=self.active,mae=choice["val"]["mae"],first=best(self.rows[1:7])["step"],
                      fallback=best([self.rows[0],*self.rows[6:]])["step"],replay={})
        require(ck["coef"]==choice["coef"] and ck["step"]==choice["step"],file)
        if self.gpu:
            for k,n in self.nets.items():
                n.load_state_dict(ck["models"][k],strict=True)
                require(state_hash(n)==choice["states"][k],k)
            for split,d in self.data.items():
                pair = replay(self.s,self.f,self.g,self.nets,split,choice["step"])
                experts = {k:v[...,0,0] for k,v in pair.items()}
                p,q = mix(d,choice["coef"],self.c,experts,target=self.target)
                score = abs((p if self.target=="P" else q)-d["y"]).mean()
                if split=="validation":
                    require(abs(score-choice["val"]["mae"])<1e-10,"selected replay")
                result[split+"_mae"] = score
                path = self.root/(split+".npz")
                pack(path,**pair,P=p,coef=choice["coef"],step=choice["step"],digest=result["digest"])
                result["replay"][split] = sha(path)
        stable(self.root/"selection.json",result)
        if self.gpu:
            return dict(**peak(),calls=self.calls)


def terminal(s,f,g):
    z = opened(s)["selected"][f]["training"][g]
    target = "P" if g=="J3" else "Q"
    sel = z[target]
    path = product(s,name(f,g)+"-training")/target/sel["file"]
    require(sha(path)==sel["digest"],path)
    ck = saved(path)
    require(ck["coef"]==sel["coef"] and ck["step"]==sel["step"] and ck["binding"]["job"]==job(s,f,g),g)
    _,nets = network(s,f,g,False,inputs(s,f))
    for k,n in nets.items():
        n.load_state_dict(ck["models"][k],strict=True)
    calls = watch(nets)
    pair = replay(s,f,g,nets,"test",sel["step"])
    pack(local(s,f)/(g+"-test")/"experts.npz",**pair,step=sel["step"],digest=sel["digest"],coef=z["Q"]["coef"])
    return dict(**peak(),calls=calls)
