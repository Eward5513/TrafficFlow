"""Full-road paired training, parent replay and post-opening terminal inference."""
import os
import random
import time

import numpy as np
import torch

from experiment_archive import atomic, read, record, require, sha
from MSTT.frozen.windows import inputs as batch_inputs, slices
from MSTT.high703.evaluation import forward
from MSTT.trainer import build_optimizer
from MSTT.utils.losses import RawScaleLoss
from reimplementation.common.experiment_protocol import LibCityCosineLRScheduler
from reimplementation.common.utils.reproducibility import seed_everything
from analysis.mstt_timee_as_fusion4.protocol import pack, maximum
from analysis.mstt_timee_as_fusion4.sources import raw_seed
from MSTT.coop.training import saved, store, state_hash, peak
from MSTT.coop.objective import vector, norm
from .protocol import (DAYS, COUNTS, PICKS, SEEDS, ROLES, build, control, digest, inputs, opened,
                       product, progress, settings, stable, windows, work, scratch, initial_values)
from .objective import step


def watch(nets):
    calls = {k:dict(train=0,eval=0) for k in nets}
    def hook(k):
        def count(module,args,output):
            calls[k]["train" if module.training else "eval"] += 1
        return count
    for k,n in nets.items():
        n.embedding.register_forward_hook(hook(k))
    return calls


def guard():
    from .devices import safe_boundary
    if (control()/"evacuate"/os.environ["FUSION_TOKEN"]).exists() or not safe_boundary():
        raise InterruptedError("GPU memory reserve")


@torch.no_grad()
def prior_panel(model,d):
    args = batch_inputs(d,np.array([0,27,110,202,242,276]))
    model.eval()
    ref = forward(model,args)[0]
    x = args[0].clone()
    x[:,-1] = x[:,-1].roll(1,0)+1
    current = forward(model,(x,*args[1:]))[0]
    x[:,-1] = args[0][:,-1]
    x[:,:-1] = x[:,:-1].roll(1,0)
    history = forward(model,(x,*args[1:]))[0]
    require(torch.equal(ref,current) and ((ref-history).abs().amax((0,1,3))>1e-4).all(),"R isolation")
    return dict(samples=[0,27,110,202,242,276],current_max=0.,
                history_mae=(ref-history).abs().mean((0,1,3)).tolist(),reference=digest(ref.cpu().numpy()))


def metrics(v,x,y,high,gains,c,terms,anchor=None):
    y = y.astype(float)
    a = {k:p[...,0,0].astype(float) for k,p in v.items()}
    K,w = gains
    a["P"] = .5*(a["T"]+np.where(high,a["H"],a["L"]))
    a["corr"] = a["R"]+K*(x-(1-c)*a["R"])
    a["Q"] = (1-w)*a["P"]+w*a["corr"]
    mae = {k:[float(np.abs((p-y[...,0])[:,ix]).mean()) for ix in (slice(None),~high,high)] for k,p in a.items()}
    native = {}
    for k,p in v.items():
        ix = high if k=="H" else ~high if k=="L" else slice(None)
        final,raw = abs(p[:,ix]-y[:,ix,None,:]).mean((0,1,3))
        native[k] = dict(final=final,raw=raw,J=final+.5*raw)
    F = mae["Q"][0]
    require(abs(F-.5*sum(mae["Q"][1:]))<1e-10 and np.isfinite(F),"Q denominator")
    drift = {k:float(np.abs(a[k]-anchor[k][...,0,0]).mean()) for k in ROLES} if anchor else {}
    return dict(I=F,J=F+sum(native[k]["J"] for k in terms[1:]),mae=mae,native=native,drift=drift)


@torch.no_grad()
def infer(nets,d,key,epoch,seed,split):
    results = {k:np.empty((len(d),1406,2,4),np.float32) for k in nets}
    for i,sl in enumerate(slices(len(d),32)):
        if i%10==0:
            guard()
            progress(key,phase=split,epoch=epoch,seed=seed,window=sl.start,**peak())
        args = batch_inputs(d,sl)
        for k,n in nets.items():
            results[k][sl] = forward(n.eval(),args)[0].cpu().numpy()
    return results


def payload(d,table,split,seed):
    return dict(x=d.x_raw[:,-1,:,0],y=d.y_raw[:,0],slot=d.target_slot,sample=np.arange(len(d)),
                rest=d.day_type,dow=d.day_index,road_id=table["road_ids"],cls=table["road_class_id"],
                days=DAYS[split],split=split,seed=seed)


def origin_qc(idn,v,d,seed,split):
    from pathlib import Path
    qc = {}
    for k,p in v.items():
        a = p[...,0,:].astype(float)
        require(np.isfinite(p).all(),k)
        qc[k] = dict(conservation=maximum(a[...,3]-a[...,2]-a[...,0]+a[...,1],1e-3,k))
        if idn:
            ref = idn["parents"][k]
            old,y,dow = raw_seed(Path(ref["file"]).parent,ref["checkpoint"],split,seed)
            require(np.array_equal(y,d.y_raw[:,0]) and np.array_equal(dow,d.day_index),k)
            delta = p.astype(float)-old
            if not np.isfinite(delta).all() or abs(delta).max()>2e-4:
                i,j,a,b = np.argwhere(~np.isfinite(delta)|(abs(delta)>2e-4))[0]
                raise ValueError((ref["run"],split,seed,DAYS[split][i//277],int(d.target_slot[i]),
                                  int(j),int(a),int(b),float(delta[i,j,a,b])))
            qc[k]["replay"] = maximum(delta,2e-4,k)
    return qc


@torch.no_grad()
def evaluate(run,split,epoch):
    cpu,cuda = torch.get_rng_state(),torch.cuda.get_rng_state()
    if split=="test":
        opened(run.state)
    panel = prior_panel(run.nets["R"],run.draws[42])
    stats,files = [],{}
    gains = run.gains.tolist()
    for seed,d in run.draws.items():
        v = infer(run.nets,d,run.g,epoch,seed,split)
        data = payload(d,run.table,split,seed)
        qc = origin_qc(run.identity if epoch==0 else None,v,d,seed,split)
        rel = f"epochs/{epoch:02d}/seed_{seed}.npz" if split=="validation" else f"seed_{seed}.npz"
        source = run.root/"epochs/00"/f"seed_{seed}.npz" if split=="validation" and epoch else None
        origin = {}
        if source:
            with np.load(source) as a:
                origin = {k:a[k] for k in ROLES}
            if "frequency" in run.state:
                require(all(np.array_equal(v[k],origin[k]) for k in "TR"),("frozen output",epoch,seed))
        row = metrics(v,data["x"],data["y"],run.high,gains,run.c,run.terms,origin)
        pack(run.root/rel,**v,**data,epoch=epoch,gains=gains,c=run.c,group=run.g,batch=run.state["batch"])
        files[rel] = sha(run.root/rel)
        stats.append(dict(seed=seed,n=len(d),qc=qc,**row))
        progress(run.g,phase=split,epoch=epoch,seed=seed,I=row["I"],**peak())
        del v,origin
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)
    result = dict(epoch=epoch,split=split,draws=stats,files=files,n=sum(r["n"] for r in stats)*1406,
                  gains=gains,panel=panel)
    for k in ("I","J"):
        values = [r[k] for r in stats]
        result[k],result[k+"_std"] = float(np.mean(values)),float(np.std(values,ddof=1))
    require(result["n"]==COUNTS[split]*5*1406 and [r["seed"] for r in stats]==SEEDS,split)
    return result


class Run:
    def __init__(self,s,g,action):
        self.state,self.g = s,g
        test = action=="test"
        if test:
            self.seal = opened(s)
        else:
            require(not product(s,"seal").exists() and not product(s,g+"_training").exists(),"closed")
        cfgkey = "A" if g=="0" else g
        self.job = s["jobs"][cfgkey]
        self.root = scratch(s)/("test_"+g) if test else work(self.job)
        self.cfg,self.identity = cfg,ident = settings(s,cfgkey),inputs(s)
        self.terms = cfg["fusion"]["groups"][cfgkey]
        nets,self.table,scaler = build(cfg,ident)
        self.nets = {k:nets[k].cuda().requires_grad_(not test and (k in "HL" or k in self.terms)) for k in ROLES}
        self.calls = watch(self.nets)
        self.high = self.table["road_class_id"]>=2
        self.mask = torch.as_tensor(self.high,device="cuda")
        self.criterion = RawScaleLoss(*scaler).cuda()
        self.anchor = {k:vector(n.parameters()) for k,n in self.nets.items()}
        storage = set()
        self.optim,self.scheduler,self.initial = {},{},{}
        for k,n in self.nets.items():
            pointers = {v.untyped_storage().data_ptr() for v in (*n.parameters(),*n.buffers()) if v.numel()}
            require(storage.isdisjoint(pointers),"shared storage")
            storage.update(pointers)
            self.initial[k] = state_hash(n)
            require(self.initial[k]==ident["parents"][k]["state"],k)
            if test or not any(p.requires_grad for p in n.parameters()):
                continue
            opt = self.optim[k] = build_optimizer(n,cfg)
            ps = [id(p) for group in opt.param_groups for p in group["params"]]
            require(not opt.state and len(ps)==len(set(ps))==len(list(n.parameters())) and
                    all(id(p) in ps and p.requires_grad and p.dtype==torch.float32 for p in n.parameters()), k)
            self.scheduler[k] = LibCityCosineLRScheduler(opt,t_initial=5,lr_min=1e-6,warmup_t=5,
                                                        warmup_lr_init=1e-6,warmup_prefix=True)
        self.init = initial_values(s)
        if "frequency" in s:
            require(self.terms==["F"] and list(self.optim)==([] if test else ["H","L"])
                    and cfg["amp"]=="none" and not cfg["allow_tf32"] and cfg["batch_size"]==16
                    and cfg["eval_batch_size"]==32 and cfg["clip_grad_norm"]==5 and cfg["weight_decay"]==1e-4,
                    "A training protocol")
        self.c = self.init["c"]
        self.gains = torch.nn.Parameter(torch.tensor(self.init["fit"]["gains"],device="cuda",dtype=torch.float32),
                                         requires_grad=not test)
        self.adam = torch.optim.Adam([self.gains],lr=s["plan"]["gain_lr"],betas=(.9,.999),eps=1e-8,weight_decay=0.)
        self.rng = {}
        for i,k in enumerate(ROLES):
            gen = torch.Generator(device="cuda").manual_seed(42)
            gen.set_offset(i<<52)
            self.rng[k] = gen.get_state()
        self.loader = torch.Generator().manual_seed(42)
        self.history,self.partial = [],None
        split = "test" if test else "validation"
        self.draws = {seed:windows(s,cfg,ident,split,seed) for seed in SEEDS}
        if not test:
            stable(self.root/"resolved_config.json",cfg)
            stable(self.root/"initialization.json",dict(states=self.initial,parents=ident["parents"],
                initial_sha=sha(product(s,"initial")/"initial.json"),independent_storage=True,
                trainable=list(self.optim),initial_moments=0,count_each=699464,mask=ident["high_mask"],
                c=self.c,gains=self.gains.tolist(),rng={k:digest(v.numpy()) for k,v in self.rng.items()}))

    def save(self,path):
        store(path,dict(config_sha=sha(self.root/"resolved_config.json"),job=self.job,
            epoch=len(self.history),history=self.history,partial=self.partial,
            code=self.state["code"],global_step=347*len(self.history)+(len(self.partial["steps"]) if self.partial else 0),
            models={k:n.state_dict() for k,n in self.nets.items()},modes={k:n.training for k,n in self.nets.items()},
            optim={k:o.state_dict() for k,o in self.optim.items()},lr={k:o.state_dict() for k,o in self.scheduler.items()},
            gains=self.gains.detach(),adam=self.adam.state_dict(),c=self.c,batch=self.state["batch"],
            input_sha=self.state["input_sha"],branch_rng=self.rng,loader=self.loader.get_state(),cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()))

    def restore(self,path,resume=False):
        ck = saved(path)
        require(ck["config_sha"]==sha(path.parent/"resolved_config.json") and ck["job"]==self.job
                and ck["c"]==self.c and ck["batch"]==self.state["batch"] and ck["input_sha"]==self.state["input_sha"]
                and len(ck["history"])==ck["epoch"],path)
        with torch.no_grad():
            self.gains.copy_(ck["gains"])
        for k,n in self.nets.items():
            n.load_state_dict(ck["models"][k],strict=True)
            n.train(ck["modes"][k])
        if resume:
            require(set(ck["optim"])==set(self.optim)==set(ck["lr"]),path)
            self.adam.load_state_dict(ck["adam"])
            self.history,self.partial = ck["history"],ck["partial"]
            for k,opt in self.optim.items():
                opt.load_state_dict(ck["optim"][k])
                self.scheduler[k].load_state_dict(ck["lr"][k])
                require(all(int(a["step"])==ck["global_step"] for a in opt.state.values()),"AdamW steps")
            self.rng = ck["branch_rng"]
            self.loader.set_state(ck["loader"])
            random.setstate(ck["python"])
            np.random.set_state(ck["numpy"])
            torch.set_rng_state(ck["cpu"])
            torch.cuda.set_rng_state(ck["cuda"])
        return ck["epoch"]

    def train_epoch(self,epoch):
        guard()
        lr = self.state["lr"][epoch-1]
        for k,opt in self.optim.items():
            self.scheduler[k].step(epoch-1)
            require(all(v["lr"]==lr for v in opt.param_groups),lr)
        if self.partial is None:
            batches = torch.utils.data.DataLoader(range(5540),batch_size=16,shuffle=True,generator=self.loader)
            order = torch.cat(list(batches)).numpy()
            require(np.array_equal(np.sort(order),np.arange(5540)),epoch)
            self.partial = dict(order=order,steps=[])
        order,steps = self.partial["order"],self.partial["steps"]
        for i,sl in enumerate(slices(5540,16)):
            if i<len(steps):
                continue
            if i%10==0 or (control()/"evacuate"/os.environ["FUSION_TOKEN"]).exists():
                try:
                    guard()
                except InterruptedError:
                    self.save(self.root/"resume.pt")
                    raise
            ids = order[sl]
            inspect = i==0 and epoch in (1,5,10)
            args = batch_inputs(self.data,ids)
            x = torch.from_numpy(self.data.x_raw[ids,-1,:,0].copy()).cuda()
            y = torch.from_numpy(self.data.y_raw[ids,0].copy()).cuda()
            row,proof = step(self,args,y,x,inspect)
            steps.append(row)
            if inspect:
                record(self.root/f"monitoring/probe_{epoch}.json",dict(epoch=epoch,global_step=(epoch-1)*347+1,
                       lr=lr,samples=ids.tolist(),modules=proof,loss=row,peak=peak(),uuid=os.environ["CUDA_VISIBLE_DEVICES"]))
            if i==0 or (i+1)%25==0 or i==346:
                progress(self.g,phase="fit",epoch=epoch,step=i+1,lr=lr,loss=row["loss"],F=row["F"],
                         gains=self.gains.tolist(),calls=self.calls,**peak())
            if (i+1)%100==0 or i==346:
                self.save(self.root/"resume.pt")
        require(len(steps)==347 and steps[-1]["n"]==4 and sum(r["n"] for r in steps)==5540,epoch)
        require(all(int(v["step"])==epoch*347 for opt in [*self.optim.values(),self.adam]
                    for v in opt.state.values()),epoch)
        hashes = {k:state_hash(net) for k,net in self.nets.items()}
        for k in "TR":
            if k not in self.optim:
                require(hashes[k]==self.initial[k],k+" frozen")
        record(self.root/f"monitoring/steps_{epoch}.json",steps)
        pack(self.root/f"monitoring/order_{epoch}.npz",order=order)
        return dict(order=digest(order),updates=epoch*347,lr=lr,train=sum(r["n"]*r["loss"] for r in steps)/5540,
                    rng={k:digest(v.numpy()) for k,v in self.rng.items()},states=hashes,
                    displacement={k:norm(vector(n.parameters())-self.anchor[k])/norm(self.anchor[k])
                                  for k,n in self.nets.items()})

    def fit(self):
        root = self.root
        if not (root/"epoch_zero.json").exists():
            record(root/"epoch_zero.json",evaluate(self,"validation",0))
        self.data = windows(self.state,self.cfg,self.identity,"train",42)
        if (root/"resume.pt").exists():
            self.restore(root/"resume.pt", resume=True)
        for epoch in range(len(self.history)+1,11):
            start = time.monotonic()
            row = self.train_epoch(epoch)
            validation = evaluate(self,"validation",epoch)
            row.update(validation,seconds=time.monotonic()-start,peak=peak(),code=self.state["code"])
            self.history.append(row)
            self.partial = None
            ck = root/f"epochs/joint_{epoch}.pt"
            self.save(ck)
            atomic(root/"resume.pt",ck.read_bytes())
            record(root/"training_history.json",self.history)
            progress(self.g,phase="completed epoch",epoch=epoch,I=row["I"],J=row["J"],seconds=row["seconds"])
        record(root/"training_history.json",self.history)
        choices = {k:min(self.history,key=lambda v:v[k])["epoch"] for k in ("I","J")}
        choices["last"] = 10
        for role,epoch in choices.items():
            atomic(root/PICKS[role],(root/f"epochs/joint_{epoch}.pt").read_bytes())
            require(self.restore(root/PICKS[role])==epoch,role)
        origin = read(root/"epoch_zero.json")
        selected = dict(job=self.job,epochs=choices, fallback=min([origin,*self.history],key=lambda r:r["I"])["epoch"],
                        checkpoints={k:sha(root/f) for k,f in PICKS.items()},history=sha(root/"training_history.json"),
                        zero=sha(root/"epoch_zero.json"),initial=sha(root/"initialization.json"),
                        config=sha(root/"resolved_config.json"))
        stable(root/"selection.json",selected)
        record(root/"validation.json",self.history[choices["I"]-1])

    def test(self):
        epoch = 0
        if self.g!="0":
            root = product(self.state,self.g+"_training")
            sel = read(root/"selection.json")
            require(self.seal["selected"][self.g]==sel and
                    sha(root/PICKS["I"])==sel["checkpoints"]["I"],"selected joint")
            epoch = self.restore(root/PICKS["I"])
            require(epoch==sel["epochs"]["I"] and self.gains.tolist()==read(root/"validation.json")["gains"],epoch)
        summary = evaluate(self,"test",epoch)
        record(self.root/"test.json",summary)
        progress(self.g,phase="terminal",epoch=epoch,I=summary["I"],**peak())


def execute(s,w):
    seed_everything(42)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    key = w["key"]
    if w["action"]=="parent":
        cfg,ident = settings(s,"A"),inputs(s)
        nets,table,_ = build(cfg,ident)
        net = nets[key].cuda().eval()
        calls = watch({key:net})
        d = windows(s,cfg,ident,"train",42)
        panel = prior_panel(net,d) if key=="R" else {}
        pred = infer({key:net},d,key,0,42,"train")
        qc = origin_qc(None,pred,d,42,"train")
        dest = scratch(s)/"parents"/(key+".npz")
        pack(dest,**pred,**payload(d,table,"train",42),checkpoint=ident["parents"][key]["checkpoint"])
        record(dest.with_suffix(".json"),dict(sha=sha(dest),qc=qc,panel=panel,peak=peak()))
    else:
        run = Run(s,key,w["action"])
        calls = run.calls
        if w["action"]=="fit":
            run.fit()
        else:
            run.test()
    torch.cuda.synchronize()
    return dict(**peak(),calls=calls)
