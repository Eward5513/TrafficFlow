"""One paired run. All checkpoint states are joint, including in-epoch recovery."""
import io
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
from .protocol import (COUNTS, DAYS, PICKS, SEEDS, build, control, digest, inputs, opened,
                       product, progress, settings, stable, windows, work)
from .objective import components, probe, vector, check_delta, norm


def saved(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def store(path, payload):
    buf = io.BytesIO()
    torch.save(payload, buf)
    atomic(path, buf.getvalue())


def state_hash(net):
    return {k:digest(t.detach().cpu().numpy()) for k,t in net.state_dict().items()}


def peak():
    return dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())


def stop():
    return (control()/"evacuate"/os.environ["COOP_TOKEN"]).exists()


def guard():
    from .devices import safe_boundary
    if stop() or not safe_boundary():
        raise InterruptedError("GPU memory reserve")


def scores(t, s, y, high, cfg):
    """Float64 physical metrics. J is the group's own weighted training objective."""
    t,s,y = (u.astype(float) for u in (t,s,y))
    def measure(u, axis):
        v = u[:,axis]
        error = abs(v-y[:,axis,None,:]).mean((0,1))
        a,b = error.mean(-1)
        return dict(I=float(error[0,0]), J=float(a+.5*b), final=a, raw=b, channels=error.tolist())
    eq = t.copy()
    eq[:,high] = (s[:,high]+t[:,high])*.5
    metrics = {k:measure(u,a) for k,u,a in (("T",t,slice(None)), ("S",s,high), ("L",t,~high),
                                            ("TH",t,high), ("F",eq,high), ("EQ",eq,slice(None)))}
    obj = sum(w*metrics[k]["J"] for k,w in cfg["coop"]["terms"][cfg["group"]].items())
    require(abs(metrics["EQ"]["J"]-(metrics["L"]["J"]+metrics["F"]["J"])*.5)<1e-10,"C objective")
    return dict(I=metrics["EQ"]["I"],J=obj,metrics=metrics)


@torch.no_grad()
def evaluate(run, split, epoch, capture=False):
    if split=="test":
        opened(run.state)
    guard()
    for net in run.nets.values():
        net.eval()
    stats, files = [], {}
    for seed, d in run.draws.items():
        guard()
        blocks = {k:[] for k in "TS"}
        for sl in slices(len(d),32):
            args = batch_inputs(d,sl)
            for k,net in run.nets.items():
                blocks[k].append(forward(net,args)[0].cpu().numpy())
        pair = {k:np.concatenate(blocks[k]) for k in "TS"}
        y, x = d.y_raw[:,0], d.x_raw[:,-1,:,0]
        require(np.isfinite(y).all() and np.all((x>=0)&(x<=y[...,0])) and np.equal(x,np.floor(x)).all(), "X,Y")
        qc = {}
        for k,p in pair.items():
            require(p.shape == (len(d),1406,2,4) and np.isfinite(p).all(), k)
            a = p[...,0,:].astype(float)
            qc[k] = maximum(a[...,3]-a[...,2]-a[...,0]+a[...,1],1e-3,k)
        if epoch==0 or run.g=="B":
            ref = run.identity["refs"]["S_validation" if split=="validation" else "S_replay"]
            from data_root import output_root
            for i,day in enumerate(DAYS[split]):
                sl = slice(i*277,i*277+277)
                with np.load(output_root()/ref["path"]/split/str(seed)/(day+".npz")) as old:
                    require(np.array_equal(old["x"],x[sl]) and np.array_equal(old["y"],y[sl])
                            and np.array_equal(old["sample"],np.arange(sl.start,sl.stop))
                            and np.array_equal(old["rest"],d.day_type[sl]) and np.array_equal(old["slot"],d.target_slot[sl])
                            and str(old["day"])==day and int(old["seed"])==seed, "parent pairing")
                    for k,key in (("T","E"),("S","F")):
                        if k=="T" or epoch==0:
                            qc[day+k] = maximum(pair[k][sl].astype(float)-old[key],2e-4,day+k)
        stats.append(dict(seed=seed,n=len(d),qc=qc,**scores(pair["T"],pair["S"],y,run.high,run.cfg)))
        if capture:
            name = f"predictions/{split}/seed_{seed}.npz"
            pack(run.root/name, **pair, x=x, y=y, slot=d.target_slot, sample=np.arange(len(d)), rest=d.day_type,
                 dow=d.day_index, road_id=run.table["road_ids"], cls=run.table["road_class_id"], days=DAYS[split],
                 seed=seed, split=split, run=run.job["run_id"], epoch=epoch, checkpoint=sha(run.root/PICKS["I"]))
        else:
            name = f"monitoring/epoch_{epoch:02d}/seed_{seed}.npz"
            pack(run.root/name, **{k:v[...,0,0] for k,v in pair.items()}, seed=seed, epoch=epoch)
        files[name] = sha(run.root/name)
        progress(run.g, phase=split, epoch=epoch, seed=seed, capture=capture, I=stats[-1]["I"],**peak())
    result = dict(epoch=epoch,split=split,draws=stats,files=files,n=sum(r["n"] for r in stats)*1406)
    for k in ("I","J"):
        values = [r[k] for r in stats]
        result[k], result[k+"_std"] = float(np.mean(values)),float(np.std(values,ddof=1))
    require(result["n"]==COUNTS[split]*5*1406 and [r["seed"] for r in stats]==SEEDS, split)
    if epoch==0:
        require(abs(result["I"]-2.09599459)<2e-5 and
                abs(np.mean([r["metrics"]["T"]["I"] for r in stats])-2.11649028)<2e-5, "origin")
    return result


class Pair:
    def __init__(self, s, g, action):
        self.state, self.g, self.job = s, g, s["jobs"][g]
        self.cfg, self.identity = cfg, ident = settings(s,g), inputs(s)
        self.root = work(self.job)
        require(not product(s,g+"_training").exists(), "already published")
        if action=="test":
            self.seal = opened(s)
        else:
            require(not product(s,"seal").exists(), "fit closed")
        seed_everything(42)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        nets, self.table, scaler = build(cfg,ident)
        self.nets = {k:nets[k].cuda().requires_grad_(g!="B" or k=="S") for k in "TS"}
        self.high = self.table["road_class_id"]>=2
        self.mask = torch.as_tensor(self.high,device="cuda")
        self.criterion = RawScaleLoss(*scaler).cuda()
        self.anchor = {k:vector(n.parameters()) for k,n in self.nets.items()}
        storage = [{v.untyped_storage().data_ptr() for v in (*n.parameters(),*n.buffers()) if v.numel()}
                   for n in self.nets.values()]
        require(storage[0].isdisjoint(storage[1]), "writable model alias")
        self.optim, self.scheduler, self.initial = {}, {}, {}
        for k,n in self.nets.items():
            self.initial[k] = state_hash(n)
            require(self.initial[k] == {name:digest(v.numpy()) for name,v in
                    saved(ident["parents"][k]["file"])["model_state_dict"].items()}, k)
            if g=="B" and k=="T":
                continue
            opt = self.optim[k] = build_optimizer(n,cfg)
            ps = [id(p) for group in opt.param_groups for p in group["params"]]
            require(not opt.state and len(ps)==len(set(ps))==len(list(n.parameters())) and
                    all(id(p) in ps and p.requires_grad and p.dtype==torch.float32 for p in n.parameters()), k)
            self.scheduler[k] = LibCityCosineLRScheduler(opt,t_initial=5,lr_min=1e-6,warmup_t=5,
                                                        warmup_lr_init=1e-6,warmup_prefix=True)
        # Disjoint Philox subsequences under model seed 42, never reseeded per step.
        self.rng = {}
        for k,offset in (("T",0),("S",1<<52)):
            gen = torch.Generator(device="cuda").manual_seed(42)
            gen.set_offset(offset)
            self.rng[k] = gen.get_state()
        self.loader = torch.Generator().manual_seed(42)
        self.history, self.partial = [], None
        split = "test" if action=="test" else "validation"
        self.draws = {seed:windows(s,cfg,ident,split,seed) for seed in SEEDS}
        stable(self.root/"resolved_config.json",cfg)
        stable(self.root/"initialization.json",dict(states=self.initial, parents=ident["parents"],
               independent_storage=True, trainable=list(self.optim), initial_moments=0, count_each=699464,
               mask=ident["high_mask"], classes=ident["sources"]["classes"], calendar=ident["sources"]["calendar"],
               input=ident["sources"]["input_scaler"], target=ident["sources"]["state_normalization.json"],
               rng={k:digest(v.numpy()) for k,v in self.rng.items()}))

    def save(self,path):
        store(path,dict(config_sha=sha(self.root/"resolved_config.json"),job=self.job,
            epoch=len(self.history),history=self.history,partial=self.partial,
            code=self.state["code"],global_step=347*len(self.history)+(len(self.partial["steps"]) if self.partial else 0),
            models={k:n.state_dict() for k,n in self.nets.items()},
            optim={k:o.state_dict() for k,o in self.optim.items()},lr={k:o.state_dict() for k,o in self.scheduler.items()},
            branch_rng=self.rng,loader=self.loader.get_state(),cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()))

    def restore(self,path, *, resume=False):
        ck = saved(path)
        require(ck["config_sha"]==sha(self.root/"resolved_config.json") and ck["job"]==self.job
                and set(ck["optim"])==set(self.optim)==set(ck["lr"]) and len(ck["history"])==ck["epoch"],path)
        for k,n in self.nets.items():
            n.load_state_dict(ck["models"][k],strict=True)
        if resume:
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

    def step(self, ids, epoch, first):
        g = self.g
        args = batch_inputs(self.data,ids)
        y = torch.from_numpy(self.data.y_raw[ids,0].copy()).cuda()
        outputs = {}
        for opt in self.optim.values():
            opt.zero_grad(set_to_none=True)
        for k,net in self.nets.items():
            with torch.set_grad_enabled(k in self.optim):
                torch.cuda.set_rng_state(self.rng[k])
                x,tod,dow,day = args
                outputs[k] = net.forward_with_aux(x,tod,dow,day_type=day)
                self.rng[k] = torch.cuda.get_rng_state()
        loss, terms, parts = components(self.cfg,outputs,y,self.mask,self.criterion)
        row = dict(n=len(ids),loss=float(loss.detach()),terms={k:float(v.detach()) for k,v in terms.items()},
                   raw={k:float(v["raw_mae"].detach()) for k,v in parts.items()},
                   final={k:float(v["supervised_mae"].detach()) for k,v in parts.items()})
        inspect = first and epoch in (1,5,10)
        if inspect:
            detail, expected = probe(self.cfg,self.nets,outputs,self.criterion,y,self.mask,parts,terms,
                                     ids,epoch,self.state["lr"][epoch-1])
        loss.backward()
        for k,opt in self.optim.items():
            net = self.nets[k]
            require(all(p.grad is not None for p in net.parameters()),"missing gradient "+k)
            if inspect:
                total = vector(p.grad for p in net.parameters())
                detail[k] = dict(sum_check=check_delta(total,expected[k],k),
                                 relative_before=norm(vector(net.parameters())-self.anchor[k])/norm(self.anchor[k]))
            pre = torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            row[k] = float(pre)
            if inspect:
                detail[k].update(pre=float(pre),post=norm(vector(p.grad for p in net.parameters())))
                require(detail[k]["post"]<=5.0001,"clip")
        for opt in self.optim.values():
            opt.step()
        if inspect:
            detail.update(loss=row,peak=peak(),uuid=os.environ["CUDA_VISIBLE_DEVICES"])
            record(self.root/f"monitoring/probe_{epoch}.json",detail)
        return row

    def train_epoch(self,epoch):
        guard()
        lr = self.state["lr"][epoch-1]
        for k,opt in self.optim.items():
            self.scheduler[k].step(epoch-1)
            require(all(v["lr"]==lr for v in opt.param_groups),lr)
            self.nets[k].train()
        if self.partial is None:
            batches = torch.utils.data.DataLoader(range(5540),batch_size=16,shuffle=True,generator=self.loader)
            order = torch.cat(list(batches)).numpy()
            require(np.array_equal(np.sort(order),np.arange(5540)),epoch)
            self.partial = dict(order=order,steps=[])
        order,steps = self.partial["order"], self.partial["steps"]
        for i,sl in enumerate(slices(5540,16)):
            if i<len(steps):
                continue
            if i%25==0:
                try:
                    guard()
                except InterruptedError:
                    self.save(self.root/"resume.pt")
                    raise
            row = self.step(order[sl],epoch,i==0)
            steps.append(row)
            if i==0 or (i+1)%25==0 or i==346:
                progress(self.g,phase="fit",epoch=epoch,step=i+1,lr=lr,loss=row["loss"],**peak())
            if (i+1)%100==0 or i==346 or stop():
                self.save(self.root/"resume.pt")
                if stop():
                    raise InterruptedError("evacuate")
        require(len(steps)==347 and steps[-1]["n"]==4 and sum(r["n"] for r in steps)==5540, epoch)
        require(all(int(v["step"])==epoch*347 for opt in self.optim.values() for v in opt.state.values()),epoch)
        if self.g=="B":
            require(state_hash(self.nets["T"])==self.initial["T"],"B state")
        record(self.root/f"monitoring/steps_{epoch}.json",steps)
        pack(self.root/f"monitoring/order_{epoch}.npz",order=order)
        return dict(order=digest(order),updates=epoch*347,lr=lr,train=sum(r["n"]*r["loss"] for r in steps)/5540,
                    rng={k:digest(v.numpy()) for k,v in self.rng.items()},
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
            ck = root/f"epochs/pair_{epoch}.pt"
            self.save(ck)
            atomic(root/"resume.pt",ck.read_bytes())
            record(root/"training_history.json",self.history)
            progress(self.g,phase="completed epoch",epoch=epoch,I=row["I"],J=row["J"],seconds=row["seconds"])
        record(root/"training_history.json",self.history)
        choices = {k:min(self.history,key=lambda v:v[k])["epoch"] for k in ("I","J")}
        choices["last"] = 10
        for role,epoch in choices.items():
            atomic(root/PICKS[role],(root/f"epochs/pair_{epoch}.pt").read_bytes())
            require(self.restore(root/PICKS[role])==epoch,role)
        origin = read(root/"epoch_zero.json")
        selected = dict(job=self.job,epochs=choices, fallback=min([origin,*self.history],key=lambda r:r["I"])["epoch"],
                        checkpoints={k:sha(root/f) for k,f in PICKS.items()},history=sha(root/"training_history.json"),
                        zero=sha(root/"epoch_zero.json"),initial=sha(root/"initialization.json"),
                        config=sha(root/"resolved_config.json"))
        stable(root/"selection.json",selected)
        epoch = self.restore(root/PICKS["I"])
        summary = evaluate(self,"validation",epoch,capture=True)
        for k in ("I","J"):
            require(abs(summary[k]-self.history[epoch-1][k])<2e-5,"reloaded "+k)
        record(root/"validation.json",summary)

    def test(self):
        selected = read(self.root/"selection.json")
        require(self.seal["selected"][self.g]==selected and
                sha(self.root/PICKS["I"])==selected["checkpoints"]["I"],"selected pair")
        epoch = self.restore(self.root/PICKS["I"])
        require(epoch==selected["epochs"]["I"],epoch)
        summary = evaluate(self,"test",epoch,capture=True)
        record(self.root/"test.json",summary)
        progress(self.g,phase="terminal",epoch=epoch,I=summary["I"],**peak())


def execute(s,w):
    run = Pair(s,w["key"],w["action"])
    if w["action"]=="fit":
        run.fit()
    else:
        run.test()
    torch.cuda.synchronize()
    return peak()
