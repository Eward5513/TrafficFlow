"""Sequential branch backprop on one logical batch. No optimizer steps in this module."""
import torch

from experiment_archive import require
from MSTT.utils.losses import conservation_objective
from MSTT.coop.objective import grad, vector, compare, norm, check_delta
from MSTT.high703.training import group
from MSTT.frozen.protocol import digest


def groups(net):
    ids = {"all":[], "without_head":[], "embedding":[], "attention":[]}
    for i,(name,_) in enumerate(net.named_parameters()):
        tag = group(name)
        ids.setdefault(tag,[]).append(i)
        ids["all"].append(i)
        if tag!="head":
            ids["without_head"].append(i)
        if tag in ("states","NID","time","adaptive"):
            ids["embedding"].append(i)
        if tag in ("temporal","spatial"):
            ids["attention"].append(i)
    return ids


def fingerprint(v):
    return digest(v.detach().cpu().numpy())


def aligned(raw,params):
    # Only use zeros as missing coordinates in vector statistics. Never assign to .grad.
    return [a.detach() if a is not None else torch.zeros_like(b) for a,b in zip(raw,params,strict=True)]


def probe(net,losses,terms,y,masked,criterion,k):
    params = list(net.parameters())
    names = [name for name,p in net.named_parameters()]
    rng = torch.cuda.get_rng_state()
    raw = {name:grad(v,params) for name,v in losses.items()}
    physical = [criterion.denormalize(masked[f]) for f in ("final_pred","raw_pred")]
    errors = [(p-y).abs().mean() for p in physical]
    direct = errors[0]+.5*errors[1]
    require(abs(float(direct.detach()-losses["J"].detach()))<2e-5,k)
    vectors = {name:aligned(v,params) for name,v in raw.items()}
    independent = aligned(grad(direct,params),params)
    check = check_delta(vector(independent),vector(vectors["J"]),k+" native J")
    result = dict(j_count=y.numel(),j_physical=[float(e.detach()) for e in errors],j_check=check,
                  missing={n:[name for name,v in zip(names,vs) if v is None] for n,vs in raw.items()},
                  component_hash={n:fingerprint(vector(v)) for n,v in vectors.items()})
    expected = [sum(vectors[name][i] for name in terms) for i in range(len(params))]
    require(all(p.grad is None for p in params) and torch.equal(rng,torch.cuda.get_rng_state()),"probe RNG")
    return result,vectors,expected


def branch(run,k,args,y,x,base,inspect):
    net = run.nets[k]
    net.train()
    torch.cuda.set_rng_state(run.rng[k])
    out = net.forward_with_aux(*args[:3],day_type=args[3])
    run.rng[k] = torch.cuda.get_rng_state()
    axis = run.mask if k=="H" else ~run.mask if k=="L" else slice(None)
    masked = {f:out[f][:,axis] for f in ("final_pred","raw_pred")}
    target = y[:,axis]
    j,parts = conservation_objective(run.criterion,masked,target,run.cfg)
    losses = dict(J=j)
    terms = ["J"] if k in run.cfg["fusion"]["groups"][run.g] else []
    row = dict(J=float(j.detach()),raw=float(parts["raw_mae"].detach()),
               final=float(parts["supervised_mae"].detach()))
    evidence = {}
    if k in "HL":
        # F is the sum over disjoint responsibility axes, each with full-network denominator.
        # Computing each slice separately frees its graph before processing the next role.
        t,r = (base[b][:,axis].detach() for b in "TR")
        s = run.criterion.denormalize(out["final_pred"])[...,0]
        p = .5*(s[:,axis]+t)
        delta = x[:,axis]-(1-run.c)*r
        K,lam = run.gains.unbind()
        h = r+K*delta
        q = (1-lam)*p+lam*h
        Y = target[...,0]
        n = x.numel()
        require(Y.numel()*2==n and not t.requires_grad and not r.requires_grad,"coverage")
        f = (q-Y).abs().sum()/n
        f1 = (p-Y).abs().sum()/n
        losses.update(F1=f1,F=f)
        terms.append("F")
        with torch.no_grad():
            sign = (q-Y).sign()
            half = torch.stack(((lam*delta*sign).mean(),((h-p)*sign).mean()))
            row.update(F=float(2*f),F1=float(2*f1),half=half.tolist(),innovation=float(delta.mean()))
        if inspect:
            u,v = grad(f,[s,run.gains])
            u1, = grad(f1,[s])
            fields = {}
            for key,a,b in (("F",u,(1-lam)*sign/2),("F1",u1,(p-Y).sign()/2)):
                require(not a[:,~axis].count_nonzero(),k+" out of mask")
                fields[key] = check_delta(a[:,axis]*n,b.detach(),key)
            fields["gain"] = check_delta(2*v,half,k+" analytic gain")
            # Per-point VJP of the same operation with expanded scalar leaves.
            kv,lv = [z.detach().expand_as(p).clone().requires_grad_() for z in (K,lam)]
            point = ((1-lv)*p.detach()+lv*(r+kv*delta)-Y).abs()
            dk,dl = grad(point.sum(),[kv,lv])
            fields["K_point"] = check_delta(dk,(lam*delta*sign).detach(),"dK")
            fields["lambda_point"] = check_delta(dl,((h-p)*sign).detach(),"dLambda")
            for b in "TR":
                if b in run.optim:
                    require(all(v is None for v in grad(f,list(run.nets[b].parameters()))),"fusion leak")
            evidence.update(analytic=fields,P=fingerprint(p),Q=fingerprint(q),base_detached=True)
    require(terms,"missing gradient path")
    if inspect:
        info,components,expected = probe(net,losses,terms,target,masked,run.criterion,k)
        evidence.update(info)
    total = sum(losses[name] for name in terms)
    total.backward()
    row.update(objective=float(total.detach()),missing=[name for name,p in net.named_parameters() if p.grad is None])
    params = list(net.parameters())
    require(torch.equal(run.rng[k],torch.cuda.get_rng_state()),"backward consumed training RNG")
    if inspect:
        actual = aligned([p.grad for p in params],params)
        evidence.update(sum_check=check_delta(vector(actual),vector(expected),k+" total"),modules={},
                        total_hash=fingerprint(vector(actual)),terms=terms)
        components["actual"] = actual
        for label,ix in groups(net).items():
            v = {key:vector(z[i] for i in ix) for key,z in components.items()}
            pairs = [("J","actual")]
            if k in "HL":
                pairs += [("F1","F"),("J","F"),("F1","actual"),("F","actual")]
            evidence["modules"][label] = {a+"_"+b:compare(v[a],v[b]) for a,b in pairs}
    row["pre"] = float(torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True))
    if inspect:
        evidence.update(pre=row["pre"],post=norm(vector(p.grad for p in params)))
        require(evidence["post"]<=5.0001 and torch.equal(run.rng[k],torch.cuda.get_rng_state()),k)
    return row,evidence


def step(run,args,y,x,inspect):
    before = {k:vector(run.nets[k].parameters()) for k in run.optim} if inspect else {}
    for opt in [*run.optim.values(),run.adam]:
        opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        base = {}
        for k in "TR":
            model = run.nets[k].eval()
            z = model.forward_with_aux(*args[:3],day_type=args[3])
            base[k] = run.criterion.denormalize(z["final_pred"])[...,0].contiguous()
            del z
    branches,proof = {},{}
    for k in run.optim:
        branches[k],proof[k] = branch(run,k,args,y,x,base,inspect)
    require(all(n.training==(k in run.optim) and (k in run.optim or all(
        p.grad is None and not p.requires_grad for p in n.parameters())) for k,n in run.nets.items()),"modes")
    halves = run.gains.new_tensor([branches[k]["half"] for k in "LH"])
    require(torch.isfinite(run.gains.grad).all(),"scalar gradient")
    scalar = dict(start=run.gains.tolist(),grad=run.gains.grad.tolist(),
                  check=check_delta(run.gains.grad,halves.mean(0),"scalar sum"))
    row = dict(n=len(x),branches=branches,scalar=scalar,loss=sum(v["objective"] for v in branches.values()),
               F=sum(branches[k]["F"] for k in "HL")/2,F1=sum(branches[k]["F1"] for k in "HL")/2)
    require(abs(row["F"]+sum(branches[k]["J"] for k in run.cfg["fusion"]["groups"][run.g][1:])
                -row["loss"])<2e-5,"loss normalization")
    for opt in run.optim.values():
        opt.step()
    run.adam.step()
    with torch.no_grad():
        scalar["proposed"] = run.gains.tolist()
        for gain,limits in zip(run.gains.unbind(),run.cfg["fusion"]["gain_bounds"]):
            gain.clamp_(*limits)
        scalar["end"] = run.gains.tolist()
    if inspect:
        for k in run.optim:
            delta = vector(run.nets[k].parameters())-before[k]
            proof[k]["movement"] = norm(delta)
            offsets = [0]
            for p in run.nets[k].parameters():
                offsets.append(offsets[-1]+p.numel())
            for name,ix in groups(run.nets[k]).items():
                proof[k]["modules"][name]["movement"] = norm(torch.cat([delta[offsets[i]:offsets[i+1]] for i in ix]))
    return row,proof
