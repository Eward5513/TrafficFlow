"""Projected and pre-projection supervision. Probes use the live graph before backward."""
from collections import defaultdict

import torch

from experiment_archive import require
from MSTT.high703.training import group
from MSTT.utils.losses import conservation_objective

FIELDS = ("final_pred", "raw_pred")


def components(cfg, outputs, y, high, criterion, *, detached=None):
    g = cfg["group"]
    stop = g == "E" if detached is None else detached
    t, s = outputs["T"], outputs["S"]
    require(y.shape[1:] == (1406,4) and all(v[f].shape == y.shape for v in (t,s) for f in FIELDS), "axes")
    weights = cfg["coop"]["terms"][g]
    parts, terms = {}, {}
    for key, w in weights.items():
        axis = slice(None) if key=="T" else ~high if key=="L" else high
        if key=="F":
            pred = {f: (.5*((t[f].detach() if stop else t[f])[:,axis]+s[f][:,axis])) for f in FIELDS}
        else:
            pred = {f: (s if key=="S" else t)[f][:,axis] for f in FIELDS}
        loss, parts[key] = conservation_objective(criterion, pred, y[:,axis], cfg)
        terms[key] = w*loss
    return sum(terms.values()), terms, parts


def grad(loss, xs):
    return torch.autograd.grad(loss, xs, allow_unused=True, retain_graph=True)


def vector(values):
    tensors = [v.detach().flatten() for v in values if v is not None]
    return torch.cat(tensors).double() if tensors else None


def norm(v):
    return None if v is None else float(v.norm())


def compare(a,b):
    x, y = norm(a), norm(b)
    data = dict(independent=x, fusion=y, ratio=None, dot=None, cosine=None, conflict=None,
                missing=[k for k,v in (("independent",x),("fusion",y)) if v is None],
                zero=[k for k,v in (("independent",x),("fusion",y)) if v==0])
    if a is not None and b is not None:
        dot = float(a @ b)
        data["dot"] = dot
        if x and y:
            both = (a!=0)&(b!=0)
            data.update(ratio=y/x, cosine=dot/(x*y), paired=int(both.sum()),
                        conflict=float(((a*b)[both]<0).double().mean()) if both.any() else None)
    return data


def check_delta(a, b, label):
    diff = a-b
    relative = float(diff.norm()/b.norm().clamp_min(1e-9))
    peak = float(diff.abs().max())
    require(relative < 2e-4 or peak < 2e-7, (label,relative,peak))
    return dict(relative=relative, max=peak, exact=bool(torch.equal(a,b)))


def probe(cfg, nets, outputs, criterion, y, high, parts, terms, ids, epoch, lr):
    """Return detached component sums for comparison with the subsequent real backward."""
    g = cfg["group"]
    rng = torch.cuda.get_rng_state()
    result = dict(epoch=epoch, step=1, global_step=(epoch-1)*347+1, samples=ids.tolist(), lr=lr,
                  components={}, fields={}, modules={}, counterfactual={})
    expected = {}
    for name, p in parts.items():
        axis = slice(None) if name=="T" else ~high if name=="L" else high
        with torch.no_grad():
            errors = []
            for f in FIELDS:
                t,s = [criterion.denormalize(outputs[k][f]).double() for k in "TS"]
                u = (t+s)/2 if name=="F" else s if name=="S" else t
                errors.append(float((u[:,axis]-y[:,axis]).abs().mean()))
            delta = abs(errors[0]+.5*errors[1]-float(p["total_loss"]))
            require(delta<2e-5, (name,delta))
            result["components"][name] = dict(physical=errors, delta=delta, count=y[:,axis].numel(),
                                              weighted=float(terms[name]))
    if g in "DE":
        alt, alt_terms, alt_parts = components(cfg,outputs,y,high,criterion,detached=g=="D")
        require(torch.equal(alt,sum(terms.values())), "forward detach changed value")
        result["counterfactual"]["loss_equal"] = True
        for f, part in zip(FIELDS, ("supervised_mae","raw_mae")):
            endpoints = [outputs[k][f] for k in "TS"]
            d,e = [grad(v["F"][part],endpoints) for v in
                   ((parts,alt_parts) if g=="D" else (alt_parts,parts))]
            require(d[0] is not None and e[0] is None and torch.equal(d[1],e[1])
                    and torch.equal(d[0],d[1]) and d[0].abs().max()>0, f)
            result["counterfactual"][f] = dict(D_T=float(d[0].norm()), E_T=None, S_equal=True)
    for k, net in nets.items():
        if k=="T" and g=="B":
            require(not net.training and not any(p.requires_grad for p in net.parameters())
                    and not any(outputs[k][f].requires_grad for f in FIELDS), "B frozen")
            result["modules"][k] = {"frozen":True}
            continue
        independent = ("L" if g=="C" else "T") if k=="T" else "S"
        params = dict(net.named_parameters())
        names, xs = list(params), list(params.values())
        fields = [outputs[k][f] for f in FIELDS]
        gi = grad(terms[independent],xs) if independent in terms else [None]*len(xs)
        gf = grad(terms["F"],xs) if "F" in terms else [None]*len(xs)
        if g in "DE":
            other = grad(alt_terms["F"],xs)
            full, detached = (gf,other) if g=="D" else (other,gf)
            if k=="T":
                require(vector(detached) is None and norm(vector(full))>0, "T fusion graph")
                result["counterfactual"]["D_T_parameters"] = norm(vector(full))
                result["counterfactual"]["E_T_parameters"] = None
            else:
                result["counterfactual"]["S_parameters"] = check_delta(vector(full),vector(detached),"S")
        expected[k] = vector([a+b if a is not None and b is not None else a if b is None else b
                              for a,b in zip(gi,gf)])
        groups = defaultdict(list)
        for i,name in enumerate(names):
            groups[group(name)].append(i)
            groups["all"].append(i)
        result["modules"][k] = {name:compare(vector([gi[i] for i in loc]),vector([gf[i] for i in loc]))
                                for name,loc in groups.items()}
        result["fields"][k] = {}
        for name,term in terms.items():
            vals = grad(term,fields)
            for f,v in zip(FIELDS,vals):
                missing = (name=="S" and k=="T" or name in ("T","L") and k=="S"
                           or name=="F" and g=="E" and k=="T")
                require((v is None)==missing,(g,k,name,f))
                label = name+"."+f
                result["fields"][k][label] = None
                if v is not None:
                    lo, hi = (float(v[:,a].abs().max()) for a in (~high,high))
                    require((lo==0 if name in ("F","S") else lo>0) and
                            (hi==0 if name=="L" else hi>0),(k,label,lo,hi))
                    result["fields"][k][label] = dict(low=lo,high=hi)
    require(torch.equal(rng,torch.cuda.get_rng_state()) and all(p.grad is None for net in nets.values()
            for p in net.parameters()),"probe side effects")
    return result, expected
