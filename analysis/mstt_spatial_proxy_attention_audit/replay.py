"""Frozen replay from the actual spatial pre-norm input and residual."""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from MSTT.trainer import predict_with_aux
from .protocol import ALL, HEADS, SLOTS, RULES, require


def cpu(x):
    return x.detach().contiguous().cpu().numpy()


def fingerprint(x):
    return hashlib.sha256(cpu(x)).hexdigest()


def compare(qc, name, actual, expected, *, physical=False):
    a, b = actual.double(), expected.double()
    diff = (a - b).abs()
    scale = b.norm().item()
    qc[name] = dict(max=diff.max().item(), mae=diff.mean().item(),
                    relative=diff.norm().item() / scale if scale else None)
    atol = RULES["physical_atol" if physical else "atol"]
    require(a.shape == b.shape and torch.allclose(a, b, atol=atol, rtol=RULES["rtol"]),
            f"{name} mismatch: {qc[name]}")
    qc[name]["passed"] = True


def probability(p, scope=""):
    error = (p.sum(-1) - 1).abs().amax()
    require(bool((p.amin() >= 0) & (p.amax() <= 1) & (error <= RULES["probability_atol"])),
            f"{scope}: invalid probability")
    return float(error)


def recipient_logits(tr, scope):
    q, k = tr["Q2"], tr["K2"]
    logits = (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
    require(logits.shape == tr["B"].shape and bool(logits.isfinite().all()), f"{scope}: invalid Q2/K2 logits")
    return logits


def conditional_b(original, logits, dropped, scope):
    """Conditional recipient distribution without dividing by rounded softmax mass."""
    keep = [j for j in SLOTS if j not in dropped]
    require(keep and set(dropped) <= set(SLOTS), f"{scope}: invalid retained slots {keep}")
    if not dropped:
        return original
    if len(keep) == 1:
        result = torch.zeros_like(original)
        result[..., keep[0]] = 1
    else:
        masked = logits.clone()
        masked[..., list(dropped)] = -torch.inf
        result = masked.softmax(-1)
    require(not bool(result[..., list(dropped)].any()), f"{scope}: nonzero deleted probability")
    probability(result, scope)
    return result


def physical(model, out):
    projection = model.projection
    return torch.stack([out[key].reshape(-1, 1406, 4) * projection.target_std.reshape(4)
                        + projection.target_mean.reshape(4) for key in ("raw_pred", "final_pred")], dim=1)


def native(model, batch, *, replace=None, taps=None):
    """Hooks exist for one full invocation, including exception paths."""
    block = model.blocks[0]
    hooks = []
    def save(name):
        def hook(module, inputs, output):
            taps[name] = output
        return hook

    try:
        if taps is not None:
            hooks.append(block.spatial_norm.register_forward_hook(save("H")))
            hooks.append(block.spatial_norm.register_forward_pre_hook(
                lambda m, args: taps.update(residual=args[0])))
            hooks.append(block.spatial.register_forward_hook(save("update")))
        if replace is not None:
            hooks.append(block.spatial.register_forward_hook(lambda m, args, out: replace(args[0])))
        return physical(model, predict_with_aux(model, batch, amp="none", device=batch["x"].device))
    finally:
        for hook in hooks:
            hook.remove()


def suffix(model, residual, update):
    hidden = model.blocks[0].finish_spatial(residual, update)
    return physical(model, model.projection(hidden, model.head(hidden)))


def explicit(spatial, h):
    """One window. All tensors except P start with time, then head when split."""
    a, b = spatial.node2proxy, spatial.proxy2node
    require(not spatial.training and h.shape == (12, 1406, 96), "invalid spatial input")
    p = spatial.queries(h[-1:])
    shared = p.expand(12, -1, -1)
    q1, k1, v1 = a.project(shared, h)
    c = a.probabilities(q1, k1)
    u = c @ v1
    z = a.finish(u)
    q2, k2, v2 = b.project(h, z)
    dist = b.probabilities(q2, k2)
    j = dist @ v2
    update = b.finish(j)
    return dict(P=p[0], Q1=q1, K1=k1, V1=v1, C=c, U=u, Z=z, Q2=q2, K2=k2,
                V2=v2, B=dist, J=j, update=update)


def decompose(spatial, trace):
    # Project V per head and slot before multiplying by B to avoid [T,H,N,8,96].
    b = spatial.proxy2node
    weights = b.out_proj.weight.reshape(96, 4, 24)
    directions = torch.einsum("thjd,ohd->thjo", trace["V2"], weights)
    out = torch.einsum("thnj,thjo->tno", trace["B"], directions)
    return directions, out + b.out_proj.bias


def check_trace(model, batch, taps, trace, prediction, anchor):
    qc = {}
    s = model.blocks[0].spatial
    h = taps["H"][0]
    a, b = s.node2proxy, s.proxy2node
    require(s.readout.weight.shape == (8, 1406) and s.readout.bias.shape == (8,), "readout shape")
    for stage in (a, b):
        require(stage.heads == 4 and stage.dim == 24 and not stage.training and stage.dropout == .1
                and stage.q_norm.eps == stage.k_norm.eps == 1e-6, "projection configuration")
        require(all(layer.bias is not None and layer.weight.shape == (96, 96)
                    for layer in (stage.q_proj, stage.k_proj, stage.v_proj, stage.out_proj)), "projection shape")
    require(trace["C"].shape == (12, 4, 8, 1406) and trace["B"].shape == (12, 4, 1406, 8), "map layout")
    require(all(bool(x.isfinite().all()) for x in trace.values()), "nonfinite projection")
    qc["row_error"] = {k: probability(trace[k]) for k in "CB"}
    shared = trace["P"].expand(12, -1, -1)
    compare(qc, "readout", trace["P"], s.readout.weight @ h[-1] + s.readout.bias[:, None])
    require(torch.equal(trace["Q1"], trace["Q1"][:1].expand_as(trace["Q1"])), "query not broadcast")
    compare(qc, "stage1", a(shared, h), trace["Z"])
    compare(qc, "stage2", b(h, trace["Z"]), trace["update"])
    compare(qc, "update", taps["update"][0], trace["update"])
    directions, total = decompose(s, trace)
    compare(qc, "output_sum", total, taps["update"][0])
    replay = suffix(model, taps["residual"], trace["update"][None])
    compare(qc, "identity", replay, prediction, physical=True)
    if anchor:
        for stage, x, y, n in ((a, shared, h, "1"), (b, h, trace["Z"], "2")):
            for label, projection, value, normalizer in (
                    ("Q", stage.q_proj, x, stage.q_norm), ("K", stage.k_proj, y, stage.k_norm)):
                raw = projection(value).view(12, -1, 4, 24).transpose(1, 2)
                expected = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-6) * normalizer.weight
                compare(qc, "norm_" + label + n, trace[label+n], expected)
        # Relabel P, hence C/U/Z and both proxy axes downstream, coherently.
        def permute(x):
            roads = x[0]
            z = a(s.queries(roads[-1:]).flip(-2).expand(12, -1, -1), roads)
            return b(roads, z)[None]
        compare(qc, "permutation", native(model, batch, replace=permute), prediction, physical=True)
        for key in "PCBZ":
            restored = downstream(s, trace, key, trace[key][None])
            compare(qc, "self_" + key, restored, trace["update"][None])
        mask = trace["B"].clone()
        logits = recipient_logits(trace, "anchor t11 h0")
        mask[-1, 0] = conditional_b(trace["B"][-1, 0], logits[-1, 0], (0,), "anchor t11 h0")
        last = downstream(s, trace, "B", mask[None])
        compare(qc, "unaffected_history", last[0, :-1], trace["update"][:-1])
        def full_edit(x):
            current = explicit(s, x[0])
            edited = current["B"].clone()
            edited[-1, 0] = mask[-1, 0]
            return downstream(s, current, "B", edited[None])
        compare(qc, "hook_last", native(model, batch, replace=full_edit),
                suffix(model, taps["residual"], last), physical=True)
        # Stage-one edit followed by all four stage-two heads, over all history.
        c = trace["C"].clone()
        c[:, 1, 0] = 1 / 1406
        edited = downstream(s, trace, "C", c[None])
        def all_history(x):
            roads = x[0]
            z = a.finish(c @ a.split(a.v_proj(roads)))
            return b(roads, z)[None]
        compare(qc, "hook_all", native(model, batch, replace=all_history),
                suffix(model, taps["residual"], edited), physical=True)
    return qc, directions


def downstream(spatial, tr, stage, changed):
    """Candidates are batched. Reuse recipient K1,V1,Q2, and V2 only for B/J edits."""
    a, b = spatial.node2proxy, spatial.proxy2node
    if stage == "update":
        return changed
    if stage == "J":
        return b.finish(changed)
    if stage == "B":
        return b.finish(changed @ tr["V2"])
    if stage == "P":
        p = changed[:, None].expand(-1, 12, -1, -1) if changed.ndim == 3 else changed
        changed = a.probabilities(a.q_norm(a.split(a.q_proj(p))), tr["K1"])
        probability(changed)
        stage = "C"
    if stage == "C":
        changed = a.finish(changed @ tr["V1"])
    elif stage != "Z":
        raise ValueError(stage)
    k = b.k_norm(b.split(b.k_proj(changed)))
    v = b.split(b.v_proj(changed))
    dist = b.probabilities(tr["Q2"], k)
    probability(dist)
    return b.finish(dist @ v)


def replace(spec, s, h, tr, refs, controls, logits):
    """Only registered single-slot or whole-table probability edits are valid."""
    stage, op, slots = spec.stage, spec.operation, spec.slots
    require(slots and set(slots) <= set(SLOTS) and spec.history and set(spec.history) <= set(ALL)
            and spec.heads and set(spec.heads) <= set(HEADS), f"invalid scope {spec}")
    require(stage in ("C", "B", "J") or spec.heads == HEADS, "head has no meaning here")
    require(stage != "P" or spec.history == ALL, "shared query scope")
    require(op in {"P": {"mean", "current_step", "readout_drop", "swap", "ring", "loo"},
                   "C": {"mean", "uniform", "swap", "ring", "loo"}, "Z": {"mean", "swap"},
                   "B": {"identity", "mean", "uniform", "swap", "ring", "loo", "remove", "only", "keep"},
                   "J": {"zero"}, "update": {"zero_update"}}[stage], "invalid edit")
    t, heads = list(spec.history), list(spec.heads)
    original = tr[stage]
    result = original.clone()
    if op == "zero_update":
        result[t] = 0
    elif op == "current_step":
        result = s.queries(h)
    elif op == "readout_drop":
        j, = slots
        roads = controls["road"][spec.reference][j]
        result[j] -= s.readout.weight[j, roads] @ h[-1, roads]
    elif op == "identity":
        pass
    elif op == "zero":
        masked = tr["B"].clone()
        masked[..., list(slots)] = 0
        edited = masked @ tr["V2"]  # fixed B, no mass redistribution
        for head in heads:
            result[t, head] = edited[t, head]
    elif op in ("remove", "only", "keep"):
        if op == "keep":
            slots = tuple(controls["keep"][spec.reference])
            require(len(set(slots)) == len(slots) == int(spec.reference.split("_")[-1])
                    and set(slots) <= set(SLOTS), f"{spec}: invalid keep control {slots}")
        dropped = slots if op == "remove" else tuple(j for j in SLOTS if j not in slots)
        edited = conditional_b(original, logits, dropped, spec)
        for head in heads:
            result[t, head] = edited[t, head]
    elif op in ("mean", "uniform", "loo", "ring", "swap"):
        if op == "uniform":
            ref = torch.full_like(original, 1 / original.size(-1))
        else:
            ref = refs[spec.reference][stage]
            require(ref.shape == original.shape, "unaligned reference")
            if stage == "B":
                probability(ref, spec)
            if op == "loo":
                ref = spec.mixing * original + (1 - spec.mixing) * ref
        if stage in ("P", "Z"):
            result[..., list(slots), :] = ref[..., list(slots), :]
        elif stage == "C":
            for head in heads:
                for j in slots:
                    result[t, head, j] = ref[t, head, j]
        elif stage == "B":
            if slots != SLOTS:
                j, = slots
                r = ref[..., j:j+1]
                edited = conditional_b(original, logits, slots, spec) * (1 - r)
                edited[..., j:j+1] = r
            else:
                edited = ref
            for head in heads:
                result[t, head] = edited[t, head]
        else:
            raise ValueError(stage)
    else:
        raise ValueError(op)
    if stage in ("B", "C", "J"):
        outside = torch.ones((12, 4), dtype=torch.bool, device=h.device)
        for head in heads:
            outside[t, head] = False
        require(torch.equal(original[outside], result[outside]), f"{spec}: scope leakage")
    error = probability(result, spec) if stage in ("C", "B") else None
    return result, dict(key=spec.key, slots=slots, shape=list(result.shape), after=fingerprint(result),
                        row_error=error, support=len(t) * len(heads) if stage in ("C", "B", "J") else len(t))


def candidates(model, taps, trace, specs, refs, controls, size=4):
    """Group compatible edits, restore registered order with the returned row index."""
    s = model.blocks[0].spatial
    logits = recipient_logits(trace, "B recipient, all history and heads")
    for stage in ("P", "C", "Z", "B", "J", "update"):
        indexes = [i for i, spec in enumerate(specs) if spec.stage == stage]
        before = fingerprint(trace[stage])
        for start in range(0, len(indexes), size):
            group = indexes[start:start + size]
            items, logs = zip(*(replace(specs[i], s, taps["H"][0], trace, refs, controls, logits) for i in group))
            if stage == "P" and any(v.ndim == 3 for v in items):
                items = [v.expand(12, -1, -1) for v in items]
            update = downstream(s, trace, stage, torch.stack(items))
            predictions = cpu(suffix(model, taps["residual"], update))
            require(np.isfinite(predictions).all(), "nonfinite intervention")
            for i, log, pred in zip(group, logs, predictions):
                yield i, dict(**log, before=before, suffix_batch=f"{stage}_{start}"), pred
        require(fingerprint(trace[stage]) == before, "recipient changed")
