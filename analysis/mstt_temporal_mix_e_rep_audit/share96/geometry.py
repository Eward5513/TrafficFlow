"""Balanced-grid functional ANOVA. The three-way remainder is materialized one position at a time."""
from itertools import combinations
import shutil

import numpy as np
import torch

from MSTT.model.representation import effective
from MSTT.rep_evidence import ROOT
from MSTT.run_contract import _torch_load
from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, TABLES, check, read, write
from . import C, REFS, SPEC


def terms(x, axes, weights=None):
    # Return all lower moments. Retain singleton dimensions for correct orthogonal broadcasting.
    components = {}
    dims = range(len(axes))
    for degree in range(len(axes)):
        for keep in combinations(dims, degree):
            value = x
            for axis in dims:
                if axis not in keep:
                    if weights is not None:
                        w = weights[axis]
                        shape = [1]*x.ndim
                        shape[axis] = len(w)
                        value = (value*(w/w.sum()).reshape(shape)).sum(axis, keepdim=True)
                    else:
                        value = value.mean(axis, keepdim=True, dtype=torch.float64)
            value = value.double()
            for previous, part in components.items():
                if set(previous).issubset(keep):
                    value = value-part
            components[keep] = value
    return {"_".join(axes[i] for i in group) or "constant": v for group, v in components.items()}


def slices(x, axes, weights=None):
    lower = terms(x, axes, weights)
    for i in range(x.shape[0]):
        slab = x[i].double()
        parts = {name: part[i if part.size(0) > 1 else 0].expand_as(slab) for name, part in lower.items()}
        parts["_".join(axes)] = slab-sum(parts.values())
        yield i, slab, parts


def decompose(x, axes, weights=None):
    size = 2**len(axes)
    gram = torch.zeros(size, size, dtype=torch.float64)
    total = reconstruction = 0.
    split = np.zeros((size, 2))
    for i, slab, parts in slices(x, axes, weights):
        delta = (slab-sum(parts.values())).abs()
        reconstruction = max(reconstruction, float(delta.max()))
        stacked = torch.stack(list(parts.values()))
        if weights is not None:
            w = weights[0][i]*weights[1]/(weights[0].sum()*weights[1].sum())
            stacked *= w.sqrt().view(1, -1, 1)
            slab = slab*w.sqrt().view(-1, 1)
        total += float(slab.square().sum())
        flat = stacked.flatten(1)
        gram += flat @ flat.T
        if len(axes) == 3:
            pair = stacked.reshape(size, -1, 2, 24, slab.shape[-1])
            shared = pair.mean(2, keepdim=True)
            split[:, 0] += 2*shared.flatten(1).square().sum(1).numpy()
            split[:, 1] += (pair-shared).flatten(1).square().sum(1).numpy()
    energy = gram.diag()
    cross = float((gram-torch.diag(energy)).abs().max())
    gap = abs(float(energy.sum())-total)
    check(reconstruction < 1e-8 and max(gap, cross) <= 1e-8*max(1., total), (axes, reconstruction, gap, cross))
    result = dict(total=total, energies=dict(zip(parts, energy.tolist())), max_off_diagonal=cross,
                  reconstruction=reconstruction, closure=gap, gram=gram.numpy())
    if len(axes) == 3:
        check(np.allclose(split.sum(1), energy.numpy()), "day-type split")
        result["common_and_contrast"] = dict(zip(parts, split))
    return result


def support(study, model, tables):
    hist = torch.tensor(study.training()["hits"], dtype=torch.float64)
    q = hist.sum(0)
    w = {}
    if model.class_time is not None:
        sizes = torch.bincount(model.class_time.class_ids.cpu()).double()
        w["st"] = (sizes, q)
    data = study.data()
    tod = np.bincount((data.window_start_slot[:, None]+np.arange(12)).flatten(), minlength=288)
    w.update(tod=(torch.tensor(tod, dtype=torch.float64),), jointhour=(q,))
    return w, hist


def geometry(x, name, weights=None):
    if x.ndim == 4:
        gram = torch.zeros(x.size(-1), x.size(-1), dtype=torch.float64)
        for slab in x:
            u = slab.flatten(0, -2).double()
            gram += u.T @ u
        return dict(shape=list(x.shape), spectrum=torch.linalg.eigvalsh(gram).clamp_min(0).sqrt().tolist(),
                    decomposition=decompose(x, ("position", "road", "hour")))
    x = x.double()
    flat = x.reshape(-1, x.size(-1))
    singular = torch.linalg.svdvals(flat-flat.mean(0))
    mass = singular.square()/singular.square().sum().clamp_min(1e-30)
    result = dict(shape=list(x.shape), rms=float(x.square().mean().sqrt()), norm=float(x.norm()),
                  centered_spectrum=singular.tolist(), effective_rank=float(torch.exp(-torch.special.xlogy(mass, mass).sum())),
                  marginal_max=[float(x.mean(a).abs().max()) for a in range(x.ndim-1)])
    if name == "jointhour":
        result["within_hour_max"] = float(x.reshape(2, 24, 8).mean(0).abs().max())
    if x.ndim == 3:
        axes = ("space", "time") if name == "st" else ("position", "road")
        result["uniform"] = decompose(x, axes)
        if weights is not None:
            result["train_product"] = decompose(x, axes, weights)
    elif weights is not None:
        w = weights[0]/weights[0].sum()
        result["train_mean"] = (w @ x).tolist()
        result["train_energy"] = float(w @ x.square().sum(1))
    return result


@torch.no_grad()
def static(study, arm, role, out):
    key, job = study.source_job(arm)
    path = study.run(key)
    run, model, tables, counts = study.restore(arm, role, "cpu")
    weights, hits = support(study, model, tables)
    mode = (model.config.representation or {}).get("layout")
    init = _torch_load(path/ROOT/"initial.pt") if arm not in REFS else {}
    fields = dict(TABLES, adaptive="adaptive.adaptive_embedding")
    geometry_rows, features = {}, {}
    for name, value in tables.items():
        orig = init.get(fields[name])
        entry = dict(raw=geometry(value, name, weights.get(name)), parameters=value.numel())
        actual = effective(name, value, mode)
        if actual is not value:
            entry["effective"] = geometry(actual, name, weights.get(name))
        if orig is not None:
            entry["change"] = geometry(value-orig, name, weights.get(name))
            if actual is not value:
                entry["effective_change"] = geometry(actual-effective(name, orig, mode), name, weights.get(name))
        if value.ndim == 4:
            # Non-product empirical supports are separate from the equal-grid ANOVA.
            energy = torch.stack([slab.double().square().sum(2).mean(0) for slab in value])
            entry["support_weighted_energy"] = float((energy*hits).sum()/hits.sum())
            entry["unhit_cells"] = int((hits == 0).sum())*1406
            if orig is not None:
                entry["initial"] = geometry(orig, name)
            features["adaptive"] = value.mean(2).transpose(0, 1).flatten(1).numpy()
        elif name == "adaptive":
            expanded = value
            if arm in C:
                expanded = value[:, model.adaptive.slot_ids]
                entry.update(expanded=geometry(expanded, name), independent=geometry(value[:, :422], name),
                             shared=geometry(value[:, 422:], name),
                             distances=torch.cdist(value[:, 422:].transpose(0, 1).flatten(1).double(),
                                                   value[:, 422:].transpose(0, 1).flatten(1).double()).tolist())
            if arm == "A48":
                entry["absorbed_node"] = geometry(value[..., :16], name)
                entry["position"] = geometry(value[..., 16:], name)
                entry["node_position_rms"] = float(value[..., :16].std(0, unbiased=False).square().mean().sqrt())
            features["adaptive"] = expanded.transpose(0, 1).flatten(1).numpy()
        else:
            features[name] = actual.detach().numpy()
            if actual is not value:
                features[name+"_raw"] = value.detach().numpy()
        geometry_rows[name] = entry
    np.savez_compressed(out/"features.npz", **features)
    history = read(path/"training_history.json")
    check(len(history) == 100, "history")
    for name in ("training_history.json", "time_first_step.json", "run_metadata.json", "resolved_config.json"):
        if (path/name).exists():
            shutil.copyfile(path/name, out/name)
    if arm not in REFS:
        for file in (path/ROOT).glob("*.json"):
            shutil.copyfile(file, out/file.name)
    if arm in ("A48", "A56") and role == MAIN:
        from .grouping import balanced
        mean = np.asarray(study.training()["mean"])
        ids = np.sort(np.argsort(-mean, kind="stable")[422:])
        # Fixed last snapshot only for exploratory clustering.
        last = _torch_load(path/ROOT/"weights_100.pt")["adaptive.adaptive_embedding"]
        if last.ndim == 4:
            last = last.mean(2)
        labels = balanced(last[:, ids].transpose(0, 1).flatten(1).numpy(), out/"exploratory.json")
        write(out/"clusters.json", dict(ids=ids, labels=labels, source="epoch100"))
    write(out/"tables.json", geometry_rows)
    seconds = sum(row.get("epoch_total_seconds", 0) for row in history)
    return dict(counts=counts, source=job["run_id"], epoch_seconds=seconds,
                windows_per_second=100*len(study.data())/seconds if seconds else None)


def intervention(key, op, x):
    if op == "zero":
        return torch.zeros_like(x)
    if op in ("mean", "demean"):
        center = x.mean(tuple(range(x.ndim-1)), keepdim=True)
        return center.expand_as(x) if op == "mean" else x-center
    if op == "permute":
        axis = 1 if key == "adaptive" else 0
        order = np.random.default_rng(SPEC["seed"]).permutation(24 if key == "jointhour" else x.shape[axis])
        if key == "jointhour":
            order = np.r_[order, order+24]
        return x.index_select(axis, torch.as_tensor(order, device=x.device))
    if op in ("independent_mean", "shared_mean", "rotate_templates"):
        change = x.clone()
        sl = slice(0, 422) if op == "independent_mean" else slice(422, None)
        change[:, sl] = x[:, sl].roll(1, 1) if op == "rotate_templates" else x[:, sl].mean(1, True)
        return change
    if op.startswith(("drop_node16_", "drop_tail32_")):
        _, segment, term = op.split("_", 2)
        sl = slice(None, 16) if segment == "node16" else slice(16, None)
        change = x.clone()
        change[..., sl] = intervention(key, "drop_"+term, x[..., sl])
        return change
    axes = ("space", "time") if key == "st" else ("position", "road") + (("hour",) if x.ndim == 4 else ())
    changed = torch.empty_like(x)
    for i, slab, parts in slices(x, axes):
        if op == "mean_interaction":
            changed[i] = parts["constant"]+parts["space_time"]
        elif op == "interaction_only":
            changed[i] = parts["space_time"]
        else:
            term = op.removeprefix("drop_")
            changed[i] = slab-parts["space_time" if term == "interaction" else term]
    return changed
