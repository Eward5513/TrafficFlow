"""Usage gradients, signed graph, and independent output-road VJPs on replayed AdamW steps."""
import csv
import gzip
from itertools import groupby

import numpy as np
import torch

from MSTT.model.representation import effective
from MSTT.rep_evidence import ROOT
from MSTT.run_contract import _torch_load
from MSTT.utils.losses import conservation_objective
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write
from analysis.mstt_temporal_mix_e_stage2_audit.replay import batch, output
from . import LOSSES, SPEC, SNAPS
from .grouping import M, K, permute
from .parts import block

EPS = SPEC["zero_norm"]


def errors(run, values, moved):
    raw, final = [run.criterion.elementwise(values[k], moved["y_raw"]) for k in ("raw_pred", "final_pred")]
    loss = conservation_objective(run.criterion, values, moved["y_raw"], run.config)[0]
    roads = (final + run.config["projection_raw_loss_weight"]*raw).mean((0, 1, 3))
    inflow = final[..., 0].mean((0, 1))
    check(torch.allclose(roads.mean(), loss), "loss denominator")
    return {"objective": (loss, roads), "inflow": (inflow.mean(), inflow)}


def forward(run, model, moved):
    module = model.class_time if model.class_time is not None else model.adaptive
    capture = []
    module.observe_use = lambda z, table: capture.extend((z, table))
    try:
        values = output(run, model, moved)
    finally:
        del module.observe_use
    z, table = capture
    theta = module.st_table if model.class_time is not None else module.adaptive_embedding
    return values, errors(run, values, moved), z, table, theta


def close(x, y, name):
    delta = (x-y).double()
    maximum = float(delta.abs().max())
    relative = float(delta.norm()/y.double().norm().clamp_min(EPS))
    ok = torch.allclose(x, y, atol=SPEC["grad_atol"], rtol=SPEC["grad_rtol"])
    check(ok, dict(context=name, max_abs=maximum, relative=relative, atol=SPEC["grad_atol"], rtol=SPEC["grad_rtol"]))
    return dict(max_abs=maximum, relative=relative)


def usage(model, moved, loss, z, table, theta, context):
    st = model.class_time
    grads = torch.autograd.grad(loss, (z, table, theta) if theta is not table else (z, theta), retain_graph=True)
    dz, dt, raw = grads[0], grads[1], grads[-1]
    if st is None:
        ids = model.adaptive.slot_ids
        g = dz.sum(0)
        keys = torch.arange(12, device=g.device)
        total = torch.zeros_like(table).index_add_(1, ids, g)
        transformed = total
    else:
        ids = st.class_ids
        q = moved["day_type"].reshape(-1, 1)*24 + (
            moved["window_start_slot"].reshape(-1, 1) + torch.arange(12, device=dz.device))//12
        keys, inverse = torch.unique(q.flatten(), sorted=True, return_inverse=True)
        g = dz.new_zeros(len(keys), *dz.shape[2:]).index_add_(0, inverse, dz.flatten(0, 1))
        total = torch.zeros_like(table)
        total[:, keys] = dz.new_zeros(len(table), len(keys), dz.shape[-1]).index_add_(0, ids, g.transpose(0, 1))
        transformed = effective("st", total, st.mode)
    qc = dict(effective=close(total, dt, (context, "effective")), raw=close(transformed, raw, (context, "raw")))
    return g.detach().cpu().numpy().astype(float), keys.tolist(), qc, grads


def graph_inputs(study, side):
    check(side in ("A", "B", "B_union"), side)
    members = np.asarray(study.mapping("C1")) >= M
    if side == "B_union":
        check(np.array_equal(members, np.asarray(study.mapping("C2")) >= M), "C2 membership")
        members |= np.asarray(study.mapping("C3")) >= M
    return study.training()["A" if side == "A" else "B"], np.flatnonzero(members)


def directions(study, side, name, epoch, out):
    """Three common points. Store vectors temporarily, never window-by-pair arrays."""
    run, model, _, _ = study.restore("C1", snapshot=epoch)
    probe, nodes = graph_inputs(study, side)
    check(probe and name in LOSSES, side)
    data = study.data()
    original = model.adaptive.slot_ids.clone()
    results = []
    try:
        for ref in range(K):
            model.adaptive.slot_ids[nodes] = M+ref
            for date, records in groupby(probe, key=lambda r: r["date"]):
                def one(dest):
                    vectors = []
                    qc = []
                    for r in records:
                        moved = batch(run, data, [r["sample_index"]])
                        _, losses, z, table, theta = forward(run, model, moved)
                        g, _, closure, _grads = usage(model, moved, losses[name][0], z, table, theta,
                                                      (date, r["sample_index"], ref, name))
                        vectors.append(g[:, nodes].transpose(1, 0, 2).reshape(len(nodes), -1))
                        qc.append(dict(window=r, loss=name, **closure))
                        del losses, z, table, theta, _grads
                    np.savez(dest/"vectors.npz", nodes=nodes, vectors=np.array(vectors, dtype=np.float32))
                    return qc
                results.extend(block(study, out/f"{ref}-{date}", [side, name, epoch, ref, date, digest(nodes)], one))
    finally:
        model.adaptive.slot_ids.copy_(original)
    check(len(results) == K*len(probe), "direction coverage")
    write(out/"closure.json", results)
    return dict(side=side, loss=name, epoch=epoch, nodes=digest(nodes), probe=digest(probe), rows=len(results))


def normalized(x):
    norms = np.linalg.norm(x, axis=-1)
    check(np.isfinite(norms).all(), "nonfinite directions")
    return np.divide(x, norms[..., None], out=np.zeros_like(x), where=norms[..., None] > EPS), norms


def ratio(a, n):
    return np.divide(a, n, out=np.zeros_like(a, dtype=float), where=n > 0)


def graph(study, side, name, out):
    probe, nodes = graph_inputs(study, side)
    check(name in LOSSES, name)
    shape = (len(nodes), len(nodes))
    dates = sorted({r["date"] for r in probe})
    needed = SPEC["min_support"]
    # Collapse windows first, then days, epochs and references, ignoring unsupported cells at each level.
    sums, squares, negatives, global_sum = [np.zeros(shape) for _ in range(4)]
    count, references = [np.zeros(shape, dtype=np.int32) for _ in range(2)]
    period_sums = np.zeros((4, *shape))
    period_counts = np.zeros((4, *shape), dtype=np.int32)
    day_bits = np.zeros(shape, np.uint64)
    epoch_bits = np.zeros(shape, np.uint8)
    check(len(dates) <= 64 and len(SNAPS) <= 8, "support bitset capacity")
    for ref in range(K):
        by_epoch, num_epochs = np.zeros(shape), np.zeros(shape)
        for e, epoch in enumerate(SNAPS):
            by_day, num_days = np.zeros(shape), np.zeros(shape)
            for d, date in enumerate(dates):
                path = study.part("C1", "directions", side, name, epoch)/f"{ref}-{date}"
                windows = [r for r in probe if r["date"] == date]
                with np.load(path/"vectors.npz") as file:
                    check(np.array_equal(nodes, file["nodes"]), "different reference members")
                    unit, norms = normalized(file["vectors"].astype(float))
                check(unit.shape == (len(windows), len(nodes), 384), "gradient graph shape")
                day, hits = np.zeros(shape), np.zeros(shape)
                for u, n, row in zip(unit, norms, windows):
                    valid = n > EPS
                    period = row["period"]
                    for start in range(0, len(u), SPEC["edge_block"]):
                        sl = slice(start, start+SPEC["edge_block"])
                        ok = valid[sl, None] & valid[None, :]
                        cosine = np.clip(u[sl] @ u.T, -1., 1.)
                        cosine[~ok] = 0
                        day[sl] += cosine
                        hits[sl] += ok
                        count[sl] += ok
                        sums[sl] += cosine
                        squares[sl] += cosine**2
                        negatives[sl] += cosine < 0
                        period_sums[period, sl] += cosine
                        period_counts[period, sl] += ok
                by_day += ratio(day, hits)
                num_days += hits > 0
                day_bits[hits > 0] |= np.uint64(1 << d)
            by_epoch += ratio(by_day, num_days)
            num_epochs += num_days > 0
            epoch_bits[num_days > 0] |= np.uint8(1 << e)
        global_sum += ratio(by_epoch, num_epochs)
        references += num_epochs > 0
    days = np.unpackbits(day_bits.view("uint8").reshape(*shape, 8), axis=-1).sum(-1)
    epochs = np.unpackbits(epoch_bits[..., None], axis=-1).sum(-1)
    mask = (days >= needed) & (epochs >= needed) & (references >= needed)
    np.fill_diagonal(mask, False)
    w = np.where(mask, ratio(global_sum, references), 0)
    w = (w+w.T)/2
    p = ratio(period_sums, period_counts)
    flip = (p.min(0) < 0) & (p.max(0) > 0)
    qc = dict(side=side, loss=name, nodes=digest(nodes), probe=digest(probe),
              edges=int(mask.sum()//2), reversed=int((flip & mask).sum()//2))
    check(mask.any(), f"{side}/{name} has no supported edges")
    np.savez_compressed(out/f"{name}.npz", nodes=nodes, weight=w, mask=mask, days=days, epochs=epochs,
                        refs=references, count=count, sums=sums, negative_rate=ratio(negatives, count),
                        std=np.sqrt(np.maximum(0, ratio(squares, count)-ratio(sums, count)**2)),
                        period_mean=p, period_count=period_counts, reversal=flip & mask)
    return qc


def group_totals(x):
    unit, norms = normalized(x)
    valid = norms > EPS
    total = x[valid].sum(0)
    other, lengths = normalized(total-x)
    cosine = (unit*other).sum(-1).clip(-1, 1)
    cosine[~valid | (lengths <= EPS)] = np.nan
    den = norms[valid].sum()
    return norms, cosine, ratio(norms, den), None if den == 0 else 1-np.linalg.norm(total)/den


def pair_stats(x):
    norms, other, fractions, cancel = group_totals(x)
    valid = norms > EPS
    vec = x[valid]
    i, j = np.triu_indices(len(vec), 1)
    dot = (vec @ vec.T)[i, j]
    cos = (dot/(norms[valid][i]*norms[valid][j])).clip(-1, 1)
    row = dict(pairs=len(cos), zero=int((norms == 0).sum()), near=int(((norms > 0) & ~valid).sum()),
               negative=float((cos < 0).mean()) if len(cos) else None,
               negative_dot=float(np.maximum(0, -dot).mean()) if len(cos) else None,
               median=float(np.median(cos)) if len(cos) else None,
               p10=float(np.quantile(cos, .10)) if len(cos) else None, cancellation=cancel)
    return row, np.stack((norms, other, fractions), -1)


def classes(model):
    labels = model.class_time.class_ids if model.class_time is not None else model.adaptive.slot_ids
    return labels.cpu().numpy()


def describe(g, labels, flow, mask, tag, writer):
    result = np.full((len(labels), 3), np.nan)
    active = labels >= M if labels.max() >= M else np.ones(len(labels), bool)
    result[:, 0] = np.linalg.norm(g, axis=1)
    randomized, movable = permute(labels[active], flow[active], SPEC["seed"])
    control = labels.copy()
    control[active] = randomized
    for p, key in enumerate(np.unique(labels[active])):
        for scheme, assignment in (("actual", labels), ("regroup_fixed_gradients", control)):
            ids = np.flatnonzero(assignment == key)
            stats, detail = pair_stats(g[ids])
            if scheme == "actual":
                result[ids] = detail
            writer.writerow([*tag, key, scheme, movable[p], "all", len(ids), *stats.values()])
            if mask is not None and scheme == "actual":
                for value in (0, 1):
                    subset = ids[mask[ids] == value]
                    stats, _ = pair_stats(g[subset])
                    writer.writerow([*tag, key, scheme, movable[p], value, len(subset), *stats.values()])
    return result


def gradient(study, arm, epoch, side, out):
    run, model, tables, _ = study.restore(arm, snapshot=epoch)
    data, training = study.data(), study.training()
    flow = np.array(training["mean"])
    labels = classes(model)
    st = model.class_time is not None
    closures = []
    for date, samples in groupby(training[side], key=lambda r: r["date"]):
        def day(folder):
            records, full = [], []
            with gzip.open(folder/"groups.csv.gz", "wt", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample", "day_type", "period", "loss", "entry", "class", "reference", "movable",
                                 "count_zero", "roads", "pairs", "zero", "near", "negative", "negative_dot",
                                 "median", "p10", "cancellation"])
                for r in samples:
                    i = r["sample_index"]
                    zero = data.x_raw[i, -1, :, 5] == 0
                    moved = batch(run, data, [i])
                    outputs, losses, z, table, theta = forward(run, model, moved)
                    for name in LOSSES:
                        loss = losses[name][0]
                        g, entries, qc, grads = usage(model, moved, loss, z, table, theta, (arm, epoch, i, name))
                        norms = torch.autograd.grad(loss, tuple(tables.values()), retain_graph=True)
                        records.append(dict(sample=r, loss=name, entries=entries, **qc,
                                            unhit=sorted(set(range(48 if st else 12))-set(entries)),
                                            tables={k: float(v.norm()) for k, v in zip(tables, norms)}))
                        tag = [i, r["day_type"], r["period"], name]
                        for a, vec in zip(entries, g):
                            full.append(describe(vec, labels, flow, zero, tag+[a], writer))
                        if not st:
                            vec = g.transpose(1, 0, 2).reshape(1406, -1)
                            full.append(describe(vec, labels, flow, zero, tag+["all384"], writer))
                        else:
                            for pos, vec in enumerate(grads[0][0].cpu().numpy().astype(float)):
                                describe(vec, labels, flow, None, tag+[f"r{pos}/q{r['q'][pos]}"], writer)
                    del z, table, theta, outputs, losses, grads, norms
            np.savez_compressed(folder/"roads.npz", records=np.stack(full).astype("float32"), labels=labels,
                                fields=["norm", "cos_other", "share"])
            return records
        closures += block(study, out/date, [arm, epoch, date], day)
    check(closures and len(closures) == len(LOSSES)*len(training[side]), "missing diagnostics")
    write(out/"closure.json", closures)
    return dict(uses=len(closures), side=side, epoch=epoch, dates=sorted({r["date"] for r in training[side]}),
                probe=training["hashes"][side], unhit_units="unqueried table entries",
                layout="window/loss/entry, road, statistic")


def select_roads(g, labels, flow):
    """Average cos-to-rest only at jointly hit entries."""
    selections = []
    for group in np.unique(labels):
        ids = np.flatnonzero(labels == group)
        if len(ids) == 1:
            continue
        by_entry = np.stack([group_totals(v[ids])[1] for v in g])
        count = np.isfinite(by_entry).sum(0)
        score = ratio(np.nansum(by_entry, 0), count)
        order = sorted(zip(score[count > 0], ids[count > 0]))
        controls = {node: cosine for cosine, node in order[len(order)//2:]}
        for cosine, i in order[:min(SPEC["controls"], len(order)//2)]:
            j = min(controls, key=lambda k: (abs(flow[k]-flow[i]), k))
            selections.extend([(int(group), int(i), "high", float(cosine), len(order)),
                               (int(group), int(j), "matched", float(controls.pop(j)), len(order))])
    return selections


def update(study, arm, epoch, out):
    run, model, _, _ = study.restore(arm, snapshot=epoch)
    path = study.run(study.source_job(arm)[0])/ROOT
    step = path/f"step_{epoch}.pt"
    check(sha(step) == read(path/f"epoch_{epoch}.json")["files"]["step"], "step SHA")
    saved = _torch_load(step)
    check(saved["identity"] == digest(read(path/"identity.json")) and saved["epoch"] == epoch, "step identity")
    moved = batch(run, study.data(), saved["samples"].tolist())
    model.load_state_dict(saved["before"], strict=True)
    model.train()
    labels = classes(model)
    flow = np.array(study.training()["mean"])

    def reset():
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"], run.device)

    def section(t, k):
        return t[k] if model.class_time is not None else t[:, k]

    theta = model.get_parameter(saved["parameter"])
    after = saved["after"].to(run.device)
    delta = saved["delta"].to(run.device)
    check(torch.equal(after-theta.detach(), delta), "step update bytes")
    rows, projections, details = [], [], {}
    with torch.random.fork_rng(devices=[0]):
        reset()
        values, losses, z, table, parameter = forward(run, model, moved)
        check(theta is parameter, "shared block")
        for name, pred in saved["prediction"].items():
            close(values[name], pred.to(run.device), (arm, epoch, name, "dropout replay"))
        check(abs(float(losses["objective"][0])-saved["loss"]) <= SPEC["grad_atol"], "step loss")
        baselines = {name: data[1].detach().clone() for name, data in losses.items()}
        for name, (loss, roads) in losses.items():
            g, keys, qc, grads = usage(model, moved, loss, z, table, theta, (arm, epoch, name))
            if name == "objective":
                for field, grad in zip(("usage", "effective_grad", "raw_grad"), (grads[0], grads[1], grads[-1])):
                    qc[field] = close(grad, saved[field].to(run.device), field)
            candidates = select_roads(g, labels, flow)
            details[name] = dict(entries=keys, closure=qc, selected=len(candidates),
                                 classes={str(k): sum(k == i for i, *_ in candidates)
                                          for k in np.unique(labels) if (labels == k).sum() > 1})
            np.savez_compressed(out/f"{name}.npz", g=g.astype("float32"), entries=keys, labels=labels)
            for k, i, kind, score, supported in candidates:
                h = torch.autograd.grad(roads[i]/len(labels), theta, retain_graph=True)[0]
                vec = section(h, k)
                dot = float((vec.double()*section(delta, k)).sum())
                projections.append(vec.detach().cpu().numpy())
                rows.append(dict(loss=name, group=k, road=i, flow=flow[i], kind=kind, cos_other=score,
                                 supported=supported, vjp_dot_delta=dot, predicted_harm=dot > 0))
        check(len(rows) > 0, "no real step supports VJP")
        del losses, values, grads, roads, z, table, loss
        # Only the actual raw parameter rows of this group change. Double centering couples all ST groups.
        with torch.no_grad():
            for k in sorted({r["group"] for r in rows}):
                original = section(theta, k).clone()
                try:
                    section(theta, k).copy_(section(after, k))
                    reset()
                    changed = errors(run, output(run, model, moved), moved)
                    for row in rows:
                        if row["group"] == k:
                            diff = changed[row["loss"]][1] - baselines[row["loss"]]
                            row.update(road_delta=float(diff[row["road"]]),
                                       road_delta_over_nodes=float(diff[row["road"]])/len(labels),
                                       group_delta=float(diff[labels == k].mean()),
                                       network_delta=float(diff.mean()), harmed=bool(diff[row["road"]] > 0))
                finally:
                    section(theta, k).copy_(original)
    np.savez_compressed(out/"vjp.npz", h=np.stack(projections), delta=saved["delta"].numpy(),
                        samples=saved["samples"].numpy())
    write(out/"effects.json", rows)
    return dict(details=details, step_sha=sha(step), clip=saved["clip"], norm=saved["norm"],
                space="raw single group, centered ST propagates across groups",
                reduction="road_delta is per road. road_delta_over_nodes and vjp_dot_delta use the network denominator 1406")
