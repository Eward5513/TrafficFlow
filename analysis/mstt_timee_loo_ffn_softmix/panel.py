"""Longitudinal fixed-window diagnostics, with no optimizer or training-mode calls."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from MSTT.monitor_road_experts import _tracked_groups
from MSTT.softmix_evidence import groups, flatten, GROUPS
from .common import TARGETS, periods, read, require, table, write
from .routing import Candidates, Reassembly


def gradient_panel(c, net, meta, matrix, conflicts):
    grouped = defaultdict(list)
    for _, parameter, group in _tracked_groups(c.model):
        if group in ("shared:temporal", "shared:spatial", "shared:head", "shared:router") or group.startswith("expert:"):
            grouped[group].append(parameter)
    grouped["shared:head"] = list(c.model.head.parameters())
    require(len(grouped) == 8, list(grouped))
    params = sum(grouped.values(), [])
    masks = {str(i): net["cls"] == i for i in range(4)}
    masks["high_I"] = masks["3"]
    masks["near_zero_J"] = net["zero_bin"] >= 1
    for scheme, pair in (("learned", c.original), ("equal", c.mix(torch.full_like(c.w, 1/3)))):
        vectors = defaultdict(dict)
        for label, mask in masks.items():
            if not mask.any() or (scheme == "equal" and not label.isdigit()):
                continue
            if label == "high_I":
                loss = (pair[0]-c.truth).abs()[0, mask, 0].mean()
            else:
                loss = c.objective(pair)[0, mask].sum()/1406
            gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            start = 0
            for group, members in grouped.items():
                parts = gradients[start:start+len(members)]
                start += len(members)
                expert = int(group[-1]) if group.startswith("expert:") else None
                eligible = expert is None or (net["cls"][mask] != expert).any()
                missing = sum(t is None for t in parts)
                present = [t.flatten() for t in parts if t is not None]
                v = torch.cat(present) if present else None
                norm = float(v.norm()) if present else None
                require(norm is None or np.isfinite(norm), meta)
                if not eligible:
                    require(v is None or not v.count_nonzero(), (meta, group, label))
                if scheme == "equal" and expert is None:
                    continue
                if eligible and not missing:
                    vectors[group][label] = v
                matrix.append(dict(**meta, scheme=scheme, group=group, loss_class=label, allowed=bool(eligible),
                                   roads=mask.sum(), parameters=len(parts), missing=missing, zero=norm == 0,
                                   l2=norm, rms=norm/v.numel()**.5 if present else None,
                                   internal_l2=norm*1406/mask.sum() if present and label != "high_I" else norm))
        for group in grouped:
            expert = int(group[-1]) if group.startswith("expert:") else None
            if scheme == "equal" and expert is None:
                continue
            keys = [str(i) for i in range(4) if i != expert]
            vec = vectors[group]
            valid = [vec[k] for k in keys if k in vec]
            denom = sum(float(v.norm()) for v in valid)
            retained = float(torch.stack(valid).sum(0).norm())/denom if denom and len(valid) == len(keys) else None
            pairs = list(combinations(keys, 2))
            if scheme == "learned" and expert != 3:
                if expert != 0:
                    pairs.append(("high_I", "0"))
                if expert is None or (masks["near_zero_J"] & (net["cls"] != expert)).any():
                    pairs.append(("high_I", "near_zero_J"))
            for a, b in pairs:
                dot = cos = None
                reason = "missing"
                if a in vec and b in vec:
                    d = float(vec[a].norm()*vec[b].norm())
                    dot = float(vec[a].dot(vec[b]))
                    cos = dot/d if d else None
                    reason = "" if d else "zero"
                conflicts.append(dict(**meta, scheme=scheme, group=group, left=a, right=b,
                                      cosine=cos, negative=None if cos is None else int(cos < 0),
                                      dot=dot, reason=reason, retained_classes=retained))


def paired_gradients(out, matrix, windows, epochs):
    """Match the two J contributions on the entire expected train panel, including zero norms."""
    train = [(r["date"], r["seed"], r["sample_index"]) for r in windows if r["split"] == "train"]
    require(len(train) == len(set(train)) and all(s == 42 for _, s, _ in train), "duplicate training probes")
    index = {}
    for r in matrix:
        if not r["group"].startswith("expert:ffn.") or r["loss_class"] not in ("0", "1", "2", "3"):
            continue
        key = tuple(r[k] for k in ("frequency", "epoch", "date", "seed", "sample_index", "loss_class", "group"))
        require(r["split"] == "train" and (key, r["scheme"]) not in index, ("duplicate gradient", key))
        require(r["allowed"] == (r["loss_class"] != r["group"][-1]), ("mask", key))
        index[key, r["scheme"]] = r
    result = []
    for epoch in epochs:
        for cls in range(4):
            for expert in range(4):
                pairs = []
                for date, seed, sample in train:
                    key = (out.name, epoch, date, seed, sample, str(cls), f"expert:ffn.{expert}")
                    a, b = [index.pop((key, scheme), None) for scheme in ("learned", "equal")]
                    require(a is not None and b is not None, ("incomplete panel key", key))
                    if not a["allowed"]:
                        continue
                    if any(r["missing"] or r["l2"] is None or not np.isfinite(r["l2"]) for r in (a, b)):
                        continue
                    a["equal_l2"] = b["l2"]
                    a["learned_over_equal"] = a["l2"]/b["l2"] if b["l2"] else None
                    pairs.append((a["l2"], b["l2"]))
                if cls == expert:
                    continue
                x, y = np.asarray(pairs, dtype=float).reshape(-1, 2).T
                result.append(dict(frequency=out.name, epoch=epoch, cls=cls, expert=expert,
                                   expected=len(train), paired=len(x), missing=len(train)-len(x),
                                   learned=x.mean() if len(x) else None, equal=y.mean() if len(y) else None,
                                   equal_minus_learned=(y-x).mean() if len(x) else None,
                                   equal_stronger=(y>x).mean() if len(x) else None,
                                   learned_zero=(x == 0).sum(), equal_zero=(y == 0).sum(),
                                   ratio_n=(y != 0).sum()))
    require(not index, "unexpected panel keys")
    table(out/"gradient_pairs.csv", result)


def summaries(rows, keys, fields):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    for key, batch in buckets.items():
        summary = dict(zip(keys, key), windows=len(batch))
        for field in fields:
            values = [r[field] for r in batch if r[field] is not None]
            summary[field] = np.mean(values) if values else None
            summary[field+"_n"] = len(values)
            if field in ("zero", "missing"):
                summary[field+"_count"] = sum(values)
        yield summary


@torch.no_grad()
def dynamics(c, net, windows, snapshot):
    values = {k: (f[..., 0].cpu().numpy(), raw[..., 0].cpu().numpy(), c.objective((f, raw)).cpu().numpy())
              for k, (f, raw) in c.schemes(panel=True)}
    weights, truth = c.w.cpu().numpy(), c.truth[..., 0].cpu().numpy()
    for i, meta in enumerate(windows):
        for cls in range(4):
            mask = net["cls"] == cls
            def point(name, field=0):
                return values[name][field][i, mask]
            def error(name):
                return abs(point(name)-truth[i, mask])
            spread = [np.ptp([point(f"single{j}", k) for j in range(3)], axis=0).mean() for k in (0, 1)]
            for j, expert in enumerate(net["eligible"][mask][0]):
                w = weights[i, mask, j]
                low = w < .05
                row = dict(**meta, snapshot=snapshot, cls=cls, expert=expert, n=len(w), relative=3*w.mean(),
                           low=low.sum(), spread=spread[0], raw_spread=spread[1], learned=error("learned").mean(),
                           equal=error("equal").mean(), single=error(f"single{j}").mean(),
                           J=point("learned", 2).mean(), equal_J=point("equal", 2).mean())
                for pct in (10, 25):
                    name = f"boost{pct}_{j}"
                    for key, diff in (("I", error("learned")-error(name)), ("J", point("learned", 2)-point(name, 2))):
                        row[f"boost{pct}_{key}"] = diff.mean()
                        row[f"low_boost{pct}_{key}"] = diff[low].mean() if low.any() else None
                yield row


def panel(run, model, order, directory, out, net, best, batch, dates):
    windows = []
    for split, ds in run.datasets.items():
        days = dates(run, split, ds)
        for day in dict.fromkeys(days):
            choices = np.flatnonzero(days == day)
            for slot in TARGETS:
                i = min(choices, key=lambda i: (abs(int(ds.target_slot[i])-slot), ds.target_slot[i], i))
                windows.append(dict(split=split, date=day, seed=42, sample_index=i, slot=ds.target_slot[i],
                                    center=slot, rest=ds.day_type[i], period=periods(ds.target_slot[i])))
    table(out / "panel_windows.csv", windows)
    root = directory / "monitoring/softmix_v2"
    manifest = read(root / "manifest.json")
    files = manifest["files"]
    snapshots = sorted((k for k in files if k.endswith(".pt")),
                       key=lambda k: (files[k]["global_step"], files[k]["kind"] == "epoch"))
    matrix, conflicts, movement = [], [], []
    qc = []
    previous = None
    for name in snapshots:
        info = files[name]
        label = name.split("/")[-1][:-3]
        state = torch.load(root / name, weights_only=True, map_location="cpu")
        require({k:[list(v.shape), str(v.dtype)] for k,v in state.items()} == manifest["tensors"], name)
        model.load_state_dict(state, strict=True)
        current = [flatten(g) for g in groups(model)]
        if previous:
            for group, a, b in zip(GROUPS, previous, current):
                movement.append(dict(snapshot=label, group=group, global_step=info["global_step"],
                                     displacement=float((a-b).norm()), from_init=float((b-initial[group]).norm())))
        else:
            initial = dict(zip(GROUPS, current))
        if info["kind"] != "step":
            previous = current
        rows = []
        for split, ds in run.datasets.items():
            subset = [w for w in windows if w["split"] == split]
            identity = Reassembly(f"{out.name}/{label}/{split}/42")
            for i in range(0, len(subset), 16):
                group = subset[i:i+16]
                b = batch(ds, [w["sample_index"] for w in group], run.device)
                with torch.no_grad():
                    c = Candidates(run, model, b, order, context=(identity.name, group))
                    identity.observe(c, [w["sample_index"] for w in group])
                    rows.extend(dynamics(c, net, group, label))
            qc.append(identity.result(len(subset)))
        table(out / f"panel/{label}.csv", rows)
        if info["kind"] == "epoch" and info["epoch_no"] in {1, 5, 20, 50, 100, best}:
            for window in windows:
                if window["split"] == "train":
                    b = batch(run.datasets["train"], [window["sample_index"]], run.device)
                    gradient_panel(Candidates(run, model, b, order), net,
                                   dict(window, frequency=out.name, epoch=info["epoch_no"]), matrix, conflicts)
    require(len(snapshots) == 110, "panel snapshot coverage")
    write(out/"panel_qc.json", qc)
    paired_gradients(out, matrix, windows, sorted({1, 5, 20, 50, 100, best}))
    special = [dict(r, zero=int(r["reason"] == "zero"), missing=int(r["reason"] == "missing"))
               for r in conflicts if r["scheme"] == "learned" and r["left"] == "high_I"]
    table(out / "target_conflicts.csv", summaries(special, ["epoch", "group", "right"],
                                                  ["cosine", "negative", "zero", "missing"]))
    table(out / "movement.csv", movement)
    table(out / "gradient.csv", matrix)
    table(out / "conflict.csv", conflicts)
    keys = ["epoch", "scheme", "rest", "period", "group"]
    table(out / "gradient_period.csv", summaries(matrix, keys+["loss_class"], ["l2", "rms", "internal_l2", "missing"]))
    table(out / "conflict_period.csv", summaries(conflicts, keys+["left", "right"],
                                                ["cosine", "negative", "retained_classes"]))
