"""Longitudinal fixed-window diagnostics, with no optimizer or training-mode calls."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from MSTT.monitor_road_experts import _tracked_groups
from MSTT.softmix_evidence import groups, flatten, GROUPS
from .common import TARGETS, periods, read, require, table
from .routing import Candidates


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
            if scheme == "learned" and expert not in (0, 3):
                pairs.extend([("high_I", "0"), ("high_I", "near_zero_J")])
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
            for i in range(0, len(subset), 16):
                group = subset[i:i+16]
                b = batch(ds, [w["sample_index"] for w in group], run.device)
                with torch.no_grad():
                    rows.extend(dynamics(Candidates(run, model, b, order), net, group, label))
        table(out / f"panel/{label}.csv", rows)
        if info["kind"] == "epoch" and info["epoch_no"] in {1, 5, 20, 50, 100, best}:
            for window in windows:
                if window["split"] == "train":
                    b = batch(run.datasets["train"], [window["sample_index"]], run.device)
                    gradient_panel(Candidates(run, model, b, order), net,
                                   dict(window, epoch=info["epoch_no"]), matrix, conflicts)
    expected = len({1, 5, 20, 50, 100, best}) * len(run.package["days"]["train"]) * len(TARGETS) * 16
    direct = [r for r in matrix if r["group"].startswith("expert:") and r["loss_class"].isdigit()]
    require(len(snapshots) == 110 and len(direct) == 2*expected and all(
        not r["missing"] for r in direct if r["allowed"]), "panel coverage or missing allowed gradient")
    paired = {}
    for row in direct:
        key = (row["epoch"], row["sample_index"], row["loss_class"], row["group"])
        if row["scheme"] == "learned":
            paired[key] = row
        elif row["allowed"]:
            learned = paired[key]
            learned["equal_l2"] = row["l2"]
            learned["learned_over_equal"] = learned["l2"]/row["l2"] if row["l2"] else None
    table(out / "movement.csv", movement)
    table(out / "gradient.csv", matrix)
    table(out / "conflict.csv", conflicts)
    keys = ["epoch", "scheme", "rest", "period", "group"]
    table(out / "gradient_period.csv", summaries(matrix, keys+["loss_class"], ["l2", "rms", "internal_l2", "missing"]))
    table(out / "conflict_period.csv", summaries(conflicts, keys+["left", "right"],
                                                ["cosine", "negative", "retained_classes"]))
