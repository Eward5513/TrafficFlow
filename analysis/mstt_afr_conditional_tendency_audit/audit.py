"""Fit before the collective barrier, then replay one split and one score at a time."""
from collections import defaultdict

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import SIDES
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    SIZE, digest, read, require, sha, table, write)
from . import conditional as cond, decisions, probes, replication, scores, source, targets
from .design import DIRECTIONS, FEATURES, LAYERS, MAIN, PLAN, folds


def lock(key, prepared, dest, tick):
    doc = read(prepared/"source.json")
    spec = dict(key=key, plan=PLAN, source=digest(doc), folds=folds(doc), parameters={},
                constants=doc["constants"])
    for split in SIDES[:2]:
        p = targets.attach(source.panel(key, split, prepared, tick))
        for fold, dates in spec["folds"].items():
            if (fold == "train") == (split == "train"):
                spec["parameters"][fold] = cond.fit(p, dest/fold, dates["fit"], tick)
        if split == "train":
            spec["gap"] = np.quantile(p.g[p.strict], PLAN["gap"]).tolist() if p.strict.any() else []
            spec["probes"] = probes.fit(p, dest, tick)
        del p
    spec["files"] = {str(f.relative_to(dest)): sha(f) for f in sorted(dest.rglob("*")) if f.is_file()}
    write(dest/"selection.json", spec)


class Output:
    def __init__(self, key, split, root):
        self.key, self.split, self.root = key, split, root
        self.rows = defaultdict(list)

    def __call__(self, name, **row):
        self.rows[name].append(dict(key=self.key, split=self.split, **row))

    def save(self):
        for name, rows in self.rows.items():
            for r in rows:
                for k, v in r.items():
                    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                        r[k] = None
            table(self.root/(name+".csv"), rows)
        return {k: len(v) for k, v in self.rows.items()}


def label(name, fit, direction, policy="probability"):
    return dict(method=name, fit=fit, direction=direction, policy=policy)


class Evaluation:
    def __init__(self, p, spec, locked, emit, tick):
        self.p, self.spec, self.locked, self.emit, self.tick = p, spec, locked, emit, tick
        self.fixed = p.source["constants"]["fixed"]
        self.gaps = np.where(p.strict, np.searchsorted(spec["gap"], p.g)+1, 0)
        roads = cond.load(locked/"train", "R")
        self.base = decisions.defaults(p, roads["id_D"])
        self.current = cond.encode(p.visible, spec["parameters"]["train"]["cuts"])
        self.weights = np.arange(p.n, dtype=np.int32)

    def action(self, meta, choice, primary=False, estimate=None):
        decisions.decision(self.p, self.emit, meta, choice, self.base, self.gaps, primary, estimate)

    def fixed_actions(self):
        p = self.p
        road = cond.load(self.locked/"train", "R")
        vote = np.where(road["id_wins"]*2 == road["strict"], self.fixed,
                        road["id_wins"]*2 > road["strict"])
        for name, choice in dict(force0=np.zeros(p.n, bool), force1=np.ones(p.n, bool),
                                 **self.base, **{"ROAD-VOTE": vote[p.index["road"]]},
                                 oracle_inflow=p.cost["inflow"].winner, blend=None).items():
            self.action(label(name, "reference", "id", "control"),
                        choice.astype(bool) if choice is not None else None, True)
        for name, sign in (("always_low", -1), ("always_high", 1)):
            choice = np.where(p.order == 0, self.fixed, p.order == sign).astype(bool)
            self.action(label(name, "reference", "hi", "control"), choice, True)

    def set_folds(self, fit):
        p = self.p
        if fit == "lodo":
            names = p.dates.tolist() if p.split == "validation" else ["refit"]
        else:
            names = ["train"]
        self.fit = fit
        self.parts = []
        for name in names:
            f = self.spec["parameters"][name]
            if len(names) == 1:
                idx = self.weights
            else:
                idx = np.flatnonzero(np.repeat([b["date"] == name for b in p.blocks], SIZE)).astype(np.int32)
            if name == "train":
                data = self.current
            else:
                visible = {k: p.visible[k][idx] for k in (*cond.CONTINUOUS, "available", "road", "hour",
                           "rest", "period", "observed", "order")}
                data = cond.encode(visible, f["cuts"])
                self.emit("fold_support", fold=name, fit=fit, n=len(idx),
                          unseen_rest=(~np.isin(data["rest"], f["daytypes"])).sum())
            self.parts.append((name, idx, data, f))
        require(np.all(np.bincount(np.concatenate([part[1] for part in self.parts])) == 1), "fold support")

    def bins(self, token):
        return [(name, idx, f["bins"][token]) for name, idx, _, f in self.parts]

    def lookup(self, name, side, option=0, score=None):
        prediction, diff = np.empty(self.p.n), np.empty(self.p.n)
        for fold, idx, data, f in self.parts:
            if score is not None:
                token = name.rsplit(".", 1)[0]
                data = dict(data, score=cond.score_bin(f, token, score[idx]))
            q, d, flags = cond.predict(self.locked/fold, name, data, side, option, score is not None)
            prediction[idx], diff[idx] = q, d
            for kind, values in flags.items():
                unseen, low, used = np.bincount(values, minlength=3)
                require(unseen+low+used == len(idx), "fallback")
                self.emit("fallback", fit=self.fit, fold=fold, method=name, direction=side,
                          option=option, kind=kind, n=len(idx), unseen=unseen, low=low,
                          used=used, fallback=(unseen+low)/len(idx), usage=used/len(idx))
        return prediction, diff

    def run(self, name, side, q, d, bins, refs, main=False, hard=None, raw=False):
        p = self.p
        self.tick(" ".join((p.split, self.fit, side, name)))
        meta = label(name, self.fit, side)
        if q is not None:
            action = targets.route(q, side, p.order, self.fixed, .5) if hard is None else hard
            positive = action if side == "id" else (action == (p.order > 0))
            align = {"RTO": "RT", "RPTO": "RPT", "PRE": "CLOCK", "POST": "PRE"}.get(name)
            if raw:
                align = "RT"
            scores.probability(p, self.emit, self.emit.root, meta, q, positive, bins, refs,
                               main, align, hard_group=hard if raw else None)
            if not raw or side == "id":
                self.action(dict(meta, policy="original" if raw else "vote"), action, main)
        if d is not None:
            choice = targets.route(d, side, p.order, self.fixed, 0.)
            self.action(dict(meta, policy="cost"), choice, main, d)

    def layers(self, side, option=0):
        params = self.parts[0][3]
        saved = {}
        for name in params["layers"]:
            q, d = self.lookup(name, side, option)
            parent = LAYERS[name][0] if name != "G" else None
            refs = {k: saved[k] for k in ("G", "R", "RT", parent) if k in saved}
            if name == "FULL":
                refs["RTO_ORDER"] = saved["RTO_ORDER"]
            self.run(name, side, q, d, self.bins(f"{side}.{name}.{option}"), refs,
                     main=name in MAIN and option == 0)
            if any(v and v[0] == name for v in LAYERS.values()) or name in MAIN or name == "RT_ORDER":
                saved[name] = q
        return saved

    def train_rules(self, side, saved):
        p = self.p
        refs = {k: saved[k] for k in ("G", "R", "RT")}
        probes_lock = self.spec["probes"]
        prev = None
        for name in FEATURES:
            token = side+"."+name
            model = probes_lock["models"].get(token)
            q, d = probes.predict(p.visible, p.split == "train", self.locked, model, side, name)
            if d is None:
                continue
            compare = dict(refs, RTO=saved["RTO"], ORDER=saved["ORDER"])
            if prev:
                compare[prev[0]] = prev[1]
            cuts = probes_lock["bins"].get(token, [])
            self.run(name, side, q, d, [("train", self.weights, cuts)], compare, True)
            if q is not None:
                prev = (name, q)
        raw_refs = dict(refs, ORDER=saved["ORDER"], RT_ORDER=saved["RT_ORDER"])
        if side == "hi":
            for name in refs:
                q, _, _ = cond.predict(self.locked/"train", name, self.current, "id")
                mapped = targets.high(q, p.order)
                raw_refs["map."+name] = mapped
                self.run("map."+name, side, mapped, None, self.bins("map."+name),
                         dict(refs, ORDER=saved["ORDER"]))
        for method, score in p.scores.items():
            q = score if side == "id" else targets.high(score, p.order)
            hard = score > .5
            if side == "hi":
                valid = (p.order != 0) & (q != .5)
                require(np.array_equal((hard == (p.order > 0))[valid], q[valid] > .5), "score mapping")
            token = side+"."+method
            self.run("raw."+method, side, q, None, self.bins(token), raw_refs, True, hard=hard, raw=True)
            if side == "id":
                task = p.cost["task"].d
                for target, y, good in (("production", p.x["production"], np.ones(p.n, bool)),
                                         ("task_strict", p.x["exact"], task != 0)):
                    scores.probability(p, self.emit, self.emit.root,
                        label("raw."+method, "train", target), score, hard, self.bins(token), {},
                        label=(y.astype(bool), good, task))

    def calibrated(self, side, saved):
        p = self.p
        refs = {k: saved[k] for k in ("G", "R", "RT")}
        if side == "hi":
            refs["RT_ORDER"] = saved["RT_ORDER"]
        for method, raw in p.scores.items():
            score = targets.high(raw, p.order) if side == "hi" else raw
            token = side+"."+method
            q = np.empty(p.n)
            for _, idx, _, param in self.parts:
                groups = cond.score_bin(param, token, score[idx])
                q[idx] = np.asarray(param["calibration"][token]["values"])[groups]
            self.run("cal."+method, side, q, None, self.bins("cal."+token), refs, True)
            for parent in refs:
                stem = token+"."+parent
                q, d = self.lookup(stem, side, score=score)
                self.run(parent+"."+method, side, q, d, self.bins(stem), refs,
                         main=parent in ("RT", "RT_ORDER"))

    def evaluate(self):
        p = self.p
        self.fixed_actions()
        for fit in (["train"] if p.split == "train" else ["train", "lodo"]):
            self.set_folds(fit)
            for side in DIRECTIONS:
                saved = self.layers(side)
                if fit == "train":
                    self.train_rules(side, saved)
                    self.fit = "sensitivity50"
                    self.layers(side, 1)
                    self.fit = fit
                else:
                    self.calibrated(side, saved)
                del saved


def score(key, prepared, locked, dest, tick):
    spec = read(locked/"selection.json")
    checks = {}
    for split in SIDES:
        root = dest/split
        root.mkdir()
        p = targets.attach(source.panel(key, split, prepared, tick))
        emit = Output(key, split, root)
        source.replay(p, emit)
        targets.geometry(p, emit, root, spec["parameters"]["train"]["cuts"])
        engine = Evaluation(p, spec, locked, emit, tick)
        replication.cells(p, engine.current, locked/"train", root, emit)
        engine.evaluate()
        require(p.n == (25 if split == "test" else 20)*SIZE and
                sum(r["method"].startswith("raw.") and r["direction"] == "id"
                    for r in emit.rows["probability_metrics"]) == len(p.scores), "coverage")
        checks[split] = dict(rows=p.n, blocks=len(p.blocks), dates=p.dates.tolist(), methods=list(p.scores),
                             geometry=p.qc, tables=emit.save())
        del engine, emit, p
    emit = Output(key, "cross", dest)
    replication.across(dest, read(prepared/"source.json")["nodes"], emit)
    write(dest/"checks.json", dict(sides=checks, cross=emit.save(), problems=spec["probes"]["problems"]))
