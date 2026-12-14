"""Evaluate the immutable policy set on each split, one resident panel at a time."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..frozen.store import KEYS, SIDES, checked, unseal
from ..protocol import SIZE, read, require, sha, write
from . import experts, routers, rules
from .design import DEFAULTS, POINT_IDS, RIDGE, TABLES, TARGETS
from .metrics import Metrics
from .panel import Panel, close, combine, grouped


def save_frame(path, frame, csv=False):
    require(len(frame) > 0, path)
    if csv:
        frame.to_csv(path.with_suffix(".csv"), index=False, lineterminator="\n")
        return
    columns = {}
    for k in frame:
        v = frame[k].to_numpy()
        columns[k] = v.astype(str) if v.dtype.kind == "O" else v
    np.savez_compressed(path.with_suffix(".npz"), **columns)


def rule_cells(metrics, t, name, pred, save):
    p, spec = metrics.p, metrics.spec
    ids, width = combine(p.index, TABLES[name], spec["widths"])
    n = grouped(ids, width=width)
    present = n > 0
    values = {"cell": np.flatnonzero(present), "support": n[present]}
    c = p.cost[t]
    loss = c.select(pred > 0)
    for k, v in dict(score=pred, D=c.d, cost=loss, gain=c.select(metrics.defaults[t]["ROAD-COST"])-loss).items():
        sums = grouped(ids, v, width)
        close(sums.sum()/p.n, v.mean(), name)
        values[k] = sums[present]/n[present]
    require(n.sum() == p.n, name)
    save("cells_"+t+"_"+name, pd.DataFrame(values))


def evaluate(metrics, arrays, save, tick):
    spec, p = metrics.spec, metrics.p
    metrics.record("blend", "archive", None, "control")
    for t, c in p.cost.items():
        metrics.record("oracle-"+t, "posthoc", c.winner, "control")
        for name, route in rules.fixed_rules(p, t, spec):
            metrics.record(name, t, route)
        for name in (*TABLES, *RIDGE, "ROAD-COST"):
            tick(f"score {t} {name}")
            pred = rules.score(p, t, name, spec, arrays)
            if name != "ROAD-COST":
                row = metrics.record(name, t, pred > 0)
                if p.split == "validation":
                    close(row[t], spec["candidate_costs"][t]["validation"][name], name)
            if name in TABLES:
                rule_cells(metrics, t, name, pred, save)
            for title, rule in spec["curves"][t].items():
                if name == rule["name"]:
                    metrics.curve(t, title, rule, pred, save)


def split_score(p, spec, arrays, folder, tick):
    folder.mkdir()
    def save(name, frame, csv=False):
        save_frame(folder/name, frame.assign(key=p.key, split=p.split), csv)
    p.encode(spec)
    metrics = Metrics(p, spec)
    tick("candidate geometry")
    experts.geometry(metrics)
    experts.conditional(metrics, save)
    experts.sampling(metrics)
    experts.upper_bounds(metrics)
    evaluate(metrics, arrays, save, tick)
    routers.audit(metrics, save, tick)
    tables = metrics.tables
    expected = len(p.source["snapshots"])+1
    scopes = [("pooled", "")]+[("date", date) for date in p.dates]
    expected_points = {(target, title, point, scope, date) for target in TARGETS for title in spec["curves"][target]
                       for point in POINT_IDS for scope, date in scopes}
    actual_points = {(r["target"], r["curve"], r["point_id"], r["scope"], r["date"])
                     for r in tables["selective_switching"]}
    selected = [(r["fit_target"], r["method"]) for r in tables["rule_metrics"] if r["family"] == "selective"]
    expected_selected = {(t, f"select-{stage}_{base}") for t in TARGETS
                         for stage in ("pre", "post") for base in (*DEFAULTS, "any")}
    require(len(selected) == len(expected_selected) and set(selected) == expected_selected, "selected policies")
    require(len(tables["router_error_decomposition"]) == 16*expected
            and len(tables["candidate_geometry"]) == 16
            and len(tables["selective_switching"]) == len(expected_points)
            and actual_points == expected_points, "audit coverage")
    for name, rows in tables.items():
        save(name, pd.DataFrame(rows), True)
    return dict(rows=p.n, routers=expected, blocks=len(p.blocks), dates=p.dates.tolist(), point_ids=POINT_IDS,
                tables={name: len(rows) for name, rows in tables.items()})


def score(key, prepared, locked, barrier, folder, tick):
    gate = unseal(Path(barrier), {})
    require(set(gate["locks"]) == set(KEYS), "test gate")
    for obj, item in gate["locks"].items():
        selection = read(checked(item))
        require(selection["key"] == obj and selection["selected_on"] == ["validation"], "selection identity")
        for target in TARGETS:
            for rule in selection["curves"][target].values():
                rules.points(rule)
    spec = read(locked/"selection.json")
    require(str(locked/"selection.json") == gate["locks"][key]["path"]
            and spec["source_sha"] == sha(prepared/"source.json")
            and spec["parameters_sha"] == sha(locked/"parameters.npz"), key)
    source = read(prepared/"source.json")
    with np.load(locked/"parameters.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    summary = {}
    for split in SIDES:
        tick("load "+split)
        p = Panel(key, split, source, prepared, tick)
        summary[split] = split_score(p, spec, arrays, folder/split, tick)
        del p
    require([summary[s]["rows"] for s in SIDES] == [20*SIZE, 20*SIZE, 25*SIZE], key)
    write(folder/"checks.json", summary)
