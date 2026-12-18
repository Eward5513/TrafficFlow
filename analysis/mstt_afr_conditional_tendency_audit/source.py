"""Immutable v5 IO, content-bound resume and independent metric replay."""
from pathlib import Path

import numpy as np

from data_root import resolve_role_path
from analysis.mstt_auto_functional_routing.oracle_learnability.evidence import locate
from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function import source
from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.panel import Panel
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.inventory import file_stamp
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import SIDES, tag
from analysis.mstt_auto_functional_routing.oracle_learnability.full_representation.evaluate import by_group
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    GRID, N, SIZE, SEEDS, digest, read, records, require, write)
from .design import PLAN, old, stack


def inspect(key, folder):
    """Only stat daily archives. Their bytes are checked inside daily(), after the gate for test."""
    folder.mkdir(parents=True, exist_ok=True)
    datasets = read(old.review()/"dataset_manifest.json")[key]
    caches = read(old.review()/"cache_manifest.json")
    decisions = read(old.review()/"decision_manifest.json")
    refs = {}
    for b in datasets["blocks"]:
        for field, v in b["inputs"].items():
            refs[tag(b)+"/"+field] = (v, "input")
    for name in ("cache", "test"):
        for row in caches[name+"/"+key]["blocks"]:
            refs[row["block"]+"/physical"] = (row["file"], "output")
    for s in SIDES:
        for row in decisions[key+"."+s]["files"]:
            refs[row["block"]+"/decisions"] = (row["file"], "output")
    require(len(refs) == 65*5, key+" missing or duplicate physical, decision or window files")

    def identities():
        stamps = {}
        for name, (v, role) in refs.items():
            path = resolve_role_path(v["path"], role=role, parameter="v5")
            require(path.is_file() and path.stat().st_size == v["bytes"],
                    f"blocked {key} {path} expected SHA256 {v['sha256']}, restore exact CPU2 original")
            stamps[name] = dict(path=str(path), original=v["path"], sha256=v["sha256"], stamp=file_stamp(path))
        return stamps

    before = identities()
    write(folder/"expected_files.json", before)
    view = source.inventory(key, folder)
    run = locate(view["expert"]["job"])
    config = read(run/"resolved_config.json")
    for field, value in dict(model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=list(SEEDS),
                             physical_definition_version="independent_fcd_v1", input_window=12,
                             forecast_horizon=0, task="AllSpC2All", conservation_mode="projected",
                             projection_raw_loss_weight=.5, dataset_id=view["job"]["dataset"]).items():
        require(config[field] == value, (key, field))
    doc = read(folder/"source.json")
    require(before == identities() and datasets == view and len(doc["days"]) == 65, key)
    require(all(isinstance(x, str) for x in doc["nodes"]) and
            set(doc["snapshots"]) == set(PLAN["scores"][key])-{"router"}, key)
    layout = [{k: b[k] for k in ("split", "seed", "date", "daytype", "rows")} for b in view["blocks"]]
    doc.update(layout=layout, files=before, dataset=view["job"]["dataset"], model_seed=42, schedule_seed=42,
               physical_version=config["physical_definition_version"], selected_epoch=view["expert"]["selected_epoch"],
               expert_files=view["expert"]["identity"]["files"])
    write(folder/"source.json", doc)
    return digest(doc)


def unchanged(doc):
    for row in doc["files"].values():
        require(file_stamp(Path(row["path"])) == row["stamp"], row)


def prepare(key, root, spec, tick):
    doc = read(Path(spec["inventory"])/"source.json")
    require(digest(doc) == spec["identity"], key)
    unchanged(doc)
    write(root/"source.json", doc)
    view = read(old.review()/"dataset_manifest.json")[key]
    for side in SIDES[:2]:
        for i, data in enumerate(source.daily(view, side, tick)):
            require(all(len(x) == SIZE and np.isfinite(x).all() for x in data.values()), (side, i))
            np.savez(root/f"{side}-{i}.npz", **data)
        require(i == 19, side)
    unchanged(doc)


def panel(key, side, root, tick):
    doc = read(root/"source.json")
    unchanged(doc)
    p = Panel(key, side, doc, root, tick)
    require(set(p.scores) == set(PLAN["scores"][key]) and
            [tag(b) for b in p.blocks] == [tag(b) for b in doc["layout"] if b["split"] == side], key)
    require(np.isfinite(p.x["obs"]).all() and all(np.isfinite(v).all() and
            v.min() >= 0 and v.max() <= 1 for v in p.scores.values()), "observations or scores")
    seeds = [42] if side == "train" else list(SEEDS)
    require([(b["seed"], b["date"], b["daytype"]) for b in p.blocks] ==
            [(seed, date, doc["daytypes"][date]) for seed in seeds for date in p.dates.tolist()]
            and len(p.dates) == {"train": 20, "validation": 4, "test": 5}[side], "date/seed cube")
    if side == "validation":
        a, b = p.x["final"][:, :, 0].astype(float).T
        grid = [np.abs((1-w)*a+w*b-p.x["y"][:, 0]).sum() for w in GRID]
        require(p.weight == GRID[np.argmin(grid)] and doc["constants"]["fixed"] ==
                np.argmin([grid[0], grid[-1]]), "v5 constants")
    unchanged(doc)
    return p


def replay(p, emit):
    """Require exact key coverage, retain the maximum discrepancy per field."""
    c = p.cost["inflow"]
    fixed = p.source["constants"]["fixed"]
    routes = dict(p.routers())
    routes.update(force0=np.zeros(p.n, bool), force1=np.ones(p.n, bool),
                  fixed=np.full(p.n, fixed, bool), fixed_bit=p.x["fixed"], oracle_task=p.x["exact"],
                  oracle_inflow=c.winner, blend=None)
    expected = {}
    for name, route in routes.items():
        loss = c.select(route) if route is not None else p.soft["inflow"]
        daily = loss.reshape(-1, SIZE).sum(1)
        sent = route.reshape(-1, SIZE).sum(1) if route is not None else None
        for (scope, date, seed), ids in p.scopes():
            n = SIZE*len(ids)
            value = dict(rows=n, inflow_mae=daily[ids].sum()/n)
            if sent is not None:
                value.update(route1=sent[ids].sum()/n)
            file = "classifier_metrics" if scope == "pooled" else "metrics_by_day_seed"
            expected[file, name, scope, date, seed] = value
            if scope == "seed" and p.split != "train" and name in ("router", "fixed", "oracle_inflow", "blend"):
                cut = loss.reshape(-1, SIZE)[ids, 11*N:]
                require(cut.size == len(ids)*266*N and cut.size*5 ==
                        (7479920 if p.split == "validation" else 9349900), "266 windows")
                expected["paired_by_seed", name, seed] = dict(rows=cut.size, mae=cut.mean())
        if name not in p.source["snapshots"]:
            continue
        strata = {}
        for j, block in enumerate(p.blocks):
            sl = slice(j*SIZE, (j+1)*SIZE)
            x = dict(x=p.x["obs"][sl][:, [0, 4, 5]], inflow=p.x["inflow"][sl],
                     error=np.column_stack((c.a[sl], c.b[sl])), delta=-c.d[sl])
            by_group(strata, x, block, p.source, route[sl].astype(np.uint8))
        for field, sums in strata.items():
            require(sums[0].sum() == p.n, field)
            for j, (n, sent, wins, err, gain, high, high_gain) in enumerate(sums.T):
                if not n:
                    continue
                group = p.source["nodes"][j] if field == "road" else str(j)
                expected["conditional", name, field, group] = dict(support=n, route1=sent/n,
                    winner1=wins/n, mae=err/n, gain_vs_fixed=gain/n, high_support=high,
                    high_gain_contribution=high_gain/n)
    checks = {}
    for file in sorted({k[0] for k in expected}):
        base = stack() if file == "paired_by_seed" else old.review()
        for row in records(base/(file+".csv")):
            if row["key"] != p.key or row["split"] != p.split or row["method"] not in routes:
                continue
            if file == "paired_by_seed":
                fields = ("seed",)
            elif file == "conditional":
                fields = ("field", "group")
            else:
                fields = ("scope", "date", "seed")
            idx = (file, row["method"], *(row[k] for k in fields))
            require(idx in expected, idx)
            for col, val in expected.pop(idx).items():
                original = float(row[col])
                error = abs(val-original)
                token = (file, row["method"], col)
                a = checks.setdefault(token, dict(count=0, maximum=-1., position=""))
                a["count"] += 1
                if error > a["maximum"]:
                    a.update(maximum=error, position=str(idx))
                require(np.isclose(val, original, atol=1e-8, rtol=1e-8) if col not in
                        ("rows", "support", "high_support") else val == original,
                        f"first replay mismatch {idx} {col}: {val} vs {original}, max {a}")
    require(not expected, list(expected)[:2])
    for (file, method, field), result in checks.items():
        emit("replay_qc", file=file, method=method, field=field, **result)
