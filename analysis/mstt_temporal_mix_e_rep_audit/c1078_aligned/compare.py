"""One exact support for three models, with no pooling across draws or frequencies."""
from collections import defaultdict

import numpy as np

import data_root as dr
from MSTT.rep_evidence import ROOT
from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, SEEDS, SPLITS, csv_table, rows, sha, write
from ..nidgen96.audit import close
from ..posgen96.audit import training
from . import ALIGNED, DIAG, GROUPS, LEGACY, PAIRS, ROLES, SPEC, TIMEE, check, read
from .audit import WINDOWS, load_points, official, restore_role, statistics
from .sources import check_lookup


def key(pair):
    return "-".join(pair)


def paired(values):
    return {key((a,b)): values[a]-values[b] for a,b in PAIRS}


def summary(records):
    def aggregate(name):
        values = [r[name] for r in records]
        if any(v is None for v in values):
            return None, None
        return np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
    return {name:dict(zip(("mean","std"), aggregate(name))) for name in records[0]}


def masks(records, observed, truth, road_masks, freq):
    dates = np.array([r["date"] for r in records])
    hours = np.array([int(r["target_slot"])//12 for r in records])
    check(np.array_equal(hours, [int(r["hour"]) for r in records]), "target hours")
    hit = observed != 0
    for name, mask in road_masks.items():
        yield name, np.broadcast_to(mask, truth.shape)
    yield "tail_positive", road_masks["band3"] & (truth != 0)
    yield "zero", ~hit
    yield "positive", hit
    morning, evening = (hours >= 7) & (hours < 9), (hours >= 17) & (hours < 19)
    for name, mask in (("morning", morning), ("evening", evening), ("other", ~(morning | evening))):
        yield name, np.broadcast_to(mask[:,None], truth.shape)
    for date in np.unique(dates):
        daily = np.broadcast_to((dates == date)[:,None], truth.shape)
        yield "day/"+date, daily
        if freq == "2h":
            yield "head_positive/"+date, daily & hit & road_masks["band0"]


def within(residual, mask):
    values = residual[mask]
    if not values.size:
        return dict(mae=None, bias=None, over=None, under=None, over_count=0, under_count=0,
                    under_conditional=None, network=0.)
    negative = values[values < 0]
    positive = values[values > 0]
    absolute = abs(values).sum()
    return dict(mae=absolute/values.size, bias=values.mean(), over=positive.sum()/values.size,
                under=-negative.sum()/values.size, over_count=len(positive), under_count=len(negative),
                under_conditional=-negative.mean() if negative.size else None, network=absolute/residual.size)


def historical_sources(study, root):
    jobs = {ALIGNED: study.source()}
    roles = {ALIGNED: read(study.part("replay", ALIGNED)/"roles.json")}
    resources = {ALIGNED: study.state["jobs"][study.freq+"/"+ALIGNED+"/score"]["summary"]["training"]}
    roots = {ALIGNED: study.part("replay", ALIGNED)}
    metrics = {}
    for arm in (LEGACY, TIMEE):
        job = jobs[arm] = study.historical(arm)
        dest = root/arm
        dest.mkdir(exist_ok=True)
        write(dest/"lookup.json", check_lookup(study, job))
        old = dr.output_root()/job["previous"]["path"]
        roots[arm] = old/"replay"
        prior = read(roots[arm]/"roles.json")
        roles[arm] = {}
        for role in ROLES:
            _, _, info = restore_role(study, job, role, "cpu")
            check(all(info[k] == prior[role][k] for k in ("epoch","weights","total","adaptive","validation_value")),
                  (arm, role, "old weights"))
            roles[arm][role] = info
        metrics[arm] = {(r["role"],r["split"],r["seed"],r["output"]):float(r["mae"])
                        for r in rows(old/"score/metrics.csv") if r["state"] == "inflow"}
        resources[arm] = training(study, study.run(job["key"]), None, dest)
    for arm, job in jobs.items():
        path = study.run(job["key"])
        meta = read(path/"run_metadata.json")
        resources[arm]["versions"] = {k:meta.get(k) for k in (
            "code_version","cuda_version","pytorch_version","gpu_name","visible_cuda_devices","driver_version")}
        resources[arm]["revision"] = read(path/"monitoring/manifest.json")["git_revision"]
        if study.freq == "2h" and arm != ALIGNED:
            check([roles[arm][r]["epoch"]+1 for r in ROLES] == ([68,82] if arm == LEGACY else [82,83]),
                  "2h reference epochs")
    write(root/"sources.json", jobs)
    write(root/"roles.json", roles)
    write(root/"resources.json", resources)
    return jobs, roles, roots, metrics


def compare_draw(study, root, jobs, paths, previous, selected, split, seed, role, records, road_masks):
    data = study.data(split, seed)
    n = WINDOWS[split]
    check(len(data) == len(records) == n and len({r["date"] for r in records}) == n//277 and
          [int(r["sample_index"]) for r in records] == list(range(n)), "draw support")
    for field in ("target_slot","window_start_slot","day_index"):
        check(np.array_equal([int(r[field]) for r in records], np.asarray(getattr(data, field)).reshape(-1)), field)
    truth, obs = data.y_raw[:,0], data.x_raw[:,-1,:,0]
    errors, values, provenance = {}, {}, {}
    for arm, source_role in selected.items():
        folder = paths[arm]/source_role/split/str(seed)
        pred = load_points(folder, data)
        unit = read(folder/"done.json")["result"]
        job = jobs[arm]
        check(unit["boundaries"] == [*range(0, n, 32), n] and unit["run_id"] == job["run_id"]
              and (unit["role"],unit["split"],unit["seed"]) == (source_role,split,seed)
              and unit["order"] == ["final","raw"] and unit["truth"] == sha(folder/"truth.npy"), "point identity")
        values[arm] = statistics(pred, truth)
        errors[arm] = pred[0,...,0].astype(float)-truth[...,0]
        if source_role != DIAG:
            check(unit["checkpoint"] == job["checkpoints"][source_role], "checkpoint SHA")
            official(study.run(job["key"]), source_role, split, seed, pred, truth)
        if arm != ALIGNED:
            for out, field in (("final","final"),("raw","raw")):
                expected = previous[arm][source_role,split,str(seed),out]
                check(abs(values[arm][field]-expected) <= 1e-9, ("old score", arm, field))
            if (folder/"replay.json").exists():
                check(read(folder/"replay.json")["failures"] == 0, "old replay")
            if source_role == MAIN:
                ids = read(folder/"probe.json")["ids"]
                close(np.load(folder/"native.npy"), pred[:,ids],
                      root/arm/f"{role}_{split}_{seed}_sample.json")
        provenance[arm] = dict(source_role=source_role, checkpoint=unit["checkpoint"],
                               predictions=sha(folder/"predictions.npy"), truth=unit["truth"],
                               observed=sha(folder/"observed.npy"))
    check(len({p["truth"] for p in provenance.values()}) == 1 and
          len({p["observed"] for p in provenance.values()}) == 1, "truth or observation alignment")
    deltas = paired({a:v["final"] for a,v in values.items()})
    check(abs(deltas[key(PAIRS[0])]-sum(deltas[key(p)] for p in PAIRS[1:])) < 1e-12, "triangle")
    result = {}
    for label, mask in masks(records, obs, truth[...,0], road_masks, study.freq):
        points = int(mask.sum())
        stats = {arm:within(error, mask) for arm,error in errors.items()}
        contributions = paired({a:v["network"] for a,v in stats.items()})
        for pair in PAIRS:
            a, b = pair
            stats[key(pair)] = dict(contribution=contributions[key(pair)],
                                    delta=stats[a]["mae"]-stats[b]["mae"] if points else None)
        result[label] = dict(points=points, stats=stats)
    for labels in (["band"+str(i) for i in range(4)], ["independent","band3"], ["zero","positive"],
                   ["morning","evening","other"], [k for k in result if k.startswith("day/")]):
        check(sum(result[k]["points"] for k in labels) == n*1406, "point partition")
        for p, delta in deltas.items():
            check(abs(sum(result[k]["stats"][p]["contribution"] for k in labels)-delta) < 1e-10, (p,labels))
    road = {arm:abs(error).mean(0) for arm,error in errors.items()}
    return dict(seed=seed, values=values, deltas=deltas, provenance=provenance, strata=result), road


def paired_results(study, root):
    jobs, roles, paths, previous = historical_sources(study, root)
    index = defaultdict(list)
    for row in rows(study.prep(study.freq)/"index.csv"):
        index[row["split"], int(row["sampling_seed"])].append(row)
    initial = study.run(jobs[ALIGNED]["key"])/ROOT
    roads = list(rows(initial/"roads.csv"))
    bands = np.array([int(r["band"]) for r in roads])
    moved = np.array([bool(int(r["C1078_TimeE_changed"])) for r in roads])
    road_masks = {"band"+str(i): bands == i for i in range(4)}
    road_masks.update(independent=bands < 3, same=(bands < 3) & ~moved, changed=(bands < 3) & moved)
    summaries, detail, records, per_road = {}, [], [], []
    for role in (*ROLES, DIAG) if study.freq == "2h" else ROLES:
        selected = {a:SPEC["diagnostic"].get(a, DIAG) if role == DIAG else role for a in GROUPS}
        epochs = {a:roles[a][r]["epoch"]+1 for a,r in selected.items()}
        if role == DIAG:
            check(set(epochs.values()) == {82}, "same epoch only")
        for split in SPLITS:
            draws, road_scores = [], []
            for seed in SEEDS:
                draw, road = compare_draw(study, root, jobs, paths, previous, selected, split, seed, role,
                                          index[split,seed], road_masks)
                draws.append(draw)
                road_scores.append(road)
                for label, part in draw["strata"].items():
                    for name, values in part["stats"].items():
                        detail.append(dict(role=role, split=split, seed=seed, label=label, points=part["points"],
                                           name=name, **values))
                for arm, values in draw["values"].items():
                    records.append(dict(role=role, split=split, seed=seed, model=arm, epoch=epochs[arm], **values))
                records.append(dict(role=role, split=split, seed=seed, model="paired", **draw["deltas"]))
            road_mae = {a:np.mean([r[a] for r in road_scores], 0) for a in GROUPS}
            for i, r in enumerate(roads):
                per_road.append(dict(role=role, split=split, node=i, road_id=r["road_id"], band=bands[i],
                                     **{a:v[i] for a,v in road_mae.items()}))
            strata = {}
            for label in draws[0]["strata"]:
                parts = [d["strata"][label] for d in draws]
                stats = {k:summary([p["stats"][k] for p in parts]) for k in parts[0]["stats"]}
                part = strata[label] = dict(points=sum(p["points"] for p in parts), stats=stats)
                if label in road_masks:
                    mask = road_masks[label]
                    part["roads"] = int(mask.sum())
                    part["signs"] = {}
                    for p, delta in paired(road_mae).items():
                        part["signs"][p] = [int((d & mask).sum()) for d in (delta < 0, delta == 0, delta > 0)]
            summaries[role+"/"+split] = dict(epochs=epochs, strata=strata,
                values={a:summary([d["values"][a] for d in draws]) for a in GROUPS},
                deltas=summary([d["deltas"] for d in draws]), seeds=[d["values"] for d in draws],
                seed_deltas=[d["deltas"] for d in draws])
            write(root/role/(split+".json"), draws)
            if split == "validation":
                for a, r in selected.items():
                    if r == MAIN:
                        check(abs(summaries[role+"/"+split]["values"][a]["final"]["mean"]
                                  -roles[a][r]["validation_value"]) <= 1e-4, "validation selection")
                if role == DIAG:
                    curve = read(study.run(jobs[ALIGNED]["key"])/"training_history.json")
                    check(abs(summaries[role+"/"+split]["values"][ALIGNED]["final"]["mean"]
                              -curve[81]["val_inflow_mae"]) <= 1e-4, "diagnostic validation")
    csv_table(root/"strata.csv", detail)
    csv_table(root/"draws.csv", records)
    csv_table(root/"roads.csv", per_road)
    write(root/"paired.json", summaries)
    return summaries
