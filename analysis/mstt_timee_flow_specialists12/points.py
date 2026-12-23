"""Resolve the same timestamp and string road order across all pure endpoints."""
import numpy as np

import experiment_archive as ar
from MSTT.flow_specialists.protocol import (DAYS, SEEDS, digest, joint, opening, read, replay, require, scores, sha)
from MSTT.frozen.evaluation import check
from MSTT.time_calendar import load_calendar


def members(state, f, split):
    require(split in ("validation","test"), split)
    if split=="test":
        opening(state)
    cpu = ar.cpu_root()
    result = {}
    for job in state["jobs"].values():
        if job["freq"] == f:
            result[job["arm"]] = (job, replay(job,split), job["arm"])
    for arm, source in state["inputs"][f]["legacy"].items():
        ticket = source["refs"]["validation" if arm=="S" and split=="validation" else "replay"]
        result[arm] = source["job"], cpu/ticket["path"], "F"
    return result


def days(state, f, split, qc):
    paths = members(state, f, split)
    cpu = ar.cpu_root()
    cal = load_calendar()
    inventory = {}
    for arm,(job,folder,_) in paths.items():
        if arm in "SABC":
            ref = state["inputs"][f]["legacy"][arm]["refs"]
            receipt = ref["validation" if split=="validation" and arm=="S" else "replay"]
            inventory[arm] = read(cpu/receipt["receipt"])["files"]
        else:
            proof = read(folder/(split+".json"))
            require(proof["job"]==job and proof["seeds"]==SEEDS, arm)
            inventory[arm] = {p:dict(sha256=h) for r in proof["rows"] for p,h in r["points"].items()}
    for seed in SEEDS:
        frozen = {}
        for arm in ("A","B","C"):
            if arm not in paths:
                continue
            job = paths[arm][0]
            source = state["inputs"][f]["legacy"][arm]
            rel = f"expert/predictions/I/{split}/seed_{seed}.npz"
            file = cpu/job["result_rel"]/rel
            require(sha(file)==read(cpu/source["refs"]["training"]["receipt"])["files"][rel]["sha256"], file)
            with np.load(file) as z:
                require(str(z["checkpoint"])==source["sha256"] and str(z["run"])==job["run_id"]
                        and int(z["seed"])==seed and str(z["split"])==split and z["dates"].tolist()==DAYS[split]
                        and np.array_equal(z["sample"],np.arange(277*len(DAYS[split])))
                        and np.array_equal(z["slot"],np.tile(np.arange(11,288),len(DAYS[split]))), file)
                frozen[arm] = (z["pair"], z["rest"], z["day_index"])
        for i,day in enumerate(DAYS[split]):
            values, checks = {}, {}
            sl = slice(277*i,277*(i+1))
            rel = f"{split}/{seed}/{day}.npz"
            for arm,(job,folder,field) in paths.items():
                path = folder/rel
                require(sha(path)==inventory[arm][rel]["sha256"], path)
                with np.load(path) as v:
                    require(len(set(v.files))==len(v.files) and str(v["run"])==job["run_id"]
                            and str(v["dataset"])==job["dataset_id"] and int(v["seed"])==seed
                            and str(v["split"])==split and str(v["day"])==day
                            and np.array_equal(v["slot"],np.arange(11,288))
                            and np.array_equal(v["sample"],np.arange(sl.start,sl.stop))
                            and np.all(v["rest"]==int(cal[day]["arranged_rest"])), path)
                    if not values:
                        values.update({k:v[k] for k in ("x","y","E")})
                    require(np.array_equal(v["x"],values["x"]) and np.array_equal(v["y"],values["y"]), path)
                    checks[arm+"_E"] = check(v["E"]-values["E"])
                    values[arm]=v[field]
                    require(values[arm].shape==(277,1406,2,4) and np.isfinite(values[arm]).all(), path)
                    if arm in frozen:
                        pair, rest, dow = frozen[arm]
                        checks[arm+"_pure"] = check(pair[sl]-values[arm],0)
                        require(np.array_equal(rest[sl],v["rest"]) and np.all(dow[sl]%7==int(cal[day]["dow"])), arm)
            x,y = values["x"],values["y"]
            require(y.shape==(277,1406,4) and x.shape==(277,1406) and np.isfinite(y).all()
                    and np.all((x>=0)&(x<=y[...,0])), rel)
            qc[rel] = dict(checks=checks, truth=digest(y), observed=digest(x))
            yield day,seed,values


def prior(root, f, split, day, seed, cls, road, x, e, params):
    with np.load(root/"prior"/f/split/str(seed)/(day+".npz")) as a:
        require(str(a["split"])==split and str(a["day"])==day and int(a["seed"])==seed
                and np.array_equal(a["slots"],np.arange(11,288)) and np.array_equal(a["road_id"],road)
                and np.array_equal(a["cls"],cls), (day,seed))
        c,k,lam = params
        raw = a["A_hist"]
        h = raw+k*(x-(1-c)*raw)
        b = (1-lam)*e+lam*h
        check(h-a["H"],1e-10)
        check(b-a["B_K"],1e-10)
        return h,b
