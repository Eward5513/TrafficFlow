"""Shared parent readers plus the independent Low703 primary endpoint, never the raw axis."""
import numpy as np

import data_root as dr
from experiment_archive import read, require, sha
from ..high703_r2_ac import sources as ac
from ..high703_r2_ac.sources import old, parent, point, states, SLOTS
from ..kalman_io_bounds.science import digest, residual
from . import DATES, N, POLICIES, SEEDS, SOURCE_TOL, TOL


class Check(ac.Check):
    def __call__(self, name, diff, tol=TOL):
        super().__call__(name,diff,tol)
        if name.startswith("source."):
            v = abs(diff).ravel()
            self.rows[name].update(count=v.size, different=int(np.count_nonzero(v)), total=float(v.sum()),
                                   above_1e_10=int((v>TOL).sum()), above_1e_6=int((v>1e-6).sum()))


def parent_path(plan, key):
    f,s,seed,date = key
    return dr.output_root()/plan["ac"]["points"][s][f]["path"]/s/str(seed)/date


def inputs(plan,key,check,reread=False):
    f,s,seed,date = key
    info = plan["frequencies"][f]
    rel = f"{s}/{seed}/{date}"
    entry = plan["days"][f][rel]
    require(entry["key"] == key,key)
    (u,h,x,y,_,_),_ = parent.arrays(entry)
    day = DATES[s].index(date)
    cal = plan["calendar"][date]
    require(cal["split"] == s and (x>=0).all() and (x<=y).all() and
            all(np.array_equal(a,np.rint(a)) and not np.any(residual(a)) for a in (x,y)),key)
    sl = slice(day*277,(day+1)*277)
    if not reread:
        shared,span,truth,observed = old.inputs(info,s,seed,day)
        require(span == sl and np.array_equal(y,truth.T) and np.array_equal(observed,x[0])
                and np.array_equal(ac.window(info,s,seed,date,shared,sl).T,x),key)
    official = ac.published(info,s,seed,sl,cal,y)
    check("source.U",u-official["E0"],0)
    check("source.H",h-official["H"],0)
    files = dict(base=entry["done"])
    for role,label,arm in (("anchor","L","L"),("S","F","S")):
        ref = info["replays"][role+("_validation" if s=="validation" else "_replay")]
        path = dr.output_root()/ref["path"]/(rel+".npz")
        files[arm] = sha(path)
        item = read(dr.output_root()/ref["receipt"])["files"][rel+".npz"]
        require(item == dict(bytes=path.stat().st_size,sha256=files[arm]),path)
        with np.load(path,allow_pickle=False) as a:
            require(len(set(a.files)) == len(a.files) and str(a["run"]) == info["models"][arm]["run"]
                    and str(a["day"]) == date and str(a["split"]) == s and str(a["dataset"]) == info["dataset"]
                    and int(a["seed"]) == seed and np.array_equal(a["slot"],SLOTS)
                    and np.array_equal(a["sample"],np.arange(sl.start,sl.stop))
                    and (a["rest"] == int(cal["arranged_rest"])).all() and (a["dow"] == int(cal["dow"])).all()
                    and np.array_equal(states(a["y"]),y) and a["x"].shape == (277,1406)
                    and np.array_equal(a["x"].ravel(),x[0]),path)
            e,p = a["E"],a[label]
            require(e.shape == p.shape == (277,1406,2,4) and np.isfinite(e).all() and np.isfinite(p).all(),path)
            final = states(p[...,0,:])
            check("source."+label+"_official",final-official[arm],0)
            if arm == "L":
                t,low = states(e[...,0,:]),final
                check("source.T_U",t-u,SOURCE_TOL["prediction"])
            else:
                check("source.S_E_T",states(e[...,0,:])-t,SOURCE_TOL["prediction"])
    spec = official["S"]
    pin = plan["parents"][f][rel]
    base = parent_path(plan,key)
    files["parent"] = sha(base/"done.json")
    require(files["parent"] == pin["day"] and digest(t,spec,h,x,y) == pin["inputs"],key)
    stage = "seal" if s == "validation" else "score"
    prior = ac.root(plan,"flow_"+stage)/"prior"/f/(rel+".npz")
    files["prior"] = sha(prior)
    require(files["prior"] == plan["aligned"][f"{f}/{s}_{date}_{seed}.npz"]["file"],prior)
    if reread:
        return t,spec,official["L"],official["H"],x,y,files
    with np.load(prior) as a:
        require(a["road_id"].tolist() == info["edges"] and a["cls"].tolist() == info["cls"]
                and str(a["day"]) == date and int(a["seed"]) == seed and str(a["split"]) == s
                and np.array_equal(a["slots"],SLOTS),prior)
        check("source.history",a["A_hist"].ravel()-h[0],SOURCE_TOL["prediction"])
    return t,spec,low,h,x,y,files


def flow_checks(plan,key,metrics):
    """Direct and inflow-only Flow12 controls, per date and draw. Never score other states as QA."""
    f,s,seed,date = key
    side = "full" if s=="validation" else "test"
    file = ac.root(plan,"flow_score")/"tables"/f/(side+".npz")
    with np.load(file) as a:
        require(a["days"].tolist()==DATES[s] and a["seeds"].tolist()==SEEDS,file)
        sums = a["metrics"][DATES[s].index(date),SEEDS.index(seed)]
        methods,rules = a["method"].tolist(),a["rules"].tolist()
    errors = {}
    for w in POLICIES:
        for arm,method in (("2","S"),("3","LS")):
            for stage,rule in (("P",w),("QA","EQ-K" if w=="EQ" else "transfer")):
                ref = sums[methods.index(method),:,rules.index(rule),0,0].sum()/N
                name = ".".join((w,arm,stage))
                errors[name] = float(abs(metrics[name][0]-ref))
                require(errors[name] <= SOURCE_TOL["metric"],(key,name,errors[name]))
    return errors
