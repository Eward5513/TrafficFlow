"""Observation agreement for a known plan. Direction always denotes an inferred arm."""

import numpy as np
import pandas as pd

from .batch import A, read, require, sha, sources, stage, write
from .demand import BOTH, dist_stats


def panel(day, g, raw, visits, passed, folder, step):
    cols = ["s","entry","bin"]
    def count(frame,key,label):
        return frame.groupby([frame.s,frame.entry,(frame[key]//step).rename("bin")]).size().rename(label)
    grid = pd.MultiIndex.from_tuples([(s,a,t) for s,r in g["sites"].items()
                  for a in r["entries"] for t in range(86400//step)],names=cols)
    table = pd.concat([count(raw,"t","raw"),count(visits,"t","obs"),count(passed,"sim","sim"),
                       count(visits.dropna(subset="sim"),"t","matched")],axis=1)
    require(table.index.isin(grid).all(),"Unknown gate")
    table = table.reindex(grid).fillna(0).astype(int).reset_index()
    table["date"] = day
    table["level"] = table.s.map({s:r["source"] for s,r in g["sites"].items()})
    table["bearing"] = table.entry.map({a:round((90-r["in"])%360) for a,r in g["roads"].items()})
    result = {}
    for unit,idx in (("arm",["date","level","s","entry","bearing","bin"]),
                     ("site",["date","level","s","bin"]),("level",["date","level","bin"])):
        x = table.groupby(idx,as_index=False)[["raw","obs","matched","sim"]].sum()
        if unit!="level":
            zero = table.groupby(["s",table.bin*step//3600]).raw.sum()
            missing = zero[zero==0].index
            hour = pd.MultiIndex.from_arrays([x.s,x.bin*step//3600])
            x["unknown_hour"] = hour.isin(missing)
        else:
            x["unknown_hour"] = False
        x["delta"] = (x.sim-x.obs).where(~x.unknown_hour)
        x["abs_error"] = x.delta.abs()
        x.to_csv(folder/f"{unit}_{step}.csv",index=False)
        peaks = x.groupby(idx[:-1])
        peak = x.loc[peaks.obs.idxmax(),idx+["obs"]].rename(columns={"bin":"peak_bin_obs"})
        other = x.loc[peaks.sim.idxmax(),idx+["sim"]].rename(columns={"bin":"peak_bin_sim"})
        peak.merge(other,on=idx[:-1]).to_csv(folder/f"peaks_{unit}_{step}.csv",index=False)
        result[unit] = dict(absolute=int(x.abs_error.sum()),mae=float(x.abs_error.mean()),
                            valid=int(x.abs_error.count()),unknown=int(x.unknown_hour.sum()),
                            wape=float(x.abs_error.sum()/x.loc[~x.unknown_hour,"obs"].sum()))
        if step==3600 and unit=="site":
            result["unknown_hours"] = x.loc[x.unknown_hour,["s","bin","sim"]].values.tolist()
    return result


def segment_stats(v):
    same = v.trip.eq(v.trip.shift())
    linked = same & v.sim.notna() & v.sim.shift().notna()
    dt,ds = v.t.diff(),v.sim.diff()
    require((ds[linked]>=0).all() and (v.ordinal.diff()[same]>0).all(),"Visit order")
    def metrics(keep):
        return dict(n=int(keep.sum()),first=dist_stats(dt[keep]),between=dist_stats((v.t-v["last"].shift())[keep]),
                    sim=dist_stats(ds[keep]),abs_error=dist_stats((ds-dt)[keep].abs()))
    result = dict(ordered=metrics(linked),adjacent=int(same.sum()),B={})
    prior = v.s.shift()
    eligible = linked & v["last"].shift().between(32400,68399) & (v.t-v["last"].shift()).between(1,600)
    for a,b in BOTH:
        result["B"][a+"-"+b] = metrics(eligible & (prior==a) & (v.s==b))
    four = v.s.eq("15") & v.s.shift(-1).eq("16") & v.s.shift(-2).eq("31") & v.s.shift(-3).eq("28")
    four &= v.trip.eq(v.trip.shift(-3))
    common = four & v.sim.notna() & v.sim.shift(-3).notna() & v.sim.shift(-2).notna() & v.sim.shift(-1).notna()
    result["sequence"] = dict(planned=int(four.sum()),simulated=int(common.sum()),
                               observed_elapsed=dist_stats((v.t.shift(-3)-v.t)[common]),
                               simulated_elapsed=dist_stats((v.sim.shift(-3)-v.sim)[common]))
    return result


def candidate_pairs(root, reference, v, balance):
    before = pd.read_parquet(reference/"crossings.parquet",columns=["trip","block","entry","sim"])
    require(before[["trip","block","entry"]].equals(v[["trip","block","entry"]]),"Incomparable plans")
    common = v.sim.notna() & before.sim.notna()
    result = {"matched_both":int(common.sum()),"before_only":int((before.sim.notna() & ~common).sum()),
              "after_only":int((v.sim.notna() & ~common).sum()),
              "absolute_error_change":dist_stats(((v.sim-v.t).abs()-(before.sim-v.t).abs())[common])}
    fields = ["departDelay","duration","waitingTime","timeLoss","routeLength"]
    df = pd.read_csv(balance/"times.csv.gz").merge(
        pd.read_csv(A/read(reference/"inputs.json")["balance"]/"times.csv.gz"),on=["trip","planned"],
        validate="1:1",suffixes=("","_ref"))
    both = (df.arrival>=0) & (df.arrival_ref>=0)
    for field in fields:
        result[field] = dist_stats((df[field]-df[field+"_ref"])[both])
    result["inserted_both"] = len(df)
    result["arrived_both"] = int(both.sum())
    df.to_parquet(root/"paired.parquet",index=False)
    return result


def compare(rev,day,streets,demand,balance,reference=None):
    impl = sources("agreement.py")
    identity = dict(balance=sha(balance/"manifest.json"),reference=sha(reference/"manifest.json") if reference else None,
                    implementation=impl)
    def work(root):
        write(root/"inputs.json",dict(balance=str(balance.relative_to(A))))
        g = read(streets/"geometry.json")
        v = pd.read_parquet(demand/"visits.parquet")
        raw = pd.read_parquet(demand/"ledger.parquet",columns=["block","s","t"])
        raw = raw.loc[raw.block>=0].copy()
        raw["entry"] = v.entry.values[raw.block]
        passed = pd.read_csv(balance/"exits.csv.gz",dtype={"s":str})
        virtual = int(passed.virtual.sum())
        passed = passed.loc[passed.virtual==0].copy()
        repeated = passed.trip.eq(passed.trip.shift()) & passed.s.eq(passed.s.shift()) & passed.ordinal.diff().eq(1)
        passed = passed.loc[~repeated]
        keys = ["trip","ordinal","entry","s"]
        v = v.merge(passed[keys+["sim"]],how="left",on=keys,sort=False,validate="1:1")
        require(np.array_equal(v.block,np.arange(len(v))),"Order changed")
        v["residual"] = v.sim-v.t
        v["after_last"] = v.sim-v["last"]
        v.to_parquet(root/"crossings.parquet",index=False)
        linked = v.sim.notna()
        stats = dict(date=day,raw=len(raw),visits=len(v),matched=int(linked.sum()),
                     simulated=len(passed),extra=int(len(passed)-linked.sum()),virtual=virtual,
                     same_gate_suppressed=int(repeated.sum()),complete=int(linked.groupby(v.trip).all().sum()),
                     from_first=dist_stats(v.residual[linked]),from_last=dist_stats(v.after_last[linked]),
                     abs_first=dist_stats(v.residual[linked].abs()),paired=segment_stats(v),
                     hour=panel(day,g,raw,v,passed,root,3600),five=panel(day,g,raw,v,passed,root,300))
        v.groupby(["s","entry","kind"],as_index=False).residual.agg(
            ["size","count","median","mean"]).to_csv(root/"residual.csv",index=False)
        if reference:
            stats["before_after"] = candidate_pairs(root,reference,v,balance)
        write(root/"comparison.json",stats)
    return stage(A/rev/day/(balance.parents[2].name+"_fit")/impl["agreement.py"][:12]/
                 identity["balance"][:12],identity,work)
