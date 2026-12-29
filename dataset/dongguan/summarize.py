"""Aggregate only the single bound generation. All denominators use actual vehicles or observations."""
from collections import Counter
import sys

import numpy as np
import pandas as pd

from .batch import A, DAYS, lock, preflight, read, require, sha, sources, stage
from .batch import write, verify
from .demand import dist_stats
from .review import detours, review


def target(arg):
    path = (A/arg).resolve()
    require(path.is_relative_to(A) and path.name.startswith("try_"),"Generation path")
    meta = verify(path)
    bundle = read(path/"days.json")
    require(meta["identity"]=={k:v for k,v in bundle.items() if k!="review"}
            and sorted(bundle["days"])==DAYS,"Incomplete bundle")
    return path,bundle


def statistics(bundle_path,bundle):
    impl = sources("summarize.py","review.py")
    identity = dict(bundle=sha(bundle_path/"manifest.json"),implementation=impl)
    base = A/bundle["revision"]/"totals"/identity["bundle"][:16]/(impl["summarize.py"][:12]+impl["review.py"][:12])
    def work(root):
        safety,unmatched = [],[]
        programs = read(A/bundle["network"]/"programs.json")
        records, tables, times, intervals, od, sequences = [],[],[],[],[],[]
        raw, trips, codes, reasons, outcomes, locs = (Counter() for _ in range(6))
        sites, used, actual, unknown = set(),set(),set(),set()
        coverage = []
        for day in DAYS:
            paths = {}
            for k,ref in bundle["days"][day].items():
                path = A/ref["path"]
                require(sha(path/"manifest.json")==ref["manifest"],"Binding "+day)
                paths[k] = path
            day_info = read(paths["balance"]/"files/day_result.json")
            m = read(paths["demand"]/"demand.json")
            quality = read(paths["acceptance"]/"files/quality.json")
            receipt = read(paths["acceptance"]/"files/acceptance.json")
            c = read(paths["frames"]/"verified.json")
            obs = quality["observations"]
            require(day_info==quality["traffic"] and c==quality["fcd"] and receipt["hard"] and
                    receipt["network"]==bundle["network_hash"] and receipt["date"]==day and
                    receipt["revision"]==bundle["revision"],day)
            for s,h,n in obs["hour"]["unknown_hours"]:
                unknown.add((day,s,h))
            actual.update(c["external"])
            used.update(m["edges"])
            events = read(paths["balance"]/"files/events.json")
            locs.update(e["lane"] for e in events)
            raw.update(m["raw"])
            trips.update(m["counts"])
            codes.update(m["types"])
            reasons.update(day_info["reasons"])
            outcomes.update(day_info["outcomes"])
            d = dict(date=day,review=",".join(receipt["review"]),used=day_info["used"],observed_edges=len(c["external"]))
            for obj,keys in ((m,"rows vehicles explained groups planned visits fallback_rows"),
                        (day_info,"loaded inserted arrived on_road in_buffer waiting teleports unique repeats collisions emergency braking"),
                        (c["frames"],"frames records internal stopped empty_frames errors multiple_exits_extra teleport_seconds"),
                        (obs,"simulated matched extra complete virtual")):
                d.update({k:obj[k] for k in keys.split()})
            d.update(single=m["counts"]["single"],multiple=m["counts"]["multiple"],rate=day_info["rate"],
                     xml_bytes=c["xml"]["bytes"],gz_bytes=c["gzip"]["bytes"])
            records.append(d)
            table = pd.read_csv(paths["balance"]/"times.csv.gz")
            safety.append(review(day,paths,table,day_info,programs,root))
            times.append(table[["arrival","departDelay","duration","waitingTime","timeLoss","routeLength"]])
            if m["rows"]>m["explained"]:
                x = pd.read_parquet(paths["demand"]/"ledger.parquet",columns=["s","t","reason","block","code"])
                unassigned = x[x.block<0]
                require(len(unassigned)==m["rows"]-m["explained"],day)
                unmatched.extend(unassigned.assign(date=day).to_dict("records"))
            changes = pd.read_csv(paths["demand"]/"changes.csv.gz",usecols=[
                "sumo_id","start_delta","end_delta","before_m","after_m"])
            v = pd.read_parquet(paths["comparison"]/"crossings.parquet",columns=[
                "s","trip","t","last","sim","residual","after_last"])
            same = v.trip.eq(v.trip.shift())
            od.append(detours(paths["demand"],v,changes,m["counts"]["multiple"]))
            v["previous"] = v.s.shift()
            v["obs_elapsed"] = v.t.diff()
            v["departure"] = v["last"].shift()
            v["gap"] = v.t-v.departure
            v["sim_elapsed"] = v.sim.diff()
            v["error"] = v.sim_elapsed-v.obs_elapsed
            v["paired"] = same & v.sim_elapsed.notna()
            v["adjacent"] = same
            v.loc[~v.paired,["error","obs_elapsed","sim_elapsed","gap"]] = np.nan
            v["direction"] = (v.previous+"-"+v.s).where(
                v.paired & v.departure.between(32400,68399) & v.gap.between(1,600),"")
            intervals.append(v[["s","residual","after_last","direction","obs_elapsed","gap","sim_elapsed","error","adjacent"]])
            sequences.append(obs["paired"]["sequence"])
            coverage.append(pd.read_csv(paths["balance"]/"gaps.csv",dtype={"s":str,"code":str}).assign(date=day))
            for step in (300,3600):
                panel = pd.read_csv(paths["comparison"]/f"arm_{step}.csv",dtype={"s":str})
                sites.update(panel.s)
                tables.append(panel.assign(seconds=step))
        require(len(sites)==34 and actual<=used,"Road or site inventory")
        expected = {("2023_03_02","25",4)}
        for date,site,start,end in (("09","2",2,9),("13","21",18,23),("14","21",0,10)):
            expected.update(("2023_03_"+date,site,h) for h in range(start,end+1))
        require(unknown==expected,"Zero hours "+str(unknown))
        write(root/"safety.json",safety)
        write(root/"unassigned.json",unmatched)
        frame = pd.DataFrame(records)
        frame.to_csv(root/"daily.csv",index=False)
        sums = frame.drop(columns=["date","review","used","observed_edges","rate"]).sum().to_dict()
        require(sums["frames"]==1728000 and sums["rows"]==40616159 and sums["vehicles"]==2614334
                and sums["planned"]==sums["inserted"] and sums["waiting"]==sums["errors"]==0 and
                sums["inserted"]==sums["arrived"]+sums["on_road"]+sums["in_buffer"],"Final totals")
        sums["rate"] = 10000*sums["teleports"]/sums["inserted"]
        df = pd.concat(times,ignore_index=True)
        delays = {k:dist_stats(df[k]) for k in df if k!="arrival"}
        completed = {k:dist_stats(df.loc[df.arrival>=0,k]) for k in df if k!="arrival"}
        df = pd.concat(od,ignore_index=True)
        shifts = {k:dist_stats(df[k].dropna().abs()) for k in df}
        v = pd.concat(intervals,ignore_index=True)
        stats = {k:dist_stats(v[k].dropna()) for k in ("residual","after_last","obs_elapsed","gap","sim_elapsed","error")}
        stats.update(abs_elapsed=dist_stats(v.error.dropna().abs()),adjacent=int(v.adjacent.sum()),
                     abs_first=dist_stats(v.residual.dropna().abs()))
        directions = {}
        from .demand import BOTH
        for a,b in BOTH:
            tag = a+"-"+b
            subset = v.loc[v.direction==tag]
            directions[tag] = {k:dist_stats(subset[k]) for k in ("obs_elapsed","gap","sim_elapsed","error")}
        panel = pd.concat(tables,ignore_index=True)
        result = {}
        pd.concat(coverage,ignore_index=True).to_csv(root/"source_coverage.csv",index=False)
        for unit,idx in (("arm",["level","s","entry","bearing"]),("site",["level","s"]),("level",["level"])):
            for step in (300,3600):
                tmp = panel[panel.seconds==step]
                # Raw rows excluded for simultaneous conflicting sites have no
                # defensible direction. Restore them only in site/level raw counts.
                obj = tmp.groupby(idx+["date","bin"],as_index=False)[["raw","obs","matched","sim"]].sum()
                if unit!="arm":
                    for row in unmatched:
                        mask = (obj.date==row["date"]) & (obj.bin==row["t"]//step)
                        level = tmp.loc[tmp.s==row["s"],"level"].iloc[0]
                        mask &= obj.s.eq(row["s"]) if unit=="site" else obj.level.eq(level)
                        require(mask.sum()==1,"Unmatched row bucket")
                        obj.loc[mask,"raw"] += 1
                require(obj.raw.sum()==sums["rows"]-len(unmatched)*(unit=="arm")
                        and obj.obs.sum()==sums["visits"] and obj.sim.sum()==sums["simulated"],"Count panel")
                if unit!="level":
                    obj["unknown"] = [(d,s,t*step//3600) in unknown for d,s,t in zip(obj.date,obj.s,obj.bin)]
                else:
                    # Preserve the full totals, withhold a level's error whenever
                    # a constituent site has a missing hour in this bin.
                    mask = tmp.groupby(["level","date","bin"]).unknown_hour.any()
                    obj["unknown"] = mask.loc[pd.MultiIndex.from_frame(obj[["level","date","bin"]])].to_numpy()
                obj["delta"] = (obj.sim-obj.obs).where(~obj.unknown)
                obj["absolute"] = obj.delta.abs()
                tag = unit+"_"+str(step)
                obj.to_parquet(root/(tag+".parquet"),index=False)
                result[tag] = dict(valid=int(obj.absolute.count()),absolute=int(obj.absolute.sum()),
                                   mae=float(obj.absolute.mean()),wape=float(obj.absolute.sum()/obj.loc[~obj.unknown,"obs"].sum()))
                group = obj.groupby(idx)
                totals = group[["raw","obs","matched","sim","absolute"]].sum()
                for key in ("obs","sim"):
                    peaks = obj.loc[group[key].idxmax(),idx+["date","bin",key]].set_index(idx)
                    totals = totals.join(peaks.add_prefix("peak_"+key+"_"))
                totals.to_csv(root/(tag+".csv"))
        write(root/"totals.json",dict(days=DAYS,revision=bundle["revision"],totals=sums,used=sorted(used),
            observed=sorted(actual),unknown=sorted(unknown),review=bundle["review"],raw=raw,trips=trips,classes=codes,
            reasons=reasons,outcomes=outcomes,locations=locs,worst=frame.loc[frame.rate.eq(frame.rate.max()),"date"].tolist(),
            trip_metrics=delays,completed=completed,endpoint=shifts,intervals=stats,directions=directions,
            ordered={k:sum(item[k] for item in sequences) for k in ("planned","simulated")},flow=result))
    return stage(base,identity,work)


if __name__=="__main__":
    with lock("controller"):
        preflight()
        root,record = target(sys.argv[1])
        statistics(root,record)
