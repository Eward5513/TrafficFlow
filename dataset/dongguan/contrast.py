"""Paired analysis of two already checked Dongguan generations on the same demand."""
from collections import Counter
import sys

import pandas as pd

from .batch import A, DAYS, NET, digest, lock, preflight, read, require, sha, sources, stage, write
from .demand import dist_stats, names
from .summarize import target


def input_file(bundle,day,key,name):
    ref = bundle["days"][day][key]
    root = A/ref["path"]
    file = root/name
    require(sha(root/"manifest.json")==ref["manifest"] and
            digest(file)==read(root/"manifest.json")["files"][name],str(file))
    return file


def direction_audit(bundle,day,previous):
    """For sharp bends compare the reported bearing to the vehicle's full longitudinal chord."""
    import csv
    import gzip
    import math
    def file(stage,path):
        return input_file(bundle,day,stage,path)
    meta = read(file("frames","counts.json"))
    flagged = pd.read_csv(file("frames","headings.tsv"),sep="\t")
    lengths = {k:float(v["length"]) for k,v in read(file("balance","files/day_result.json"))["classes"].items()}
    wanted = set(flagged.vehicle)
    with gzip.open(file("demand",names(day)["ids"]),"rt") as f:
        size = {row["sumo_id"]:lengths[row["type"]] for row in csv.DictReader(f) if row["sumo_id"] in wanted}
    geo = {}
    with file("balance","geometry.tsv").open() as f:
        for line in f:
            key,length,*coords = line.split()
            values = iter(map(float,coords))
            geo[key] = float(length),list(zip(values,values,values))
    lanes = pd.read_csv(file("frames","lanes_report.tsv"),sep="\t")
    pointlike = {k for k,(_,pts) in geo.items() if len(pts)==1}
    count = int(lanes.loc[lanes.lane.isin(pointlike),"records"].sum())
    require(all(l.startswith(":") for l in pointlike) and count+meta["angles_compared"]==meta["records"]
            and len(flagged)==meta["opposite_tangent"],"Angle coverage "+day)
    def point(key,pos):
        length,shape = geo[key]
        if pos<0:
            prev = previous[key]
            return point(prev,geo[prev][0]+pos)
        if len(shape)==1:
            return shape[0][:2]
        s = pos/length*shape[-1][2]
        for a,b in zip(shape,shape[1:]):
            if b[2]>=s:
                break
        f = (s-a[2])/(b[2]-a[2])
        return tuple(a[j]+f*(b[j]-a[j]) for j in (0,1))
    errors = []
    for row in flagged.itertuples():
        x,y = point(row.lane,row.pos)
        a,b = point(row.lane,row.pos-size[row.vehicle])
        bearing = math.degrees(math.atan2(x-a,y-b))
        errors.append(abs(math.remainder(bearing-row.angle,360)))
    return dict(date=day,tangents=meta["angles_compared"],points=count,flagged=len(flagged),
                max_chord=max(errors,default=0.),over_one=sum(e>1 for e in errors))


def queues(bundle,day):
    """Use all native seconds, including the empty ones, as the denominator."""
    from .refine import rows
    result = read(input_file(bundle,day,"balance","files/day_result.json"))
    path = input_file(bundle,day,"run",f"fcd_data/{day}/summary_full_{day}.xml")
    fields = ("running","waiting","halting")
    curves = pd.DataFrame.from_records(
        ((int(float(e.get("time"))),*(int(e.get(k)) for k in fields)) for e in rows(path,"step")),
        columns=["second",*fields])
    require(curves.second.tolist()==list(range(86400)),day)
    for k in fields:
        require(curves[k].max()==result["peak"][k] and
                curves[k].sum()==sum(h[k+"_seconds"] for h in result["hours"]),day+" "+k)
    return curves


def corridor(x,y,day,start,end):
    """Compare an evening approach using the exact same trips and upstream detections."""
    pick = (x.s.eq(end) & x.s.shift().eq(start) & x.trip.eq(x.trip.shift())
            & x.t.shift().between(57600,71999))
    pair = pick & x.sim.diff().notna() & y.sim.diff().notna()
    row = dict(date=day,planned=int(pick.sum()),both=int(pair.sum()))
    for key,v in (("obs",x.t),("old",x.sim),("new",y.sim)):
        dt = v.diff()[pair]
        require((dt>=0).all() and len(dt)>0,day)
        for k,value in dist_stats(dt).items():
            row[key+"_"+k] = value
        row[key+"_over_1200"] = int((dt>1200).sum())
    return row


def paired(before,after):
    left,old = target(before)
    right,new = target(after)
    ident = dict(old=sha(left/"manifest.json"),new=sha(right/"manifest.json"),
                 implementation=sources("contrast.py","summarize.py","demand.py","refine.py"))
    def work(folder):
        measures = ["departDelay","duration","waitingTime","timeLoss","routeLength"]
        from xml.etree import ElementTree as ET
        graph = ET.parse(A/new["network"]/NET)
        require(sha(A/new["network"]/NET)==new["network_hash"],"Angle network")
        previous = {x.get("via"):x.get("from")+"_"+x.get("fromLane") for x in graph.findall("connection")
                    if x.get("via")}
        records,shifts,gates,delays,arms,angles = [],[],[],[],[],[]
        corridors = {("23","1"):[],("28","20"):[]}
        samples = {"old":[],"new":[]}
        for day in DAYS:
            angles.append(direction_audit(new,day,previous))
            def get(k,n):
                return [input_file(x,day,k,n) for x in (old,new)]
            def unchanged(n):
                a,b = get("demand",n)
                return a.samefile(b) or sha(a)==sha(b)
            for name in ["plan.csv.gz",names(day)["ids"],"ledger.parquet"]:
                require(unchanged(name),"Demand changed "+day+" "+name)
            a,b = [pd.read_csv(f).set_index("trip",verify_integrity=True)
                   for f in get("balance","times.csv.gz")]
            require(len(a)==len(b) and a.index.isin(b.index).all(),day)
            b = b.reindex(a.index)
            require(a.planned.equals(b.planned),day)
            ok = (a.arrival>=0) & (b.arrival>=0)
            row = dict(date=day,planned=len(a),routes_equal=unchanged(names(day)["route"]),
                       both_arrived=int(ok.sum()),both_unfinished=int(((a.arrival<0)&(b.arrival<0)).sum()),
                       newly_arrived=int(((a.arrival<0)&(b.arrival>=0)).sum()),
                       formerly_arrived=int(((a.arrival>=0)&(b.arrival<0)).sum()))
            shifts.append((b.loc[ok,measures]-a.loc[ok,measures]).reset_index(drop=True))
            delays.append((b.departDelay-a.departDelay).reset_index(drop=True))
            for k,df in (("old",a),("new",b)):
                curve = queues(old if k=="old" else new,day)
                for field in ("running","waiting","halting"):
                    row[k+"_"+field+"_peak"] = int(curve[field].max())
                    row[k+"_"+field+"_at"] = int(curve[field].idxmax())
                row[k+"_am_waiting"] = int(curve.waiting.iloc[:36000].sum())
                samples[k].append(curve)
                row[k+"_am_delay"] = int(df.loc[df.planned<36000,"departDelay"].sum())
                row[k+"_late"] = int((df.departDelay>600).sum())
                row[k+"_max_insert"] = int(df.departDelay.max())
                row[k+"_long_wait"] = int((df.waitingTime>600).sum())
            cols = ["trip","block","s","entry","t"]
            x,y = [pd.read_parquet(p,columns=cols+["sim","residual"])
                   for p in get("comparison","crossings.parquet")]
            require(x[cols].equals(y[cols]),"Unmatched assignment "+day)
            for (p,q),entries in corridors.items():
                entries.append(corridor(x,y,day,p,q))
            common = x.sim.notna() & y.sim.notna()
            v = pd.DataFrame(dict(before=x.residual.abs(),after=y.residual.abs(),
                                  delta=y.residual.abs()-x.residual.abs(),time=y.sim-x.sim))
            gates.append(v.loc[common,["delta","time"]].reset_index(drop=True))
            v["s"],v["entry"] = x.s,x.entry
            v["old_only"] = x.sim.notna() & y.sim.isna()
            v["new_only"] = x.sim.isna() & y.sim.notna()
            row.update(visits=len(x),common=int(common.sum()),old_only=int(v.old_only.sum()),
                       new_only=int(v.new_only.sum()),mean_abs_change=float(v.delta.mean()))
            v.loc[~common,["before","after"]] = float("nan")
            arm = v.groupby(["s","entry"],as_index=False).agg(
                common=("delta","count"),old_only=("old_only","sum"),new_only=("new_only","sum"),
                old_absolute=("before","sum"),new_absolute=("after","sum"),difference=("delta","sum"))
            arms.append(arm.assign(date=day))
            records.append(row)
        distribution = {}
        for tag,days in samples.items():
            curve = pd.concat(days,ignore_index=True)
            distribution[tag] = {k:dist_stats(curve[k]) for k in ("running","waiting","halting")}
        write(folder/"queues.json",distribution)
        for (p,q),entries in corridors.items():
            pd.DataFrame(entries).to_csv(folder/f"corridor_{p}_{q}.csv",index=False)
        pd.DataFrame(angles).to_csv(folder/"angles.csv",index=False)
        require(not any(a["over_one"] for a in angles),"Review front-to-rear bearings")
        days = pd.DataFrame(records)
        days.to_csv(folder/"daily.csv",index=False)
        by_arm = pd.concat(arms,ignore_index=True)
        by_arm.to_csv(folder/"gates.csv",index=False)
        by_arm.drop(columns=["date","entry"]).groupby("s").sum().to_csv(folder/"sites.csv")
        xy = pd.concat(gates,ignore_index=True)
        tt = pd.concat(shifts,ignore_index=True)
        summary = {k:int(days[k].sum()) for k in ("planned","routes_equal","both_arrived","both_unfinished",
                   "newly_arrived","formerly_arrived","visits","common","old_only","new_only")}
        require(summary["common"]==len(xy) and summary["both_arrived"]==len(tt),"Paired counts")
        write(folder/"change.json",dict(old=old["revision"],new=new["revision"],totals=summary,
             all_insert=dist_stats(pd.concat(delays)),arrivals={k:dist_stats(tt[k]) for k in measures},
             visits={k:dist_stats(xy[k]) for k in xy},
             change=Counter("better" if x<0 else "worse" if x>0 else "same" for x in xy.delta)))
    key = ident["old"][:12]+ident["new"][:12]
    return stage(A/new["revision"]/"paired"/key/ident["implementation"]["contrast.py"][:12],ident,work)


if __name__=="__main__":
    with lock("controller"):
        preflight()
        paired(*sys.argv[1:])
