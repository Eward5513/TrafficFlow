"""Inspect the immediate surroundings of safety reports and long delays on the accepted network."""
from collections import Counter
import math
import re
from xml.etree import ElementTree as ET

import pandas as pd

from .batch import require, write
from .demand import names


def window(xml,at):
    # Native frame order, fields and time coverage have already passed the whole-file check.
    low, high = 0,xml.stat().st_size
    with xml.open("rb") as f:
        while high-low>2**21:
            mid = (low+high)//2
            f.seek(mid)
            m = re.search(rb'<timestep time="(\d+)\.00"',f.read(2**21))
            if not m or int(m[1])>=at-4:
                high = mid
            else:
                low = mid
        f.seek(low)
        t = -1
        for line in f:
            if b"<timestep " in line:
                t = int(float(line.split(b'"')[1]))
                if t>at+5:
                    break
            if at-4<=t and t>=0 and b"<vehicle " in line:
                yield t,ET.fromstring(line).attrib


def warnings(out,day,programs):
    xml = out/f"fcd_{day}.xml"
    rows = []
    for msg in (out/"console.log").read_text().splitlines():
        if "performs emergency" not in msg and "collision with vehicle" not in msg:
            continue
        key = msg.split("'")[1]
        at = int(re.search(r"time=(\d+)",msg)[1])
        cars = list(window(xml,at))
        path = {t:c for t,c in cars if c["id"]==key}
        require(path or "collision" in msg,msg)
        # A same-step teleport already puts the reporter on the receiving edge.
        focus = (path.get(at-1) if "collision" in msg else path.get(at)) or path.get(at) or path.get(at-1)
        if not focus:
            rows.append(dict(date=day,time=at,warning=msg,path=path,lane="unobserved"))
            continue
        def dist(c):
            return math.hypot(float(c["x"])-float(focus["x"]),float(c["y"])-float(focus["y"]))
        nearby = [[t,c] for t,c in cars if c["id"]!=key and abs(t-at)<=2 and dist(c)<=18]
        lane = focus["lane"]
        node = lane.split("_")[0].removeprefix(":")
        state = None
        if node in programs:
            p = programs[node]
            offset = (at-int(p["offset"]))%p["cycle"]
            for phase in p["after"]:
                if offset<int(phase["duration"]):
                    state = phase["state"]
                    break
                offset -= int(phase["duration"])
        rows.append(dict(date=day,time=at,warning=msg,path=path,nearby=nearby,lane=lane,signal=state))
    return rows


def review(day, paths, times, summary, programs, folder):
    incident = warnings(paths["run"]/"fcd_data"/day,day,programs)
    write(folder/(day+"_braking.json"),incident)
    require(sum("performs emergency braking" in r["warning"] for r in incident)==summary["braking"],day)
    waits = times.loc[times.departDelay.gt(600) | times.waitingTime.gt(600)]
    waits.to_csv(folder/(day+"_delays.csv"),index=False)
    mapping = pd.read_csv(paths["demand"]/names(day)["ids"],usecols=["sumo_id","vehicle_day","trip"])
    df = mapping.merge(times.rename(columns={"trip":"sumo_id"}),on="sumo_id",validate="1:1",sort=False)
    require(len(mapping)==len(df)==len(times) and df.trip.eq(df.vehicle_day.groupby(df.vehicle_day).cumcount()+1).all(),day)
    # Trips run independently. A later plan may start before its own group's previous arrival.
    prev = df.arrival.replace(-1,86400).groupby(df.vehicle_day).cummax().shift()
    overlap = df.trip.gt(1) & df.depart.lt(prev)
    return dict(date=day,overlap=int(overlap.sum()),overlap_groups=int(df.loc[overlap,"vehicle_day"].nunique()),
                late=int((times.departDelay>600).sum()),waiting=int((times.waitingTime>600).sum()),
                lanes=Counter(times.loc[times.departDelay>600,"lane"]),
                braking=Counter(row["lane"] for row in incident if "emergency braking" in row["warning"]))


def detours(demand, visits, changes, multiple):
    """Match the original table-distance denominator to the fitted entrance and exit."""
    from .demand import TABLE
    plan = pd.read_csv(demand/"plan.csv.gz",usecols=["sumo_id","start_m","end_m","metres","lead"])
    tab = plan.merge(changes,on="sumo_id",validate="1:1",sort=False)
    require(len(tab)==len(plan) and (tab.metres-tab.before_m).abs().max()<.02,"Distance ledger")
    same = visits.trip.eq(visits.trip.shift())
    distance = pd.Series([TABLE[p,q] for p,q in zip(visits.s.shift()[same],visits.s[same])],
                         index=visits.index[same],dtype=float)
    total = distance.groupby(visits.trip[same],sort=False).sum()
    ref = tab.sumo_id.map(total)
    require(len(total)==multiple==ref.notna().sum() and total.min()>0,"Multi-point distance")
    # Include the terminal through/turn connection, exclude the local origin and destination tails.
    tab["ratio_frozen"] = (tab.before_m-tab.start_m-tab.end_m)/ref
    tab["ratio_fitted"] = (tab.after_m-tab.start_m-tab.start_delta-tab.end_m-tab.end_delta)/ref
    return tab.drop(columns=["sumo_id","metres"])
