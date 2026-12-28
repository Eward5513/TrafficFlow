"""Locate first queue, blocked movements, braking and long passages in each simulation."""
import bisect
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from experiment_archive import read, sha
from .common import part, write_json
from .network import distribution
from .quality import parse_log, rows, seconds
from .run_sumo import attempt_for
from .scan import require
from .simulation import filenames, publish_dir, seal, verify


def replay(file, starts, folder, limit):
    """Keep observed queue snapshots from the warmed Kalda replay, never splice them."""
    targets = set()
    for event in starts:
        targets.update(event["start"]-offset for offset in (611,601,597,595,300,1,0,-1))
    sample = defaultdict(list)
    passage = Counter()
    for f in rows(file,"timestep"):
        t = seconds(f.get("time"))
        if t in targets:
            for v in f:
                lane = v.get("lane")
                if any(x in lane for x in ("601748718#0","-997949105#2","873271231#0",
                                           "1115576881_3234018975_330041065","223586488#0")):
                    sample[t].append([v.get(x) for x in ("id","lane","pos","speed")])
        for v in f:
            lane = v.get("lane")
            if lane.startswith((":329983478_",":330036700_",":330045874_",":3037609364_")):
                passage[lane.rsplit("_",2)[0]] += 1
    require(t==limit-1 and len(passage)==4,"Warmed junction observations")
    write_json(folder/"probe.json",dict(internal_observations=passage, snapshots=sample))


def examine(job):
    root,name,day = job
    run = attempt_for(root,name,day)
    folder = root/"diagnostics"/name/day
    if folder.exists():
        require(verify(folder)["run_sha256"]==sha(run/"manifest.json"),"Changed run")
        return read(folder/"results.json")
    req = read(run/"request.json")
    key = req["identity"]
    exit_info = read(run/"exit.json")
    end = int(key["options"]["time"]["end"])
    require(exit_info["exit_code"]==0 and exit_info["last_step"]+1==end and
            key==read(run/"manifest.json")["identity"] and key["day"]==day and key["name"]==name
            and req["code"]==key["execution"], "Failed run")
    out = run/"fcd_data"/day
    stage = part(folder)
    stage.mkdir(parents=True)
    console = (out/"console.log").read_text()
    # The clipped probe lacks a full-day end marker. Keep its starts as such.
    if end==86400:
        events = parse_log(console)
    else:
        events = [dict(id=m[1],lane=m[2],start=int(m[3])) for m in re.finditer(
            r"Teleporting vehicle '([^']+)'.*?lane='([^']+)'.*?time=(\d+)", console)]
        replay(out/f"fcd_{day}.xml",events,stage,end)
    warnings = defaultdict(list)
    for match in re.finditer(r"Vehicle '([^']+)' performs emergency (braking|stop).*?time=(\d+)",console):
        warnings[match[1]].append((match[2],int(match[3])))
    peak = Counter()
    limit = 0
    for e in rows(out/f"summary_full_{day}.xml","step"):
        require(seconds(e.get("time"))==limit,"Summary clock")
        limit += 1
        for k in ("waiting","running","halting"):
            peak[k] = max(peak[k],int(e.get(k)))
    final = {k:int(e.get(k)) for k in ("loaded","inserted","arrived","running","waiting","teleports","collisions")}
    require(limit==end and final["teleports"]==len(events) and final["inserted"]==final["arrived"]+final["running"],
            "End balance")
    if end==86400:
        require(final["loaded"]==final["inserted"]+final["waiting"]==read(
                root/"variants"/key["revision"]/"checks"/day/"result.json")["counts"]["planned"],"Demand")
    extreme, halted, brakes, durations = {}, Counter(), Counter(), defaultdict(list)
    for info in rows(out/f"tripinfo_{day}.xml","tripinfo"):
        for k in ("departDelay","duration","waitingTime","timeLoss","routeLength"):
            x = float(info.get(k))
            durations[k].append(x)
            if x>extreme.get(k,[-1])[0]:
                extreme[k] = [x,info.get("id")]
    require(len(durations["duration"])==final["inserted"],"Tripinfo count")
    by_id = defaultdict(list)
    for event in events:
        by_id[event["id"]].append(event)
    for trip in rows(run/filenames(day)["route"],"vehicle"):
        i = trip.get("id")
        if i in by_id:
            for event in by_id[i]:
                event["route"] = trip[0].get("edges")
    worst = {}
    for vehicle in rows(out/f"vehroute_{day}.xml","vehicle"):
        route = vehicle[0]
        edges = route.get("edges").split()
        times = [int(t.partition(".")[0]) for t in route.get("exitTimes").split()]
        ident = vehicle.get("id")
        for kind,t in warnings.get(ident,()):
            j = bisect.bisect_right(times,t)
            brakes[kind+" "+(edges[j] if j<len(edges) else "unfinished")] += 1
        t = seconds(vehicle.get("depart"))
        for edge,u in zip(edges,times,strict=True):
            if u-t>220:
                halted[edge] += 1
                if u-t>worst.get(edge,[-1])[0]:
                    worst[edge] = [u-t,ident,t,u]
            t = u
    write_json(stage/"events.json",events)
    record = dict(name=name,revision=key["revision"],day=day,execution=req["code"],end=end,
                  **final,peak=peak,emergency=console.count("performs emergency stop "),
                  braking=console.count("performs emergency braking "),by_exit_interval=brakes,
                  by_lane=Counter(x["lane"] for x in events),passages_over_220s=halted,
                  worst_passages=worst,extreme=extreme,
                  measures={k:distribution(v) for k,v in durations.items()})
    write_json(stage/"results.json",record)
    seal(stage,run_sha256=sha(run/"manifest.json"))
    publish_dir(stage,folder)
    return record


def diagnose(root):
    jobs = sorted({(root,p.parents[2].name,p.parents[1].name)
                   for p in (root/"runs").glob("*/*/*/receipt.json")})
    require(jobs,"Empty execution list")
    with ProcessPoolExecutor(10) as pool:
        for q in pool.map(examine,jobs):
            print(q["name"],q["day"],q["teleports"],q["peak"],q["extreme"]["waitingTime"],flush=True)
