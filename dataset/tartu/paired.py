"""Compare a full FCD run with B0, including the final merge and outlying roads."""
import argparse
import csv
import gzip
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from data_root import result_component
from experiment_archive import read, sha
from .common import part, write_json
from .entry import FIRST
from .network import distribution
from .quality import rows, topology
from .scan import require
from .simulation import DAYS, locations, mutex, process, publish_dir, seal, verify

MEASURES = ("departDelay", "duration", "waitingTime", "timeLoss")
CURVES = ("planned", "departed", "arrived", "running_seconds", "waiting_seconds",
          "halting_seconds", "original", "simulation")


def daily(arg):
    root, name, day, zones = arg
    folder = root / "quality" / name / day
    report = read(folder / "quality.json")
    require(report["loaded"] == report["planned"] == report["inserted"] + report["waiting"]
            and report["inserted"] == report["running"] + report["arrived"]
            and not report["other_terminations"], "Unaccounted trips")
    hist = {k: Counter() for k in MEASURES}
    age = []
    for trip in rows(folder / f"tripinfo_{day}.xml.gz", "tripinfo"):
        for key in hist:
            hist[key][float(trip.get(key))] += 1
        if float(trip.get("arrival")) < 0:
            age.append(86400 - int(float(trip.get("depart"))))
    require(len(age) == report["running"] and
            all(distribution(h.elements()) == report["distributions"][k] for k,h in hist.items()),
            "Tail mismatch")
    # Keep sparse exit counts only until the five spatial aggregates have been reconciled.
    diff = Counter()
    area = {zone: Counter(reference=0, observed=0, absolute=0)
            for zone in sorted(set(zones.values()) | {"periphery"})}
    with gzip.open(root / "demand" / day / "reference.csv.gz","rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for edge,h,count in reader:
            diff[edge,int(h)] -= int(count)
            area[zones.get(edge,"periphery")]["reference"] += int(count)
    count = 0
    for vehicle in rows(folder / f"vehroute_{day}.xml.gz","vehicle"):
        route = vehicle[0]
        for edge,stamp in zip(route.get("edges","").split(), route.get("exitTimes","").split(), strict=True):
            t = int(stamp.partition(".")[0])
            if t >= 0:
                diff[edge,t//3600] += 1
                count += 1
    for (edge,_),delta in diff.items():
        a = area[zones.get(edge,"periphery")]
        a["absolute"] += abs(delta)
        a["observed"] += delta
    for a in area.values():
        a["observed"] += a["reference"]
    for k in ("reference","observed","absolute"):
        require(sum(a[k] for a in area.values()) == report["zones"]["all"][k]
                and all(area[z][k] == report["zones"][z][k] for z in ("core","upstream")), "Region totals")
    require(count == report["zones"]["all"]["observed"], "Exit coverage")
    return dict(name=name,day=day,worker=process(os.getpid()),quality_sha256=sha(folder/"manifest.json"),
                areas=area,oldest_running_s=max(age,default=0),peak=report["peak"],hours=report["hours"]), hist


def paired(name):
    _,_,root = locations()
    target = root / "paired" / name
    if target.exists():
        verify(target)
        return
    stage = part(target)
    stage.mkdir(parents=True)
    first = read(root / "quality" / name / DAYS[0] / "quality.json")
    require(first["inputs"]["fcd"], "Need FCD")
    _,_,_,_,core,upstream = topology(root / "variants" / first["revision"] / "network/osm.net.xml")
    areas = dict(core=core,upstream=upstream,merge={"299715509","299715510#0","975415114#0"},
                 entry=FIRST | {"-975401570#0"})
    zones = {e:z for z,edges in areas.items() for e in edges}
    require(len(zones) == sum(map(len,areas.values())), "Zones overlap")
    names = ("B0",name)
    days = {n:{} for n in names}
    totals = {n:{k:Counter() for k in MEASURES} for n in names}
    with ProcessPoolExecutor(max_workers=10) as pool:
        for record,hist in pool.map(daily, [(root,n,d,zones) for n in names for d in DAYS]):
            n,d = record["name"],record["day"]
            days[n][d] = record
            for key,counts in hist.items():
                totals[n][key].update(counts)
    result = {}
    for n,records in days.items():
        region = {}
        for zone in (*areas,"periphery"):
            a = sum((x["areas"][zone] for x in records.values()),Counter())
            region[zone] = dict(a,relative=a["absolute"]/a["reference"] if a["reference"] else None)
        result[n] = dict(areas=region, distributions={k:distribution(h.elements()) for k,h in totals[n].items()},
                         oldest_running_s=max(x["oldest_running_s"] for x in records.values()),
                         peaks={k:max(x["peak"][k] for x in records.values())
                                for k in ("waiting","running","halting")})
    for k in CURVES:
        base,new = ([hour.get(k,0) for x in days[n].values() for hour in x["hours"]] for n in names)
        result.setdefault("hourly",{})[k] = dict(B0=sum(base),candidate=sum(new),
                    absolute=sum(abs(a-b) for a,b in zip(base,new,strict=True)))
    require(all(result["hourly"][k]["absolute"] == 0 for k in ("planned","original")), "Demand drift")
    write_json(stage / "summary.json", result)
    write_json(stage / "days.json", days)
    seal(stage, name=name, zones={k:sorted(v) for k,v in areas.items()},
         periphery="All other external edges. Counts by edge and hour of nonnegative exitTimes.",
         curves="Absolute differences across 240 day-hours. Stock, halted and waiting in vehicle seconds.")
    publish_dir(stage,target)
    print(name,result[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    arg = result_component(parser.parse_args().name)
    with mutex("paired_"+arg):
        paired(arg)
