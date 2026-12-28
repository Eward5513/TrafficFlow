"""Keep localized, warmed queue and movement evidence separate from the FCD delivery."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from xml.etree import ElementTree as ET

from experiment_archive import sha
from .common import part,write_json
from .quality import rows,seconds
from .run_sumo import attempt_for
from .scan import require
from .simulation import HOT,locations,mutex,publish_dir,seal,verify

PROBES = {"probe_B0":["01","05"],"probe_noon":["05"],
          **{"probe_C"+str(i):["05","14"] for i in range(1,5)}}


def queue(item):
    root,stage,name,day = item
    run = attempt_for(root,name,day)
    identity = verify(run)["identity"]
    n = int(identity["options"]["time"]["end"])
    rev = identity["revision"]
    out = run/"fcd_data"/day
    file = out/f"summary_full_{day}.xml"
    steps = list(rows(file,"step"))
    require(len(steps)==n,"Clipped replay")
    full = attempt_for(root,rev,day)
    compare = False
    if not full and rev=="C3":
        # The clipped prefix may precede the slow full-day receipt.
        folders = list((root/"runs"/rev/day).glob("*/request.json"))
        if len(folders)==1:
            full = folders[0].parent
    if full:
        src = full/"fcd_data"/day/file.name
        def metrics(el):
            return {k:x for k,x in el.attrib.items() if k!="duration"}
        daily = rows(src,"step")
        compare = all(metrics(a)==metrics(b) for a,b in zip(steps,islice(daily,n),strict=True))
        require(compare,"Prefix mismatch")
    sites = HOT|{"329983478","248427959","330043315"}
    lanes = {}
    for _,el in ET.iterparse(run/"network/osm.net.xml"):
        if el.tag=="lane":
            continue
        if el.tag=="edge" and (sites & {el.get("from"),el.get("to")} or
                               any(el.get("id").startswith(":"+s+"_") for s in sites)):
            for lane in el.findall("lane"):
                lanes[lane.get("id")] = float(lane.get("length"))
        el.clear()
    select = {21561,21562,23784,25841,25844,26000,26444,26445,26446,43520,44079,44111,44112}
    windows = defaultdict(Counter)
    samples = {}
    previous = {}
    longest = Counter()
    seen = 0
    for frame in rows(out/f"fcd_{day}.xml","timestep"):
        t = seconds(frame.get("time"))
        require(t==seen,"Probe clock")
        seen += 1
        stopped = {}
        queues = Counter()
        vehicles = []
        for v in frame:
            lane = v.get("lane")
            if lane not in lanes:
                continue
            key = v.get("id"),lane
            if float(v.get("speed"))<.1:
                queues[lane] += 1
                stopped[key] = previous.get(key,0)+1
                longest[lane] = max(longest[lane],stopped[key])
            if t in select:
                vehicles.append(dict(id=key[0],lane=lane,position_m=float(v.get("pos")),
                                     speed=float(v.get("speed")),halt_s=stopped.get(key,0)))
        previous = stopped
        for lane,count in queues.items():
            w = windows[t//3600,lane]
            w["max_queued"] = max(w["max_queued"],count)
            w["stopped_vehicle_seconds"] += count
        if t in select:
            samples[t] = vehicles
    require(seen==n,"Truncated local FCD")
    result = dict(name=name,day=day,revision=rev,steps=n,paired_prefix=compare,
                  raw_manifest=sha(run/"manifest.json"),totals=steps[-1].attrib,
                  longest_stop_s=longest,length_m=lanes,snapshots=samples,
                  queues=[dict(hour=h,lane=k,**v) for (h,k),v in sorted(windows.items())])
    write_json(stage/(name+"_"+day+".json"),result)
    return name,day,int(steps[-1].get("teleports")),compare


def main():
    root = locations()[2]
    target = root/"queues"
    if target.exists():
        verify(target)
        return
    stage = part(target)
    stage.mkdir()
    with ProcessPoolExecutor(max_workers=8) as pool:
        jobs = [(root,stage,name,"2023_06_"+day) for name,days in PROBES.items() for day in days]
        result = list(pool.map(queue,jobs))
    seal(stage,probes=result)
    publish_dir(stage,target)
    print(result)


if __name__=="__main__":
    with mutex("queues"):
        main()
