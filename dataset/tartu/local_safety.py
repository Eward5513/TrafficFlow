"""Queue and collision diagnosis for the two full FCD versions, separate from acceptance."""
import argparse
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET

from data_root import result_component
from experiment_archive import read,sha
from .common import part,write_json
from .quality import parse_log
from .run_sumo import attempt_for
from .scan import require
from .simulation import DAYS,HOT,locations,mutex,process,publish_dir,seal,verify

SITES = {"median":HOT,"merge":{"3037609364"},"roundabout":{"329983478"},
         "short":{"248427959","330040960"}}


def monitored(net):
    roads,ids = {},{}
    for _,el in ET.iterparse(net):
        if el.tag=="lane":
            continue
        if el.tag=="edge":
            edge = el.get("id")
            roads[edge] = {el.get("from"),el.get("to")}
            for lane in el.findall("lane"):
                ids[lane.get("id").encode()] = edge
        el.clear()
    result = {}
    for site,nodes in SITES.items():
        incoming = {k for k,v in roads.items() if v&nodes or any(k.startswith(":"+s+"_") for s in nodes)}
        near = set().union(*(roads[e] for e in incoming))-{None}
        around = {k for k,v in roads.items() if v&near}-incoming
        for lane,edge in ids.items():
            if edge in incoming:
                result[lane] = site
            elif edge in around:
                result[lane] = site+"_adjacent"
    return result


def examine(item):
    root,stage,name,day = item
    run = attempt_for(root,name,day)
    require(run is not None and read(run/"request.json")["identity"]["fcd"],"Require native FCD")
    out = run/"fcd_data"/day
    file = out/f"fcd_{day}.xml"
    watched = monitored(run/"network/osm.net.xml")
    text = (out/"console.log").read_text()
    events = parse_log(text)
    alarms = defaultdict(set)
    collisions = []
    for line in text.splitlines():
        if line.startswith("Warning: Teleporting") and "collision with" in line:
            collisions.append(line)
            t = int(line.partition("time=")[2].split(".")[0])
            for sec in range(t-6,t+3):
                alarms[sec].update(line.split("'")[1:4:2])
    for event in events:
        for sec in (event["start"]-601,event["start"]-1,event["start"],event["end"]):
            alarms[sec].add(event["id"])
    stops = Counter(s.split("'")[3] for s in text.splitlines() if "performs emergency stop " in s)
    target = {t:{x.encode() for x in ids} for t,ids in alarms.items()}
    last = {}
    t = -1
    longest,maximum,area = Counter(),Counter(),Counter()
    frame = Counter()
    hourly = [Counter() for _ in range(24)]
    samples = []
    ids = set()
    with file.open("rb") as f:
        for line in f:
            if line.startswith(b'    <timestep '):
                maximum |= frame
                frame.clear()
                t += 1
                require(line.startswith(f'    <timestep time="{t}.00"'.encode()),"Unexpected FCD format")
                ids = target.get(t)
                continue
            if ids and b'<vehicle id="' in line and line.split(b'"',2)[1] in ids:
                samples.append(dict(second=t,**ET.fromstring(line).attrib))
            if b' speed="0.0' not in line:
                continue
            lane = line.partition(b' lane="')[2].partition(b'"')[0]
            site = watched.get(lane)
            if not site:
                continue
            vehicle = line.split(b'"',2)[1]
            prev,span = last.get((vehicle,site),(-2,0))
            span = span+1 if prev==t-1 else 1
            last[vehicle,site] = t,span
            longest[site] = max(longest[site],span)
            frame[site] += 1
            area[site] += 1
            hourly[t//3600][site] += 1
    maximum |= frame
    require(t==86399 and len(collisions)==sum(e["reason"]=="collision" for e in events),"Coverage")
    write_json(stage/(day+".json"),dict(day=day,worker=process(os.getpid()),attempt=str(run),
               raw_manifest=sha(run/"manifest.json"),hours=hourly,halt_vehicle_s=area,
               peak_halted=maximum,longest_stop=longest,alarm_samples=samples,
               collision_log=collisions,emergency_by_lane=stops))
    return day,dict(halt=area,peak=maximum,longest=longest,collisions=len(collisions),emergency=sum(stops.values()))


def main(name):
    _,_,base = locations()
    target = base/"safety"/name
    if target.exists():
        verify(target)
        return
    stage = part(target)
    stage.mkdir(parents=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        records = dict(pool.map(examine,[(base,stage,name,d) for d in DAYS]))
    seal(stage,scope=name,by_day=records,threshold_mps=.1)
    publish_dir(stage,target)
    print(name,[(k,v["longest"].get("merge",0),v["collisions"]) for k,v in records.items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    name = result_component(parser.parse_args().name)
    with mutex("safety_"+name):
        main(name)
