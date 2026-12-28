"""A single deterministic repair for the physical median reversal, independent of IDs."""
import argparse
import csv
import gzip
import os
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET

from experiment_archive import sha
from .common import part, write_json
from .scan import require
from .simulation import DAYS, filenames, locations, mutex, publish_dir, seal, verify

OLD = "223138927#0 -29980955 29980955 919352324"
NEW = "223138927#0 919352324"
PARENTS = {"C8":"C3","C9":"C6"}
REPAIRED = {*PARENTS,"C10","C11","C12","C13"}
EXPECTED_CHANGES = {"01":67,"05":118,"06":2,"13":65}


def convert(edges):
    return (" "+edges+" ").replace(" "+OLD+" "," "+NEW+" ").strip()


def costs(net):
    # The legal lane alternatives on the straight movement have identical cost.
    old = [":8538627061_6_0","-29980955_0",":330036700_5_0","29980955_0",":8538627061_11_0"]
    new = [":8538627061_4_1"]
    costs = {}
    for _,el in ET.iterparse(net):
        if el.tag=="lane" and el.get("id") in old+new+[":8538627061_4_0"]:
            length = float(el.get("length"))
            costs[el.get("id")] = (length,length/float(el.get("speed")))
        el.clear()
    require(costs[new[0]]==costs[":8538627061_4_0"] and
            costs[old[1]][0]==costs[old[3]][0]==.20,"Geometry")
    return dict(lanes=costs,before=old,after=new,external_m=-.4,
                including_internal_m=sum(costs[k][0] for k in new)-sum(costs[k][0] for k in old),
                free_flow_s=sum(costs[k][1] for k in new)-sum(costs[k][1] for k in old))


def one(args):
    day,source,stage,cost = args
    route = stage/filenames(day)["route"]
    count = 0
    with source.open(encoding="utf-8") as src,route.open("x",encoding="utf-8") as out, \
            gzip.open(stage/"edits"/(day+".csv.gz"),"xt",encoding="utf-8",newline="") as g:
        w = csv.writer(g)
        w.writerow("sumo_id start_index old new external_m with_internal_m free_flow_s reason".split())
        for line in src:
            if OLD in line:
                el = ET.fromstring(line)
                before = el[0].get("edges")
                after = convert(before)
                require(len(before.split())==len(after.split())+2 and before.count(OLD)==1 and
                        line.count(before)==1,"Unexpected loop multiplicity")
                line = line.replace(before,after)
                w.writerow([el.get("id"),len(before.partition(OLD)[0].split()),OLD,NEW,cost["external_m"],
                            cost["including_internal_m"],cost["free_flow_s"],"median_reversal"])
                count += 1
            out.write(line)
    require(count==EXPECTED_CHANGES.get(day[-2:],0),"Class coverage")
    return day,dict(changes=count,parent_sha256=sha(source),sha256=sha(route))


def build(name):
    _,_,base = locations()
    target = base/"variants"/name
    if target.exists():
        verify(target)
        return
    parent = base/"variants"/PARENTS[name]
    verify(parent)
    stage = part(target)
    for sub in ("network","behavior"):
        if (parent/sub).is_dir():
            (stage/sub).mkdir(parents=True)
            for path in (parent/sub).iterdir():
                os.link(path,stage/sub/path.name)
    (stage/"trip_data/refined").mkdir(parents=True)
    (stage/"edits").mkdir()
    cost = costs(stage/"network/osm.net.xml")
    jobs = []
    for day in DAYS:
        src = parent/filenames(day)["route"]
        jobs.append((day,src if src.exists() else base/"demand"/day/filenames(day)["route"],stage,cost))
    with ProcessPoolExecutor(max_workers=10) as pool:
        result = dict(pool.map(one,jobs))
    write_json(stage/"edits/changes.json",dict(parent=PARENTS[name],rollback=PARENTS[name],
               basis="C3 and C5 blocking reversals, 06-05 t44112 and t38244. Direct lane paths remain legal.",
               risk="Loss of a short excursion, classified as changed path. Same OD and departure.",
               before=OLD,after=NEW,cost=cost,days=result))
    seal(stage,parent=PARENTS[name],parent_manifest=sha(parent/"manifest.json"),revision=name)
    publish_dir(stage,target)
    print(name,cost,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=PARENTS)
    with mutex("reversal"):
        build(parser.parse_args().name)
