"""Earlier lane selection for routes with constrained lane choice on three short links."""
import argparse
import csv
import gzip
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET

from experiment_archive import sha
from .common import part, write_json
from .scan import EXPECTED, require
from .simulation import DAYS, filenames, locations, mutex, publish_dir, seal, verify

SHORT = {"-975401570#0","975401566#1","975415114#0"}
PARENT = {"C6":"C3","C7":"C5","C13":"C12"}
ROUND = "29394280 27096650#4 27096650#5 27096650#6 27096650#7 27096650#0 30000958"


def roundabout(edges):
    return " "+ROUND+" " in " "+edges+" "


def prepare(arg):
    target,day,name = arg
    ring = name=="C13"
    base = locations()[2]
    source = (base/"variants/C12" if ring else base/"demand"/day)/filenames(day)["route"]
    route = target/filenames(day)["route"]
    mapped = target/"behavior"/(day+".csv.gz")
    count = Counter()
    n = 0
    with source.open("rt",encoding="utf-8") as src, route.open("x",encoding="utf-8") as out, \
            gzip.open(mapped,"xt",encoding="utf-8",newline="") as g:
        writer = csv.writer(g)
        writer.writerow(["sumo_id","from","to","parameter","value"])
        require(next(src)=="<routes>\n","Expected frozen routes")
        vtype,param,value = ("careful","lcAssertive","0.8") if ring else ("early","lcStrategic","1.5")
        out.write(f'<routes>\n    <vType id="{vtype}" vClass="passenger" {param}="{value}"/>\n')
        for line in src:
            if "<vehicle " in line:
                n += 1
                if (ROUND in line if ring else any(edge in line for edge in SHORT)):
                    el = ET.fromstring(line)
                    edges = el[0].get("edges")
                    seq = edges.split()
                    if ring:
                        selected = [("29394280","27096650#4")] if roundabout(edges) else []
                    else:
                        selected = [(a,b) for a,b in zip(seq,seq[1:]) if a in SHORT]
                    if selected:
                        require(el.get("type") is None,"Existing type")
                        line = line.replace("<vehicle ",f'<vehicle type="{vtype}" ',1)
                        for a,b in selected:
                            count[a] += 1
                            writer.writerow([el.get("id"),a,b,param,value])
                        count["vehicles"] += 1
            out.write(line)
    require(n==EXPECTED[day.replace("_","-")][0],"Daily route count")
    return day,dict(count,original=sha(source),variant=sha(route))


def build(name):
    _,_,base = locations()
    parent = base/"variants"/PARENT[name]
    verify(parent)
    path = base/"variants"/name
    if path.exists():
        verify(path)
        return
    stage = part(path)
    for sub in (("network","edits","insertion") if name=="C13" else ("network",)):
        (stage/sub).mkdir(parents=True)
        for f in (parent/sub).iterdir():
            os.link(f,stage/sub/f.name)
    (stage/"trip_data/refined").mkdir(parents=True)
    (stage/"behavior").mkdir()
    with ProcessPoolExecutor(max_workers=10) as pool:
        counts = dict(pool.map(prepare,[(stage,d,name) for d in DAYS]))
    if name=="C13":
        require(sum(c["vehicles"] for c in counts.values())==7610,"Roundabout class")
        spec = dict(basis="Five F2 laneChange collision leaders share this third-exit movement",
                    fragment=ROUND,rule="lcAssertive=0.8 to request larger gaps. Other defaults unchanged.",
                    risk="More cautious lane changes throughout these trips, possible missed lane choice")
    else:
        spec = dict(basis="B0 repeated wrongLane, C3 simultaneous wrong-lane stops and upstream spillback",
                    lengths_m={"-975401570#0":5.04,"975401566#1":14.59,"975415114#0":15.79},
                    rule="lcStrategic=1.5 only for trips continuing from these edges. Other defaults unchanged.",
                    risk="earlier lane changes elsewhere along those trips")
    write_json(stage/"behavior/changes.json",dict(parent=PARENT[name],rollback=PARENT[name],
               **spec,counts=counts))
    seal(stage,parent=PARENT[name],parent_manifest=sha(parent/"manifest.json"),revision=name)
    publish_dir(stage,path)
    print(name,{d:c["vehicles"] for d,c in counts.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=PARENT)
    with mutex("strategy"):
        build(parser.parse_args().name)
