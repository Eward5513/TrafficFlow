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
PARENT = {"C6":"C3","C7":"C5"}


def prepare(arg):
    target,day = arg
    source = locations()[2]/"demand"/day/filenames(day)["route"]
    route = target/filenames(day)["route"]
    mapped = target/"behavior"/(day+".csv.gz")
    count = Counter()
    n = 0
    with source.open("rt",encoding="utf-8") as src, route.open("x",encoding="utf-8") as out, \
            gzip.open(mapped,"xt",encoding="utf-8",newline="") as g:
        writer = csv.writer(g)
        writer.writerow(["sumo_id","from","to","parameter","value"])
        require(next(src)=="<routes>\n","Expected frozen routes")
        out.write('<routes>\n    <vType id="early" vClass="passenger" lcStrategic="1.5"/>\n')
        for line in src:
            if "<vehicle " in line:
                n += 1
                if any(edge in line for edge in SHORT):
                    el = ET.fromstring(line)
                    seq = el[0].get("edges").split()
                    selected = [(a,b) for a,b in zip(seq,seq[1:]) if a in SHORT]
                    if selected:
                        require(el.get("type") is None,"Existing type")
                        line = line.replace("<vehicle ",'<vehicle type="early" ',1)
                        for a,b in selected:
                            count[a] += 1
                            writer.writerow([el.get("id"),a,b,"lcStrategic","1.5"])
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
    (stage/"network").mkdir(parents=True)
    (stage/"trip_data/refined").mkdir(parents=True)
    (stage/"behavior").mkdir()
    for f in (parent/"network").iterdir():
        os.link(f,stage/"network"/f.name)
    with ProcessPoolExecutor(max_workers=10) as pool:
        counts = dict(pool.map(prepare,[(stage,d) for d in DAYS]))
    write_json(stage/"behavior/changes.json",dict(parent=PARENT[name],rollback=PARENT[name],
               basis="B0 repeated wrongLane, C3 simultaneous wrong-lane stops and upstream spillback",
               lengths_m={"-975401570#0":5.04,"975401566#1":14.59,"975415114#0":15.79},
               rule="lcStrategic=1.5 only for trips continuing from these edges. Other defaults unchanged.",
               risk="earlier lane changes elsewhere along those trips",counts=counts))
    seal(stage,parent=PARENT[name],parent_manifest=sha(parent/"manifest.json"),revision=name)
    publish_dir(stage,path)
    print(name,{d:c["vehicles"] for d,c in counts.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=PARENT)
    with mutex("strategy"):
        build(parser.parse_args().name)
