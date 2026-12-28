"""Keep C8 traffic except for constrained movement classes at insertion."""
import argparse
import csv
import gzip
import os
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET

from experiment_archive import sha
from .common import part,write_json
from .scan import require
from .simulation import DAYS,filenames,locations,mutex,publish_dir,seal,verify

# All entries are checked against the parent net. Do not select by day or ID.
FIRST = {"-975401570#1","975401566#1","996545975"}


def movement(seq):
    if len(seq)>=3 and seq[:2]==["-975401570#1","-975401570#0"]:
        return seq[:3]
    if len(seq)>=2 and seq[0] in FIRST-{"-975401570#1"}:
        return seq[:2]
    return []


def select(seq,turns):
    prefix = movement(seq)
    if not prefix:
        return "free"
    eligible = None
    for a,b in reversed(list(zip(prefix,prefix[1:]))):
        eligible = {x for x,y in turns[a,b] if eligible is None or y in eligible}
        require(eligible,"No direct passenger lane "+str(prefix))
    return next(iter(eligible)) if len(eligible)==1 else "allowed"


def lane_pairs(parent):
    pairs = {}
    with (parent/"connections.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["passenger"]=="1" and row["from"] in FIRST|{"-975401570#0"}:
                pairs.setdefault((row["from"],row["to"]),set()).add((row["fromLane"],row["toLane"]))
    return pairs


def one(arg):
    stage,source,day,turns = arg
    route = stage/filenames(day)["route"]
    count = 0
    with source.open(encoding="utf-8") as src,route.open("x",encoding="utf-8") as out, \
            gzip.open(stage/"insertion"/(day+".csv.gz"),"xt",encoding="utf-8",newline="") as g:
        w = csv.writer(g)
        w.writerow(["sumo_id","prefix","from_lane_policy","to_lane_policy"])
        for line in src:
            if any('edges="'+e+' ' in line for e in FIRST):
                el = ET.fromstring(line)
                seq = el[0].get("edges").split()
                new = select(seq,turns)
                if new!="free":
                    require(el.get("departLane")=="free","Unexpected policy")
                    line = line.replace('departLane="free"','departLane="'+new+'"')
                    w.writerow([el.get("id")," ".join(movement(seq)),"free",new])
                    count += 1
            out.write(line)
    return day,dict(count=count,source=sha(source),sha256=sha(route))


def build(name):
    _,_,base = locations()
    target = base/"variants"/name
    if target.exists():
        verify(target)
        return
    parent = base/"variants/C8"
    verify(parent)
    stage = part(target)
    for sub in ("network","edits"):
        (stage/sub).mkdir(parents=True)
        for f in (parent/sub).iterdir():
            os.link(f,stage/sub/f.name)
    (stage/"trip_data/refined").mkdir(parents=True)
    (stage/"insertion").mkdir()
    graph = base/"variants/C3"
    verify(graph)
    require(sha(graph/"network/osm.net.xml")==sha(stage/"network/osm.net.xml"),"Wrong lane catalog")
    turns = lane_pairs(graph)
    with ProcessPoolExecutor(max_workers=10) as pool:
        counts = dict(pool.map(one,[(stage,parent/filenames(d)["route"],d,turns) for d in DAYS]))
    write_json(stage/"insertion/changes.json",dict(parent="C8",rollback="C8",counts=counts,
               reason="B0 repeated first or second link wrongLane, e.g. June 1 insertion 23180 and halt 23185",
               risk="queue before insertion",rule="reverse unique lane chain or allowed if multiple"))
    seal(stage,parent="C8",parent_manifest=sha(parent/"manifest.json"),revision=name)
    publish_dir(stage,target)
    print({k:v["count"] for k,v in counts.items()},flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=["C11"])
    with mutex("entry"):
        build(parser.parse_args().name)
