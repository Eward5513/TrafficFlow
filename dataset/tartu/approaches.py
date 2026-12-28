"""Import only measured external speed changes from PlainXML, preserving original junctions."""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET

from experiment_archive import read, sha
from .common import part,write_json
from .scan import require
from .simulation import DAYS,filenames,locations,mutex,publish_dir,seal,verify
from .strategy import SHORT
from .variant import census,comparison,elements


def speeds(net,roads):
    return {el.get("id"):{lane.get("id"):(lane.get("speed"),lane.get("length"))
                          for lane in el.findall("lane")} for el in elements(net)
            if el.tag=="edge" and el.get("id") in roads}


def impact(arg):
    route,extra = arg
    values = []
    with route.open(encoding="utf-8") as f:
        for line in f:
            if "<vehicle " in line and any(e in line for e in extra):
                seq = line.split('edges="')[1].split('"')[0].split()
                change = sum(extra.get(k,0) for k in seq)
                if change:
                    values.append(change)
    return dict(affected=len(values),seconds_sum=sum(values),maximum=max(values,default=0))


def build(name):
    _,project,base = locations()
    target = base/"variants"/name
    if target.exists():
        verify(target)
        return
    parent = base/"variants"/"C8"
    verify(parent)
    stage = part(target)
    net = stage/"network"
    for sub in ("network","trip_data/refined","edits"):
        (stage/sub).mkdir(parents=True)
        for f in (parent/sub).iterdir():
            if f.name!="osm.net.xml":
                os.link(f,stage/sub/f.name)
    source = parent/"network/osm.net.xml"
    batch = read(base/"batch.json")
    patch = base/"conversions/short"
    require((patch/"exit_code").read_text().strip()=="0" and
            read(project/"source.json")["network_sha256"] in (patch/"start.log").read_text(),"Conversion")
    if not (patch/"receipt.json").exists():
        seal(patch,tool=batch["tools"]["netconvert"],run_code=(patch/"start.log").read_text().splitlines()[1])
    verify(patch)
    for file in ("short.edg.xml","command.txt","netconvert.log"):
        shutil.copyfile(patch/file,net/("local_"+file))
    orig = speeds(source,SHORT)
    compiled = speeds(patch/"output.net.xml",SHORT)
    plain = speeds(base/"conversions/roundtrip/output.net.xml",SHORT)
    update,extra = {},{}
    require(orig.keys()==compiled.keys()==SHORT,"Target edges")
    for road,lanes in orig.items():
        for key,(old,length) in lanes.items():
            value = compiled[road][key][0]
            require(old==plain[road][key][0]=="22.22" and value=="8.33" and float(length)<16,
                    "Unexpected approach")
            update[key] = value
            extra[road] = float(length)*(1/float(value)-1/float(old))
    # No regenerated internal geometry, priorities, permissions or junction requests.
    dest = net/"osm.net.xml"
    with source.open("rb") as src,dest.open("xb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>' + b"\n")
        f.write(next(line for line in src if line.startswith(b"<net ")))
        for el in elements(source):
            if el.tag=="edge" and el.get("id") in SHORT:
                for lane in el.findall("lane"):
                    lane.set("speed",update[lane.get("id")])
            f.write(ET.tostring(el,encoding="utf-8")+b"\n")
        f.write(b"</net>\n")
    diff = comparison(census(source),census(dest))
    require(diff["external_fields"]=={"lane.speed":6} and
            diff["changed_keys"]==[("edge",e) for e in sorted(SHORT)],"Unrelated change")
    with ProcessPoolExecutor(max_workers=10) as pool:
        impacts = dict(zip(DAYS,pool.map(impact,[(stage/filenames(d)["route"],extra) for d in DAYS]),strict=True))
    write_json(net/"speed_changes.json",dict(parent="C8",rollback="C8",diff=diff,old=orig,limits=update,
               basis="B0 repeated wrongLane on short links. C6 simultaneous wrongLane at t58327 on June 7.",
               risk="New upstream queue, induced traversal delay and braking. Simulation policy, not posted limits.",
               free_flow_increase_s=extra,impacts=impacts))
    seal(stage,parent="C8",parent_manifest=sha(parent/"manifest.json"),revision=name,
         conversion_manifest=sha(patch/"manifest.json"))
    publish_dir(stage,target)
    print(name,extra,impacts,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=["C10"])
    with mutex("approaches"):
        build(parser.parse_args().name)
