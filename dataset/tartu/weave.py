"""Apply only netconvert's signal change to the two-stream merge. Preserve geometry."""
import os
import shutil
from xml.etree import ElementTree as ET

from experiment_archive import read, sha
from .common import part,write_json
from .scan import require
from .simulation import locations,mutex,publish_dir,seal,verify
from .variant import census,comparison,elements,key,signature

NODE = "3037609364"


def parts(net):
    return {key(el):el for el in elements(net) if el.get("id")==NODE or
            el.get("via","").startswith(":"+NODE+"_")}


def build():
    _,project,base = locations()
    target = base/"variants/C12"
    if target.exists():
        verify(target)
        return
    parent = base/"variants/C11"
    verify(parent)
    stage = part(target)
    for sub in ("network","trip_data/refined","edits","insertion"):
        (stage/sub).mkdir(parents=True)
        for f in (parent/sub).iterdir():
            if f.name!="osm.net.xml":
                os.link(f,stage/sub/f.name)
    source = parent/"network/osm.net.xml"
    batch = read(base/"batch.json")
    patch = base/"conversions/weave"
    require((patch/"exit_code").read_text().strip()=="0" and
            read(project/"source.json")["network_sha256"] in (patch/"start.log").read_text(),"Conversion")
    if not (patch/"receipt.json").exists():
        seal(patch,tool=batch["tools"]["netconvert"],run_code=(patch/"start.log").read_text().splitlines()[1])
    verify(patch)
    for file in ("weave.nod.xml","weave.tll.xml","command.txt","netconvert.log"):
        shutil.copyfile(patch/file,stage/"network"/("merge_"+file))
    orig = parts(source)
    raw = parts(base/"conversions/roundtrip/output.net.xml")
    new = parts(patch/"output.net.xml")
    node = "junction",NODE
    # Roundtrip changes outlines independently. Require identical request matrices
    # and identical lane lists before restoring the original outline.
    require(raw[node].get("shape")==new[node].get("shape"),"Patch moved the intersection")
    for group in (raw,new):
        group[node].set("shape",orig[node].get("shape"))
    require(orig.keys()==raw.keys() and len(orig)==3 and
            all(signature(raw[k])==signature(orig[k]) for k in orig),"Unexpected drift")
    require(new[node].get("type")=="traffic_light","No signal")
    signal = new.pop(("tlLogic",NODE,"0"))
    require(new.keys()==orig.keys() and
            [(p.get("duration"),p.get("state")) for p in signal.findall("phase")]==
            [("6","Gr"),("3","yr"),("3","rr"),("14","rG"),("3","ry"),("3","rr")],"Program drift")
    for k in orig:
        if k!=node:
            require(new[k].get("tl")==NODE and new[k].get("linkIndex")==
                    {"299715510#0":"0","299715509":"1"}[new[k].get("from")],"Wrong stream")
    dest = stage/"network/osm.net.xml"
    with source.open("rb") as src,dest.open("xb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>' + b"\n")
        f.write(next(line for line in src if line.startswith(b"<net ")))
        for el in elements(source):
            if el.tag=="tlLogic" and signal is not None:
                f.write(ET.tostring(signal,encoding="utf-8")+b"\n")
                signal = None
            f.write(ET.tostring(new.get(key(el),el),encoding="utf-8")+b"\n")
        f.write(b"</net>\n")
    diff = comparison(census(source),census(dest))
    require(diff["added"]=={"tlLogic":1} and not diff["removed"] and
            diff["changed"]=={"junction":1,"connection":2} and diff["external_fields"]==
            {"connection.state":2,"connection.tl":2,"connection.linkIndex":2,"junction.type":1},
            "Unrelated change")
    write_json(stage/"network/merge.json",dict(parent="C11",rollback="C11",diff=diff,
               basis="F1 June 10 second 48000, both 975415114#0 lanes stopped at 15.79m, opposing weaves",
               approach_peak_hour_counts={"299715509":363,"299715510#0":143},risk="Extra stop/queue upstream",
               program="32 s, 6/14 green, separate 3 s yellows and 3 s all-red"))
    seal(stage,parent="C11",parent_manifest=sha(parent/"manifest.json"),revision="C12",
         conversion_manifest=sha(patch/"manifest.json"))
    publish_dir(stage,target)
    print("C12",diff,flush=True)


if __name__=="__main__":
    with mutex("weave"):
        build()
