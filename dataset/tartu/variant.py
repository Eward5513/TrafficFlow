"""Apply only complete netconvert elements changed by a local PlainXML patch."""
import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from experiment_archive import read, sha
from .common import part, write_json
from .network import connections, read_net
from .scan import require
from .simulation import HOT, locations, mutex, publish_dir, seal, verify

PLANS = {
    "C1": ("priority_stop", "Stop minor streams before merging. Risk of extra side-road queues."),
    "C2": ("traffic_light", "Separate merging streams in time. Risk of queueing across the median."),
    "C3": ("traffic_light-sync", "C2 spillback at 330036700. Coordinate both nodes, drain each direction before reversal. Extra red time."),
    "C4": ("allway_stop-both", "Separate conflicts using stop order on both sides. Risk of main-road delays."),
    "C5": ("traffic_light-clear", "C3 noon lock with -29980955 to 29980955 reversals. Drain return before serving side road. Longer cycle."),
}
NODE = "8538627061"


def elements(net):
    src = ET.iterparse(net, events=("start","end"))
    _, root = next(src)
    depth = 0
    for event, el in src:
        depth += 1 if event=="start" else -1
        if depth==0:
            el.tail = None
            yield el
            root.clear()


def key(el):
    if el.tag=="connection":
        return (el.tag, *(el.get(k) for k in ("from","fromLane","to","toLane")))
    if el.tag=="tlLogic":
        return (el.tag,el.get("id"),el.get("programID"))
    if el.tag=="roundabout":
        return (el.tag," ".join(sorted(el.get("edges").split())))
    return (el.tag,el.get("id",""))


def semantic(el):
    return (el.tag,sorted(el.attrib.items()),[semantic(c) for c in el])


def signature(el):
    return hashlib.sha256(repr(semantic(el)).encode()).digest()


def census(path):
    sig, attributes = {}, {}
    for el in elements(path):
        k = key(el)
        require(k not in sig,"Nonunique net key "+str(k))
        sig[k] = signature(el)
        if el.tag=="edge" and not el.get("function"):
            attributes[k] = [el.get(a) for a in ("from","to","priority")] + [len(el.findall("lane"))]
            for lane in el.findall("lane"):
                attributes["lane",lane.get("id")] = [lane.get(a) for a in
                    ("length","speed","allow","disallow","shape")]
        if el.tag=="connection" and not el.get("from").startswith(":"):
            attributes[k] = [el.get(a) for a in ("dir","state","tl","linkIndex","via")]
        if el.tag=="junction" and not el.get("id").startswith(":"):
            attributes[k] = [el.get(a) for a in ("x","y","type")]
    return sig, attributes


def delta(a,b):
    return {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}


def counts(keys):
    return Counter(k[0]+(".internal" if k[1].startswith(":") else "") for k in keys)


def comparison(before,after):
    a,x = before
    b,y = after
    fields = dict(edge=["from","to","priority","lanes"],lane=["length","speed","allow","disallow","shape"],
                  connection=["dir","state","tl","linkIndex","via"],junction=["x","y","type"])
    changes = Counter()
    for k in x.keys()&y.keys():
        for label,l,r in zip(fields[k[0]],x[k],y[k],strict=True):
            if l!=r:
                changes[k[0]+"."+label] += 1
    return dict(added=counts(b.keys()-a.keys()),removed=counts(a.keys()-b.keys()),
                changed=counts(delta(a,b) & a.keys() & b.keys()),external_fields=changes,
                location_same=a["location",""]==b["location",""],changed_keys=sorted(delta(a,b)))


def apply(source, base, candidate, dest):
    before = census(source)
    plain = census(base)
    report = comparison(before,plain)
    print("Roundtrip", {k:v for k,v in report.items() if k!="changed_keys"},flush=True)
    ref = plain[0]
    new = census(candidate)[0]
    edits = delta(ref,new)
    require(edits and edits<=new.keys(),"Review deletions or no patch")
    for k in edits:
        require(before[0].get(k)==ref.get(k),"Ambiguous roundtrip: "+str(k))
    insert = {}
    replace = {}
    for el in elements(candidate):
        k = key(el)
        if k not in edits:
            continue
        require(any(el.get("id")==node or el.get("id","").startswith(":"+node+"_") or
                el.get("via","").startswith(":"+node+"_") or el.get("from","").startswith(":"+node+"_")
                    for node in HOT),
                "Offsite delta "+str(k))
        if k in ref:
            replace[k] = el
        else:
            insert.setdefault(k[0],[]).append(el)
    with dest.open("xb") as f, source.open("rb") as src:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>' + b"\n")
        f.write(next(line for line in src if line.startswith(b"<net ")))
        for el in elements(source):
            for entry in insert.pop(el.tag,[]) + [replace.pop(key(el),el)]:
                f.write(ET.tostring(entry,encoding="utf-8")+b"\n")
        f.write(b"</net>\n")
    require(not insert and not replace,"Missing XML section")
    final = census(dest)
    require(delta(before[0],final[0])==edits and all(final[0][k]==new[k] for k in edits),
            "Unauthorised net change")
    turns = lambda s:{k for k in s if k[0]=="connection" and not k[1].startswith(":")}
    require(turns(before[0])==turns(final[0]),"Turn set")
    return report,comparison(before,final)


def build(rev):
    raw,project,root = locations()
    kind,reason = PLANS[rev]
    target = root/"variants"/rev
    if target.exists():
        verify(target)
        return
    stage = part(target)
    out = stage/"network"
    out.mkdir(parents=True)
    batch = read(root/"batch.json")
    original = Path(batch["net"])
    require(sha(original)==read(project/"source.json")["network_sha256"],"Source changed")
    inputs = []
    for name in ("roundtrip",kind):
        folder = root/"conversions"/name
        require((folder/"exit_code").read_text().strip()=="0" and
                sha(original) in (folder/"start.log").read_text(),"Conversion failure")
        if not (folder/"receipt.json").exists():
            seal(folder,tool=batch["tools"]["netconvert"],run_code=(folder/"start.log").read_text().splitlines()[1])
        verify(folder)
        inputs.append(sha(folder/"manifest.json"))
    base = root/"conversions/roundtrip/output.net.xml"
    folder = root/"conversions"/kind
    for name in ("hotspot.nod.xml","command.txt","netconvert.log"):
        shutil.copyfile(folder/name,out/name)
    if (folder/"sync.tll.xml").exists():
        shutil.copyfile(folder/"sync.tll.xml",out/"sync.tll.xml")
    net = out/"osm.net.xml"
    rt, diff = apply(original,base,folder/"output.net.xml",net)
    write_json(out/"roundtrip.json",rt)
    nodes = sorted(HOT) if rev in {"C3","C4","C5"} else [NODE]
    if rev in {"C3","C5"}:
        signals = {el.get("id"):el for el in elements(net) if el.tag=="tlLogic" and el.get("id") in HOT}
        junctions = {el.get("id"):el for el in elements(net) if el.tag=="junction" and el.get("id") in HOT}
        timeline = {}
        for node in nodes:
            requests = junctions[node].findall("request")
            states = []
            for phase in signals[node].findall("phase"):
                state = phase.get("state")
                require(len(state)==len(requests) and set(state)<=set("Gyr"),"Unexpected signal")
                active = [i for i,c in enumerate(state) if c=="G"]
                require(all(requests[i].get("foes")[::-1][j]=="0" for i in active for j in active),
                        "Conflicting protected movements")
                states.extend([state]*int(phase.get("duration")))
            timeline[node] = states
        for a,b in zip(timeline["330036700"],timeline[NODE],strict=True):
            require((a[7]=="r" or b[10:13]=="GGG") and
                    (b[1]==b[6]=="r" or a[3:6]=="GGG"),"Median outlet not green")
        if rev=="C5":
            require(sum(a[3:6]=="GGG" and b[10:]=="GGG" for a,b in zip(timeline["330036700"],
                        timeline[NODE]))==10,"Reversal clearance")
        write_json(out/"signal_seconds.json",timeline)
    write_json(out/"changes.json",dict(parent="B0",reason=reason,nodes=nodes,
               cause="06-05 from step 25844 stopped merging into 919352324_1 despite space",
               identity="All external edges, junction IDs, lane IDs, turns, ODs and routes unchanged",
               rollback="B0",diff=diff))
    graph = read_net(net)
    checked = connections(stage,graph)
    require(all(v["declared"]==v["resolved"] for v in checked.values()),"Broken via")
    seal(stage,parent="B0",revision=rev,conversion_manifests=inputs,network=graph[-1],original=sha(original))
    publish_dir(stage,target)
    print(rev,sha(target/"manifest.json"),sha(target/"network/osm.net.xml"),diff["changed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("revision",choices=list(PLANS))
    with mutex("variant"):
        build(parser.parse_args().revision)
