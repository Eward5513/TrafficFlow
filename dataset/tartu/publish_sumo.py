"""Atomic CPU2 delivery of one coherent Tartu version and independent audit receipt."""
import argparse
import csv
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

from data_root import result_component
from experiment_archive import read, safe, sha
from .common import context, now, part, write_json
from .run_sumo import attempt_for
from .scan import require
from .simulation import DAYS, filenames, locations, mutex, publish_dir, seal, verify

SUMS = "planned inserted arrived running waiting collisions emergency teleports unique repeats diversions".split()
ZONES = ["all","core","upstream","other"]


def checksum(path):
    require(path.is_file() and path.resolve()==path and not path.is_symlink(),"Unsafe file "+str(path))
    st = path.stat()
    digest = sha(path)
    after = path.stat()
    require((st.st_ino,st.st_size,st.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns),
            "Changed file "+str(path))
    return dict(bytes=st.st_size,sha256=digest)


def inventory(root):
    paths = sorted(root.rglob("*"))
    require(not any(p.is_symlink() for p in paths),"Symlink in inventory")
    files = [p for p in paths if not p.is_dir() and p not in (root/"manifest.json",root/"receipt.json")]
    # Hard links share data. Rehash distinct inodes, bind every relative path separately.
    indexed = {}
    refs = {}
    for p in files:
        st = p.stat()
        key = st.st_dev,st.st_ino
        indexed[key] = p
        refs[str(p.relative_to(root))] = key
    with ThreadPoolExecutor(max_workers=10) as pool:
        hashes = dict(zip(indexed,pool.map(checksum,indexed.values()),strict=True))
    return {path:hashes[key] for path,key in refs.items()}


def finish(folder,meta):
    manifest = folder/"manifest.json"
    receipt = folder/"receipt.json"
    files = inventory(folder)
    if not manifest.exists():
        write_json(manifest,dict(**context(),**meta,files=files))
    body = read(manifest)
    require(body["files"]==files and all(body[k]==v for k,v in meta.items()),"Prior delivery differs")
    if not receipt.exists():
        require(inventory(folder)==files,"Readback failed")
        write_json(receipt,dict(status="verified",verified=now(),sha256=sha(manifest),files=len(files),
                   bytes=sum(f["bytes"] for f in files.values()),version_id=meta["version_id"],
                   fcd_complete=meta["fcd_complete"],traffic_quality=meta["traffic_quality"],
                   low_teleport_met=meta["low_teleport_met"]))
    rec = read(receipt)
    require(rec["status"]=="verified" and rec["sha256"]==sha(manifest),"Receipt mismatch")
    return rec


def link(src,dst):
    require(src.is_file() and src==src.resolve() and not src.is_symlink(),"Source "+str(src))
    dst.parent.mkdir(parents=True,exist_ok=True)
    os.link(src,dst)


def table(out,records):
    with out.open("x",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def totals(group):
    result = {k:sum(r[k] for r in group) for k in SUMS}
    result["days"] = len(group)
    result["worst_count"] = max(r["teleports"] for r in group)
    result["worst_rate"] = max(r["per_10k"] for r in group)
    result["per_10k"] = 10000*result["teleports"]/result["inserted"]
    result["per_10k_planned"] = 10000*result["teleports"]/result["planned"]
    result["reasons"] = sum((Counter(r["reasons"]) for r in group),Counter())
    result["zones"] = {}
    for zone in ZONES:
        numerator = sum(r["zones"][zone]["absolute"] for r in group)
        denominator = sum(r["zones"][zone]["reference"] for r in group)
        result["zones"][zone] = dict(absolute=numerator,reference=denominator,
                                    relative=numerator/denominator if denominator else None)
    return result


def compare(root):
    results = {}
    for path in sorted((root/"quality").glob("*/2023_*/quality.json")):
        name,day = path.parent.parent.name,path.parent.name
        obj = read(path)
        require(obj["day"]==day and obj["name"]==name,"Date identity")
        results.setdefault(name,{})[day] = obj
    if "C8" in results and len(results["C8"])==4:
        # Six C3 dates never use a reversed fragment. Only compare if byte-identical.
        for day in DAYS:
            if day not in results["C8"] and day in results["C3"]:
                r = results["C3"][day]
                parent = root/"variants/C8"
                require(sha(parent/filenames(day)["route"])==r["inputs"]["route"] and
                        sha(parent/"network/osm.net.xml")==r["inputs"]["network"],"Unpaired reuse")
                results["C8"][day] = r
    return results


def row(cohort,r):
    item = dict(candidate=cohort,source=r["name"],day=r["day"],code=r["code"],
                network=r["inputs"]["network"],config=r["config_sha256"],
                **{k:r[k] for k in SUMS+["loaded","other_terminations","unchanged_routes","changed_OD",
                                      "per_10k","per_10k_planned"]})
    for key in ["jam","yield","wrongLane","collision"]:
        item[key] = r["reasons"].get(key,0)
    for k in ["depart_last_900","earlier","on_network_over_3600","plan_over_3600"]:
        item[k] = r["day_end"].get(k,0)
    for k in ["departDelay","duration","waitingTime","timeLoss","core_waitingTime","core_timeLoss"]:
        for stat in ["median","p95","p99","max"]:
            item[k+"_"+stat] = r["distributions"][k][stat]
    for k in ZONES:
        item["relative_"+k] = r["zones"][k].get("relative")
    item.update({"peak_"+k:v for k,v in r["peak_hours"].items()})
    entry = r["entry_policies"] if r["revision"] in {"C11","C12","C13"} else {}
    item.update(unchanged_share=r["unchanged_routes"]/r["planned"],
                equivalent=0,equivalent_share=0,diversion_share=r["diversions"]/r["planned"],
                insertion_changes=sum(entry.values()),od_displacement_m=0,
                running_peak=r["peak"]["running"],waiting_peak=r["peak"]["waiting"],
                halting_peak=r["peak"]["halting"])
    for k in ("departDelay","duration","waitingTime","timeLoss"):
        item[k+"_over_600"] = r["day_end"].get(k+"_over_600",0)
    return item


def export_day(root,stage,version,name,day,r,base):
    run = attempt_for(root,name,day)
    demand = root/"demand"/day
    quality = root/"quality"/name/day
    qc = root/"frames"/name/day
    packed = root/"compressed"/name/day
    raw = run/"fcd_data"/day
    cfg = run/"fcd_configs"/(day+".sumocfg")
    result = read(qc/"result.json")
    request = read(run/"request.json")
    for folder in (demand,run,quality,qc,packed):
        require(read(folder/"receipt.json")["sha256"]==sha(folder/"manifest.json"),"Receipt "+str(folder))
    require(result["verified"] and result["run_sha256"]==sha(run/"manifest.json")
            and result["inputs"]==request["identity"]==r["inputs"] and result["counts"]["frames"]==86400
            and result["counts"]["unique"]==r["inserted"] and r["statistics_end"]==86400
            and r["exit"]["exit_code"]==0 and sha(cfg)==r["config_sha256"],"Daily QC")
    require(result["digest"]==read(packed/"manifest.json")["digest"] and
            read(qc/"manifest.json")["quality_sha256"]==sha(quality/"manifest.json") and
            read(quality/"manifest.json")["run_sha256"]==result["run_sha256"],"QC chain")
    dest = stage/"fcd_data"/day
    spec = filenames(day)
    for k in ("mapping","plan"):
        link(demand/spec[k],stage/spec[k])
    link(run/spec["route"],stage/spec["route"])
    link(demand/spec["route"],stage/"trip_data/original"/Path(spec["route"]).name)
    link(cfg,stage/"fcd_configs"/cfg.name)
    for file in ("process.json","exit.json","request.json","heartbeat.jsonl"):
        link(run/file,stage/"fcd_configs"/"execution"/day/file)
    for f in raw.iterdir():
        link(f,dest/f.name)
    for tag in ("summary","statistics","tripinfo","vehroute","fcd"):
        file = f"{tag}_{day}.xml.gz"
        link((packed if tag=="fcd" else quality)/file,dest/file)
    for file in ("undeparted.json","quality.json","events.json"):
        link(quality/file,dest/file)
    conf = stage/"fcd_configs"/cfg.name
    for group in ET.parse(conf).getroot():
        for el in group:
            value = el.get("value")
            if "/" in value:
                file = (conf.parent/value).resolve()
                require(not Path(value).is_absolute() and file.is_relative_to(stage) and file.is_file(),
                        "Relocated configuration")
    info = dict(day=day,status="SUCCESS",exit_code=0,statistics_end=86400,run=name,
                attempt=str(run),config=str(version/"fcd_configs"/cfg.name),
                data=str(version/"fcd_data"/day),source_mapping=str(version/spec["mapping"]),
                mapping_rows=r["planned"],mapping_sha256=sha(stage/spec["mapping"]),
                route=str(version/spec["route"]),config_sha256=sha(cfg),execution_code=r["code"],
                run_sha256=result["run_sha256"],quality_sha256=sha(quality/"manifest.json"),
                frames_sha256=sha(qc/"manifest.json"),inputs=result["inputs"],
                fcd=str(version/"fcd_data"/day/("fcd_"+day+".xml.gz")),digest=result["digest"],
                counts=result["counts"],traffic={k:r[k] for k in SUMS},B0_teleports=base["teleports"],
                traffic_quality="see quality.json and events.json",within_daily_goal=r["per_10k"]<=1,
                fcd_complete=True)
    write_json(dest/"day_result.json",info)
    return info


def bind_manifest(folder,record):
    for key,meta in record.items():
        path = folder/key
        if path.name!="receipt.json" or not path.with_name("manifest.json").exists():
            continue
        receipt = read(path)
        doc = path.with_name("manifest.json")
        prefix = str(path.parent.relative_to(folder))+"/"
        require(receipt["status"]=="verified" and receipt["sha256"]==record[prefix+"manifest.json"]["sha256"],
                "Broken dependency "+key)
        for file,expected in read(doc)["files"].items():
            require(record[prefix+file]==expected,"Changed after stage "+prefix+file)


def package(name,verdict,decision):
    _,project,root = locations()
    group = compare(root)
    require(set(group[name])==set(group["B0"])==set(DAYS),"Missing day")
    final = [group[name][d] for d in DAYS]
    paired = [group["B0"][d] for d in DAYS]
    require(len({(r["revision"],r["inputs"]["network"],r["code"]) for r in final})==1,"Multiple versions")
    revision = final[0]["revision"]
    patch = root/"variants"/result_component(revision)
    verify(patch)
    net = patch/"network/osm.net.xml"
    batch = read(root/"batch.json")
    require(sha(net)==final[0]["inputs"]["network"] and
            sha(Path(batch["catalog"]))==batch["source_sha256"],"Drift")
    selected = totals(final)
    require(selected["planned"]==908150 and selected["inserted"]+selected["waiting"]==908150,
            "Incomplete delivery")
    low = selected["per_10k"]<=.5 and selected["worst_rate"]<=1
    version_id = "_".join([root.name,revision,name,final[0]["code"][:10],sha(net)[:12]])
    version = safe(project,"simulation_data/versions/"+version_id)
    versions = version.parent
    versions.mkdir(parents=True,exist_ok=True)
    require(versions.stat().st_dev==root.stat().st_dev,"Different storage")
    common = dict(version_id=version_id,dates=DAYS,simulation=name,revision=revision,
                  FCD_ROOT=str(version/"fcd_data"),NET_FILE=str(version/"network/osm.net.xml"),
                  ID_MAP_ROOT=str(version/"trip_data/id_map"),net_sha256=sha(net),
                  batch_input_sha256=sha(root/"batch.json"),static_manifest=batch["static_manifest"],
                  demand="Published Tartu CSV routes with estimated departures, re-simulated on CPU2",
                  traffic_quality=verdict,decision=decision,low_teleport_met=low,fcd_complete=True,
                  totals=selected,B0=totals(paired),simulation_code=final[0]["code"])
    if not version.exists():
        stage = part(version)
        stage.mkdir()
        for sub in ("network","edits","insertion","behavior"):
            if not (patch/sub).exists():
                continue
            for src in (patch/sub).iterdir():
                dest = stage/sub if sub=="network" else stage/"trip_data"/sub
                link(src,dest/src.name)
        for src in (root/"demand/method").glob("*.json"):
            link(src,stage/"trip_data/method"/src.name)
        days = [export_day(root,stage,version,name,r["day"],r,b) for r,b in zip(final,paired,strict=True)]
        require(len(list((stage/"network").glob("*.net.xml")))==1 and
                sum(d["counts"]["frames"] for d in days)==864000,"Data coverage")
        details = dict(**common,days=days,tools=batch["tools"],audit=str(root),
                       format="SUMO fcd-export XML and byte-identical gzip, 1 s, metres and m/s",
                       statistics="1.4 native summary + console, see statistics source and undeparted.json",
                       config="Resolve paths from .sumocfg. Copy into a fresh isolated output tree for replay.")
        finish(stage,details)
        manifest = read(stage/"manifest.json")
        for d in days:
            data = "fcd_data/"+d["day"]+"/fcd_"+d["day"]+".xml"
            for ext,prefix in [("","xml_"),(".gz","")]:
                require(manifest["files"][data+ext]=={k:d["digest"][prefix+k] for k in ("bytes","sha256")},
                        "Released FCD digest")
        publish_dir(stage,version)
    release = finish(version,common)
    print("Release",version,release,flush=True)
    return common,version,group


def close(name,verdict,decision):
    raw,project,root = locations()
    require((root/"queues/receipt.json").exists(),"No probe review")
    for folder in (root/"conversions").iterdir():
        if not (folder/"receipt.json").is_file():
            require((folder/"exit_code").read_text().strip()=="0","Check conversion")
            seal(folder,run_code=(folder/"start.log").read_text().splitlines()[1],purpose="signal index inspection")
    counts = Counter()
    interrupted = []
    for daily in sorted((root/"runs").glob("*/*")):
        key,day = daily.parent.name,daily.name
        # A killed controller may leave an unsealed attempt. Its child inherits this
        # lock until exit. Keep such attempts as evidence, never count them as days.
        with mutex(key+"_"+day):
            folder = attempt_for(root,key,day)
            require(folder is not None and read(folder/"exit.json")["exit_code"]==0,
                    "Unsettled run "+str(daily))
            for old in sorted(daily.iterdir()):
                if old!=folder:
                    require(old.is_dir() and old.name<folder.name and not (old/"receipt.json").exists(),
                            "Unresolved attempt "+str(old))
                    interrupted.append(str(old.relative_to(root)))
            if not key.startswith("probe_"):
                qc = read(root/"quality"/key/day/"manifest.json")
                require(qc["run_sha256"]==sha(folder/"manifest.json"),"Stale QC "+str(folder))
            counts[key] += 1
    require(counts["B0"]==counts[name]==10 and sum(v for k,v in counts.items() if k.startswith("probe_"))==11,
            "Job counts")
    paired = root/"paired"/name
    verify(paired)
    for run,days in read(paired/"days.json").items():
        require(set(days)==set(DAYS) and all(rec["quality_sha256"]==
                sha(root/"quality"/run/d/"manifest.json") for d,rec in days.items()),"Pairing drift")
    for run in counts:
        if run.startswith("probe_"):
            continue
        sample = next((root/"quality"/run).glob("2023_*/quality.json"))
        if read(sample)["inputs"]["fcd"]:
            verify(root/"safety"/run)
            for d in DAYS:
                require(read(root/"frames"/run/d/"result.json")["verified"] and
                        read(root/"safety"/run/(d+".json"))["raw_manifest"]==
                        sha(attempt_for(root,run,d)/"manifest.json"),"FCD evidence")
    bind_manifest(root,inventory(root))
    common,version,group = package(name,verdict,decision)
    reports = root/"comparison"
    if not reports.exists():
        temp = part(reports)
        temp.mkdir()
        table(temp/"daily.csv",[row(k,days[d]) for k,days in sorted(group.items()) for d in sorted(days)])
        write_json(temp/"summary.json",{k:totals(days.values()) for k,days in sorted(group.items())})
        write_json(temp/"decision.json",dict(**common,job_counts=counts,
                   reuse="C8 uses C3 only where the network and input bytes are identical",
                   diagnostic_source="quality/<run>/<date>/quality.json, events.json, queues and native summary"))
        seal(temp,release=sha(version/"manifest.json"),paired=sha(paired/"manifest.json"))
        publish_dir(temp,reports)
    require(verify(reports)["release"]==sha(version/"manifest.json"),"Selection drift")
    meta = dict(**common,job_counts=counts,unsealed_prior_attempts=interrupted,
                official_manifest=str(version/"manifest.json"),
                official_sha256=sha(version/"manifest.json"),official_receipt_sha256=sha(version/"receipt.json"),
                comparison_sha256=sha(reports/"manifest.json"))
    receipt = finish(root,meta)
    print("Audit",root,receipt,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--traffic-quality",required=True)
    parser.add_argument("--decision",required=True)
    args = parser.parse_args()
    with mutex("publication"):
        close(result_component(args.name),args.traffic_quality,args.decision)
