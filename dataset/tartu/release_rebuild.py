"""Publish one independently usable rebuilt network, explicit plans and original native outputs."""
import argparse
import csv
import gzip
from contextlib import ExitStack
from pathlib import Path
from xml.etree import ElementTree as ET

from data_root import result_component
from experiment_archive import read, sha
from .common import context, part, write_json
from .publish_sumo import bind_manifest, finish, inventory, link
from .quality import rows
from .rebuild import NET
from .rewire import Graph
from .run_sumo import attempt_for, options
from .scan import require
from .simulation import DAYS, filenames, locations, mutex, publish_dir, verify


def day_files(root,stage,version,name,day):
    run = attempt_for(root,name,day)
    qc = root/"quality"/name/day
    frames = root/"frames"/name/day
    packed = root/"compressed"/name/day
    report = read(qc/"quality.json")
    result = read(frames/"result.json")
    key = read(run/"request.json")["identity"]
    spec = filenames(day)
    source = root/"source"
    cfg = f"fcd_configs/{day}.sumocfg"
    dst = stage/"fcd_data"/day
    for folder in (run,qc,frames,packed):
        require(sha(folder/"manifest.json")==read(folder/"receipt.json")["sha256"],"Receipt "+str(folder))
    require(result["verified"] and result["run_sha256"]==sha(run/"manifest.json")
            and result["inputs"]==key==report["inputs"] and key["fcd"] and key["day"]==day
            and result["digest"]==read(packed/"manifest.json")["digest"]
            and read(packed/"manifest.json")["run_sha256"]==result["run_sha256"]
            and read(frames/"manifest.json")["quality_sha256"]==sha(qc/"manifest.json")
            and read(qc/"manifest.json")["run_sha256"]==result["run_sha256"],"QC dependencies")
    for src in (run/"fcd_data"/day).iterdir():
        link(src,dst/src.name)
    for tag in ("summary","statistics","tripinfo","vehroute","fcd"):
        file = f"{tag}_{day}.xml.gz"
        link((packed if tag=="fcd" else qc)/file,dst/file)
    for label in ("undeparted","events","quality"):
        link(qc/(label+".json"),dst/(label+".json"))
    link(frames/"result.json",dst/"acceptance.json")
    link(run/spec["route"],stage/spec["route"])
    link(run/cfg,stage/cfg)
    for file in ("process.json","exit.json","request.json","heartbeat.jsonl"):
        link(run/file,stage/"fcd_configs/execution"/day/file)
    # Only the retained string IDs, not the original roads, belong in the release.
    mapping = stage/spec["mapping"]
    mapping.parent.mkdir(exist_ok=True,parents=True)
    excluded = {x["id"] for x in report["exclusions"]}
    if not excluded:
        link(source/spec["mapping"],mapping)
    else:
        with gzip.open(source/spec["mapping"],"rt") as src, gzip.open(mapping,"xt") as out:
            w = csv.writer(out)
            for row in csv.reader(src):
                if row[-1] not in excluded:
                    w.writerow(row)
    item = dict(day=day,status="SUCCESS",run=name,attempt=str(run),config=str(version/cfg),
                data=str(version/"fcd_data"/day),route=str(version/spec["route"]),
                source_mapping=str(version/spec["mapping"]),mapping_sha256=sha(mapping),
                mapping_rows=report["planned"],config_sha256=sha(run/cfg),execution_code=report["code"],
                run_sha256=result["run_sha256"],quality_sha256=sha(qc/"manifest.json"),
                frames_sha256=sha(frames/"manifest.json"),inputs=key,
                fcd=str(version/"fcd_data"/day/f"fcd_{day}.xml.gz"),digest=result["digest"],
                counts=result["counts"],statistics_end=report["statistics_end"],exit_code=report["exit"]["exit_code"],
                traffic={k:report[k] for k in ("planned","inserted","arrived","running","waiting","teleports",
                                              "collisions","emergency","per_10k","other_terminations")},
                fcd_complete=True,within_daily_goal=report["per_10k"]<=1)
    write_json(dst/"day_result.json",item)
    return item


def reopen(stage, version, name):
    """Resolve from the actual relocated config. Bind every file to the full streaming checks."""
    graph = Graph(stage/NET,True)
    network = sha(stage/NET)
    require(len(list((stage/"network").glob("*.net.xml")))==1,"Ambiguous network")
    codes = set()
    for day in DAYS:
        dst = stage/"fcd_data"/day
        item = read(dst/"day_result.json")
        key = item["inputs"]
        cfg = stage/"fcd_configs"/(day+".sumocfg")
        requested = read(cfg.parent/"execution"/day/"request.json")
        expected = options(day,True)
        expected["routing"] = {"device.rerouting.probability":"0"}
        settings = {section.tag:{e.tag:e.attrib["value"] for e in section} for section in ET.parse(cfg).getroot()}
        require(settings==expected==key["options"] and sha(cfg)==item["config_sha256"]==requested["config_sha256"]
                and item["exit_code"]==0 and item["statistics_end"]==86400 and item["run"]==name
                and key==requested["identity"]==read(dst/"acceptance.json")["inputs"]==read(dst/"quality.json")["inputs"]
                and key["day"]==day and key["execution"]==item["execution_code"]==requested["code"]
                and key["network"]==network and item["config"]==str(version/"fcd_configs"/cfg.name),
                "Run binding "+day)
        codes.add(key["execution"])
        for group in settings.values():
            for val in group.values():
                if "/" in val:
                    file = (cfg.parent/val).resolve()
                    require(not Path(val).is_absolute() and file.is_relative_to(stage) and file.is_file(),val)
        route = (cfg.parent/settings["input"]["route-files"]).resolve()
        require(sha(route)==key["route"] and (cfg.parent/settings["input"]["net-file"]).resolve()==stage/NET,
                "Inputs "+day)
        paths = [(route,"routes"),(dst/f"vehroute_{day}.xml","routes"),(dst/f"tripinfo_{day}.xml","tripinfos"),
                 (dst/f"summary_full_{day}.xml","summary"),(dst/f"fcd_{day}.xml","fcd-export"),
                 (dst/f"fcd_{day}.xml.gz","fcd-export")]
        for file,tag in paths:
            with (gzip.open(file,"rb") if file.suffix==".gz" else file.open("rb")) as f:
                require(next(ET.iterparse(f,events=("start",)))[1].tag==tag,str(file))
        mapping = stage/filenames(day)["mapping"]
        require(sha(mapping)==item["mapping_sha256"],"Identity file "+day)
        with gzip.open(mapping,"rt") as f:
            mapped,original = set(),set()
            for row in csv.DictReader(f):
                i = row["sumo_id"]
                old = row["original_vehicle_id"]
                require(row["date"]==day and i and old and i not in mapped and old not in original,
                        "Duplicate or invalid identity "+day)
                mapped.add(i)
                original.add(old)
        # The identity CSV is in source order. SUMO plans are stably sorted
        # by estimated departure, already checked against the frozen estimates.
        remaining = mapped.copy()
        last = -1
        for vehicle in rows(route,"vehicle"):
            i = vehicle.get("id")
            depart = int(vehicle.get("depart"))
            require(i in remaining and 0<=depart<86400 and last<=depart, "Unexpected plan "+str(i))
            remaining.remove(i)
            last = depart
        require(not remaining and len(mapped)==item["mapping_rows"]==item["counts"]["unique"]
                and item["counts"]["frames"]==86400 and item["counts"]["errors"]==0
                and read(dst/"undeparted.json")["waiting"]==[], "Vehicle coverage "+day)
    require(len(codes)==1,"Mixed simulator code")
    return graph.summary


def verify_release(path,meta):
    body,receipt = read(path/"manifest.json"),read(path/"receipt.json")
    require(receipt["status"]=="verified" and sha(path/"manifest.json")==receipt["sha256"]
            and all(body[k]==v for k,v in meta.items()) and body["files"]==inventory(path)
            and len(body["files"])==receipt["files"]
            and sum(f["bytes"] for f in body["files"].values())==receipt["bytes"], "Verification "+str(path))
    return body


def originals(root,name,files,stage,catalog):
    for day in DAYS:
        run = attempt_for(root,name,day)
        d = str(run.relative_to(root))
        item = read(stage/"fcd_data"/day/"day_result.json")
        prefix = f"fcd_data/{day}/"
        for label,src in [("fcd",d+"/"+prefix),("tripinfo",d+"/"+prefix),("vehroute",d+"/"+prefix),
                          ("summary_full",d+"/"+prefix)]:
            key = f"{label}_{day}.xml"
            require(files[src+key]==catalog[prefix+key],"Original changed "+key)
        for ext,tag in ((".xml","xml_"),(".xml.gz","")):
            require(catalog[prefix+"fcd_"+day+ext]==
                    {k:item["digest"][tag+k] for k in ("bytes","sha256")},"FCD binding "+day)


def deliver(name, verdict, decision):
    _,project,root = locations()
    batch = read(root/"batch.json")
    require(batch["task"]=="physical_rebuild" and context()["branch"]==batch["branch"],"Task")
    comparison = root/"comparison"/name
    manifest = verify(comparison)
    stats = read(comparison/"summary.json")
    results = [read(root/"quality"/name/d/"quality.json") for d in DAYS]
    code, = {q["code"] for q in results}
    revision, = {q["revision"] for q in results}
    variant = root/"variants"/revision
    demand = verify(variant)
    digest = sha(variant/NET)
    require(manifest["frames"]=={d:sha(root/"frames"/name/d/"manifest.json") for d in DAYS}
            and demand["network"]==digest and demand["physical"]==sha(root/"physical"/revision/"manifest.json")
            and all(q["inputs"]["network"]==digest and q["inputs"]["sumo"]==batch["tools"]["sumo"]
                    and q["inputs"]["demand"]==sha(variant/"manifest.json") and q["day"]==d
                    and q["planned"]==q["inserted"]==q["arrived"]+q["running"]
                    and not q["waiting"] and not q["other_terminations"] for d,q in zip(DAYS,results,strict=True))
            and stats["frames"]["frames"]==864000 and stats["frames"]["errors"]==0, "Acceptance")
    version_id = "_".join([root.name,revision,name,code[:10],digest[:12]])
    versions = project/"simulation_data/versions"
    version = versions/version_id
    require(versions.resolve()==versions and versions.stat().st_dev==root.stat().st_dev, "Storage")
    common = dict(version_id=version_id,dates=DAYS,simulation=name,simulation_code=code,revision=revision,
                  audit=str(root),FCD_ROOT=str(version/"fcd_data"),NET_FILE=str(version/NET),
                  ROUTE_ROOT=str(version/"trip_data/refined"),CONFIG_ROOT=str(version/"fcd_configs"),
                  ID_MAP_ROOT=str(version/"trip_data/id_map"),net_sha256=digest,tools=batch["tools"],
                  batch_input_sha256=sha(root/"batch.json"),frozen_sha256=sha(variant/"manifest.json"),
                  source_manifest=read(root/"source/manifest.json")["parent"],source=batch["origin"],
                  comparison_sha256=sha(comparison/"manifest.json"),totals=stats["current"],
                  demand="Published Tartu routes and estimated departures simulated anew on the rebuilt network",
                  traffic_quality=verdict,decision=decision,fcd_complete=True,
                  low_teleport_met=stats["per_10k"]<=0.5 and stats["worst"][1]<=1)
    require(all(p==version for p in versions.glob(root.name+"_*")), "Batch already published")
    attempts, rejected = {}, {}
    for file in sorted((root/"runs").glob("*/*/*/request.json")):
        run = file.parent
        if not (run/"receipt.json").exists():
            require((run/"exit.json").exists(),"Check unfinished attempt "+str(run))
            key = read(file)["identity"]
            failure = read(run/"exit.json")
            item = dict(request=sha(file),worker=read(run/"process.json"),exit=failure)
            if (run/"rejected.json").is_file():
                stop = read(run/"rejected.json")
                require(stop["request"]==sha(file) and stop["worker"]==item["worker"]
                        and int(float(stop["last_summary"]["time"]))<=failure["last_step"]
                        <int(key["options"]["time"]["end"])-1,"Invalid partial record")
                item["decision"] = stop["reason"]
            else:
                require(failure["exit_code"]!=0 or
                        failure["last_step"]!=int(key["options"]["time"]["end"])-1, "Unsealed result")
            rejected[str(run.relative_to(root))] = item
            continue
        label,day = run.parents[1].name,run.parent.name
        diag = root/"diagnostics"/label/day
        require(attempt_for(root,label,day)==run and read(diag/"manifest.json")["run_sha256"]==sha(run/"manifest.json"),
                "Unreviewed run")
        attempts[str(run.relative_to(root))] = sha(run/"manifest.json")
    # Check the entire nested chain before issuing the independent audit receipt.
    files = inventory(root)
    bind_manifest(root,files)
    if not version.exists():
        stage = part(version)
        stage.mkdir()
        link(variant/NET,stage/NET)
        days = [day_files(root,stage,version,name,day) for day in DAYS]
        graph = reopen(stage,version,name)
        require(graph==read(variant/"graph.json")["new"],"Relocated graph mismatch")
        finish(stage,dict(**common,days=days,graph=graph,format="Native 1 s SUMO XML, metric and gzip equivalent",
                      replay="Copy network, trip_data/refined and fcd_configs to a fresh root. Create empty fcd_data/date.",
                      statistics="SUMO 1.4.0 native step summary and console. Statistics XML derived from both."))
        originals(root,name,files,stage,read(stage/"manifest.json")["files"])
        publish_dir(stage,version)
    published = verify_release(version,common)
    require(reopen(version,version,name)==published["graph"],"Release reopen")
    print("Verified version",version,sha(version/"manifest.json"),flush=True)
    originals(root,name,files,version,published["files"])
    extra = dict(**common,official_manifest=str(version/"manifest.json"),official_sha256=sha(version/"manifest.json"),
                 official_receipt_sha256=sha(version/"receipt.json"),verified_attempts=attempts,
                 incomplete_attempts=rejected)
    finish(root,extra)
    verify_release(root,extra)
    print("Verified audit",root,sha(root/"manifest.json"),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",type=result_component)
    parser.add_argument("--verdict",required=True)
    parser.add_argument("--decision",required=True)
    args = parser.parse_args()
    with ExitStack() as locks:
        locks.enter_context(mutex("rebuild"))
        locks.enter_context(mutex("frames_"+args.name))
        for day in DAYS:
            locks.enter_context(mutex(args.name+"_"+day))
        deliver(args.name,args.verdict,args.decision)
