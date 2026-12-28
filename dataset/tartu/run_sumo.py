"""CPU2 SUMO 1.4 controller. Immutable attempts, native XML, no output rewriting."""
import argparse
import csv
import gzip
import multiprocessing
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree as ET

from data_root import result_component
from experiment_archive import read, sha
from .common import context, log, now, write_json
from .departures import read_input
from .scan import require
from .simulation import DAYS, HOT, filenames, locations, mutex, process, seal, verify


def set_gate(event):
    global gate
    gate = event


def probe_edges(net, extra=()):
    watched = HOT | {"248427959", "330043315", "329983478"} | set(extra)
    edges = {}
    for _, el in ET.iterparse(net):
        if el.tag=="edge" and el.get("function","normal")=="normal":
            edges[el.get("id")] = {el.get("from"),el.get("to")}
        el.clear()
    around = set().union(*(nodes for nodes in edges.values() if nodes & watched))
    return sorted(e for e,nodes in edges.items() if nodes & around)


def options(day, fcd):
    out = f"../fcd_data/{day}/"
    outputs = {"summary-output":out+f"summary_full_{day}.xml",
               "tripinfo-output":out+f"tripinfo_{day}.xml",
               "tripinfo-output.write-unfinished":"true",
               "vehroute-output":out+f"vehroute_{day}.xml",
               "vehroute-output.write-unfinished":"true",
               "vehroute-output.exit-times":"true"}
    if fcd:
        outputs["fcd-output"] = out+f"fcd_{day}.xml"
    return dict(input={"net-file":"../network/osm.net.xml",
                       "route-files":"../"+filenames(day)["route"]},
                time={"begin":"0","end":"86400","step-length":"1"},
                processing={"time-to-teleport":"600","time-to-teleport.highways":"0",
                            "max-depart-delay":"-1","route-steps":"200","threads":"1",
                            "ignore-route-errors":"false","collision.action":"teleport"},
                output=outputs, random_number={"seed":"42","random":"false"},
                fcd_device={"device.fcd.period":"1"},
                report={"log":out+"sumo.log","error-log":out+"error.log",
                        "no-step-log":"true","aggregate-warnings":"-1","duration-log.statistics":"true"})


def progress(out):
    path = out/f"summary_full_{out.name}.xml"
    if not path.exists():
        return -1
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-65536))
        times = re.findall(rb'<step time="([\d.]+)"', f.read())
    return int(float(times[-1])) if times else -1


def input_check(root, day, route, revision):
    if read(root/"batch.json").get("task")=="physical_rebuild":
        variant = root/"variants"/revision
        frozen = read(variant/"manifest.json")
        require(frozen["files"][filenames(day)["route"]]["sha256"]==sha(route) and
                frozen["network"]==sha(variant/"network/osm.net.xml"), "Frozen input changed")
        return sha(variant/"manifest.json")
    demand = root/"demand"/day
    manifest = verify(demand)
    require(manifest["source"]==sha(root/"batch.json"),"Source drift")
    ids = read_input(demand,day)
    last = -1
    edges = 0
    with gzip.open(demand/filenames(day)["plan"], "rt", encoding="utf-8") as f:
        elements = (e for _,e in ET.iterparse(route) if e.tag=="vehicle")
        for el,row in zip(elements,csv.DictReader(f),strict=True):
            name = el.attrib["id"]
            parts = el[0].get("edges").split()
            planned = int(el.get("depart"))
            require(name==row["sumo_id"] and name in ids and planned==int(row["planned"])>=last
                    and el[0].tag=="route" and len(el)==1 and parts,"Unaligned vehicle")
            if revision=="B0":
                require((parts[0],parts[-1])==(row["first_edge"],row["last_edge"]), "Original OD")
            del ids[name]
            edges += len(parts)
            last = planned
            el.clear()
    require(not ids and (revision!="B0" or edges==manifest["stats"]["events"]),"Incomplete route")
    return sha(demand/"manifest.json")


def inputs(root, revision, day):
    meta = read(root/"batch.json")
    if meta.get("task")=="physical_rebuild":
        folder = root/"variants"/result_component(revision)
        return folder/"network/osm.net.xml", folder/filenames(day)["route"]
    route = root/"demand"/day/filenames(day)["route"]
    net = Path(meta["net"])
    if revision!="B0":
        patch = root/"variants"/result_component(revision)
        net = patch/"network/osm.net.xml"
        alternative = patch/filenames(day)["route"]
        if alternative.exists():
            route = alternative
    return net, route


def attempt_for(root, name, day):
    path = root/"runs"/result_component(name)/day
    ok = [f.parent for f in path.glob("*/receipt.json")]
    require(len(ok)<=1,"Conflicting attempts")
    return ok[0] if ok else None


def task(root, name, revision, day, fcd, probe_end, meta):
    with mutex(name+"_"+day) as lock:
        net, route = inputs(root,revision,day)
        key = dict(day=day,revision=revision,name=name,fcd=fcd,network=sha(net),route=sha(route),
                   options=options(day,fcd),demand=input_check(root,day,route,revision))
        batch = read(root/"batch.json")
        extra = []
        if batch.get("task")=="physical_rebuild":
            key.update(sumo=batch["tools"]["sumo"],execution=meta["code"])
            key["options"]["routing"]={"device.rerouting.probability":"0"}
            if probe_end:
                extra = read(root/"variants"/revision/"graph.json")["junctions"]
        if probe_end:
            key["options"]["time"]["end"] = str(probe_end)
            key["options"]["output"]["fcd-output.filter-edges.input-file"] = "edges.txt"
        prior = attempt_for(root,name,day)
        if prior:
            require(verify(prior)["identity"]==key,"Unmatched resume")
            gate.set()
            return str(prior)
        folder = root/"runs"/name/day/now().replace(":","")
        out = folder/"fcd_data"/day
        out.mkdir(parents=True)
        for file, target in [(net,folder/"network/osm.net.xml"),(route,folder/filenames(day)["route"])]:
            target.parent.mkdir(parents=True,exist_ok=True)
            if file.is_relative_to(root):
                os.link(file,target)
            else:
                shutil.copyfile(file,target)
            require(sha(file)==sha(target),"Input copy")
        cfg = folder/"fcd_configs"/(day+".sumocfg")
        cfg.parent.mkdir()
        if probe_end:
            (cfg.parent/"edges.txt").write_text("\n".join(probe_edges(net,extra))+"\n",encoding="utf-8")
        conf = ET.Element("configuration")
        for section, opts in key["options"].items():
            group = ET.SubElement(conf,section)
            for k,v in opts.items():
                ET.SubElement(group,k,value=v)
        ET.indent(conf)
        ET.ElementTree(conf).write(cfg,encoding="utf-8",xml_declaration=True)
        require({e.tag:e.get("value") for e in ET.parse(cfg).iter() if "value" in e.attrib}==
                {k:v for opts in key["options"].values() for k,v in opts.items()}, "Config readback")
        cmd = [read(root/"batch.json")["tools"]["sumo"]["path"],"-c",str(cfg)]
        write_json(folder/"request.json",dict(**meta,identity=key,command=cmd,cwd=str(folder),
                   config_sha256=sha(cfg),requested=now()))
        with (out/"console.log").open("xb") as console:
            child = subprocess.Popen(cmd, cwd=folder, stdout=console, stderr=subprocess.STDOUT,
                                     pass_fds=(lock,))
            start = process(child.pid) if child.poll() is None else dict(pid=child.pid)
            write_json(folder/"process.json",dict(**start, started=now()))
            journal = folder/"heartbeat.jsonl"
            log(journal, stage="start", day=day, **start, command=cmd)
            last = time.monotonic()
            while child.poll() is None:
                seconds = progress(out)
                opening = not gate.is_set() and seconds>=600
                if opening or time.monotonic()-last>=30:
                    log(journal,stage="progress",day=day,seconds=seconds,
                        output_bytes=sum(p.stat().st_size for p in out.iterdir()),free=shutil.disk_usage(root).free)
                    last = time.monotonic()
                if opening:
                    gate.set()
                try:
                    child.wait(timeout=2 if not gate.is_set() else 10)
                except subprocess.TimeoutExpired:
                    pass
        result = dict(exit_code=child.returncode,finished=now(),last_step=progress(out))
        write_json(folder/"exit.json",result)
        log(journal,stage="exit",day=day,**result)
        require(result["exit_code"]==0 and result["last_step"]==(probe_end or 86400)-1,
                "Check logs at "+str(out))
        gate.set()
        seal(folder,identity=key,execution_code=meta["code"])
        return str(folder)


def run(args):
    mp = multiprocessing.get_context("spawn")
    gate = mp.Event()
    raw,project,root = locations()
    name = result_component(args.name)
    days = args.days or DAYS
    require(len(set(days))==len(days) and set(days)<=set(DAYS),"Invalid dates")
    if args.status:
        for d in days:
            for folder in sorted((root/"runs"/name/d).glob("*")):
                print(folder.name,d, progress(folder/"fcd_data"/d),
                      read(folder/"process.json") if (folder/"process.json").exists() else "pending",
                      read(folder/"exit.json") if (folder/"exit.json").exists() else "check process",
                      "verified run" if (folder/"receipt.json").exists() else "")
        return
    require(not args.probe_end or (name.startswith("probe_") and args.fcd and 600 < args.probe_end <= 86400),
            "Probes need isolated output and FCD")
    with mutex("dispatch_"+name):
        require(not (root/"manifest.json").exists(),"Sealed batch. Use --status or a new batch.")
        batch = read(root/"batch.json")
        binary = batch["tools"]["sumo"]
        require(sha(Path(binary["path"]))==binary["sha256"] and "Version 1.4.0" in binary["version"],
                "Review simulator version")
        physical = batch.get("task")=="physical_rebuild"
        if physical:
            require(args.revision!="B0" and sha(Path(batch["net"]))==batch["source_network"],
                    "Require sealed physical inputs")
        else:
            require(sha(Path(batch["net"]))==read(project/"source.json")["network_sha256"],"Original net")
        if args.revision!="B0":
            verify(root/"variants"/result_component(args.revision))
        meta = dict(**context(),controller=process(os.getpid()))
        require(meta["branch"]==batch["branch"],"Wrong branch")
        workers = min(args.workers,len(days),len(os.sched_getaffinity(0)))
        require(workers>0 and shutil.disk_usage(root).free > sum(
            (read(root/"variants"/args.revision/"checks"/d/"result.json")["counts"]["events"]
             if physical else read(root/"demand"/d/"manifest.json")["stats"]["events"]) for d in days) *
            (4500 if args.fcd else 200), "CPU or storage headroom")
        journal = root/"progress.jsonl"
        log(journal,stage="dispatch",name=name,dates=days,workers=workers,revision=args.revision,
            fcd=args.fcd,controller=meta["controller"],code=meta["code"])
        errors = []
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp,initializer=set_gate,
                                 initargs=(gate,)) as pool:
            jobs = {}
            for day in days:
                if jobs and not gate.is_set():
                    first = next(iter(jobs))
                    while not gate.wait(1):
                        if first.done():
                            first.result()
                job = pool.submit(task,root,name,args.revision,day,args.fcd,args.probe_end,meta)
                jobs[job] = day
            for job in as_completed(jobs):
                try:
                    log(journal,stage="run_verified",name=name,day=jobs[job],attempt=job.result())
                except Exception as exc:
                    errors.append(jobs[job])
                    log(journal,stage="run_error",name=name,day=jobs[job],error=repr(exc))
        require(not errors,"Review failed dates: "+str(errors))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--revision", default="B0")
    parser.add_argument("--days", nargs="+",choices=DAYS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--fcd",action="store_true")
    parser.add_argument("--probe-end",type=int)
    parser.add_argument("--status",action="store_true")
    run(parser.parse_args())
