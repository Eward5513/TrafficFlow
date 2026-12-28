"""CPU2 physical rebuild from the sealed C12/F2 release. No calibration or B0."""
import argparse
import os
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET

from data_root import result_component
from experiment_archive import read, sha
from .common import context, log, now, part, write_json
from .frames import compiler
from .publish_sumo import inventory
from .scan import require
from .simplify_source import bind, F2_NET, roots
from .simulation import DAYS, filenames, locations, mutex, process, publish_dir, seal, verify

NET = "network/osm.net.xml"
CONVERT = ["--offset.disable-normalization", "true", "--no-turnarounds", "true",
           "--geometry.remove", "false", "--junctions.join", "false", "--tls.guess", "false",
           "--tls.join", "false", "--junctions.corner-detail", "5", "--junctions.limit-turn-speed", "5.5"]


def lengths(path):
    short, lengths, extra = {}, [], {}
    count = 0
    for _, e in ET.iterparse(path):
        if e.tag == "lane":
            continue
        if e.tag == "edge":
            kind = e.get("function", "normal")
            if kind != "normal":
                extra[kind] = extra.get(kind, 0)+1
            else:
                count += 1
                lanes = e.findall("lane")
                require(lanes, e.get("id"))
                for lane in lanes:
                    x = Decimal(lane.attrib["length"])
                    require(x.is_finite() and x > 0, lane.get("id"))
                    lengths.append(x)
                    if x < Decimal("5.00"):
                        short.setdefault(e.get("id"), {})[lane.get("id")] = str(x)
        e.clear()
    return dict(edges=count, lanes=len(lengths), minimum=str(min(lengths)), special=extra,
                short=short, short_edges=len(short), short_lanes=sum(map(len, short.values())))


def convert(folder, args, output):
    tool = read(locations()[2]/"batch.json")["tools"]["netconvert"]
    require(sha(Path(tool["path"])) == tool["sha256"], "Compiler changed")
    cmd = [tool["path"], *args, *CONVERT, "-o", output]
    write_json(folder/"command.json", dict(command=cmd, cwd=str(folder), **context()))
    with (folder/"netconvert.log").open("xb") as f:
        run = subprocess.run(cmd, cwd=folder, stdout=f, stderr=subprocess.STDOUT)
    write_json(folder/"exit.json", dict(code=run.returncode, utc=now()))
    run.check_returncode()
    return write_json(folder/"lengths.json", lengths(folder/output))


def initialize(root):
    _, _, v = roots()
    target = root/"source"
    tools = {}
    for name in ("python", "sumo", "netconvert", "g++"):
        exe = Path(shutil.which(name)).resolve()
        tools[name] = dict(path=str(exe), sha256=sha(exe),
                           version=subprocess.check_output([exe, "--version"], text=True).splitlines()[0])
    require(all("Version 1.4.0" in tools[t]["version"] for t in ("sumo", "netconvert")), "SUMO version")
    require(Path(sys.executable).resolve() == Path(tools["python"]["path"]), "Python")
    package = Path(os.environ["SUMO_HOME"])/"tools/sumolib/__init__.py"
    identity = dict(tools=tools, sumo_home=os.environ["SUMO_HOME"], sumolib=str(package),
                    sumolib_sha256=sha(package), net=str(target/NET), origin=str(v), dates=DAYS,
                    task="physical_rebuild", source_network=F2_NET)
    if not (root/"batch.json").exists():
        write_json(root/"batch.json", dict(**context(), **identity, controller=process(os.getpid()),
                   cpu_affinity=sorted(os.sched_getaffinity(0)), free=shutil.disk_usage(root).free,
                   mount=subprocess.check_output(["findmnt", "-T", str(root)], text=True),
                   plan=["verify C12/F2 release + copy network and refined demand", "plain export + baseline",
                         "F2 frame coverage x10", "short removal, simplification, topology and TLS",
                         "freeze ten explicit routes, check permissions, endpoints and lane chains",
                         "diagnostic runs from midnight, repair and screen", "single final FCD x10",
                         "trip + native frames x10, paired review", "stage, publish, verify both, report and index"]))
    require(all(read(root/"batch.json")[k] == val for k,val in identity.items()), "Source/tool drift")
    if target.exists():
        verify(target)
        return
    stage = part(target)
    stage.mkdir()
    pins = bind()
    require(inventory(v) == read(v/"manifest.json")["files"], "Historical release changed")
    write_json(stage/"pins.json", pins)
    write_json(stage/"release_files.json", read(v/"manifest.json")["files"])
    for rel in [NET]+[rel for d in DAYS for rel in filenames(d).values()]:
        dst = stage/rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(v/rel, dst)
        require(not dst.samefile(v/rel) and sha(dst) == sha(v/rel), rel)
    require(sha(stage/NET) == F2_NET, "Network")
    write_json(stage/"input_lengths.json", lengths(stage/NET))
    plain = stage/"plain"
    plain.mkdir()
    convert(plain, ["--sumo-net-file", "../"+NET, "--plain-output-prefix", "base"], "roundtrip.net.xml")
    seal(stage, parent=sha(v/"manifest.json"))
    publish_dir(stage,target)


def reference(root):
    """Recount old external road observations with exactly the same frame reader."""
    v = roots()[2]
    old = Path(read(v/"manifest.json")["audit"])
    catalog = read(old/"manifest.json")["files"]
    binary = compiler()

    def one(day):
        target = root/"reference"/day
        if target.exists():
            verify(target)
            return
        q = old/"quality/F2"/day
        for name in ("life.tsv","counts.txt","lanes.tsv"):
            require(sha(q/name) == catalog[str((q/name).relative_to(old))]["sha256"], name)
        data = v/"fcd_data"/day
        stage = part(target)
        stage.mkdir(parents=True)
        args = [str(binary),day.replace("_",""),str(q),str(data/f"fcd_{day}.xml.gz"),
                "anomalies.tsv","lanes.tsv"]
        with (stage/"counts.json").open("xb") as f, (stage/"check.log").open("xb") as err:
            child = subprocess.Popen(args, cwd=stage, stdout=f, stderr=err)
            write_json(stage/"request.json", dict(command=args, checker=sha(binary),
                       worker=process(child.pid), **context()))
            rc = child.wait()
            write_json(stage/"exit.json", dict(code=rc, utc=now()))
            require(rc == 0, day)
        require(read(stage/"counts.json") == read(data/"day_result.json")["counts"], day)
        seal(stage, release=sha(v/"manifest.json"))
        publish_dir(stage,target)
        log(root/"progress.jsonl", stage="F2_coverage", day=day)

    with ThreadPoolExecutor(10) as pool:
        list(pool.map(one, DAYS))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "reference", "network", "freeze", "probe", "screen", "final", "frames", "diagnose", "compare"])
    parser.add_argument("--revision", type=result_component, default="R1")
    parser.add_argument("--name",type=result_component)
    parser.add_argument("--days", nargs="+", choices=DAYS)
    parser.add_argument("--until", type=int, default=32000)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    root = locations()[2]
    require(context()["branch"] == "exp/mstt-observation-model" and not os.getenv("CUDA_VISIBLE_DEVICES"),
            "CPU2 observation checkout, CPU only")
    with mutex("rebuild"):
        require(not (root/"manifest.json").exists(), "Sealed batch")
        journal = root/"progress.jsonl"
        log(journal, stage="start", args=vars(args), controller=process(os.getpid()), execution=context())
        try:
            initialize(root)
            if args.action == "compare":
                from .compare_rebuild import compare
                compare(root, args.name or "full_"+args.revision)
            if args.action == "diagnose":
                from .diagnose import diagnose
                diagnose(root)
            if args.action == "reference":
                reference(root)
            if args.action in ("network","freeze","probe","screen","final"):
                from .physical import build
                build(root, args.revision)
            if args.action in ("freeze","probe","screen","final"):
                from .rewire import freeze
                freeze(root, args.revision)
            if args.action in ("probe","screen","final","frames"):
                from . import run_sumo, frames
                probe = args.action=="probe"
                args.name = args.name or ("probe_" if probe else "screen_" if args.action=="screen" else "full_")+args.revision
                args.days = args.days or (["2023_06_05"] if probe else [DAYS[i] for i in (2,8,0,6,7,1,3,4,5,9)])
                args.fcd = args.action!="screen"
                args.status = args.as_ready = args.build_only = False
                args.probe_end = args.until if probe else None
                if args.action=="frames":
                    frames.run(args)
                else:
                    run_sumo.run(args)
        except Exception:
            log(journal, stage="failed", error=traceback.format_exc())
            raise
        log(journal, stage="complete", args=vars(args))


if __name__ == "__main__":
    main()
