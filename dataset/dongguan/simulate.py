"""Single CPU2 SUMO process per day. Full-day screening is restricted to March 6."""
import os
import re
import shutil
import subprocess as sp
import sys
import time
from xml.etree import ElementTree as ET

from .batch import (A, FIRST, NET, context, initialize, lock, log, now, preflight, process, read,
                    require, sha, sources, stage, write)
from .demand import names
from .refine import fit
from .signals import network
from .streets import geometry, write_xml


def options(day,full):
    out = f"../fcd_data/{day}/"
    outputs = {"summary-output":out+f"summary_full_{day}.xml",
               "tripinfo-output":out+f"tripinfo_{day}.xml",
               "tripinfo-output.write-unfinished":"true",
               "vehroute-output":out+f"vehroute_{day}.xml",
               "vehroute-output.write-unfinished":"true",
               "vehroute-output.exit-times":"true"}
    if full:
        outputs["fcd-output"] = out+f"fcd_{day}.xml"
    return dict(input={"net-file":"../"+NET,"route-files":"../"+names(day)["route"]},
                time={"begin":"0","end":"86400","step-length":"1"},
                processing={"time-to-teleport":"600","time-to-teleport.highways":"0",
                            "max-depart-delay":"-1","route-steps":"200","threads":"1",
                            "ignore-route-errors":"false","collision.action":"teleport"},
                output=outputs, random_number={"seed":"42","random":"false"},
                fcd_device={"device.fcd.period":"1"},routing={"device.rerouting.probability":"0"},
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


def settings(cfg):
    return {s.tag:{e.tag:e.attrib["value"] for e in s} for s in ET.parse(cfg).getroot()}


def simulate(rev,day,demand,net,full,fds,until=86400):
    files = names(day)
    opts = options(day,full)
    require(day==FIRST or full,"Screening scope")
    require(until==86400 or (day==FIRST and not full and 0<until<86400),"Diagnostic cutoff")
    opts["time"]["end"] = str(until)
    tool = shutil.which("sumo")
    identity = dict(date=day,revision=rev,network=sha(net/NET),route=sha(demand/files["route"]),
        demand=sha(demand/"manifest.json"),id_map=sha(demand/files["ids"]),options=opts,
        binary=sha(__import__("pathlib").Path(tool)),implementation=sources("simulate.py"))
    def work(root):
        out = root/"fcd_data"/day
        out.mkdir(parents=True)
        for src,rel in ((net,NET),(demand,files["route"])):
            (root/rel).parent.mkdir(parents=True)
            os.link(src/rel,root/rel)
        cfg = root/files["cfg"]
        cfg.parent.mkdir()
        conf = ET.Element("configuration")
        for sec,items in opts.items():
            group = ET.SubElement(conf,sec)
            for k,v in items.items():
                ET.SubElement(group,k,value=v)
        write_xml(conf,cfg)
        require(settings(cfg)==opts and sha(cfg.parent/opts["input"]["route-files"])==identity["route"]
                and sha(cfg.parent/opts["input"]["net-file"])==identity["network"],"Input mismatch")
        cmd = [tool,"-c",files["cfg"]]
        write(root/"execution.json",dict(command=cmd,cwd=str(root),config=sha(cfg),**context()))
        with (out/"console.log").open("xb") as f:
            p = sp.Popen(cmd,cwd=root,stdout=f,stderr=sp.STDOUT,pass_fds=fds)
            worker = process(p.pid)
            write(root/"sumo.json",dict(**worker,utc=now()))
            while p.poll() is None:
                log("sumo",stage=rev+"/"+day,worker=worker,detail=progress(out),
                    free=shutil.disk_usage(A).free,bytes=sum(q.stat().st_size for q in out.iterdir()))
                try:
                    p.wait(timeout=20)
                except sp.TimeoutExpired:
                    continue
        write(root/"exit.json",dict(utc=now(),code=p.returncode,last=progress(out)))
        require(p.returncode==0 and progress(out)==until-1,"SUMO did not complete "+str(out))
    name = "full" if full else "screen" if until==86400 else "probe_"+str(until)
    return stage(A/rev/day/name,identity,work)


def first_inputs(rev,fd):
    require(re.fullmatch("R[0-9]+",rev) and int(rev[1:])>=4, "Use a new physical revision")
    with lock("construction") as buildfd,lock("plan_"+FIRST):
        initialize()
        streets = geometry(rev,buildfd)
        first = fit(rev,FIRST,streets)
        net = network(rev,streets,first)
        return streets, first, net


if __name__=="__main__":
    if sys.argv[1]=="build":
        rev, = sys.argv[2:]
        with lock("builder") as fd:
            preflight()
            first_inputs(rev,fd)
    else:
        rev = sys.argv[1]
        stop = int(sys.argv[2]) if len(sys.argv)>2 else 86400
        with lock("controller") as fd, lock(FIRST) as dayfd:
            preflight()
            streets, first, net = first_inputs(rev,fd)
            simulate(rev,FIRST,first,net,False,(fd,dayfd),stop)
