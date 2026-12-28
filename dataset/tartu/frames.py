"""Compress native full-day FCD once, verify all frames, resume only sealed stages."""
import argparse
import os
import shutil
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from data_root import result_component
from experiment_archive import read, sha
from .common import context, log, now, part, write_json
from .quality import check, compress, END
from .run_sumo import attempt_for
from .scan import require
from .simulation import DAYS, locations, mutex, process, publish_dir, seal, verify


def compiler():
    source = Path(__file__).with_name("check_fcd.cpp").resolve()
    root = locations()[2]
    target = root/"tools"/("frames_"+sha(source)[:16])
    with mutex("compiler"):
        if not target.is_dir():
            stage = part(target)
            stage.mkdir(parents=True)
            cmd = [shutil.which("g++"),"-std=c++17","-O3","-Wall","-Wextra",str(source),
                   "-o","check_fcd","-lexpat","-lz"]
            with (stage/"build.log").open("xb") as f:
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=stage,check=True)
            seal(stage,command=cmd,source_sha256=sha(source),compiler=subprocess.check_output(
                [cmd[0],"--version"],text=True).splitlines()[0])
            publish_dir(stage,target)
        require(verify(target)["source_sha256"]==sha(source),"Checker drift")
        return target/"check_fcd"


def pack(root,name,day,run):
    xml = "fcd_"+day+".xml"
    src = run/"fcd_data"/day/xml
    target = root/"compressed"/name/day
    if not target.exists():
        stage = part(target)
        stage.mkdir(parents=True)
        record = compress(src,stage/(xml+".gz"))
        require(record["xml_sha256"]==read(run/"manifest.json")["files"][str(src.relative_to(run))]["sha256"],
                "Unsealed source")
        seal(stage,run_sha256=sha(run/"manifest.json"),digest=record)
        publish_dir(stage,target)
    receipt = verify(target)
    require(receipt["run_sha256"]==sha(run/"manifest.json"),"Compressed source")
    return target/(xml+".gz"),receipt["digest"]


def one(name,day,binary,as_ready):
    root = locations()[2]
    journal = root/"progress.jsonl"
    with mutex("frames_"+name+"_"+day) as lock:
        run = attempt_for(root,name,day)
        if as_ready and not run:
            requests = sorted((root/"runs"/name/day).glob("*/request.json"))
            require(requests,"No dispatched attempt for "+day)
            current = requests[-1]
            controller = read(current)["controller"]
            log(journal,stage="awaiting_run_receipt",day=day,name=name,controller=controller)
            while not run:
                status = current.with_name("exit.json")
                if status.exists():
                    require(read(status)["exit_code"]==0,"Failed run "+day)
                try:
                    alive = process(controller["pid"])==controller
                except FileNotFoundError:
                    alive = False
                if alive:
                    time.sleep(10)
                run = attempt_for(root,name,day)
                require(alive or run,"No controller or receipt "+day)
        require(run and read(run/"request.json")["identity"]["fcd"],"Require full FCD")
        quality = root/"quality"/name/day
        target = root/"frames"/name/day
        log(journal,stage="start_frames",day=day,name=name,worker=process(os.getpid()))
        check(name,day)
        fcd,digest = pack(root,name,day,run)
        if target.exists():
            require(verify(target)["quality_sha256"]==sha(quality/"manifest.json") and
                    read(target/"result.json")["digest"]==digest,"QC source")
            return
        stage = part(target)
        stage.mkdir(parents=True)
        cmd = [str(binary),day.replace("_",""),str(quality),str(fcd),"anomalies.tsv"]
        if read(root/"batch.json").get("task")=="physical_rebuild":
            cmd.append("lanes.tsv")
        info = dict(**context(),day=day,name=name,command=cmd,checker_sha256=sha(binary),
                    run_sha256=sha(run/"manifest.json"),quality_sha256=sha(quality/"manifest.json"),
                    compression_sha256=sha(fcd.parent/"manifest.json"))
        write_json(stage/"request.json",info)
        try:
            with (stage/"check.log").open("xb") as err, (stage/"counts.json").open("xb") as output:
                child = subprocess.Popen(cmd,cwd=stage,stdout=output,stderr=err,pass_fds=(lock,))
                log(journal,stage="reading_gzip",day=day,name=name,**process(child.pid))
                rc = child.wait()
                write_json(stage/"exit.json",dict(exit_code=rc,time=now()))
                require(rc==0,"FCD discrepancy at "+str(stage))
            counts = read(stage/"counts.json")
            traffic = read(quality/"quality.json")
            require(counts["frames"]==END and counts["boundaries"]==counts["window_ends"]==288 and
                    counts["unique"]==traffic["inserted"] and counts["records"]==traffic["expected_fcd"]
                    and counts["errors"]==0 and counts["start"]==0 and counts["end"]==END-1
                    and counts["crc"] and counts["xml_closed"],"Unreconciled records")
            write_json(stage/"result.json",dict(name=name,day=day,digest=digest,counts=counts,verified=True,
                       inputs=traffic["inputs"],run_sha256=info["run_sha256"]))
            seal(stage,quality_sha256=info["quality_sha256"],execution_code=info["code"])
            publish_dir(stage,target)
        except Exception:
            if stage.exists():
                write_json(stage/"failure.json",dict(error=traceback.format_exc(),time=now()))
            raise


def run(args):
    name = result_component(args.name)
    root = locations()[2]
    journal = root/"progress.jsonl"
    with mutex("frames_"+name):
        binary = compiler()
        if args.build_only:
            print(binary)
            return
        log(journal,stage="frame_qc",name=name,dates=args.days,controller=process(os.getpid()),code=context()["code"])
        errors = []
        with ProcessPoolExecutor(max_workers=min(len(args.days),args.workers)) as pool:
            jobs = {pool.submit(one,name,d,binary,args.as_ready):d for d in args.days}
            for job in as_completed(jobs):
                day = jobs[job]
                try:
                    job.result()
                    log(journal,stage="frames_verified",name=name,day=day)
                except Exception as exc:
                    errors.append(day)
                    log(journal,stage="frame_failure",name=name,day=day,error=str(exc)[:400])
        require(not errors,"Review "+str(errors))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--days",nargs="+",choices=DAYS,default=DAYS)
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--build-only",action="store_true")
    parser.add_argument("--as-ready",action="store_true")
    run(parser.parse_args())
