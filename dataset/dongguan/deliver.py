"""CPU2 controller. A verified March 6 release is the sole gate for the other dates."""
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agreement import compare
from .batch import (A, BATCH, DAYS, FIRST, NET, P, context, lock, log, now, preflight, process,
                    read, require, seal, sha, sources, stage, verify, write)
from .diagnose import assess_screen, queues
from .frames import accept, compile_checker, frames, pack_xml
from .reconcile import reconcile
from .refine import fit
from .simulate import first_inputs, simulate

REST = [day for day in DAYS if day!=FIRST]
MODEL = ("demand.py","refine.py","signals.py","topology.py","streets.py","turns.py","simulate.py")
CHECKS = ("frames.py","check_fcd.cpp","reconcile.py","agreement.py","diagnose.py")


def handle(rev,day,fd,streets,demand,net,binary,baseline=None):
    with lock(day) as dayfd:
        fds = (fd,dayfd)
        if demand is None:
            with lock("plan_"+day):
                demand = fit(rev,day,streets)
        run = simulate(rev,day,demand,net,True,fds)
        with ThreadPoolExecutor(1) as pool:
            z = pool.submit(pack_xml,rev,day,run)
            balance = reconcile(rev,day,streets,demand,run)
            packed = z.result()
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(frames,rev,day,run,balance,packed,binary,fds)
            comparison = compare(rev,day,streets,demand,balance,baseline)
            if day==FIRST or read(balance/"files/day_result.json")["teleports"]:
                queues(rev,day,streets,run,balance)
            checked = task.result()
        result = accept(rev,day,run,balance,comparison,checked)
        files = dict(demand=demand,run=run,balance=balance,compressed=packed,
                     comparison=comparison,frames=checked,acceptance=result)
        return {key:dict(path=str(p.relative_to(A)),manifest=sha(p/"manifest.json")) for key,p in files.items()}


def available():
    return int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")))*1024


def gate(rev,first,streets,net,binary,rules):
    acceptance = A/first["acceptance"]["path"]
    record = read(acceptance/"files/acceptance.json")
    require(record["hard"] and record["status"]=="accepted" and record["date"]==FIRST
            and record["revision"]==rev and record["network"]==sha(net/NET),str(acceptance))
    identity = dict(revision=rev,first=first,network=sha(net/"manifest.json"),rules=rules,
                    streets=sha(streets/"manifest.json"),checker=sha(binary))
    def admit(folder):
        first_bytes = sum(read(A/d["path"]/"receipt.json")["bytes"] for d in first.values())
        reserve = first_bytes*len(REST)*2
        write(folder/"admit.json",dict(**context(),status="admitted",proof=identity,dates=REST,
            paths=dict(network=str(net.relative_to(A)),streets=str(streets.relative_to(A)),
                       checker=str(binary.relative_to(A))),first_bytes=first_bytes,provision=reserve,
            space=shutil.disk_usage(A).free,memory=available(),cpu=sorted(os.sched_getaffinity(0))))
    return stage(A/rev/"admission"/first["acceptance"]["manifest"][:16],identity,admit)


def worker(job,day,fd):
    # Workers descend from the controller with the same open-file description.
    key = P/".locks"/("fcd_"+BATCH)/"controller"
    require(os.path.samestat(os.fstat(fd),key.stat()) and day in REST and job.is_relative_to(A),"Controller")
    info = read(job/"order.json")
    admission = A/info["admission"]
    stored = verify(admission)["identity"]
    record = read(admission/"admit.json")
    paths = record["paths"]
    net,streets,binary = [A/paths[k] for k in ("network","streets","checker")]
    require(info["gate"]==sha(admission/"manifest.json") and record["proof"]==stored
            and day in record["dates"] and record["status"]=="admitted" and
            stored["rules"]==sources(*MODEL,*CHECKS) and stored["checker"]==sha(binary)
            and stored["network"]==sha(net/"manifest.json") and stored["streets"]==sha(streets/"manifest.json"),
            "Admission dependencies")
    verify(net)
    verify(streets)
    rev = stored["revision"]
    result = handle(rev,day,fd,streets,None,net,binary)
    write(job/(day+".json"),dict(**context(),date=day,result=result))


def schedule(fd,rev,admission):
    base = A/rev/"dispatch"
    base.mkdir(exist_ok=True)
    job = base/f"try_{len(list(base.glob('try_*')))+1:03}"
    job.mkdir()
    permit = read(admission/"admit.json")
    capacity = max(1,min(len(REST),len(os.sched_getaffinity(0))//4))
    order = dict(**context(),admission=str(admission.relative_to(A)),gate=sha(admission/"manifest.json"),
                 tasks=REST,capacity=capacity)
    write(job/"order.json",order)
    pending = REST.copy()
    active, results, errors = {}, {}, {}
    log("admitted",stage=rev,detail=order["gate"],tasks=REST)
    while pending or active:
        for day,p in list(active.items()):
            if p.poll() is None:
                continue
            del active[day]
            exit_record = dict(utc=now(),pid=p.pid,code=p.returncode)
            write(job/(day+"_exit.json"),exit_record)
            if p.returncode:
                errors[day] = exit_record
            else:
                result = read(job/(day+".json"))["result"]
                proof = result["acceptance"]
                path = A/proof["path"]
                verify(path)
                require(sha(path/"manifest.json")==proof["manifest"],"Receipt changed")
                results[day] = result
            log("worker_exit",stage=rev+"/"+day,detail=p.returncode)
        while pending and len(active)<capacity:
            if (available()<max(64,20*(len(active)+1))*2**30 or
                shutil.disk_usage(A).free<permit["first_bytes"]*(len(active)+len(pending))*2 or
                os.getloadavg()[0]>len(os.sched_getaffinity(0))*.85):
                break
            day = pending.pop(0)
            cmd = [sys.executable,"-B","-m","dataset.dongguan.deliver","worker",str(job),day,str(fd)]
            with (job/(day+".log")).open("xb") as f:
                p = sp.Popen(cmd,pass_fds=(fd,),stdout=f,stderr=sp.STDOUT)
            active[day] = p
            snapshot = dict(**process(p.pid),utc=now(),command=cmd)
            write(job/(day+"_start.json"),snapshot)
            log("worker",stage=rev+"/"+day,worker=snapshot)
        if pending or active:
            log("queue",stage=rev,detail=[len(active),len(pending),len(results),len(errors)],
                active=sorted(active),pending=pending,available=available(),free=shutil.disk_usage(A).free)
            time.sleep(20)
    write(job/"result.json",dict(utc=now(),results=results,errors=errors))
    seal(job,order)
    require(not errors and set(results)==set(REST),"Failed workers "+str(errors))
    return results


def all_days(rev,fd):
    preflight()
    rules = sources(*MODEL,*CHECKS)
    with lock("screen_checks"):
        baseline = assess_screen("R3")
    streets,demand,net = first_inputs(rev,fd)
    binary = compile_checker()
    first = handle(rev,FIRST,fd,streets,demand,net,binary,baseline)
    require(rules==sources(*MODEL,*CHECKS),"Source changed during first day")
    admission = gate(rev,first,streets,net,binary,rules)
    results = schedule(fd,rev,admission)
    results[FIRST] = first
    require(rules==sources(*MODEL,*CHECKS) and set(results)==set(DAYS),"Inconsistent generation")
    identity = dict(revision=rev,days=results,admission=str(admission.relative_to(A)),
                    gate=sha(admission/"manifest.json"),rules=rules,network=str(net.relative_to(A)),
                    streets=str(streets.relative_to(A)),network_hash=sha(net/NET))
    def finish(root):
        review = []
        for day in DAYS:
            proof = read(A/results[day]["acceptance"]["path"]/"files/acceptance.json")
            require(proof["network"]==identity["network_hash"] and proof["date"]==day
                    and proof["revision"]==rev,"Inconsistent day "+day)
            if proof["status"]!="accepted":
                review.append(day)
        write(root/"days.json",dict(**identity,review=review))
    code = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    bundle = stage(A/rev/"complete"/code,identity,finish)
    log("bundle",stage=rev,detail=str(bundle))
    require(not read(bundle/"days.json")["review"],"Traffic or integrity review pending")


if __name__=="__main__":
    if sys.argv[1]=="worker":
        _,_,job,date,fd = sys.argv
        worker(Path(job),date,int(fd))
    else:
        rev, = sys.argv[1:]
        with lock("controller") as token:
            try:
                all_days(rev,token)
            except Exception:
                if A.exists() and not (A/"manifest.json").exists():
                    log("controller_failure",stage=rev,detail=traceback.format_exc()[-800:])
                raise
