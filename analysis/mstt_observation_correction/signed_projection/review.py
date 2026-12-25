"""Seal the reviewed interpretation alongside the accepted frequency tables."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import sys

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.run_signed_projection import stage_version
from MSTT.signed_projection_protocol import (AUDIT, BATCH, BRANCH, DOCS, FREQ, NAME, OPS, guard, PLAN, ROOT, STATUS,
                                           graph, product, read, require, versions, write)
from .report import acceptance


def dispatch_evidence(evidence):
    """Reconstruct simultaneous reservations independently of the controller's peak field."""
    pending, locks, failures = {}, {}, {}
    peak = used = launched = 0
    occupancy, probe_errors = [], []
    repairs = {ar.sha(p.parent/"batch.json"):read(p) for p in (OPS/"repairs").glob("*/repair.json")}
    for line in (OPS/"dispatch.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind, token = event["event"], event.get("attempt")
        uid = event.get("uuid")
        if kind == "probe_error":
            probe_errors.append(event)
        elif kind == "reserve":
            require(token not in pending and (not uid or uid not in pending.values()), event)
            pending[token] = uid
            if uid:
                path = runtime.gpu_lock_dir()/(uid+".lock")
                info = path.stat()
                locks[uid] = dict(path=str(path.resolve()),dev=info.st_dev,inode=info.st_ino)
                require(event["lock"] == locks[uid], event)
        elif kind == "launch":
            require(pending[token] == uid, event)
            launched += 1
        elif kind == "exit":
            require(pending.pop(token) == uid, event)
            stage,key = event["node"]
            folder = OPS/"attempts"/stage/key/token
            start = read(folder/("started.json" if (folder/"started.json").exists() else "request.json"))
            end = read(folder/"exit.json")
            require(start["uuid"] == uid and start["attempt"] == token and end["exit_code"] == event["rc"]
                    and event["used_gpu"] == end["used_gpu"], folder)
            if end["used_gpu"]:
                gpu = read(folder/"gpu.json")
                require(gpu["pid"] == start["pid"] and gpu["uuid"] == uid and start["lock"] == locks[uid]
                        and gpu["mapped"].removeprefix("GPU-").lower() == uid[4:].lower(), folder)
                occupancy.extend([(gpu["started"],1),(end["ended"],-1)])
                used += 1
            if (folder/"failure.json").exists():
                replacement = evidence["records"][stage+"/"+key]
                require(replacement["attempt"] != token and replacement["end"] > end["ended"], folder)
                repair = repairs.get(start["batch_sha"])
                if repair:
                    require(key in repair["archived"] or stage!="train" or not end["used_gpu"],key)
                failures[token] = dict(stage=stage,key=key,head=start["head"],repair=repair,
                                       successful=replacement["attempt"],result=replacement["sha256"])
        occupied = sorted(u for u in pending.values() if u)
        peak = max(peak,len(occupied))
        if "occupied" in event:
            require(occupied == sorted(event["occupied"]), event)
    require(not pending and peak==evidence["peak"],peak)
    running = actual = 0
    for _,delta in sorted(occupancy):
        running += delta
        actual = max(actual,running)
    require(running==0 and 0<actual<=peak,(running,actual,peak))
    return dict(peak=peak,gpu_peak=actual,locks=locks,launched=launched,used=used,recovered=failures,
                probe_errors=probe_errors)


def link_recoveries(item, evidence, batch):
    for attempt, record in evidence["dispatch"]["recovered"].items():
        stage, key = record["stage"], record["key"]
        ref = "/".join((stage,key,attempt))
        entry = idx.event("failure",[NAME,ref],BATCH)
        require(entry.get("failure") and entry["code"] == record["head"],ref)
        if key in batch["jobs"]:
            training = delivery.training_event(batch["jobs"][key]["relative_path"],BATCH)
            entry.update(conditions=training["conditions"],runs=training["archive"]["path"])
        repair = record["repair"]
        cause = repair["reason"] if repair else "详见失败日志"
        version = repair["head"] if repair else evidence["records"][stage+"/"+key]["head"]
        entry.update(identity=f"{NAME} / 失败现场 {ref}",archive=item["archive"],reports=item["reports"],
                     scope=f"本次尝试失败。{cause}。已修复 {version}，通过的尝试 {record['successful']}。"
                           "回执指向终稿中的故障证据。")
        idx.update(entry)


def review(body):
    batch,status = read(PLAN),read(STATUS)
    require(status["batch"] == batch["batch"] == BATCH and status["finished"] and
            not any(status[k] for k in ("active","outstanding","ready","failed","stopped"))
            and set(status["done"]) == {"/".join(n) for n in graph()}
            and not list((OPS/"active").glob("*/*.json")) and read(OPS/"exit.json")["exit_code"]==0, status["pid"])
    evidence = acceptance()
    require({k:r["sha256"] for k,r in evidence["records"].items()} == status["done"],"receipt mismatch")
    code = versions()
    for name, row in evidence["records"].items():
        require(row["version"] == stage_version(row["stage"],code), name)
    evidence["review"] = dict(head=idx.head(), sha256=code["audit"]["review"])
    evidence["dispatch"] = dispatch_evidence(evidence)
    require(len(evidence["records"])==78 and len(batch["calibration"])==20,PLAN)
    summary = product("summary","all")["archive"]
    source = ar.verify(summary)
    require(read(source/"summary.json")["pins"] == {f:product("score",f)["archive"] for f in FREQ},source)
    require(BATCH in body and source.name in body and all(f"({f}/FULL_REPORT.md)" in body for f in FREQ),source.name)
    generation = "review_"+ar.identifier([status["done"],evidence["review"],body])[:24]
    target = AUDIT/generation
    target.mkdir(parents=True,exist_ok=True)
    reports = ["REPORT.md"]
    for f in FREQ:
        file = f+"/FULL_REPORT.md"
        reports.append(file)
        (target/f).mkdir(exist_ok=True)
        shutil.copyfile(source/file,target/file)
    (target/"REPORT.md").write_text(body,encoding="utf-8")
    write(target/"acceptance.json",evidence)
    for file in ("batch.json","physical.json","status.json","exit.json","dispatch.jsonl","controller.log"):
        shutil.copyfile(OPS/file,target/file)
    for file in OPS.glob("failure_*.json"):
        shutil.copyfile(file,target/file.name)
    for file in OPS.glob("attempts/*/*/*/*"):
        if file.suffix in (".json",".log"):
            dest = target/file.relative_to(OPS)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(file,dest)
    for directory in ("controllers","repairs","receipts"):
        if (OPS/directory).exists():
            shutil.copytree(OPS/directory,target/directory,dirs_exist_ok=True)
    jobs = [*batch["jobs"].values(),*batch["reuse"].values()]
    scope = "16 项完整训练、四频 E0/H 复用、20 组验证系数及原件逐文件回读通过"
    if evidence["dispatch"]["probe_errors"]:
        scope += f"。调度探测异常 {len(evidence['dispatch']['probe_errors'])} 次，恢复经过见总报告"
    item = delivery.deliver(target,DOCS/generation,batch=BATCH,module=NAME,generation=generation,
                            runs=[j["relative_path"] for j in jobs],reports=reports,
                            scope=scope)
    require(item["index"]=="written" and ar.verify(item["archive"]) == ar.cpu_root()/item["archive"]["path"],target)
    require(len(item["reports"]) == 5 and len(jobs) == 24, generation)
    for j in jobs:
        entry = delivery.training_event(j["relative_path"],BATCH)
        require(entry["archive"]["path"] in evidence["objects"],j["key"])
        entry["reports"] = item["reports"]
        entry["linked_audit"] = f"{generation} · {item['archive']['receipt']}"
        model = product("freeze",j["frequency"])["models"][j["arm"]]
        scope = "正式训练 100 轮"
        if j["arm"] in ("E0","H"):
            # The delivery key survives a controller repair. Cite the accepted verification,
            # while keeping earlier receipts and the original training archive intact.
            row = evidence["records"]["reuse/"+j["key"]]
            pin = product("reuse",j["key"])
            require(pin["archive"] == entry["archive"] == model["archive"] and pin["sha"] == model["sha"],j["key"])
            entry["code"] = row["head"]
            scope = f"只读复用 · 有效核验 {row['attempt']}"
            for old in sorted((OPS/"attempts/reuse"/j["key"]).glob("*/superseded_receipt.json")):
                previous = read(old)
                scope += f" · 旧核验 {previous['attempt']} @ {previous['head']} 已替代"
        entry["scope"] = f"{scope} · {j['arm']} · 主轮 {model['epoch']+1} · 主权重 SHA-256 {model['sha']}"
        idx.update(entry)
    link_recoveries(item,evidence,batch)
    for path in idx.control().glob("*.json"):
        entry = read(path)
        if (entry.get("batch")==BATCH and entry["kind"]=="audit" and "archive" in entry
                and entry["archive"]["path"] in evidence["objects"]):
            entry.update(reports=item["reports"],scope="本代已核验，见终稿及分频附表")
            idx.update(entry)
    write(OPS/"review.json",dict(gpu_peak=evidence["dispatch"]["gpu_peak"],generation=generation,archive=item["archive"],reports=item["reports"],
                                 summary=summary,index=item["key"],peak=evidence["peak"],contention=evidence["contention"]))
    print(generation,item["archive"])


if __name__=="__main__":
    require(os.environ.get("TRAFFICFLOW_BATCH_ID")==BATCH and socket.gethostname()=="gpu1" and ROOT==Path.cwd() and idx.ref()==BRANCH,ROOT)
    guard()
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        review(sys.stdin.read())
