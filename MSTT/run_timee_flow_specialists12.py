"""One GPU1 queue. The controller never initializes a CUDA context."""
import argparse
import random
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as index
import task_runtime as rt
from MSTT.run_time_decomposition import cmdline, start_ticks, query_gpus, rss_bytes
from MSTT.run_timee_loo_ffn_softmix import idle, resources, GIB
from MSTT.flow_specialists.protocol import (BASE, BRANCH, FREQ, KEYS, MODULE, PLAN, PROJECT, QUEUE, control,
                                  jobs, plan as read_plan, read, record, require, sha, stable, update, work)

ENTRY = "MSTT.run_timee_flow_specialists12"
GPU = {"fit", "test", "timing"}
STARTUP = 4
RESERVE = dict(fit=36, test=32, validation=8, publish=12, check=8, direct=24, seal=64, timing=32, archive_time=4, score=124)


def source():
    require(index.ref() == BRANCH and dr.code_root() == PROJECT == Path.cwd().resolve() and
            socket.gethostname().split(".")[0].lower() == "gpu1" and not os.getenv("TRAFFICFLOW_RESULT_REL")
            and os.getenv("MSTT_AFR_DIRECT") != "1", "GPU1 checkout / environment")
    require(ar.cpu_root() == dr.output_root(), "CPU2 canonical output")
    for path in (dr.tmp_root(), ar.cpu_root()):
        dr.assert_not_code_root_output(path)
        require(os.access(path, os.W_OK | os.X_OK), path)
    paths = ["MSTT", "data_root.py", "experiment_archive.py", "experiment_index.py", "task_runtime.py",
             "experiment_delivery.py", "reimplementation/common", "analysis/mstt_timee_loo_decoupled",
             "analysis/mstt_timee_frozen", "analysis/mstt_timee_high703", "analysis/"+MODULE]
    require(not index.git("diff", "--name-only", "HEAD", "--", *paths), "uncommitted changes to sources")
    return dict(roots=dr.runtime_roots(), mount=os.getenv("TRAFFICFLOW_CPU2_MOUNT_SOURCE"),
                python=sys.executable, plan=sha(PLAN), base=sha(BASE), limit=STARTUP)


def initial(signature, visible):
    plan, code = read_plan(), index.head()
    batch = dr.new_run_id(QUEUE, "p5_p15")
    generation = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())+"_"+code[:10]
    matrix = jobs(batch, generation, plan)
    rel = ar.RESULTS/"audits"/MODULE/batch/"products/report/all"/generation
    require(not (ar.cpu_root()/rel).exists(), rel)
    for job in matrix.values():
        require(not work(job).exists() and not rt.official_result(job["result_rel"]).exists()
                and all(not (ar.cpu_root()/job[k]).exists() for k in ("audit_rel", "validation_rel")), job)
    return dict(batch=batch, generation=generation, plan=plan, jobs=matrix, signature=signature,
                revision=code, base=index.git("rev-parse", "HEAD^").decode().strip(), code=code,
                inputs={}, workers={}, phase="initial", first_exit=None, cycle=0,
                initial_peak=0, initial_observed=0, contention=0, started=index.timestamp(), reservations_peak=0, observed_peak=0,
                locks=lock_inventory(visible), visible=sorted(visible), timing_rel=str(rel.with_name(generation+"_timing")),
                joint_rel=str(rel), seal_rel=str(rel.with_name(generation+"_seal")), completed=[], events=[], fixes=[])


def ticket_lock(w):
    return control()/(w["key"]+".lock")


def invoke(state, w):
    key, action = w["key"], w["action"]
    job = state["jobs"].get(key)
    if action == "check":
        from MSTT.flow_specialists.sources import authenticate
        authenticate(state, key)
    elif action in GPU:
        import torch
        require(action == "timing" or (job is not None and not rt.official_result(job["result_rel"]).exists()), key)
        torch.cuda.set_device(0)
        require(torch.cuda.device_count() == 1 and
                "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == w["gpu_uuid"],
                "CUDA physical UUID mismatch")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.environ["FLOW12_TOKEN"] = w["token"]
        if action == "timing":
            from analysis.mstt_timee_flow_specialists12.timing import benchmark
            return benchmark(state)
        rt.begin_task(job["run_id"])
        if action == "fit":
            from MSTT.flow_specialists.evaluation import fit
            fit(state, job)
        else:
            from MSTT.flow_specialists.evaluation import evaluate
            evaluate(state, job, "test")
    elif action == "validation":
        from MSTT.flow_specialists.delivery import archive_validation
        archive_validation(state, job)
    elif action == "publish":
        from MSTT.flow_specialists.delivery import publish
        publish(state, job)
    elif action == "direct":
        from analysis.mstt_timee_flow_specialists12.calibration import direct
        direct(state, key)
    elif action == "archive_time":
        from analysis.mstt_timee_flow_specialists12.timing import publish
        publish(state)
    elif action == "seal":
        from analysis.mstt_timee_flow_specialists12.calibration import seal
        seal(state)
    elif action == "score":
        from analysis.mstt_timee_flow_specialists12.score import score
        from MSTT.flow_specialists.delivery import archive_joint
        from MSTT.flow_specialists.protocol import scores
        if not (scores(state)/"qc.json").exists():
            score(state)
        archive_joint(state)
    else:
        raise ValueError(action)


def lock_inventory(visible):
    from MSTT.run_time_decomposition import LOCK_DIR
    result = {}
    for uuid in sorted(visible):
        path = rt.gpu_lock_dir()/(uuid+".lock")
        require(path.samefile(LOCK_DIR/path.name) and not path.is_symlink() and
                path.resolve() == dr.tmp_root()/"trafficflow/control/gpu_uuid_locks"/path.name, path)
        info = path.stat()
        result[uuid] = dict(path=str(path), device=info.st_dev, inode=info.st_ino)
    return result


def leases(state):
    active = [w for w in state["workers"].values() if w["status"] in ("running","dispatch")]
    devices = [w["gpu_uuid"] for w in active if w["action"] in GPU]
    require(len(devices) == len(set(devices)) and set(devices) <= set(state["visible"])
            and len({w["key"] for w in active}) == len(active)
            and all(bool(w["gpu_uuid"]) == (w["action"] in GPU) for w in active)
            and (state["phase"] == "open") == bool(state["first_exit"])
            and (state["first_exit"] or len(devices) <= STARTUP), "invalid batch reservations")
    return active, set(devices)


def confirm_fd(fd, uuid, info):
    from MSTT.run_time_decomposition import LOCK_DIR
    path = LOCK_DIR/(uuid+".lock")
    require(lock_inventory([uuid])[uuid] == info and os.path.samefile(f"/proc/self/fd/{fd}", path), path)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # The legacy and new entry points must see contention via a second open file description.
    with path.open("a+") as other:
        try:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError(f"invisible UUID lock: {path}")


def worker(token):
    for _ in range(300):
        state = read(control()/"state.json")
        w = state["workers"][token]
        if w["status"] != "dispatch":
            break
        time.sleep(.2)
    leases(state)
    require(w["status"] == "running" and w["pid"] == os.getpid() == os.getpgrp()
            and w["ticks"] == start_ticks(os.getpid()) and w["gpu_uuid"] == os.environ["CUDA_VISIBLE_DEVICES"]
            and set(w["cpus"]) == os.sched_getaffinity(0) and state["code"] == w["code"] == index.head()
            and source() == state["signature"] and os.environ["TRAFFICFLOW_BATCH_ID"] == state["batch"], token)
    if w["gpu_uuid"]:
        confirm_fd(w["fds"][0], w["gpu_uuid"], w["lock"])
    with ticket_lock(w).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rc = 1
        try:
            invoke(state, w)
            rc = 0
        except Exception as exc:
            traceback.print_exc()
            if w["action"] in ("fit","test","publish"):
                delivery.training_failure(state["jobs"][w["key"]]["result_rel"], exc)
            raise
        finally:
            record(control()/"exits"/(token+".json"), dict(pid=w["pid"], ticks=w["ticks"], code=w["code"],
                   time=index.timestamp(), rc=rc, batch=state["batch"], token=token))


def pending(state):
    done = set(state["completed"])
    if "score-joint" in done:
        return []
    ready = []
    for f in FREQ:
        keys = [k for k in KEYS if state["jobs"][k]["freq"] == f]
        if "check-"+f not in done:
            ready.append(("check", f))
        elif all("validation-"+k in done for k in keys) and "direct-"+f not in done:
            ready.append(("direct", f))
    for key in KEYS:
        if "check-"+state["jobs"][key]["freq"] in done and "fit-"+key not in done:
            ready.append(("fit", key))
        elif "fit-"+key in done and "validation-"+key not in done:
            ready.append(("validation", key))
    if ready:
        return ready
    if "seal-joint" not in done:
        return [("seal","joint")]
    if "timing-cost" not in done:
        ready.append(("timing","cost"))
    elif "archive_time-cost" not in done:
        ready.append(("archive_time","cost"))
    for key in KEYS:
        if "test-"+key not in done:
            ready.append(("test", key))
        elif "publish-"+key not in done:
            ready.append(("publish", key))
    return ready or [("score","joint")]


def cards(visible):
    result = query_gpus(check_compute_mode=True)
    require(visible <= {c["uuid"] for c in result.values()}, "missing GPU telemetry")
    for c in result.values():
        if c["uuid"] in visible:
            require(all(c[k] is not None for k in ("memory_used","memory_free","util")), c)
    return result


def descendants(pid):
    # No multiprocessing loaders or external GPU children are used. Refuse
    # release while any member of this worker's dedicated session survives.
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")",1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(fields[3]) == pid and fields[0] != "Z":
            yield int(path.parent.name)


class Queue:
    def __init__(self, state, visible):
        self.s, self.visible = state, visible
        self.children, self.failed, self.quarantine = {}, set(), set()
        self.last = None
        for w in state["workers"].values():
            if w["status"] == "dispatch":
                # No CUDA is possible until the running/PID handshake is durable.
                w.update(status="interrupted", ended=index.timestamp(), reason="pre-handshake")

    def event(self, action, **details):
        row = dict(action=action, time=index.timestamp(), cycle=self.s["cycle"], phase=self.s["phase"], **details)
        print(row, flush=True)
        self.s["events"].append(row)

    def save(self):
        s = self.s
        active, held = leases(s)
        s["reservations_peak"] = max(len(held), s["reservations_peak"])
        if not s["first_exit"]:
            s["initial_peak"] = max(len(held), s["initial_peak"])
        ids = sorted((w["token"], w["gpu_uuid"], w.get("pid")) for w in active)
        if ids != self.last:
            self.event("active", active=ids, count=len(held))
            self.last = ids
        s["heartbeat"] = index.timestamp()
        record(control()/"state.json", s)

    def poll(self):
        s = self.s
        active, held = leases(s)
        devices = cards(self.visible | held)
        apps = {c["uuid"]:c["pids"] for c in devices.values()}
        measured = set()
        exits = []
        for w in active:
            pid, token, uuid = w["pid"], w["token"], w["gpu_uuid"]
            child = self.children.get(token)
            rc = child.poll() if child else None
            current = start_ticks(pid)
            same = current == w["ticks"]
            if uuid:
                evidence = control()/"device"/(token+".json")
                if evidence.exists() and not w.get("device"):
                    row = read(evidence)
                    require(row["pid"] == pid and row["ticks"] == w["ticks"] and row["uuid"] == uuid
                            and row["batch"] == s["batch"] and row["lock"] == w["lock"], token)
                    w.update(device=row, seen=True)
                if same and pid in apps[uuid]:
                    measured.add(uuid)
                    w.setdefault("observed", index.timestamp())
            if same:
                try:
                    same = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0] != "Z"
                except (FileNotFoundError, ProcessLookupError):
                    same = False
            if same:
                if not child:
                    require(os.getpgid(pid) == pid and cmdline(pid).strip() == " ".join(w["argv"]), token)
                    if uuid:
                        require(os.path.samefile(f"/proc/{pid}/fd/{w['fds'][0]}", w["lock"]["path"]), token)
                w["rss_peak"] = max(w.get("rss_peak",0), rss_bytes(pid))
                continue
            if uuid and (any(pid in pids for pids in apps.values()) or list(descendants(pid))):
                continue
            if child:
                rc = child.wait()
            marker = control()/"exits"/(token+".json")
            end = read(marker) if marker.exists() else {}
            if end:
                require(all(end[k] == w[k] for k in ("pid","ticks","code","token")) and end["batch"]==s["batch"], token)
            exits.append((end.get("time", index.timestamp()), token, rc, end))
        s["measured"] = sorted(measured)
        s["observed_peak"] = max(s["observed_peak"], len(measured))
        if not s["first_exit"]:
            s["initial_observed"] = max(s["initial_observed"], len(measured))
        for _, token, rc, end in sorted(exits):
            w = s["workers"][token]
            action, key = w["action"], w["key"]
            name = action+"-"+key
            good = end.get("rc") == 0 and rc in (0,None) and (not w["gpu_uuid"] or w.get("seen"))
            w.update(ended=index.timestamp(), exit=rc if rc is not None else end.get("rc"),
                     receipt=end, status="done" if good else "failed", release_cycle=s["cycle"])
            if w.get("seen") and not s["first_exit"]:
                s["first_exit"] = dict(token=token, pid=w["pid"], ticks=w["ticks"], uuid=w["gpu_uuid"],
                                       released=w["ended"], cycle=s["cycle"], exit=w["exit"])
                s["phase"] = "open"
                self.event("lift", evidence=s["first_exit"])
                self.event("rescan", cards=sorted(c["uuid"] for c in cards(self.visible).values()
                                                 if c["uuid"] in self.visible), released=token)
            if good:
                if action == "check":
                    s["inputs"][key] = read(control()/"inputs"/(key+".json"))
                    for j in s["jobs"].values():
                        if j["freq"] == key:
                            update(s, j["key"], "核验窗口、E 与只读 S、冻结专家回执，测试内容未开放", stage="validation")
                s["completed"].append(name)
            else:
                self.failed.add(name)
                if action in GPU:
                    # A fit error can affect the whole initialization family.
                    self.quarantine.add((action, s["jobs"].get(key,{}).get("from_scratch")))
                affected = [j["key"] for j in s["jobs"].values() if j["freq"]==key] if action=="check" else [key]
                for task in affected:
                    update(s, task, f"{token} 退出 {rc}，保留日志，待恢复", failed=True,
                           stage="validation" if action in ("check","validation","fit") else action)
            self.save()

    def reserve(self, held, action, key):
        s = self.s
        if not s["first_exit"] and len(held) >= STARTUP:
            return None
        for i, card in sorted(cards(self.visible).items()):
            if not idle(card, self.visible-held):
                continue
            uuid = card["uuid"]
            info = s["locks"][uuid]
            stream = Path(info["path"]).open("r+")
            keep = False
            try:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    s["contention"] += 1
                    self.event("contended", uuid=uuid, key=key, lock=info)
                    continue
                confirm_fd(stream.fileno(), uuid, info)
                fresh = cards(self.visible)[i]
                if fresh["uuid"] != uuid or not idle(fresh, self.visible-held):
                    self.event("busy", uuid=uuid, key=key)
                    continue
                active, current = leases(s)
                require(current == held and (action,key) in pending(s) and all(w["key"]!=key for w in active)
                        and (s["first_exit"] or len(current)<STARTUP), key)
                stream.seek(0)
                stream.truncate()
                stream.write(json.dumps(dict(batch=s["batch"], key=key, pid=os.getpid(), time=index.timestamp()))+"\n")
                stream.flush()
                keep = True
                return uuid, stream
            finally:
                if not keep:
                    stream.close()

    def launch(self, key, action, cpus, reserved):
        s = self.s
        require(index.head() == s["code"] and s["signature"] == source(), "execution revision")
        token = f"{action}-{key}-{len(s['workers']):03d}"
        argv = [sys.executable, "-B", "-u", "-m", ENTRY, "worker", token]
        log = control()/"logs"/(token+".log")
        gpu, fds = (reserved[0],[reserved[1].fileno()]) if reserved else ("",[])
        env = dict(rt.runtime_env(), CUDA_VISIBLE_DEVICES=gpu, FLOW12_CODE=s["code"], TRAFFICFLOW_BATCH_ID=s["batch"],
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        w = dict(key=key, action=action, token=token, gpu_uuid=gpu, fds=fds, cpus=cpus, argv=argv,
                 lock=s["locks"].get(gpu), cycle=s["cycle"], phase=s["phase"], log=str(log),
                 code=s["code"], started=index.timestamp(), status="dispatch")
        s["workers"][token] = w
        self.save()
        log.parent.mkdir(exist_ok=True)
        with log.open("x") as stream:
            child = subprocess.Popen(["taskset","--cpu-list",",".join(map(str,cpus)),*argv], pass_fds=fds,
                                     cwd=PROJECT, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
        self.children[token] = child
        w.update(status="running", pid=child.pid, ticks=start_ticks(child.pid))
        require(w["ticks"], token)
        self.save()

    def run(self):
        s = self.s
        while True:
            s["cycle"] += 1
            self.poll()
            active, held = leases(s)
            tasks = pending(s)
            ready = [(a,k) for a,k in tasks if a+"-"+k not in self.failed and
                     (a,s["jobs"].get(k,{}).get("from_scratch")) not in self.quarantine and
                     not any(w["key"]==k for w in active)]
            if s["first_exit"] and s["cycle"] == s["first_exit"]["cycle"]:
                self.event("refill", ready=ready, held=sorted(held))
            if not ready and not active:
                require(not self.failed and not tasks, sorted(self.failed))
                return
            s["wait"] = None
            if ready:
                res = s["resources"] = resources(active)
                res["io"] = float(Path("/proc/pressure/io").read_text().split("full avg10=")[1].split()[0])
                res["load"] = os.getloadavg()[0]
                cpus = res["cpus"][:]
                room = res["headroom"]-sum(max(0,RESERVE[w["action"]]-16)*GIB for w in active)
                unavailable = False
                for act,key in sorted(ready, key=lambda pair: pair[0] in GPU):
                    if (not cpus or room < RESERVE[act]*GIB or max(res["io"], res["pressure"]) > 20
                            or res["load"] > 1.5*os.cpu_count() or res["tmp_free"] < 100*GIB
                            or res["output_free"] < 120*GIB):
                        s["wait"] = "CPU, memory or disk headroom"
                        continue
                    if act in GPU and unavailable:
                        continue
                    reserved = self.reserve(held, act, key) if act in GPU else None
                    if act in GPU and not reserved:
                        unavailable = True
                        s["wait"] = "initial limit" if not s["first_exit"] and len(held)>=STARTUP else "idle UUID lock"
                        continue
                    size = min(len(cpus), 8 if act in ("direct","seal","score") else 3 if act in GPU else 1)
                    try:
                        self.launch(key, act, cpus[:size], reserved)
                    finally:
                        if reserved:
                            reserved[1].close()  # never unlock the inherited open file description
                    active, held = leases(s)
                    del cpus[:size]
                    room -= RESERVE[act]*GIB
            s["backoff"] = random.uniform(3.,6.)
            self.save()
            time.sleep(s["backoff"])


def validate_dispatch(s):
    require(s["first_exit"] and s["phase"]=="open" and 0 < s["observed_peak"] <= s["reservations_peak"]
            <= len(s["visible"]) and s["initial_observed"] <= s["initial_peak"] <= STARTUP, "GPU peaks")
    lifts = [e for e in s["events"] if e["action"]=="lift"]
    require(len(lifts)==1 and lifts[0]["evidence"] == s["first_exit"] and
            any(e["action"]=="rescan" and e["cycle"]==lifts[0]["cycle"] for e in s["events"]), "transition")
    for e in s["events"]:
        if e["action"]=="active":
            uuids = [u for _,u,_ in e["active"] if u]
            require(len(set(uuids))==len(uuids)==e["count"] and set(uuids)<=set(s["visible"])
                    and (e["phase"]=="open" or len(uuids)<=STARTUP), e)
    for w in s["workers"].values():
        if w["status"]=="done":
            require(w["exit"]==0 and w["receipt"]["rc"]==0 and (w["action"] not in GPU or
                    (w["device"]["uuid"]==w["gpu_uuid"] and w["lock"]==s["locks"][w["gpu_uuid"]])), w["token"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "resume", "status", "worker"))
    parser.add_argument("token", nargs="?")
    parser.add_argument("--compatible-from")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    require(not args.audit_only or args.action == "resume", "audit-only requires resume")
    path = control()/"state.json"
    if args.action == "worker":
        return worker(args.token)
    if args.action == "status":
        s = read(path)
        print(json.dumps({k: s.get(k) for k in ("batch", "stage", "code", "controller", "completed", "error",
                                               "wait", "phase", "first_exit", "cycle", "initial_peak", "initial_observed", "contention", "observed_peak", "reservations_peak", "heartbeat")}))
        for w in leases(s)[0]:
            p = control()/"progress"/(w["key"]+".json")
            print(w["token"], w["pid"], w["gpu_uuid"], read(p) if p.exists() else "")
        return
    # Enumerate the inherited mask in a short-lived driver-only process.
    visible = set(subprocess.check_output([sys.executable, "-B", "-c",
                  "from MSTT.run_timee_loo_ffn_softmix import visible_uuids; print(*visible_uuids())"],
                  text=True).split())
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    require(visible and shutil.which("taskset"), "no visible physical GPUs")
    signature = source()
    rt.scheduler_dir(QUEUE)
    with (control()/"batch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "start":
            require(not path.exists() and not (control()/"logs").exists(), "existing batch, use resume")
            s = initial(signature, visible)
            for folder, needed in ((dr.tmp_root(), 220), (ar.cpu_root(), 180)):
                require(shutil.disk_usage(folder).free > needed*GIB and os.statvfs(folder).f_favail > 50000, folder)
            record(path, s)
        else:
            s = read(path)
            if args.audit_only:
                require(all("publish-"+k in s["completed"] for k in KEYS), "finish publishing before CPU-only score")
            if s.get("stage") == "verified":  # no new work under this batch ID
                print("Already verified", s["batch"])
                return
            require(s["signature"] == signature and s["plan"] == read_plan() and
                    s["jobs"] == jobs(s["batch"], s["generation"], s["plan"]), "changed execution identity")
            if s.get("controller"):
                s.setdefault("previous_controllers", []).append(
                    {k: s.get(k) for k in ("controller", "code", "stage", "heartbeat", "error")})
            if index.head() != s["code"]:
                require(args.compatible_from == s["code"], "review revision and supply --compatible-from")
                index.git("merge-base", "--is-ancestor", s["code"], index.head())
                s["fixes"].append(dict(before=s["code"], after=index.head(), time=index.timestamp(),
                                       done=s["completed"][:]))
                s["code"] = index.head()
        require(visible & set(s["visible"]), "original GPU visibility lost")
        require(s["locks"] == lock_inventory(s["visible"]), "lock path, inode or device changed")
        for f, identity in s["inputs"].items():
            require(identity == read(control()/"inputs"/(f+".json")), f)
        if s.get("stage") == "interrupted":
            s["resume_time"] = index.timestamp()
        s.update(controller=dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), argv=sys.argv, cwd=str(PROJECT)),
                 stage="running", error=None)
        os.environ["TRAFFICFLOW_BATCH_ID"] = s["batch"]
        q = Queue(s, visible & set(s["visible"]))
        q.save()
        for job in s["jobs"].values():
            delivery.remember_run(job["result_rel"])
        update(s, "joint", "登记十二项，锁定责任路、系数清单、留日与配对规则" if args.action == "start" else "核对既有任务后续接")
        try:
            q.run()
            validate_dispatch(s)
            s["stage"] = "verified"
        except Exception as exc:
            s.update(stage="interrupted", error=repr(exc))
            raise
        finally:
            q.save()


if __name__ == "__main__":
    main()
