"""One GPU1 queue. The controller never initializes a CUDA context."""
import argparse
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
from MSTT.run_time_decomposition import GpuLease, cmdline, start_ticks, query_gpus, rss_bytes
from MSTT.run_timee_loo_ffn_softmix import idle, resources, GIB
from MSTT.high703.protocol import (BASE, BRANCH, FREQ, KEYS, MODULE, PLAN, PROJECT, QUEUE, control, inspect,
                                  jobs, plan as read_plan, read, record, require, sha, stable, update, work)

ENTRY = "MSTT.run_timee_high703"
GPU = {"fit", "test"}
LIMIT = 4
RESERVE = dict(fit=36, test=32, validation=8, publish=12, check=8, seal=36, score=64)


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
             "analysis/mstt_timee_frozen", "analysis/"+MODULE]
    require(not index.git("diff", "--name-only", "HEAD", "--", *paths), "uncommitted changes to sources")
    return dict(roots=dr.runtime_roots(), mount=os.getenv("TRAFFICFLOW_CPU2_MOUNT_SOURCE"),
                python=sys.executable, plan=sha(PLAN), base=sha(BASE), limit=LIMIT)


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
                inputs={}, workers={}, started=index.timestamp(), reservations_peak=0, observed_peak=0,
                visible=sorted(visible), joint_rel=str(rel), seal_rel=str(rel.with_name(generation+"_seal")), completed=[], events=[], fixes=[])


def ticket_lock(w):
    return control()/(w["key"]+".lock")


def invoke(state, w):
    key, action = w["key"], w["action"]
    job = state["jobs"].get(key)
    if action == "check":
        identity = inspect(state["jobs"]["High703-"+key], state["plan"], defer_test=True)
        stable(control()/"inputs"/(key+".json"), identity)
    elif action in GPU:
        import torch
        require(job is not None and not rt.official_result(job["result_rel"]).exists(), key)
        torch.cuda.set_device(0)
        require(torch.cuda.device_count() == 1 and
                "GPU-"+str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") == w["gpu_uuid"],
                "CUDA physical UUID mismatch")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        rt.begin_task(job["run_id"])
        if action == "fit":
            from MSTT.high703.evaluation import fit
            fit(state, job)
        else:
            from MSTT.high703.evaluation import evaluate
            evaluate(state, job, "test")
    elif action == "validation":
        from MSTT.high703.delivery import archive_validation
        archive_validation(state, job)
    elif action == "publish":
        from MSTT.high703.delivery import publish
        publish(state, job)
    elif action == "seal":
        from analysis.mstt_timee_high703.calibration import seal
        seal(state)
    elif action == "score":
        from analysis.mstt_timee_high703.score import score
        from MSTT.high703.delivery import archive_joint
        from MSTT.high703.protocol import scores
        if not (scores(state)/"qc.json").exists():
            score(state)
        archive_joint(state)
    else:
        raise ValueError(action)


def leases(state):
    busy = [w for w in state["workers"].values() if w["status"] in ("running", "dispatch")]
    devices = [w["gpu_uuid"] for w in busy if w["action"] in GPU]
    require(len(devices) == len(set(devices)) <= LIMIT and all(g in state["visible"] for g in devices)
            and all(bool(w["gpu_uuid"]) == (w["action"] in GPU) for w in busy)
            and LIMIT == state["signature"]["limit"] == state["plan"]["max_devices"], "GPU reservation registry")
    return busy, set(devices)


def worker(token):
    path = control()/"state.json"
    for _ in range(200):
        state = read(path)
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
        for fd, target in zip(w["fds"], [rt.gpu_lock_dir()/(w["gpu_uuid"]+".lock"),
                                         control()/f"slot{w['slot']}.lock"], strict=True):
            require(0 <= w["slot"] < LIMIT and os.path.samefile(f"/proc/self/fd/{fd}", target), target)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with ticket_lock(w).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            invoke(state, w)
        except Exception as exc:
            if w["action"] in ("fit", "test", "publish"):
                delivery.training_failure(state["jobs"][w["key"]]["result_rel"], exc)
            traceback.print_exc()
            raise
        record(control()/"exits"/(token+".json"), dict(pid=w["pid"], ticks=w["ticks"], code=w["code"], rc=0))


def pending(state):
    done = set(state["completed"])
    if "score-joint" in done:
        return []
    result = []
    for f in FREQ:
        if "check-"+f not in done:
            result.append(("check", f))
    for key in KEYS:
        if "check-"+state["jobs"][key]["freq"] in done and "fit-"+key not in done:
            result.append(("fit", key))
        elif "fit-"+key in done and "validation-"+key not in done:
            result.append(("validation", key))
    if result:
        return result
    if "seal-joint" not in done:
        return [("seal", "joint")]
    for key in KEYS:
        if "test-"+key not in done:
            result.append(("test", key))
        elif "publish-"+key not in done:
            result.append(("publish", key))
    return result or [("score", "joint")]


class Queue:
    def __init__(self, state, visible):
        self.s = state
        self.visible = visible
        self.children = {}
        self.failed = set()
        self.last = None
        for w in state["workers"].values():
            if w["status"] == "dispatch":
                # The child cannot pass the PID handshake in this state.
                w["status"] = "interrupted"

    def save(self):
        active, devices = leases(self.s)
        self.s["reservations_peak"] = max(len(devices), self.s["reservations_peak"])
        ids = sorted((w["token"], w["gpu_uuid"], w.get("pid")) for w in active)
        if ids != self.last:
            row = dict(time=index.timestamp(), active=ids, count=len(devices))
            print(row, flush=True)
            self.s["events"].append(row)
            self.last = ids
        self.s["heartbeat"] = index.timestamp()
        record(control()/"state.json", self.s)

    def poll(self):
        active, held = leases(self.s)
        devices = query_gpus(check_compute_mode=True)
        measured = {c["uuid"] for c in devices.values() for w in active if w["pid"] in c["pids"]}
        require(measured <= held and len(measured) <= LIMIT, measured)
        self.s["observed_peak"] = max(self.s["observed_peak"], len(measured))
        self.s["measured"] = sorted(measured)
        for w in active:
            pid, token = w["pid"], w["token"]
            child = self.children.get(token)
            rc = child.poll() if child else None
            if start_ticks(pid) == w["ticks"]:
                if not child:
                    require(os.getpgid(pid) == pid and cmdline(pid).strip() == " ".join(w["argv"]),
                            f"ambiguous orphan {token}")
                w["rss_peak"] = max(w.get("rss_peak", 0), rss_bytes(pid))
                if w["gpu_uuid"] in measured:
                    require(any(c["uuid"] == w["gpu_uuid"] and pid in c["pids"] for c in devices.values()), pid)
                    w["seen"] = True
                continue
            if any(pid in c["pids"] for c in devices.values()):
                continue
            if child:
                rc = child.wait()
            action, key = w["action"], w["key"]
            name = action+"-"+key
            marker = control()/"exits"/(token+".json")
            ok = marker.exists() and read(marker) == dict(pid=pid, ticks=w["ticks"], code=w["code"], rc=0)
            w.update(ended=index.timestamp(), exit=rc, status="done" if ok and rc in (0, None) else "failed")
            if w["status"] == "done":
                if action == "check":
                    self.s["inputs"][key] = read(control()/"inputs"/(key+".json"))
                    update(self.s, "High703-"+key, "同频 E、窗口签名、scaler、日程与类别核验通过", stage="validation")
                self.s["completed"].append(name)
            else:
                self.failed.add(name)
                for task in (["High703-"+key] if action == "check" else [key]):
                    update(self.s, task, f"{token} 退出 {rc}，保留日志，待恢复", failed=True,
                           stage="validation" if action in ("check", "validation", "fit") else action)
            self.save()

    def reserve(self, held):
        if len(held) >= LIMIT:
            return None
        for slot in range(LIMIT):
            quota = (control()/f"slot{slot}.lock").open("a+")
            try:
                fcntl.flock(quota, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                quota.close()
                continue
            for i, card in sorted(query_gpus(check_compute_mode=True).items()):
                if not idle(card, self.visible-held):
                    continue
                lease = GpuLease(card["uuid"])
                if lease.acquire(dict(queue=QUEUE, pid=os.getpid(), time=index.timestamp())):
                    fresh = query_gpus(check_compute_mode=True).get(i)
                    if fresh and fresh["uuid"] == lease.uuid and idle(fresh, self.visible-held):
                        return slot, quota, lease
                    lease.release()
            quota.close()
            return None

    def launch(self, key, action, cpus, reserved):
        s = self.s
        require(index.head() == s["code"] and s["signature"] == source(), "execution revision")
        token = f"{action}-{key}-{len(s['workers']):03d}"
        argv = [sys.executable, "-B", "-u", "-m", ENTRY, "worker", token]
        log = control()/"logs"/(token+".log")
        gpu, fds, slot = "", [], None
        if reserved:
            slot, quota, lease = reserved
            gpu, fds = lease.uuid, [lease.handle.fileno(), quota.fileno()]
        env = dict(rt.runtime_env(), CUDA_VISIBLE_DEVICES=gpu, HIGH703_CODE=s["code"], TRAFFICFLOW_BATCH_ID=s["batch"],
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        w = dict(key=key, action=action, token=token, gpu_uuid=gpu, fds=fds, slot=slot, cpus=cpus, argv=argv,
                 log=str(log), code=s["code"], started=index.timestamp(), status="dispatch")
        s["workers"][token] = w
        self.save()
        log.parent.mkdir(exist_ok=True)
        with log.open("x") as stream:
            child = subprocess.Popen(["taskset", "--cpu-list", ",".join(map(str, cpus)), *argv], pass_fds=fds,
                                     cwd=PROJECT, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
        self.children[token] = child
        w.update(status="running", pid=child.pid, ticks=start_ticks(child.pid))
        require(w["ticks"], token)
        self.save()

    def run(self):
        while True:
            self.poll()
            active, held = leases(self.s)
            tasks = pending(self.s)
            ready = [(a, k) for a, k in tasks if a+"-"+k not in self.failed and
                     not any(w["key"] == k for w in active)]
            if not ready and not active:
                require(not self.failed and not tasks, sorted(self.failed))
                return
            if ready:
                res = self.s["resources"] = resources(active)
                res["io"] = float(Path("/proc/pressure/io").read_text().split("full avg10=")[1].split()[0])
                res["load"] = os.getloadavg()[0]
                cpus = res["cpus"][:]
                room = res["headroom"]-sum(max(0, RESERVE[w["action"]]-16)*GIB for w in active)
                self.s["wait"] = "waiting for safe CPU, RAM and disk headroom"
                for act, key in sorted(ready, key=lambda pair: pair[0] in GPU):
                    if (not cpus or room < RESERVE[act]*GIB or max(res["io"], res["pressure"]) > 20
                            or res["load"] > 1.5*os.cpu_count() or res["tmp_free"] < 100*GIB
                            or res["output_free"] < 120*GIB):
                        continue
                    reserved = self.reserve(held) if act in GPU else None
                    if act in GPU and not reserved:
                        self.s["wait"] = "visible idle card, 16 GiB, free slot and UUID lock"
                        continue
                    size = min(len(cpus), 8 if act in ("seal", "score") else 3 if act in GPU else 1)
                    try:
                        self.launch(key, act, cpus[:size], reserved)
                    finally:
                        if reserved:
                            reserved[2].handle.close()
                            reserved[1].close()
                    active, held = leases(self.s)
                    del cpus[:size]
                    room -= RESERVE[act]*GIB
                    self.s["wait"] = None
            self.save()
            time.sleep(5 if active else 15)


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
                                               "wait", "observed_peak", "reservations_peak", "heartbeat")}))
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
            if s.get("stage") == "verified":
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
        for f, identity in s["inputs"].items():
            require(identity == read(control()/"inputs"/(f+".json")), f)
        s.update(controller=dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), argv=sys.argv, cwd=str(PROJECT)),
                 stage="running", error=None)
        os.environ["TRAFFICFLOW_BATCH_ID"] = s["batch"]
        q = Queue(s, visible & set(s["visible"]))
        q.save()
        for job in s["jobs"].values():
            delivery.remember_run(job["result_rel"])
        update(s, "joint", "登记四项，锁定方案" if args.action == "start" else "核对既有任务后续接")
        try:
            q.run()
            require(0 < s["observed_peak"] <= s["reservations_peak"] <= LIMIT, "peak")
            s["stage"] = "verified"
        except Exception as exc:
            s.update(stage="interrupted", error=repr(exc))
            raise
        finally:
            q.save()


if __name__ == "__main__":
    main()
