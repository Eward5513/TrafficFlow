"""Single local controller. A GPU lease spans dispatch through process-group exit."""
import argparse
import fcntl
import importlib
import json
import random
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from task_runtime import gpu_lock_dir, tasks_root
from MSTT.run_temporal_mix_e_stage2 import lock, GIB, THREAD_VARIABLES
from MSTT.run_time_decomposition import start_ticks
from ..resources import mount
from ..share96.scheduler import budget, constraints, free, group_alive, pool, probe_cards
from ..share96.parts import seal, verify
from ..share96.runtime import checked, persist, runtime
from .. import posgen96 as profile
from . import CODE, INITIAL_LIMIT, MODULE, check, digest, read, write

STATE = "state.json"
POLL = 10


def ops():
    return profile.ops()


def lock_identity(uid):
    path = gpu_lock_dir()/(uid+".lock")
    check(path == path.resolve() and path.is_file(), path)
    info = path.stat()
    return dict(path=str(path), device=info.st_dev, inode=info.st_ino)


def verify_exclusion(uid, shared):
    path = gpu_lock_dir()/(uid+".lock")
    check(os.path.samestat(path.stat(), os.fstat(shared.fileno())), path)
    try:
        probe = lock(path)
    except BlockingIOError:
        return
    probe.close()
    raise RuntimeError("independent description did not see UUID lock")


def environment():
    check(os.environ["TRAFFICFLOW_BATCH_ID"] == profile.BATCH, "batch binding")
    check(socket.gethostname().split(".")[0].lower() == "gpu1" and CODE == dr.code_root(), "GPU1 checkout")
    check(idx.ref() == "exp/mstt-rep_learning", "wrong branch")
    locks = gpu_lock_dir()
    check(locks == dr.tmp_root()/"trafficflow/control/gpu_uuid_locks" and locks == locks.resolve()
          and not locks.is_relative_to(CODE) and os.access(locks, os.W_OK | os.X_OK), "local lock root")
    root = ar.cpu_root()
    check(root == dr.output_root() and Path(os.environ["TRAFFICFLOW_CPU2_ROOT"]) == root, "CPU2 output")
    official = mount(root, canonical=True, writable=True)
    bulk = Path(os.environ["TRAFFICFLOW_BULK_ROOT"])
    scratch = mount(bulk, writable=True)
    check(bulk == bulk.resolve() and not bulk.is_relative_to(root/ar.RESULTS)
          and not bulk.is_relative_to(dr.xuancheng26_training_3s_root())
          and not bulk.is_relative_to(CODE) and scratch["device"] == official["device"]
          and official["source"] == scratch["source"] == os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"],
          "CPU2 scratch mismatch")
    check(official["inodes"] > 50000 and official["free"] > 64*GIB, "CPU2 capacity")
    return dict(code=str(CODE), inputs=str(dr.data_root()), output=str(root), tasks=str(tasks_root()),
                tmp=str(dr.tmp_root()), locks=str(locks), python=sys.executable, canonical=os.environ["TRAFFICFLOW_CPU2_CANONICAL"],
                source=official["source"]), official


def worktree():
    paths = ["MSTT", "analysis/"+MODULE, "analysis/mstt_temporal_mix_e_stage2_audit", "task_runtime.py",
             "experiment_archive.py", "experiment_index.py", "experiment_delivery.py", "data_root.py",
             "reimplementation/common", "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv",
             ":(exclude)analysis/"+MODULE+"/report/**"]
    check(not subprocess.check_output(["git", "status", "--porcelain", "--", *paths], cwd=CODE).strip(),
          "uncommitted executable inputs")
    return idx.head()


def identity(state, code):
    env, _ = environment()
    check(state["env"] == env and state["protocol"] == digest(profile.SPEC) and state["plan"] == profile.matrix(),
          "changed registration")
    check(worktree() == code, "implementation changed during execution")


def leases(events, final=False):
    live, peak, initial, first = {}, 0, 0, None
    for e in events:
        card, token = e["uuid"], e["token"]
        if e["action"] == "release":
            check(live.pop(card, None) == token, "unmatched lease")
            if e["cuda"]:
                mark = e["cuda"]
                check(mark["token"] == token and mark["uuid"] == card and mark["time"] <= e["time"],
                      "CUDA execution evidence")
                if first is None:
                    first = e
        else:
            check(card not in live and e["action"] == "start", "duplicate physical GPU")
            check(e["initial"] == (first is None), "startup phase reset")
            live[card] = token
        if first is None:
            initial = max(initial, len(live))
            check(initial <= INITIAL_LIMIT, "startup limit exceeded")
        peak = max(peak, len(live))
    if final:
        check(not live and first, "open leases or no actual GPU exit")
    return peak, live, initial, first


def mark_cuda(attempt, token, uid):
    """Record the first real module output after synchronizing it on the leased device."""
    import torch
    check(torch.cuda.device_count() == 1, "worker must see one device")
    props = torch.cuda.get_device_properties(0)
    observed = str(props.uuid).removeprefix("GPU-").lower()
    check(observed == uid[4:].lower(), (observed, uid))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def first_output(module, inputs, output):
        if torch.is_tensor(output) and output.is_cuda and output.device.index == 0:
            torch.cuda.synchronize(0)
            handle.remove()
            persist(attempt/"cuda.json", dict(token=token, uuid=uid, pid=os.getpid(), time=time.time(),
                    operation=type(module).__name__, device=props.name, shape=list(output.shape)))
    handle = torch.nn.modules.module.register_module_forward_hook(first_output)


def pulse(path):
    while True:
        path.touch()
        time.sleep(POLL)


def dispatch_stage(study, out):
    if study.stage in ("prepare", "train", "publish", "history"):
        module = importlib.import_module(".sources", profile.__name__)
    elif study.stage in ("replay", "score"):
        module = importlib.import_module(".audit", profile.__name__)
    else:
        module = importlib.import_module(".report", profile.__name__)
    return getattr(module, study.stage)(study, out)


def stage_index(study, receipt):
    if hasattr(study, "index_stage"):
        return study.index_stage(receipt)
    if study.stage not in ("prepare", "history", "replay", "score", "archive"):
        return
    source = study.freq+"/"+study.arm
    job = study.state["jobs"][study.key]
    item = idx.event("audit", ["progress", source], profile.BATCH)
    item.update(time=idx.timestamp(), code=receipt["result"]["code"], identity=source+" / "+study.stage,
                scope="阶段 QC 通过 · "+job["generation"]+" · "+receipt["checksum"],
                conditions="variable_"+study.freq+"_p5_p15 p5_p15 independent_fcd_v1 MSTT AllSpC2All 42 / 42–46")
    if study.stage != "prepare":
        item.update(runs=study.state["runs"][source]["relative"])
    if study.stage == "history":
        item["scope"] += " · 历史权重和运行清单只读核验"
    if study.stage == "archive":
        item["archive"] = receipt["result"]["receipt"]
    else:
        item.pop("archive", None)
    idx.update(item)


def worker(token):
    attempt = ops()/"attempts"/token
    launch = checked(attempt/"launch.json")
    key, gpu = launch["key"], launch["uuid"]
    for fd, name in launch["locks"]:
        check(os.path.samestat(os.fstat(fd), os.stat(name)), "lease descriptor")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pid = os.getpid()
    persist(attempt/"pid.json", dict(pid=pid, pgid=os.getpgrp(), ticks=start_ticks(pid), token=token, uuid=gpu))
    threading.Thread(target=pulse, args=(attempt/"heartbeat",), daemon=True).start()
    try:
        state = checked(ops()/STATE)
        job, spec = state["jobs"][key], state["plan"][key]
        check(state["batch"] == os.environ["TRAFFICFLOW_BATCH_ID"] == profile.BATCH
              and os.environ["POSGEN_TOKEN"] == token and os.getpgrp() == pid, "attempt binding")
        check(job["status"] == "running" and job["token"] == token and job["signature"] == launch["signature"]
              and os.environ["CUDA_VISIBLE_DEVICES"] == (gpu or "") and bool(gpu) == spec["gpu"]
              and len(launch["locks"]) == 1+int(bool(gpu)), key)
        if gpu:
            check(leases(state["events"])[1][gpu] == token and gpu in state["allowed"]
                  and Path(launch["locks"][1][1]) == gpu_lock_dir()/(gpu+".lock"), "GPU ownership")
        identity(state, launch["code"])
        runtime(Path(state["root"]), token)
        study = profile.Study(state, key)
        for dep in spec["needs"]:
            prior = state["jobs"][dep]
            check(prior["status"] == "ok" and verify(study.path(dep), prior["signature"])["checksum"]
                  == launch["inputs"][dep] == prior["checksum"], dep)
        from MSTT.utils.threads import apply_thread_cap
        apply_thread_cap()
        if gpu:
            import torch
            mark_cuda(attempt, token, gpu)
        out = study.cache
        check(out == out.resolve() and out.is_relative_to(study.root), out)
        out.mkdir(exist_ok=True, parents=True)
        if not (out/"done.json").exists():
            write(out/"request.json", launch)
            result = dispatch_stage(study, out)
            if gpu and (attempt/"cuda.json").exists():
                torch.cuda.synchronize()
                result.update(peak_bytes=torch.cuda.max_memory_allocated(), hardware=torch.cuda.get_device_name())
            identity(state, launch["code"])
            if gpu and not (attempt/"cuda.json").exists():
                check(result.get("phase") in ("complete", "finish") or study.stage == "replay", "no CUDA evidence")
            result.update(elapsed=time.time()-launch["started"], code=launch["code"])
            seal(out, job["signature"], result)
        done = verify(out, job["signature"])
        stage_index(study, done)
        record = dict(ok=True, checksum=done["checksum"], summary=done["result"])
    except BaseException as exc:
        traceback.print_exc()
        record = dict(ok=False, error=repr(exc), transient=isinstance(exc, (OSError, subprocess.TimeoutExpired)))
        try:
            delivery.audit_failure(MODULE, f"{key} {token} {exc}", batch=profile.BATCH, key=token)
        except Exception:
            traceback.print_exc()
    persist(attempt/"exit.json", dict(record, token=token, end=time.time()))
    return 0 if record["ok"] else 1


def new_job():
    return dict(status="pending", generation=uuid.uuid4().hex, attempts=[])


def setup(args):
    env, space = environment()
    code = worktree()
    plan = profile.matrix()
    if (ops()/STATE).exists():
        state = checked(ops()/STATE)
        reg = checked(ops()/"registration.json")
        check(all(state[k] == reg[k] for k in ("batch", "plan", "protocol", "runs", "filters", "root", "env")),
              "registration changed")
        check(state["env"] == env and state["protocol"] == digest(profile.SPEC) and state["plan"] == plan,
              "locked batch mismatch")
        if code != state["code"]:
            check(args.command == "resume" and args.repair and args.repair == state["code"],
                  "resume --repair requires the previous execution SHA")
            idx.git("merge-base", "--is-ancestor", state["code"], code)
            state["versions"].append(dict(code=code, time=time.time(), previous=state["code"]))
            state["code"] = code
        state["resumes"].append(dict(command=args.command, time=time.time(), code=code,
                                    active=[k for k,j in state["jobs"].items() if j["status"] == "running"]))
        reset = set()
        if args.redo:
            check(args.command == "resume" and args.redo in plan and
                  args.redo.split("/")[-1] in ("score", "replay", "compare", "report", "archive"), "audit key")
            reset.add(args.redo)
        if args.command == "resume":
            state.pop("quarantine", None)
            for key, spec in plan.items():
                job = state["jobs"][key]
                if set(spec["needs"]) & reset:
                    reset.add(key)
                if key in reset:
                    check(job["status"] != "running", "cannot replace live work")
                    state.setdefault("superseded", []).append(dict(key=key, job=job))
                    state["jobs"][key] = new_job()
                elif job["status"] in ("failed", "blocked"):
                    job.update(status="pending", retry_at=0, retries=0)
        return state
    check(args.command == "all", "unregistered batch")
    if (ops()/"registration.json").exists():
        state = checked(ops()/"registration.json")
        check(not (ops()/"attempts").exists(), "state lost after dispatch")
        identity(state, state["code"])
        return state
    runs = profile.register()
    size = len(profile.ARMS)*len(profile.FREQ)
    capacity = dict(training_scratch=size*12, publication=size*12, mapping=128, replay=160, audits=240, retry=160)
    check(space["free"] > sum(capacity.values())*GIB, "insufficient capacity")
    root = tasks_root().parent/"audits"/profile.BATCH
    root.mkdir(parents=True, exist_ok=True)
    check(root == root.resolve() and root.stat().st_dev == ar.cpu_root().stat().st_dev, root)
    state = dict(batch=profile.BATCH, plan=plan, jobs={k: new_job() for k in plan}, code=code,
                 versions=[dict(code=code, time=time.time())], protocol=digest(profile.SPEC), env=env, root=str(root),
                 runs=runs, filters=constraints(args.gpus), events=[], cycles=0, resumes=[], contention=0, capacity_gib=capacity, mount=space)
    persist(ops()/"registration.json", state)
    return state


class Controller:
    def __init__(self, state, args):
        self.s, self.args, self.children = state, args, {}
        self.jobs = state["jobs"]
        self.stop = ops()/"STOP"

    def save(self):
        peak, live, initial, first = leases(self.s["events"])
        check(set(live) == {j["uuid"] for j in self.jobs.values() if j["status"] == "running" and j["uuid"]},
              "inconsistent leases")
        self.s.update(peak=peak, initial_peak=initial, first_exit=first, lifted=first is not None)
        persist(ops()/STATE, self.s)

    def reap(self):
        def exited(item):
            job = item[1]
            if job["status"] == "running":
                path = ops()/"attempts"/job["token"]/"exit.json"
                if path.exists():
                    return checked(path)["end"]
            return float("inf")

        for key, job in sorted(self.jobs.items(), key=exited):
            if job["status"] != "running":
                continue
            token = job["token"]
            folder = ops()/"attempts"/token
            child = self.children.get(token)
            if child is not None and child.poll() is None:
                continue
            launch = checked(folder/"launch.json")
            if (folder/"pid.json").exists():
                info = checked(folder/"pid.json")
                check(info["token"] == token and info["uuid"] == job["uuid"], token)
                job.update(pid=info["pid"], ticks=info["ticks"])
            try:
                guard = lock(Path(launch["locks"][0][1]))
            except BlockingIOError:
                pid = job.get("pid")
                if not pid:
                    raise RuntimeError("waiting for inherited PID receipt")
                proc = Path("/proc")/str(pid)
                check(start_ticks(pid) == job["ticks"] and token.encode() in (proc/"cmdline").read_bytes().split(b"\0")
                      and all(os.path.samestat((proc/"fd"/str(fd)).stat(), os.stat(path))
                              for fd, path in launch["locks"]), "unknown worker holding lock")
                continue
            with guard:
                if job.get("pid") and group_alive(job["pid"]):
                    continue
                cuda = checked(folder/"cuda.json") if (folder/"cuda.json").exists() else None
                if job["uuid"]:
                    cards = {c["uuid"]: c for c in probe_cards().values()}
                    if job.get("pid") in cards[job["uuid"]]["pids"]:
                        continue
                    if cuda:
                        check(cuda["pid"] == job["pid"], "CUDA worker PID")
                end = time.time()
                record = (checked(folder/"exit.json") if (folder/"exit.json").exists() else
                          dict(ok=False, transient=True, token=token, error="worker exited without receipt"))
                check(record["token"] == token, token)
                code = child.returncode if child else None
                self.children.pop(token, None)
                if job["uuid"]:
                    self.s["events"].append(dict(action="release", key=key, token=token, uuid=job["uuid"], time=end,
                                                 cuda=cuda, cycle=self.s["cycles"], pid=job.get("pid")))
                job["attempts"][-1].update(exit_code=code, end=end, receipt=record)
                if record["ok"] and code in (None, 0):
                    job.update(status="ok", checksum=record["checksum"], summary=record["summary"])
                else:
                    failures = job.get("retries", 0)+1
                    retry = record.get("transient") and failures <= 2
                    job.update(status="pending" if retry else "failed", error=record.get("error", str(code)),
                               retries=failures, retry_at=end+60*failures)
                    if job["uuid"] and not retry:
                        self.s.setdefault("quarantine", {})[key.rsplit("/", 1)[1]] = key
                print(key, job["status"], token, job.get("error", ""), flush=True)
                self.save()

    def cards(self):
        cards = probe_cards()
        inventory = sorted(c["uuid"] for c in cards.values())
        if "allowed" not in self.s:
            confirm = probe_cards()
            check({i: c["uuid"] for i,c in confirm.items()} == {i: c["uuid"] for i,c in cards.items()},
                  "unstable physical inventory")
            allowed = pool(cards, self.s["filters"])
            check(allowed, "empty GPU authorization")
            self.s.update(allowed=allowed, inventory=inventory,
                          lock_files={u: lock_identity(u) for u in allowed})
            self.save()
        check(inventory == self.s["inventory"], "device inventory changed")
        usable = set(self.s["allowed"]) & set(pool(cards, constraints(self.args.gpus)))
        check(usable, "no authorized GPU")
        return {i: c for i,c in cards.items() if c["uuid"] in usable}

    def launch(self, key, guards, card=None):
        job = self.jobs[key]
        uid = card["uuid"] if card else None
        if uid:
            live = leases(self.s["events"])[1]
            check(uid not in live and (self.s["lifted"] or len(live) < INITIAL_LIMIT), "no free GPU slot")
            check(job["status"] == "pending" and all(self.jobs[k]["status"] == "ok"
                  for k in self.s["plan"][key]["needs"]), "not ready")
            check(uid in self.s["allowed"] and self.s["lock_files"][uid] == lock_identity(uid), "lock changed")
        token = uuid.uuid4().hex
        folder = ops()/"attempts"/token
        folder.mkdir(parents=True)
        log = Path(self.s["root"])/"logs"/key/(token+".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        inputs = {k: self.jobs[k]["checksum"] for k in self.s["plan"][key]["needs"]}
        signature = digest([profile.BATCH, key, self.s["runs"], job["generation"], inputs, self.s["protocol"]])
        launch = dict(key=key, token=token, uuid=uid, code=self.s["code"], signature=signature, inputs=inputs,
                      batch=profile.BATCH, concurrent=list(leases(self.s["events"])[1]),
                      locks=[[g.fileno(), str(g.name)] for g in guards], started=start, log=str(log))
        persist(folder/"launch.json", launch)
        job.update(token=token, status="running", signature=signature, uuid=uid, pid=None, ticks=None)
        job["attempts"].append(launch)
        if uid:
            self.s["events"].append(dict(action="start", key=key, token=token, time=start, uuid=uid,
                                         initial=not self.s["lifted"], cycle=self.s["cycles"]))
        self.save()
        env = dict(os.environ, POSGEN_TOKEN=token, CUDA_VISIBLE_DEVICES=uid or "", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        env.update(dict.fromkeys(THREAD_VARIABLES, "6"))
        try:
            with log.open("a") as stream:
                proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", profile.__name__+".queue", "_worker", token], env=env,
                                        pass_fds=[g.fileno() for g in guards], start_new_session=True,
                                        stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            persist(folder/"exit.json", dict(ok=False, token=token, end=time.time(), error=repr(exc),
                                             transient=True, phase="spawn"))
            raise
        self.children[token] = proc
        job.update(pid=proc.pid, ticks=start_ticks(proc.pid))
        launch.update(pid=proc.pid, pgid=proc.pid, ticks=job["ticks"])
        self.save()
        print("started", key, proc.pid, uid, log, flush=True)

    def cycle(self):
        # Finish the original dispatch cycle after a disconnect between release and rescan.
        if not self.s.get("first_exit") or self.s.get("refill"):
            self.s["cycles"] += 1
        self.reap()
        running = [j for j in self.jobs.values() if j["status"] == "running"]
        if self.stop.exists():
            return ("draining" if running else "stopped"), ""
        identity(self.s, self.s["code"])
        room = budget()
        with (ops()/"resources.jsonl").open("a") as stream:
            stream.write(json.dumps(room)+"\n")
        ready = []
        for key, spec in profile.matrix().items():
            job = self.jobs[key]
            if job["status"] != "pending":
                continue
            deps = [self.jobs[k]["status"] for k in spec["needs"]]
            if set(deps) & {"failed", "blocked"}:
                job["status"] = "blocked"
            elif all(s == "ok" for s in deps) and job.get("retry_at", 0) <= time.time():
                ready.append(key)
        gpu_ready = [k for k in ready if self.s["plan"][k]["gpu"]]
        first = self.s["first_exit"]
        refill = first and not self.s.get("refill")
        live = leases(self.s["events"])[1]
        scan = dict(time=time.time(), cycle=self.s["cycles"], active=list(live), lifted=self.s["lifted"],
                    ready=gpu_ready, issued=[], waiting={}, idle=[], locked=[], room=room)
        cards = self.cards() if gpu_ready or refill else {}
        candidates = []
        for index, card in sorted(cards.items()):
            if card["uuid"] not in live and free(card, 20000):
                candidates.append(index)
                scan["idle"].append(card["uuid"])
        if refill:
            self.s["refill"] = scan
        for key in sorted(ready, key=lambda k: self.s["plan"][k]["priority"]):
            if self.stop.exists():
                break
            live = leases(self.s["events"])[1]
            gpu = self.s["plan"][key]["gpu"]
            stage = key.rsplit("/", 1)[1]
            if stage in self.s.get("quarantine", {}):
                scan["waiting"][key] = "quarantined"
                continue
            if gpu and not self.s["lifted"] and len(live) >= INITIAL_LIMIT:
                scan["waiting"][key] = "initial phase"
                continue
            if not gpu and len(running)-len(live) >= 8:
                continue
            if (room["cpus"] < 6*(len(running)+1)+2 or room["ram"] < (48+20*(len(running)+1))*GIB
                    or room["io_full_avg10"] > 10 and running):
                scan["waiting"][key] = "CPU, memory or I/O pressure"
                continue
            with lock(ops()/"jobs"/(key+".lock")) as guard:
                if not gpu:
                    self.launch(key, [guard])
                else:
                    while candidates:
                        index = candidates.pop(0)
                        uid = cards[index]["uuid"]
                        check(lock_identity(uid) == self.s["lock_files"][uid], "lock inode mismatch")
                        try:
                            shared = lock(gpu_lock_dir()/(uid+".lock"))
                        except BlockingIOError:
                            scan["locked"].append(uid)
                            self.s["contention"] += 1
                            continue
                        with shared:
                            verify_exclusion(uid, shared)
                            card = self.cards().get(index)
                            if card and card["uuid"] == uid and free(card, 20000):
                                self.launch(key, [guard, shared], card)
                                scan["issued"].append([key, uid])
                                break
                            scan.setdefault("busy_recheck", []).append(uid)
                    else:
                        scan["waiting"][key] = "no idle authorized GPU and shared lock"
                        continue
                running.append(self.jobs[key])
        with (ops()/"dispatch.jsonl").open("a") as stream:
            stream.write(json.dumps(scan)+"\n")
        waiting = ", ".join(sorted(set(scan["waiting"].values())))
        self.save()
        if any(j["status"] in ("pending", "running") for j in self.jobs.values()):
            return "active", waiting
        if all(j["status"] == "ok" for j in self.jobs.values()):
            leases(self.s["events"], final=True)
            return "complete", ""
        return "partial", "inspect failed attempts"

    def run(self):
        self.save()
        while True:
            try:
                phase, reason = self.cycle()
            except (OSError, subprocess.SubprocessError, RuntimeError, dr.PathLayoutError) as exc:
                traceback.print_exc()
                phase, reason = "waiting", repr(exc)
            write(ops()/"status.json", dict(phase=phase, reason=reason, pid=os.getpid(), ticks=start_ticks(os.getpid()),
                                           time=time.time(), code=self.s["code"]))
            if phase in ("complete", "partial", "stopped"):
                return {"complete": 0, "partial": 3, "stopped": 2}[phase]
            time.sleep(POLL + random.uniform(0, 2))


def status():
    if not (ops()/STATE).exists():
        return dict(batch=profile.BATCH, phase="not_registered")
    state = checked(ops()/STATE)
    path = ops()/"status.json"
    result = read(path) if path.exists() else {}
    result.update(lifted=state["lifted"], initial_peak=state["initial_peak"], first_exit=state["first_exit"],
                  refill=state.get("refill"), contention=state["contention"], batch=profile.BATCH, jobs=len(state["jobs"]), peak=state["peak"], root=state["root"],
                  control=str(ops()), ok=sum(j["status"] == "ok" for j in state["jobs"].values()), active={},
                  failed={k: j["error"] for k,j in state["jobs"].items() if j["status"] == "failed"})
    for k, j in state["jobs"].items():
        if j["status"] != "running":
            continue
        folder = ops()/"attempts"/j["token"]
        result["active"][k] = dict(pid=j["pid"], ticks=j["ticks"], uuid=j["uuid"], log=j["attempts"][-1]["log"],
            heartbeat=(folder/"heartbeat").stat().st_mtime if (folder/"heartbeat").exists() else None,
            progress=read(folder/"progress.json") if (folder/"progress.json").exists() else None)
    return result


def main(batch_profile=None):
    # Bind exactly once in each fresh CLI, controller and worker interpreter.
    global profile
    if batch_profile is not None:
        profile = batch_profile
    BATCH = profile.BATCH
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("all", "status", "resume", "stop", "retry", "verify", "_worker", "_run"))
    parser.add_argument("token", nargs="?")
    parser.add_argument("--gpus")
    parser.add_argument("--redo")
    parser.add_argument("--repair")
    args = parser.parse_args()
    if args.command == "status":
        print(json.dumps(status(), indent=2))
        return 0
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    if args.command == "_worker":
        return worker(args.token)
    if args.command == "_run":
        fd = int(args.token)
        check(os.path.samestat(os.fstat(fd), os.stat(ops()/"controller.lock")), "controller lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        threading.Thread(target=pulse, args=(ops()/"heartbeat",), daemon=True).start()
        try:
            return Controller(checked(ops()/STATE), args).run()
        except BaseException as exc:
            traceback.print_exc()
            write(ops()/"status.json", dict(phase="blocked", reason=repr(exc), time=time.time()))
            delivery.audit_failure(MODULE, exc, batch=BATCH, key="controller-"+str(time.time_ns()))
            return 4
    if args.command == "stop":
        (ops()/"STOP").touch()
        return 0
    if args.command == "retry":
        record = ar.read(ar.safe(idx.control(), dr.result_component(args.token)+".json"))
        check(record["batch"] == BATCH, "foreign batch")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if record.get("source") or record["kind"] in ("training", "failure"):
            print(delivery.retry(args.token))
        else:
            print(idx.update(record))
        return 0
    try:
        guard = lock(ops()/"controller.lock")
    except BlockingIOError:
        print(json.dumps(status(), indent=2))
        return 0 if args.command == "all" else 4
    with guard:
        if args.command == "verify":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            environment()
            verify_all = importlib.import_module(".report", profile.__name__).verify_all
            print(json.dumps(verify_all(checked(ops()/STATE)), indent=2))
            return 0
        state = setup(args)
        if all(j["status"] == "ok" for j in state["jobs"].values()):
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            verify_all = importlib.import_module(".report", profile.__name__).verify_all
            print(json.dumps(verify_all(state), indent=2))
            return 0
        Controller(state, args).save()
        if (ops()/"STOP").exists():
            (ops()/"STOP").rename(ops()/("stop-"+uuid.uuid4().hex))
        argv = [sys.executable, "-B", "-u", "-m", profile.__name__+".queue", "_run", str(guard.fileno())]
        if args.gpus:
            argv.append("--gpus="+args.gpus)
        with (ops()/"controller.log").open("a") as stream:
            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     pass_fds=[guard.fileno()], start_new_session=True)
        print(dict(pid=child.pid, batch=BATCH, tasks=len(state["plan"]), control=str(ops()), code=state["code"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
