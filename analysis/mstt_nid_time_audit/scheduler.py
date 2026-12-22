"""A single detached queue. One stage per process, one in-flight process per frequency."""

import fcntl
import json
import os
import resource
import subprocess
import sys
import threading
import time
import traceback
import uuid

from analysis.mstt_temporal_mix_e_rep_audit.share96.runtime import failure_kind, mount_error
from analysis.mstt_temporal_mix_e_rep_audit.share96.scheduler import budget, constraints, free, pool, probe_cards
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, encode, read, write
from data_root import code_root
from MSTT.run_temporal_mix_e_stage2 import GIB, lock
from task_runtime import gpu_lock_dir

from . import BATCH, FREQUENCIES, GPU_STAGES, REPORT, SPEC, STAGES
from .machine import capacity, identity, mounts, previous, root_dir, threads
from .storage import Stage, bind, control, coverage, guard, seal, stage_key, unseal, verify_block, verify_stage

POLL = SPEC["poll_seconds"]
COMMAND = [sys.executable, "-B", "-u", "-m", __package__]


def heartbeat(path):
    def pulse():
        while True:
            path.touch()
            time.sleep(POLL)
    threading.Thread(target=pulse, daemon=True).start()


def verify_lock(fd, path):
    check(os.path.samestat(os.fstat(fd), path.stat()), path)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def status():
    ops = control()
    path = ops / "status.json"
    info = read(path) if path.exists() else dict(batch=BATCH, phase="not_registered")
    info.update(share96=previous(), control=str(ops))
    pulse = ops / "heartbeat"
    if pulse.exists():
        info["controller_heartbeat"] = pulse.stat().st_mtime
    for job in info.get("jobs", {}).values():
        attempt = job.get("active") or job.get("last")
        if attempt:
            folder = ops / "attempts" / attempt["token"]
            if (folder / "progress.json").exists():
                current = read(folder / "progress.json")
                if job.get("active") or current["completed_dates"]:
                    job["progress"] = current
            if (folder / "heartbeat").exists():
                job["last_heartbeat"] = (folder / "heartbeat").stat().st_mtime
    return info


def registration():
    return unseal(control() / "registration.json")


def frozen_barrier(root):
    barrier = unseal(root / "frozen.json")
    check(set(barrier) == set(FREQUENCIES), barrier)
    for freq, checksum in barrier.items():
        folder = root / "evidence" / freq / "freeze"
        accepted = unseal(control() / "accepted" / freq / "freeze.json")
        check(accepted["sha256"] == checksum == verify_stage(folder, accepted["key"]), folder)
    return barrier


def run_stage(stage):
    from .sources import bind_source

    if stage.name == "bind":
        bind_source(stage, "train")
        return
    src = read(stage.base / "bind/train_source/source.json")
    if stage.name in ("test_inputs", "test", "finish"):
        frozen_barrier(stage.root)
    if stage.name in GPU_STAGES:
        from .replay import gpu
        gpu(stage, src)
    elif stage.name == "describe":
        from .statistics import describe
        describe(stage, src)
    elif stage.name == "classify":
        from .classification import classify
        classify(stage, src)
    elif stage.name in ("freeze", "finish"):
        from .replay import summarize_split
        summarize_split(stage, "validation" if stage.name == "freeze" else "test")
    elif stage.name == "test_inputs":
        bind_source(stage, "test")
    else:
        raise ValueError(stage.name)


def worker(token, queue_fd, gpu_fd):
    folder = control() / "attempts" / token
    heartbeat(folder / "heartbeat")
    try:
        verify_lock(queue_fd, control() / "queue.lock")
        request = unseal(folder / "request.json")
        freq, name = request["freq"], request["stage"]
        uid = request["uuid"]
        check(bool(uid) == (name in GPU_STAGES) and os.environ["CUDA_VISIBLE_DEVICES"] == uid, request)
        if uid:
            verify_lock(gpu_fd, gpu_lock_dir() / (uid+".lock"))
        mounts()
        reg = registration()
        check(request["token"] == token and request["registration"] == digest(reg), "attempt registration")
        check(identity() == reg["identity"], "worker version changed")
        completed = {s: unseal(control() / "accepted" / freq / (s+".json"))["sha256"]
                     for s in STAGES[:STAGES.index(name)]}
        check(request["key"] == stage_key(reg, freq, name, completed), "dependency binding changed")
        stage = Stage(root_dir(), freq, name, request["key"], token)
        print("starting", request, flush=True)
        run_stage(stage)
        check(identity() == registration()["identity"], "implementation changed during stage")
        result = dict(ok=True, checksum=stage.complete())
    except BaseException as exc:
        traceback.print_exc()
        result = dict(ok=False, reason=repr(exc), kind=failure_kind(exc))
    result.update(token=token, ended=time.time(), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    seal(folder / "result.json", result)
    print(result, flush=True)
    return 0 if result["ok"] else 1


def inventory(reg, filters):
    first = probe_cards()
    current = {str(i): card["uuid"] for i, card in first.items()}
    path = control() / "devices.json"
    snapshot = root_dir() / "devices.json"
    if not path.exists():
        check(not snapshot.exists(), "missing frozen local GPU authorization")
        second = probe_cards()
        if current != {str(i): card["uuid"] for i, card in second.items()}:
            raise RuntimeError("physical inventory unstable")
        ceiling = pool(second, reg["filters"])
        check(ceiling, "empty original authorization")
        seal(path, dict(ceiling=ceiling, inventory=current, registration=digest(reg)))
        first = second
    allowed = unseal(path)
    check(allowed["registration"] == digest(reg), "GPU registration changed")
    bind(snapshot, allowed)
    if not set(allowed["inventory"].values()) <= set(current.values()):
        raise RuntimeError("registered GPU temporarily missing")
    usable = set(allowed["ceiling"]) & set(pool(first, filters))
    check(usable, "empty authorized GPU intersection")
    return {i: c for i, c in first.items() if c["uuid"] in usable}


def attempt_history(ops, log, registration_sha):
    """Reconcile launch/exit events with sealed receipts. A request alone precedes Popen."""
    launches, results, gaps = {}, {}, []

    def remember(info, result=None):
        token = info["token"]
        check(info["registration"] == registration_sha and info["freq"] in FREQUENCIES
              and info["stage"] in STAGES, f"foreign attempt {token}")
        fields = ("freq", "stage", "started", "key", "log", "gpu_count")
        launch = {key: info[key] for key in fields}
        check(launches.setdefault(token, launch) == launch, f"conflicting launch {token}")
        if result is not None:
            check(result["token"] == token, f"foreign result {token}")
            check(results.setdefault(token, result) == result, f"conflicting result {token}")

    if log.exists():
        with log.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                    if event["event"] == "launch":
                        remember(event)
                    elif event["event"] == "exit":
                        info = event["worker"]
                        remember(info, info["result"])
                except (KeyError, json.JSONDecodeError):
                    gaps.append(f"unreadable event {line_no}")
    for folder in sorted((ops / "attempts").glob("*")):
        request, result = folder / "request.json", folder / "result.json"
        if not request.exists():
            if folder.name not in results:
                gaps.append(f"missing request {folder.name}")
            continue
        info = unseal(request)
        check(info["token"] == folder.name and info["registration"] == registration_sha, request)
        if folder.name not in launches and not result.exists() and not (folder / "heartbeat").exists():
            gaps.append(f"unconfirmed launch {folder.name}")
            continue
        remember(info, unseal(result) if result.exists() else None)
    return launches, results, gaps


def count_launch(job, stage):
    counts = job["stage_launches"]
    counts[stage] = counts.get(stage, 0)+1
    if counts[stage] > 1 and job["retries"] is not None:
        job["retries"] += 1


def failure(token, info, result):
    return dict(token=token, stage=info["stage"], log=info["log"], ended=result["ended"],
                kind=result["kind"], reason=result["reason"])


class Queue:
    def __init__(self, fd, reg, *, report_only=False):
        self.fd, self.reg = fd, reg
        self.filters = constraints(None)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        check(gpu_lock_dir() == control().parent / "gpu_uuid_locks", "shared UUID lock directory changed")
        self.root = root_dir()
        self.ops = control()
        self.children = {}
        self.report_only = report_only
        self.verify_only = report_only and (self.ops / "accepted.json").exists()
        self.registration_sha = digest(reg)
        path = self.ops / "status.json"
        old = read(path) if path.exists() else {}
        if old:
            check(old["batch"] == BATCH and old["head"] == reg["identity"]["head"]
                  and old["registration"] == self.registration_sha, f"foreign status {path}")
        # Preserve diagnostics before registration. No prior process, lease or dependency is imported.
        self.jobs = {}
        for freq in FREQUENCIES:
            prior = old.get("jobs", {}).get(freq, {})
            self.jobs[freq] = dict(completed={}, coverage={}, active=None, reason="", failed=False,
                                   attempts=0, retries=prior.get("retries"),
                                   stage_launches=prior.get("stage_launches", {}),
                                   last_failure=prior.get("last_failure"), progress=dict(completed_dates=[], windows=0))
            previous = prior.get("progress", {})
            if not previous.get("completed_dates"):
                previous = prior.get("previous_progress")
            if previous:
                self.jobs[freq]["previous_progress"] = previous
        self.log = self.root / "logs/controller.log"
        self.delivery = "pending"
        self.controller_peak = 0
        self.peak = old.get("peak_gpus")
        self.history_gaps = old.get("history_gaps", [])
        self.last_error = old.get("last_error")
        self.reason = ""

    def history(self):
        return dict(peak_gpus=self.peak, controller_peak_gpus=self.controller_peak,
                    history_gaps=self.history_gaps, last_error=self.last_error)

    def record(self, phase, reason=""):
        if self.report_only and (self.verify_only or phase != "complete"):
            return
        if phase == "blocked":
            self.last_error = reason
        write(self.ops / "status.json", dict(batch=BATCH, pid=os.getpid(), phase=phase, reason=reason,
              jobs=self.jobs, registration=self.registration_sha, **self.history(), delivery=self.delivery, report=str(REPORT),
              heartbeat=time.time(), head=self.reg["identity"]["head"], log=str(self.log)))

    def event(self, name, **values):
        guard(self.root)
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(encode({"time": time.time(), "event": name, **values})+"\n")

    def restore_history(self):
        launches, results, gaps = attempt_history(self.ops, self.log, self.registration_sha)
        peak = max((info["gpu_count"] for info in launches.values()), default=0)
        if self.peak is not None and self.peak > peak:
            gaps.append("previous peak not accounted for")
        for freq, job in self.jobs.items():
            prior = job["stage_launches"]
            job.update(stage_launches={}, retries=0)
            for token, info in launches.items():
                if info["freq"] != freq:
                    continue
                count_launch(job, info["stage"])
                result = results.get(token)
                if not result:
                    gaps.append(f"missing exit {token}")
                    continue
                if not result["ok"]:
                    last = job["last_failure"]
                    if not last or last["ended"] <= result["ended"]:
                        job["last_failure"] = failure(token, info, result)
            counts = job["stage_launches"]
            if (any(counts.get(s, 0) < n for s, n in prior.items())
                    or any((self.root / "evidence" / freq / s).is_dir() for s in STAGES if s not in counts)):
                gaps.append(f"incomplete launch history for {freq}")
        # A lost attempt must not become a known zero after another restart.
        self.history_gaps = list(dict.fromkeys([*self.history_gaps, *gaps]))
        self.peak = None if self.history_gaps else peak
        if self.history_gaps:
            for job in self.jobs.values():
                job["retries"] = None

    def recover_dates(self, path, key, job):
        # Date blocks of an interrupted stage are progress only. They never advance next_stage.
        stage = path.name
        if not path.is_dir() or stage not in GPU_STAGES | {"describe"}:
            return
        split = stage if stage in ("validation", "test") else "train"
        source = {"train": "bind", "validation": "classify", "test": "test_inputs"}[split]
        src = read(path.parent / source / (split+"_source/source.json"))
        dates = []
        for seed in src["seeds"]:
            for item in src["days"]:
                day = item["date"] if split == "train" else f"{seed}_{item['date']}"
                local = self.ops / "blocks" / path.parent.name / stage / (day+".json")
                if local.exists():
                    check(unseal(local) == dict(key=key, sha256=verify_block(path / day, key)), local)
                    dates.append(day)
        if dates:
            job["progress"] = coverage(stage, dates)
            job["coverage"][stage] = job["progress"]

    def recover(self):
        from .sources import verify_sources
        root = self.root / "evidence"
        if any((root / freq / "test_inputs").exists() for freq in FREQUENCIES):
            frozen_barrier(self.root)
        for freq, job in self.jobs.items():
            complete = {}
            job.update(completed={}, coverage={}, failed=False, reason="", progress=dict(completed_dates=[], windows=0))
            try:
                for stage in STAGES:
                    path = root / freq / stage
                    local = self.ops / "accepted" / freq / (stage+".json")
                    key = stage_key(self.reg, freq, stage, complete)
                    if not (path / "complete.json").exists():
                        check(not local.exists(), f"lost stage {path}")
                        for later in STAGES[STAGES.index(stage)+1:]:
                            check(not (root / freq / later).exists(), f"stage gap {path}")
                        self.recover_dates(path, key, job)
                        break
                    checksum = verify_stage(path, key)
                    if self.verify_only:
                        check(local.exists(), f"missing stage receipt {local}")
                    bind(local, dict(key=key, sha256=checksum))
                    complete[stage] = checksum
                    dates = unseal(path / "complete.json")["completed_dates"]
                    if dates:
                        job["progress"] = coverage(stage, dates)
                        job["coverage"][stage] = job["progress"]
                verify_sources(root / freq)
                job.update(completed=complete, stage=self.next_stage(complete))
                job.pop("previous_progress", None)
            except Exception as exc:
                if mount_error(exc):
                    raise
                job.update(failed=True, reason=repr(exc), stage=self.next_stage(complete),
                           last_failure=dict(kind="recovery", stage=stage, reason=repr(exc), ended=time.time()))
        self.restore_history()

    @staticmethod
    def next_stage(completed):
        return STAGES[len(completed)] if len(completed) < len(STAGES) else "done"

    def reap(self):
        for freq, child in list(self.children.items()):
            status_code = child.poll()
            if status_code is None:
                continue
            job = self.jobs[freq]
            info = job["active"]
            path = self.ops / "attempts" / info["token"]
            result = (unseal(path / "result.json") if (path / "result.json").exists()
                      else dict(token=info["token"], ok=False, kind="transient",
                                reason=f"worker exited {status_code}", ended=time.time()))
            check(result["token"] == info["token"], f"foreign result {path}")
            stage = info["stage"]
            if result["ok"]:
                folder = self.root / "evidence" / freq / stage
                done = unseal(folder / "complete.json")
                check(done["key"] == info["key"] and digest(done) == result["checksum"], folder)
                bind(self.ops / "accepted" / freq / (stage+".json"), dict(key=info["key"], sha256=result["checksum"]))
                job["completed"][stage] = result["checksum"]
                dates = done["completed_dates"]
                if dates:
                    job["progress"] = coverage(stage, dates)
                    job["coverage"][stage] = job["progress"]
                job.update(reason="", stage=self.next_stage(job["completed"]), attempts=0)
            else:
                kind = result["kind"]
                if (path / "progress.json").exists():
                    job["progress"] = read(path / "progress.json")
                reason = f"{freq}/{stage} {result['reason']} ({info['log']})"
                if kind == "mount":
                    job["attempts"] -= 1
                elif kind != "transient" or job["attempts"] >= 3:
                    job["failed"] = True
                else:
                    job["retry_at"] = time.time() + (60 if job["attempts"] == 1 else 180)
                job.update(reason=reason, last_failure=failure(info["token"], info, result))
            job.update(active=None, last=dict(**info, result=result))
            del self.children[freq]
            self.event("exit", freq=freq, worker=job["last"])

    def start(self, freq, count, card=None, gpu=None):
        guard(self.root)
        job = self.jobs[freq]
        name = job["stage"]
        token = uuid.uuid4().hex
        folder = self.ops / "attempts" / token
        uid = card["uuid"] if card else ""
        log = self.root / "logs" / f"{freq}-{name}-{token}.log"
        key = stage_key(self.reg, freq, name, job["completed"])
        request = dict(freq=freq, stage=name, token=token, uuid=uid, threads=count, key=key,
                       started=time.time(), log=str(log), registration=self.registration_sha,
                       gpu_count=len(self.leased())+int(bool(uid)))
        seal(folder / "request.json", request)
        fd = gpu.fileno() if gpu else -1
        args = [*COMMAND, "_worker", token, str(self.fd), str(fd)]
        env = dict(os.environ, **threads(count), CUDA_VISIBLE_DEVICES=uid)
        with log.open("x") as out:
            child = subprocess.Popen(args, env=env, cwd=code_root(), start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                     pass_fds=(self.fd, fd) if gpu else (self.fd,))
        self.children[freq] = child
        job.update(active=dict(**request, pid=child.pid), attempts=job["attempts"]+1)
        count_launch(job, name)
        self.controller_peak = max(self.controller_peak, len(self.leased()))
        if self.peak is not None:
            self.peak = max(self.peak, self.controller_peak)
        self.event("launch", **job["active"])

    def leased(self):
        ids = [r["active"]["uuid"] for r in self.jobs.values() if r["active"] and r["active"]["uuid"]]
        check(len(ids) == len(set(ids)) <= SPEC["max_gpus"] <= 4, ids)
        return set(ids)

    def dispatch(self):
        available = budget()
        self.event("resources", **available)
        remaining = available["cpus"] - 1 - sum(j["active"]["threads"] for j in self.jobs.values() if j["active"])
        cards = None
        self.reason = ""
        ready = all("freeze" in j["completed"] for j in self.jobs.values())
        if ready:
            bind(self.root / "frozen.json", {f: j["completed"]["freeze"] for f, j in self.jobs.items()})
        for freq, job in self.jobs.items():
            if job["failed"] or job["active"] or job.get("retry_at", 0) > time.time():
                continue
            name = job["stage"]
            if name == "done" or (name == "test_inputs" and not ready):
                continue
            workers = len(self.children)
            if (remaining < 1 or available["ram"] < GIB*(SPEC["reserve_gib"]+(workers+1)*SPEC["worker_gib"])
                    or (available["io_full_avg10"] > 10 and workers)):
                self.reason = "waiting for CPU, RAM or I/O headroom"
                break
            count = min(remaining, 4 if name in GPU_STAGES else 8)
            if name not in GPU_STAGES:
                self.start(freq, count)
            else:
                if len(self.leased()) >= SPEC["max_gpus"]:
                    continue
                try:
                    if cards is None:
                        cards = inventory(self.reg, self.filters)
                    for index, card in sorted(cards.items()):
                        if card["uuid"] in self.leased() or not free(card, SPEC["gpu_mib"]):
                            continue
                        try:
                            with lock(gpu_lock_dir() / (card["uuid"]+".lock")) as handle:
                                fresh = probe_cards().get(index)
                                if fresh and fresh["uuid"] == card["uuid"] and free(fresh, SPEC["gpu_mib"]):
                                    self.start(freq, count, fresh, handle)
                                    break
                        except BlockingIOError:
                            continue
                except (RuntimeError, subprocess.SubprocessError) as exc:
                    self.reason = f"waiting for physical inventory: {exc}"
                    cards = {}
                if not job["active"]:
                    self.reason = self.reason or "waiting for an authorized idle GPU"
                    continue
            remaining -= count

    def run(self):
        recovered = False
        while True:
            try:
                info = mounts()
                check(identity() == self.reg["identity"], "batch identity changed")
                if not recovered:
                    if self.verify_only:
                        from experiment_delivery import originals
                        check(originals(REPORT).is_dir() and (self.root / "registration.json").is_file(),
                              "accepted report or CPU2 registration missing")
                    else:
                        self.root.mkdir(parents=True, exist_ok=True)
                    guard(self.root)
                    bind(self.root / "registration.json", self.reg)
                    temp = self.root / "runtime"
                    for path in (self.log.parent, temp):
                        if self.verify_only and not path.exists():
                            continue
                        if not self.verify_only:
                            path.mkdir(exist_ok=True)
                        guard(path)
                    for key in ("TMP", "TMPDIR", "TEMP", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME",
                                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH"):
                        os.environ[key] = str(temp)
                    self.record("recovering")
                    if not self.report_only:
                        self.event("storage", mounts=info, affinity=sorted(os.sched_getaffinity(0)))
                    self.recover()
                    if not self.report_only and not (self.ops/"accepted.json").exists() and any(
                            j["stage"] != "done" for j in self.jobs.values()):
                        self.event("capacity", plan=capacity(self.jobs))
                    recovered = True
                self.reap()
                if all(j.get("stage") == "done" and not j["failed"] for j in self.jobs.values()):
                    from .report import deliver
                    self.delivery = "verifying"
                    self.record("reporting")
                    self.delivery = deliver(self.root, self.reg, self.jobs, self.history())
                    self.record("complete")
                    return 0
                if self.report_only:
                    missing = {f: {k: j[k] for k in ("stage", "progress", "reason", "last_failure")}
                               for f, j in self.jobs.items() if j["failed"] or j["stage"] != "done"}
                    raise ValueError(f"report requires verified stages. Inspect these before resume: {missing}")
                self.dispatch()
                failed = any(j["failed"] for j in self.jobs.values())
                pending_freeze = any("freeze" not in j["completed"] for j in self.jobs.values())
                if failed and not self.children and all(j["failed"] or j["stage"] == "done" or
                        (pending_freeze and j["stage"] == "test_inputs") for j in self.jobs.values()):
                    from experiment_delivery import audit_failure
                    missing = {f: j.get("reason") for f,j in self.jobs.items() if j["stage"] != "done" or j["failed"]}
                    audit_failure(REPORT.parents[1].name, ValueError(f"partial {missing}"), batch=BATCH, key="freeze")
                    self.record("partial", "failed frequencies or incomplete freeze barrier")
                    return 3
                self.record("running" if self.children else "waiting", self.reason)
            except Exception as exc:
                if not mount_error(exc):
                    from experiment_delivery import audit_failure
                    audit_failure(REPORT.parents[1].name, exc, batch=BATCH, key="controller")
                    raise
                self.record("waiting_for_mount", repr(exc))
            time.sleep(POLL)


def controller(token, fd, action):
    ops = control()
    verify_lock(fd, ops / "queue.lock")
    heartbeat(ops / "heartbeat")
    queue = None
    try:
        current = identity()
        if not (ops / "registration.json").exists():
            check(action == "start", "no registered batch")
            seal(ops / "registration.json", dict(identity=current, batch=BATCH, filters=constraints(None),
                                                created=time.time()))
        reg = registration()
        check(current == reg["identity"], "different registration, HEAD, package versions, paths or config")
        queue = Queue(fd, reg, report_only=action == "report")
        if queue.report_only:
            code = queue.run()
            write(ops / "starts" / token, dict(batch=BATCH, phase="complete", delivery=queue.delivery,
                                              jobs=queue.jobs, **queue.history()))
            return code
        queue.record("registered")
        write(ops / "starts" / token, status())
        return queue.run()
    except BaseException as exc:
        reason = traceback.format_exc()
        if queue:
            queue.record("blocked", reason)
        write(ops / "starts" / token, dict(phase="blocked", reason=repr(exc), traceback=reason))
        return 4


def launch(action):
    ops = control()
    try:
        handle = lock(ops / "queue.lock")
    except BlockingIOError:
        print(encode(dict(status(), controller_lock="held")))
        return 0
    with handle:
        if action == "start" and (ops / "registration.json").exists():
            current = status()
            if current["phase"] == "complete":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
                os.environ.update(threads(1))
                from .report import verify_delivery
                result = verify_delivery(REPORT, registration())
                check(unseal(ops / "accepted.json") == result, "delivery checksum changed")
            else:
                current["next_action"] = "resume"
            print(encode(current))
            return 0
        check(not previous()["bound"], "Share96 is active on this checkout")
        token = uuid.uuid4().hex
        fd = handle.fileno()
        child = subprocess.Popen([*COMMAND, "_controller", token, str(fd), action],
                                 pass_fds=(fd,), cwd=code_root(), start_new_session=True,
                                 env=dict(os.environ, **threads(1)), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        reply = ops / "starts" / token
        if action == "report":
            code = child.wait()
            check(reply.exists(), f"report exited without a receipt: {code}")
            print(encode(read(reply)), flush=True)
            return code
        while not reply.exists() and child.poll() is None:
            time.sleep(.2)
        check(reply.exists(), f"controller exited before registration: {child.returncode}")
        receipt = read(reply)
        print(encode(receipt), flush=True)
        if receipt["phase"] != "registered":
            return 4
        return 0
