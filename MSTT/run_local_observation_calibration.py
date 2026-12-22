"""GPU4 local calibration. Parent holds one shared UUID lease across both fit slots."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import task_runtime as runtime
from MSTT.afr_runtime import GIB, check_mount, guard_writes, resources
from MSTT.local_protocol import (
    AUDIT, BATCH, BRANCH, FREQ, MODULE, OPS, OUT, ROOT, SCRATCH, checked, digest,
    fingerprints, plan, read, receipt, ref, require, seal, sha, unseal, work, write)
from MSTT.run_time_decomposition import GpuLease, cmdline, query_gpus, rss_bytes, start_ticks

GPU = {"prepare", "test_data", "fit", "finish", "replay"}
MASK = {"cache_q", "test_q"}
ANALYSIS = {"baseline", "audit"}
FINAL = {"report", "deliver", "commit"}
STAGES = GPU | MASK | ANALYSIS | FINAL | {"selection_lock", "publish", "archive"}
BATCH_FILE = OPS/"batch.json"
STATUS = OPS/"status.json"
STOP = OPS/"STOP"


def graph(jobs):
    """Topological order. Optional edges must settle but a failure allows partial analysis."""
    nodes = {}
    for f in FREQ:
        keys = [k for k, j in jobs.items() if j["frequency"] == f]
        nodes["prepare", f] = [], []
        q = [("cache_q", g+"_"+f) for g in "CE"]
        qt = [("test_q", g+"_"+f) for g in "CE"]
        for node in q:
            nodes[node] = [("prepare", f)], []
        for key in keys:
            nodes["fit", key] = [("prepare", f)], []
        nodes["selection_lock", f] = [("fit", k) for k in keys], []
        nodes["test_data", f] = [("selection_lock", f)], []
        for node, parent in zip(qt, q):
            nodes[node] = [("test_data", f), parent], []
        nodes["baseline", f] = [("test_data", f)], q+qt
        for key in keys:
            nodes["finish", key] = [("test_data", f), ("fit", key)], []
            nodes["publish", key] = [("finish", key)], []
            nodes["archive", key] = [("publish", key)], []
            nodes["replay", key] = [("archive", key)], []
            nodes["audit", key] = [("replay", key)], q+qt
    nodes["report", "combined"] = [], list(nodes)
    nodes["deliver", "combined"] = [("report", "combined")], []
    nodes["commit", "combined"] = [("deliver", "combined")], []
    return nodes


def requested(args):
    if args.stage == "all":
        stages = STAGES.copy()
    elif args.stage == "audit":
        stages = MASK | ANALYSIS | FINAL | {"replay"}
    elif args.stage == "report":
        stages = FINAL.copy()
    elif args.stage == "deliver":
        stages = {"deliver", "commit"}
    else:
        stages = {args.stage}
    if not args.commit_results:
        stages.discard("commit")
    return stages


def execute(req, batch, folder, tick):
    stage, key = req["stage"], req["key"]
    if stage in ("prepare", "test_data"):
        from MSTT.data.local_calibration import prepare
        return prepare(key, stage == "test_data", tick)
    if stage in MASK:
        from analysis.mstt_observation_correction.local_calibration.masks import build
        return build(key, stage == "test_q", tick)
    if stage in FINAL:
        from analysis.mstt_observation_correction.local_calibration.report import finalize
        return finalize(stage, batch, folder, req, tick)
    jobs = batch["jobs"]
    if stage in ANALYSIS or stage == "replay":
        from analysis.mstt_observation_correction.local_calibration.audit import analyze, replay
        if stage == "replay":
            return replay(jobs[key], folder, tick)
        return analyze(key, jobs.get(key), folder, req["parents"], tick)
    from MSTT import local_training as train
    if stage == "selection_lock":
        return train.lock(key, [j for j in jobs.values() if j["frequency"] == key], tick)
    if stage in ("fit", "finish"):
        return getattr(train, stage)(jobs[key], tick)
    return train.publication(jobs[key], stage, folder)


def version(stage, code):
    if stage in MASK:
        return digest(code["masks"])
    if stage in ANALYSIS or stage == "replay":
        return digest(code["audit"])
    if stage in FINAL:
        return digest(code["report"])
    return digest(code["training"])


def worker(path):
    req = unseal(path, dict(batch=BATCH))
    stage, key, uid = req["stage"], req["key"], req["uuid"]
    attempt = path.parent
    pid = os.getpid()
    try:
        require(path == OPS/"attempts"/stage/key/req["attempt"]/"request.json", path)
        os.sched_setaffinity(0, req["cpus"])
        batch = unseal(BATCH_FILE, dict(batch=BATCH))
        code = fingerprints()
        require(req["batch_sha"] == sha(BATCH_FILE) and code["training"] == batch["train_code"]
                and req["version"] == version(stage, code), "request code or batch changed")
        if uid:
            lock = runtime.gpu_lock_dir()/(uid+".lock")
            require(os.path.samestat(os.fstat(req["fd"]), lock.stat())
                    and read(lock)["lease"] == req["lease"] and os.environ["CUDA_VISIBLE_DEVICES"] == uid, uid)
        os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
        os.environ["TRAFFICFLOW_TMP_ROOT"] = str(SCRATCH)
        if stage not in FINAL:
            import torch
            torch.set_num_threads(len(req["cpus"]))
            torch.set_num_interop_threads(1)
            if uid:
                require(torch.cuda.device_count() == 1, uid)
                torch.cuda.set_device(0)
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                torch.empty(1, device="cuda")
                card = query_gpus(check_compute_mode=True)[req["index"]]
                require(uid == card["uuid"] and pid in card["pids"], "GPU handshake")
        identity = dict(pid=pid, ticks=start_ticks(pid), stage=stage, key=key, uuid=uid, lease=req["lease"],
                        attempt=req["attempt"], index=req["index"], batch=BATCH)
        write(attempt/"handshake.json", identity)
        def tick(phase, **values):
            check_mount(OPS)
            write(attempt/"progress.json", dict(**identity, time=time.time(), phase=phase, rss=rss_bytes(pid), **values))
            print(phase, values, flush=True)
        tick("started")
        folder = AUDIT/stage/key/req["attempt"]
        folder.mkdir(parents=True, exist_ok=True)
        path = execute(req, batch, folder, tick)
        require(version(stage, fingerprints()) == req["version"], "implementation changed during stage")
        seal(attempt/"success.json", dict(**identity, signature=req["signature"], product=ref(path),
                                          request=ref(attempt/"request.json"), completed=time.time()))
        return 0
    except BaseException as exc:
        from experiment_delivery import audit_failure
        audit_failure("mstt_observation_correction", exc, batch=BATCH, key=stage+"/"+key)
        traceback.print_exc()
        error = traceback.format_exc()
        kind = ("oom" if "out of memory" in error.lower() else
                "io" if isinstance(exc, OSError) else "gpu" if "CUDA error" in error else "contract")
        check_mount(OPS)
        write(attempt/"failure.json", dict(kind=kind, error=error))
        return 2


def hardware(allowed):
    cards = query_gpus(check_compute_mode=True)
    for env in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "TRAFFICFLOW_GPU_UUIDS"):
        if env in os.environ and os.environ[env] != "all":
            visible = os.environ[env].split(",")
            cards = {i: c for i, c in cards.items() if str(i) in visible or c["uuid"] in visible}
    if allowed:
        cards = {i: c for i, c in cards.items() if c["uuid"] in allowed}
    return cards


def live(r):
    pid = r["pid"]
    line = cmdline(pid)
    return start_ticks(pid) == r["ticks"] and MODULE in line and str(Path(r["folder"])/"request.json") in line


def valid_card(card):
    return (card["uuid"].startswith("GPU-") and all(card[k] is not None and card[k] >= 0
            for k in ("memory_free", "memory_used", "util"))
            and card["compute_mode"].lower().replace(" ", "_") in ("default", "exclusive_process"))


def snapshot(card):
    return dict(card, pids=sorted(card["pids"]))


def room(path, gib, inodes):
    require(shutil.disk_usage(path).free >= gib*GIB and os.statvfs(path).f_favail >= inodes,
            f"insufficient space or inodes on {path}, need {gib} GiB and {inodes} inodes")


def environment(folder, uid, threads):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=uid, NVIDIA_TF32_OVERRIDE="0",
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for name in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "MPLCONFIGDIR", "CUDA_CACHE_PATH",
                 "TORCH_HOME", "TRITON_CACHE_DIR", "TRAFFICFLOW_VALIDATION_CACHE"):
        env[name] = str(folder)
    for name in ("MKL", "OPENBLAS", "OMP", "MSTT", "NUMEXPR", "BLIS"):
        env[name+"_NUM_THREADS"] = str(threads)
    return env


class Queue:
    def __init__(self, batch, args):
        self.args = args
        self.jobs = batch["jobs"]
        self.stages = requested(args)
        self.nodes = graph(self.jobs)
        self.code = fingerprints()
        self.batch_sha = sha(BATCH_FILE)
        self.done, self.failed, self.skipped, self.active, self.handles = {}, {}, {}, {}, {}
        self.retry, self.attempts, self.leases, self.waiting = {}, {}, {}, {}
        self.single = set(read(OPS/"single.json")) if (OPS/"single.json").exists() else set()
        self.oom = set()
        self.cards = {}
        self.started = time.time()
        for path in (OPS/"active").glob("*/*.json"):
            r = read(path)
            node = (r["stage"], r["key"])
            require(node in self.nodes and r["batch_sha"] == self.batch_sha, "foreign active record")
            self.active[node] = r
            self.attempts[node] = r["number"]
        self.existing = {tuple((p.parent.name, p.stem)) for p in (OPS/"receipts").glob("*/*.json")}
        for node in self.nodes:
            if node in self.active:
                continue
            deps, optional = self.nodes[node]
            settled = all(k in self.done or k in self.failed or k in self.skipped for k in optional)
            if all(k in self.done for k in deps) and settled and self.reuse(node):
                continue
            if node[0] not in self.stages:
                self.skipped[node] = "not requested"

    def reuse(self, node):
        if node not in self.existing:
            return False
        self.existing.remove(node)
        stage, key = node
        try:
            r = unseal(receipt(*node), dict(batch=BATCH, stage=stage, key=key))
            if r["signature"] != self.request(node)["signature"]:
                require(stage in MASK | ANALYSIS | FINAL | {"replay"}, f"conflicting receipt {node}")
                return False
            checked(r["request"])
            path = checked(r["product"])
            if stage in {"deliver", "commit"}:
                from experiment_delivery import accepted
                info = read(path)
                if not accepted(info.get("delivery"), committed=stage == "commit"):
                    return False
                if stage == "commit" and (not (OPS/"commit.json").is_file() or read(OPS/"commit.json") != info):
                    return False
            if stage == "archive":
                from experiment_delivery import register_training
                register_training(OUT/read(path)["path"], batch=BATCH)
            if stage in MASK | {"prepare", "test_data"}:
                doc = read(path)
                files = list(doc["masks"].values()) if stage in MASK else [
                    *doc["arrays"].values(), doc["scaler_file"], *(row["raw"] for row in doc["rows"])]
                try:
                    for item in files:
                        checked(item)
                except (OSError, ValueError):
                    # Regenerate the bad shard, then compare all existing downstream signatures.
                    return False
            self.done[node] = r["product"]
        except Exception as exc:
            self.failed[node] = repr(exc)
        return True

    def request(self, node):
        stage, key = node
        required, optional = self.nodes[node]
        parents = {"/".join(k): self.done[k]["sha256"] for k in required+optional if k in self.done}
        v = version(stage, self.code)
        signature = digest([self.batch_sha, stage, key, v, parents])
        return dict(batch=BATCH, batch_sha=self.batch_sha, stage=stage, key=key, version=v, signature=signature,
                    parents=parents, blockers={"/".join(k): self.failed.get(k, self.skipped.get(k))
                                               for k in optional if k not in self.done})

    def choose(self, node):
        # Prefer empty devices. A second process must inherit this exact open file description.
        stage = node[0]
        for i, c in self.cards.items():
            uid = c["uuid"]
            if (not valid_card(c) or c["pids"] or c["memory_free"] < 12000 or uid in self.leases
                    or any(r["uuid"] == uid for r in self.active.values())):
                continue
            token = GpuLease(uid)
            token.identity = uuid4().hex
            if not token.acquire(dict(batch=BATCH, pid=os.getpid(), time=time.time(), lease=token.identity)):
                continue
            try:
                fresh = hardware(self.args.gpu_uuids).get(i)
                if fresh and fresh["uuid"] == uid and valid_card(fresh) and not fresh["pids"] and fresh["memory_free"] >= 12000:
                    self.leases[uid] = token
                    return token, i
            except BaseException:
                token.handle.close()
                raise
            token.release()
        if stage != "fit" or self.args.slots_per_gpu == 1 or node in self.oom:
            return None
        for i, c in self.cards.items():
            uid = c["uuid"]
            active = [r for r in self.active.values() if r["uuid"] == uid]
            if uid not in self.leases or uid in self.single or len(active) != 1 or not valid_card(c):
                continue
            r = active[0]
            token = self.leases[uid]
            if (r["stage"] != "fit" or ("fit", r["key"]) in self.oom
                    or r["lease"] != token.identity or c["pids"] != {r["pid"]}
                    or c["compute_mode"].lower() != "default" or not live(r)):
                continue
            p = Path(r["folder"])/"progress.json"
            if not p.exists():
                continue
            progress = read(p)
            if (not progress.get("stable") or progress["pid"] != r["pid"] or progress["ticks"] != r["ticks"]
                    or progress["lease"] != token.identity or progress["epoch"] < 1):
                continue
            need = max(4096, c["memory_used"], progress["peak_mib"])+3072
            if c["memory_free"] < need:
                continue
            fresh = hardware(self.args.gpu_uuids).get(i)
            if (fresh and fresh["uuid"] == uid and valid_card(fresh) and fresh["compute_mode"].lower() == "default"
                    and fresh["pids"] == {r["pid"]} and fresh["memory_free"] >= need and live(r)
                    and abs(fresh["memory_used"]-c["memory_used"]) <= 256):
                return token, i

    def launch(self, node, cpus, assignment):
        stage, key = node
        req = self.request(node)
        token, index = assignment or (None, None)
        uid = token.uuid if token else ""
        fd = token.handle.fileno() if token else None
        attempt = uuid4().hex
        folder = OPS/"attempts"/stage/key/attempt
        folder.mkdir(parents=True)
        count = self.attempts.get(node, 0)+1
        self.attempts[node] = count
        req.update(cpus=cpus, uuid=uid, index=index, fd=fd, lease=token.identity if token else "",
                   started=time.time(), attempt=attempt, number=count, commit_results=self.args.commit_results,
                   controller_sha=self.code["controller"],
                   slots=1+sum(r["uuid"] == uid for r in self.active.values()) if uid else 0)
        path = folder/"request.json"
        seal(path, req)
        args = [sys.executable, "-B", "-u", "-m", MODULE, "--worker", str(path)]
        with (folder/"worker.log").open("a") as log:
            proc = subprocess.Popen(args, env=environment(folder, uid, len(cpus)), stdout=log,
                                    stderr=subprocess.STDOUT, pass_fds=(fd,) if token else (), start_new_session=True)
        r = dict(pid=proc.pid, ticks=start_ticks(proc.pid), folder=str(folder), command=args, **req)
        self.handles[node] = proc
        self.active[node] = r
        write(OPS/"active"/stage/(key+".json"), r)
        print("launch", node, proc.pid, index, req["slots"], folder, flush=True)

    def poll(self):
        for node, r in list(self.active.items()):
            proc = self.handles.get(node)
            if proc is not None:
                if proc.poll() is None:
                    continue
            elif live(r):
                continue
            folder = Path(r["folder"])
            code = proc.returncode if proc else None
            del self.active[node]
            self.handles.pop(node, None)
            try:
                require(code in (None, 0), f"worker exit {code}")
                row = unseal(folder/"success.json", dict(batch=BATCH, pid=r["pid"], ticks=r["ticks"],
                             stage=node[0], key=node[1], signature=self.request(node)["signature"]))
                checked(row["request"])
                checked(row["product"])
                row["exit_code"] = code
                seal(receipt(*node), row)
                self.done[node] = row["product"]
                print("completed", node, flush=True)
            except Exception as exc:
                detail = read(folder/"failure.json") if (folder/"failure.json").exists() else {
                    "kind": "process", "error": repr(exc)}
                if detail["kind"] == "oom" and r["uuid"]:
                    self.single.add(r["uuid"])
                    self.oom.add(node)
                    write(OPS/"single.json", sorted(self.single))
                if detail["kind"] in ("oom", "io", "process", "gpu") and r["number"] < 3:
                    self.retry[node] = time.time()+10*2**(r["number"]-1)
                else:
                    self.failed[node] = str(folder)+" "+detail["error"]
                print("failed", node, detail, flush=True)
            (OPS/"active"/node[0]/(node[1]+".json")).unlink(missing_ok=True)

    def dispatch(self, ready, hw):
        self.waiting = {}
        io_limit = max(1, min(6, hw["cpus"]//10, hw["available"]//(32*GIB)))
        cpus = sorted(os.sched_getaffinity(0))[:max(1, hw["cpus"]-1)]
        gpu_wait = set()
        priority = ["test_data", "prepare", "finish", "fit", "replay", "selection_lock",
                    "test_q", "cache_q", "publish", "archive", "baseline", "audit", "report", "deliver", "commit"]
        for node in sorted(ready, key=lambda k: priority.index(k[0])):
            if STOP.exists():
                return
            stage = node[0]
            gpu = stage in GPU
            active = list(self.active.values())
            busy = {c for r in active for c in r["cpus"]}
            free = [i for i in cpus if i not in busy]
            need = sum(max(0, 12*GIB-rss_bytes(r["pid"])) for r in active)+12*GIB
            if time.time() < self.retry.get(node, 0):
                self.waiting[node] = "retry backoff"
            elif need > hw["available"]-hw["reserve"]:
                self.waiting[node] = "RAM reserve"
            elif not free:
                self.waiting[node] = "CPU quota"
            elif not gpu and sum(not r["uuid"] for r in active) >= io_limit:
                self.waiting[node] = "CPU / NFS queue"
            else:
                assignment = None
                if gpu:
                    kind = "double" if stage == "fit" and node not in self.oom else "single"
                    if kind not in gpu_wait:
                        assignment = self.choose(node)
                    if not assignment:
                        gpu_wait.add(kind)
                        self.waiting[node] = "waiting for UUID lease / stable VRAM"
                        continue
                check_mount(OPS)
                room(OPS, 8+len(active), 10000)
                threads = max(1, min(4, len(cpus)//max(1, len(self.cards)*self.args.slots_per_gpu+io_limit)))
                self.launch(node, free[:threads], assignment)

    def status(self, phase, hw):
        def named(d):
            return {"/".join(k): v for k, v in d.items()}
        tasks = {}
        for node in self.nodes:
            label = "/".join(node)
            if node in self.done:
                tasks[label] = "complete"
            elif node in self.active:
                tasks[label] = "running"
            elif node in self.failed:
                tasks[label] = "failed"
            else:
                tasks[label] = self.skipped.get(node, self.waiting.get(node, "dependencies"))
        active = {}
        for node, r in self.active.items():
            p = Path(r["folder"])/"progress.json"
            active["/".join(node)] = dict(r, progress=read(p) if p.exists() else {}, rss=rss_bytes(r["pid"]))
        counts = {s: sum(k[0] == s for k in self.done) for s in sorted(STAGES)}
        state = dict(batch=BATCH, pid=os.getpid(), ticks=start_ticks(os.getpid()), started=self.started,
                     heartbeat=time.time(), phase=phase, counts=counts, active=active, tasks=tasks, resources=hw,
                     attempts=named(self.attempts), failed=named(self.failed), skipped=named(self.skipped),
                     devices={str(i): snapshot(c) for i, c in self.cards.items()}, single=sorted(self.single),
                     free_bytes=shutil.disk_usage(OPS).free, log=str(OPS/"controller.log"))
        write(STATUS, state)

    def run(self):
        while True:
            check_mount(OPS)
            self.poll()
            pending = set(self.nodes)-self.done.keys()-self.skipped.keys()-self.failed.keys()-self.active.keys()
            ready = []
            for node, (deps, optional) in self.nodes.items():
                if node not in pending:
                    continue
                if any(d in self.failed or d in self.skipped for d in deps):
                    self.skipped[node] = "blocked by "+",".join("/".join(d) for d in deps if d not in self.done)
                elif all(d in self.done for d in deps) and all(
                        d in self.done or d in self.failed or d in self.skipped for d in optional):
                    if not self.reuse(node):
                        ready.append(node)
            hw = resources()
            if self.leases or any(n[0] in GPU for n in ready):
                try:
                    self.cards = hardware(self.args.gpu_uuids)
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    print("GPU telemetry", repr(exc), flush=True)
                    self.cards = {}
            for c in self.cards.values():
                uid = c["uuid"]
                if uid in self.leases and not c["pids"] and not any(r["uuid"] == uid for r in self.active.values()):
                    self.leases.pop(uid).release()
            stopped = STOP.exists()
            if not stopped:
                self.dispatch(ready, hw)
            if not self.active and (stopped or not ready) and not self.leases:
                require(stopped or all(k in self.done or k in self.failed or k in self.skipped for k in self.nodes),
                        "unsettled dependencies")
                failed = self.failed or any(k[0] in self.stages for k in self.skipped)
                if ("deliver", "combined") in self.done and "deliver" in self.stages:
                    failed = failed or not read(checked(self.done["deliver", "combined"]))["passed"]
                self.status("stopped" if stopped else "blocked" if failed else "complete", hw)
                return 3 if stopped else 2 if failed else 0
            self.status("stopping" if stopped else "running", hw)
            time.sleep(4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGES | {"preflight", "all"}), default="all")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--slots-per-gpu", type=int, choices=(1, 2), default=2)
    parser.add_argument("--gpu-uuids", nargs="+")
    for key in ("detach", "resume", "status", "stop", "commit-results"):
        parser.add_argument("--"+key, action="store_true",
                            help="本地仅提交已验收报告和实验索引" if key == "commit-results" else None)
    args = parser.parse_args()
    require(socket.gethostname() == "gpu4" and Path.cwd() == ROOT and not os.getenv("MSTT_AFR_DIRECT"), ROOT)
    if args.status:
        print(STATUS.read_text() if STATUS.exists() else f"{BATCH} no status")
        return 0
    guard_writes()
    if args.stop:
        require(BATCH_FILE.exists(), "no batch")
        STOP.touch()
        return 0
    if args.worker:
        return worker(args.worker)
    require(subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() == BRANCH, BRANCH)
    require(args.stage != "commit" or args.commit_results, "--commit-results required")
    check_mount(OPS)
    check_mount(SCRATCH)
    OPS.mkdir(parents=True, exist_ok=True)
    if args.detach:
        log = OPS/"controller.log"
        with log.open("a") as stream:
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", MODULE,
                                     *[s for s in sys.argv[1:] if s != "--detach"]],
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        print(dict(batch=BATCH, pid=proc.pid, log=str(log), status=str(STATUS)), flush=True)
        return 0
    with (runtime.scheduler_dir(BATCH)/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            exists = BATCH_FILE.exists()
            require(args.resume == exists, "use --resume for an existing batch only")
            room(OPS, 16 if exists else 192, 100000)
            if not exists:
                room(ROOT, 0.02, 128)
            require(os.access(runtime.gpu_lock_dir(), os.W_OK), "machine locks")
            SCRATCH.mkdir(parents=True, exist_ok=True)
            batch = plan(unseal(BATCH_FILE, {})["jobs"] if exists else None)
            if exists:
                require(unseal(BATCH_FILE, {}) == batch, "changed training identity")
                if STOP.exists() and args.stage != "preflight":
                    STOP.rename(OPS/("STOP."+uuid4().hex))
            else:
                for job in batch["jobs"].values():
                    require(not (OUT/job["result_rel"]).exists() and not work(job).exists(), job["run_id"])
                seal(BATCH_FILE, batch)
            preflight = dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), batch=BATCH, jobs=len(batch["jobs"]),
                             mount=check_mount(OPS), resources=resources(), phase="preflight",
                             locks=str(runtime.gpu_lock_dir()), heartbeat=time.time(), code=fingerprints())
            write(OPS/"preflight.json", preflight)
            print("preflight", BATCH, len(batch["jobs"]), preflight["mount"], flush=True)
            if args.stage == "preflight":
                return 0
            return Queue(batch, args).run()
        except BaseException:
            check_mount(OPS)
            write(OPS/"controller_failure.json", dict(pid=os.getpid(), time=time.time(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    sys.exit(main())
