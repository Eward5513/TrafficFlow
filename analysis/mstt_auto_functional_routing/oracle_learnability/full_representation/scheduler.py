"""One bounded admission queue across all stages, with durable worker registration."""
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from uuid import uuid4

from data_root import code_root
from task_runtime import gpu_lock_dir
from MSTT.afr_runtime import GIB, check_mount
from MSTT.run_time_decomposition import GpuLease, query_gpus, rss_bytes, start_ticks
from ..frozen.inventory import file_stamp
from ..frozen.runtime import versions
from ..frozen.store import IdentityError, checked, ref, seal, unseal
from ..protocol import digest, read, require, write
from ..run import resources as host_resources, usage
from .design import BATCH, STAGES, VERSION, fingerprint, inventory, paths, plan

GPU = ("fit", "evaluate")
GPU_WORKERS, CPU_WORKERS = 4, 8
POLL = 20


def resources():
    hw = host_resources()
    hw["cpus"] = min(128, hw["cpus"])
    hw["budget"] = min(768*GIB, hw["available"]//2, hw["available"]-hw["reserve"])
    return hw


def environment(folder, threads, uuid):
    check_mount(folder)
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               OMP_MAX_ACTIVE_LEVELS="1", MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE",
               CUDA_VISIBLE_DEVICES=uuid, NVIDIA_TF32_OVERRIDE="0", OMP_THREAD_LIMIT=str(threads),
               LOKY_MAX_CPU_COUNT="1", VECLIB_MAXIMUM_THREADS=str(threads))
    env.pop("MSTT_AFR_DIRECT", None)
    for key in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "BLIS", "MSTT"):
        env[key+"_NUM_THREADS"] = str(threads)
    for key in ("TMPDIR", "TEMP", "TMP", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "MPLCONFIGDIR", "TRAFFICFLOW_VALIDATION_CACHE"):
        env[key] = str(folder)
    return env


def lease_idle():
    for idx, card in query_gpus().items():
        if card["pids"] or card["memory_free"] < 12000:
            continue
        lease = GpuLease(card["uuid"])
        if not lease.acquire(dict(batch=BATCH, pid=os.getpid(), time=time.time())):
            continue
        fresh = query_gpus().get(idx)
        if fresh and fresh["uuid"] == lease.uuid and not fresh["pids"] and fresh["memory_free"] >= 12000:
            return lease
        lease.release()


def code(stage, package=None):
    stages = STAGES[:STAGES.index(stage)+1]
    if package == "main":
        stages.remove("threshold")
    return {s: fingerprint(s) for s in stages}


def validate_sources(dataset):
    data = read(checked(dataset))
    for item in data["assets"] + [v for b in data["blocks"] for v in [b["file"], *b["inputs"].values()]]:
        require(file_stamp(Path(item["path"])) == item["gpu4_stamp"], item["path"])
    for stage in data["proof"].values():
        checked(stage["request"])
        checked(stage["product"])
        path = Path(stage["request"]["path"]).with_name("receipt.json")
        require(unseal(path, {}) == stage["receipt"], path)


def verify_files(stage, files):
    for item in files.values():
        checked(item)
    if stage == "source":
        validate_sources(files["dataset.json"])
    if stage == "fit":
        lock = read(checked(files["selection_lock.json"]))
        for method, slot in lock["methods"].items():
            if slot["status"] != "trained":
                continue
            last = checked(slot["last"])
            unseal(last.with_suffix(".json"), dict(signature=lock["signature"], method=method,
                                                   key=lock["key"], last=slot["last"], step=slot["step"]))
            require(10 <= slot["step"] == len(slot["history"]) <= 50, method)
            for purpose, best in slot["best"].items():
                checked(best["file"])
                choose = min if purpose == "best_inflow_mae" else max
                row = choose(slot["history"], key=lambda r: r["validation"][purpose.removeprefix("best_")])
                require(row["step"] == best["step"] and row["validation"] == best["validation"], purpose)
    if stage == "evaluate":
        rows = read(checked(files["decision_manifest.json"]))["files"]
        require(len(rows) == 65 and all(files["decisions/"+r["block"]+".npz"] == {
            k: r["file"][k] for k in ("path", "bytes", "sha256")} for r in rows), "decision integrity")


def verify_request(req):
    s = req["stage"]
    require(req["code"] == code(s, req["key"] if s == "report" else None)
            and versions() == req["versions"] and req["plan"] == plan(), "implementation changed")
    for item in req["inputs"].values():
        if isinstance(item, dict) and {"path", "bytes", "sha256"} <= item.keys():
            checked(item)
    if s in ("source", "evaluate", "report"):
        provenance = req["inputs"].get("provenance", req["inputs"])
        require(inventory() == provenance["review"], "v3 archive changed")
    if s == "fit":
        view = read(checked(req["inputs"]["view"]))
        for item in view["assets"] + [v for b in view["blocks"] for v in (b["file"], *b["inputs"].values())]:
            require(file_stamp(Path(item["path"])) == item["gpu4_stamp"], item["path"])
    if s == "evaluate":
        validate_sources(req["inputs"]["dataset"])


def compute(req, folder):
    stage = req["stage"]
    if stage == "report":
        from .report import report
        return report(req, folder)
    import torch
    torch.set_num_threads(len(req["cpus"]))
    torch.set_num_interop_threads(1)
    if stage in GPU:
        require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == req["uuid"], "GPU mapping")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if stage == "source":
        from .source import prepare
        prepare(req, folder)
    elif stage == "fit":
        from .fit import fit
        return fit(req, folder)
    elif stage == "evaluate":
        from .evaluate import evaluate
        evaluate(req, folder)
    else:
        from .threshold import threshold
        threshold(req, folder)


def worker(request):
    if sys.stdin.buffer.read(1) != b"+":
        return 3
    req = read(request)
    attempt, folder = request.parent, Path(req["folder"])
    stage = req["stage"]
    pid = os.getpid()
    result = {k: req[k] for k in ("signature", "stage", "generation", "key", "attempt", "folder", "uuid", "cpus")}
    result.update(pid=pid, start_ticks=start_ticks(pid), started=time.time())
    start, cpu = time.monotonic(), time.process_time()
    try:
        temp = paths()[0]/"temp"/req["generation"]
        check_mount(temp)
        require(os.environ["TMPDIR"] == str(temp) and temp.is_dir(), "no CPU2 temp")
        tempfile.tempdir = str(temp)
        registration = unseal(attempt/"registered.json", dict(pid=pid, start_ticks=result["start_ticks"],
                               generation=req["generation"], signature=req["signature"]))
        require(checked(registration["request"]) == request and request == Path(req["attempt"])/"request.json",
                "launch identity")
        if stage in GPU:
            lock = gpu_lock_dir()/(req["uuid"]+".lock")
            require(os.path.samestat(os.fstat(req["fd"]), lock.stat()), "inherited GPU lock")
        os.sched_setaffinity(0, req["cpus"])
        verify_request(req)
        folder.mkdir(parents=True)
        partial = compute(req, folder)
        files = {str(p.relative_to(folder)): ref(p) for p in sorted(folder.rglob("*")) if p.is_file()}
        verify_files(stage, files)
        verify_request(req)
        if stage in GPU:
            import torch
            result["gpu_peak_bytes"] = torch.cuda.max_memory_allocated()
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= req["memory_bytes"], "RSS limit")
        result.update(files=files, status="partial" if partial else "complete")
    except InterruptedError:
        result.update(status="stopped")
    except Exception as exc:
        traceback.print_exc()
        result.update(status="blocked", error=repr(exc))
    result.update(usage(start, cpu), ended=time.time())
    check_mount(attempt)
    seal(attempt/"receipt.json", result)
    return {"complete": 0, "partial": 0, "stopped": 3, "blocked": 2}[result["status"]]


def live(entry):
    pid = entry["pid"]
    if start_ticks(pid) != entry["start_ticks"]:
        return False
    try:
        tokens = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    if not any(tokens):
        return False
    request = checked(entry["request"])
    require([os.fsdecode(t) for t in tokens if t] == entry["argv"]
            and read(request)["generation"] == entry["generation"] == request.parent.name
            and read(request)["signature"] == entry["signature"], "ambiguous live worker")
    return True


class Queue:
    def __init__(self, session):
        self.ops, self.audit, _ = paths()
        self.session = session
        self.stop = self.ops/"STOP"
        self.active = {}
        self.children = {}
        self.blocked = {}
        self.packages = {}
        self.registry = self.ops/"active.json"
        self.owner = dict(pid=os.getpid(), start_ticks=start_ticks(os.getpid()), session=str(session))
        hw = resources()
        self.budget = hw["budget"]
        require(self.budget >= 18*GIB and hw["cpus"] >= 2, "insufficient host resources")
        self.cpus = sorted(os.sched_getaffinity(0))[:hw["cpus"]]
        os.sched_setaffinity(0, self.cpus)
        self.versions = versions()
        self.codes = {s: fingerprint(s) for s in STAGES}
        if self.registry.exists():
            self.active = unseal(self.registry, dict(batch=BATCH))["workers"]
            while self.active:
                self.beat("adopting")
                self.active = {k: v for k, v in self.active.items() if live(v)}
                if self.active:
                    time.sleep(POLL)
            self.persist()

    def persist(self):
        seal(self.registry, dict(batch=BATCH, workers=self.active))

    def beat(self, phase, wait=None):
        check_mount(self.ops)
        active = {}
        for k, e in self.active.items():
            progress = Path(e["request"]["path"]).parent/"progress.json"
            active[k] = dict(e, rss=rss_bytes(e["pid"]), progress=read(progress) if progress.exists() else {})
        now = time.time()
        write(self.ops/"status.json", dict(**self.owner, phase=phase, time=now, wait=wait,
              active=active, blocked=self.blocked, packages=self.packages, resources=resources(), budget=self.budget))
        write(self.ops/"heartbeat", str(now))

    def launch(self, spec, cpus, cap, lease):
        stage, key, signature = spec["stage"], spec["key"], spec["signature"]
        token = uuid4().hex
        attempt = self.ops/"attempts"/stage/key/signature/token
        folder = self.audit/stage/key/signature/token
        require(attempt.resolve() == attempt and folder.resolve() == folder, "unsafe attempt path")
        uuid = lease.uuid if lease else ""
        fd = lease.handle.fileno() if lease else None
        req = dict(spec, attempt=str(attempt), generation=token, folder=str(folder), cpus=cpus, uuid=uuid,
                   fd=fd, stop=str(self.stop), memory_bytes=cap)
        path = attempt/"request.json"
        write(path, req)
        env = environment(self.ops/"temp"/token, len(cpus), uuid)
        argv = [sys.executable, "-B", "-u", "-m", __package__, "--worker", str(path)]
        with (attempt/"worker.log").open("xb") as log:
            proc = subprocess.Popen(argv, cwd=code_root(), env=env, stdin=subprocess.PIPE,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=(fd,) if lease else ())
        if lease:
            lease.handle.close()
        ticks = start_ticks(proc.pid)
        require(ticks, "worker exited before registration")
        entry = dict(pid=proc.pid, start_ticks=ticks, argv=argv, request=ref(path), cpus=cpus,
                     uuid=uuid, generation=token, signature=signature, cap=cap)
        self.children[key] = proc
        self.active[key] = entry
        seal(attempt/"registered.json", entry)
        self.persist()
        proc.stdin.write(b"+")
        proc.stdin.close()

    def reuse(self, spec):
        stage, key = spec["stage"], spec["key"]
        base = self.ops/"attempts"/stage/key/spec["signature"]
        partial = None
        for path in sorted(base.glob("*/receipt.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                r = unseal(path, dict(stage=stage, key=key, generation=path.parent.name, signature=spec["signature"]))
                if r["status"] in ("blocked", "stopped"):
                    continue
                original = read(path.with_name("request.json"))
                require(all(original[k] == v for k, v in spec.items()), "receipt request")
                verify_files(stage, r["files"])
                verify_request(original)
                if stage == "fit" and r["status"] == "partial":
                    partial = partial or r
                    continue
                return r
            except (IdentityError, ValueError, KeyError, TypeError, FileNotFoundError, IndexError) as exc:
                write(self.session/("invalid_"+uuid4().hex+".json"), dict(path=str(path), reason=repr(exc)))
        return partial

    def stage(self, stage, requests, selected):
        gpu = stage in GPU
        workers = GPU_WORKERS if gpu else CPU_WORKERS
        ready, todo, partial = {}, {}, {}
        fails = {}
        for key, inputs in requests.items():
            if self.stop.exists():
                raise InterruptedError("STOP")
            self.beat(stage, "verify "+key)
            impl = code(stage, key if stage == "report" else None)
            require(all(self.codes[k] == v for k, v in impl.items()), "restart after implementation change")
            spec = dict(key=key, stage=stage, protocol=VERSION, code=impl, versions=self.versions,
                        inputs=inputs, plan=plan())
            spec.update(signature=digest(spec))
            result = self.reuse(spec)
            if result and result["status"] == "partial":
                partial[key] = result
            if result and (key not in partial or not selected or stage == "report"):
                ready[key] = result
            elif selected:
                todo[key] = spec
                fails[key] = 0
            else:
                self.blocked[stage+"/"+key] = "missing or invalid prerequisite"
        while todo or self.active:
            for key, entry in list(self.active.items()):
                proc = self.children[key]
                if proc.poll() is None:
                    continue
                path = Path(entry["request"]["path"]).parent/"receipt.json"
                del self.active[key], self.children[key]
                self.persist()
                try:
                    result = unseal(path, {k: entry[k] for k in ("generation", "signature", "pid", "start_ticks")})
                    require(result["stage"] == stage and result["key"] == key and proc.returncode == 0,
                            result.get("error", "exit "+str(proc.returncode)))
                    verify_files(stage, result["files"])
                    verify_request(read(checked(entry["request"])))
                    if result["status"] == "partial" and stage == "fit":
                        partial[key] = result
                        raise ValueError("incomplete paired fits")
                    require(result["status"] in ("complete", "partial"), result)
                    ready[key] = result
                    del todo[key]
                except (IdentityError, ValueError, FileNotFoundError, TypeError, KeyError) as exc:
                    fails[key] += 1
                    write(self.session/(entry["generation"]+"_failure.json"), dict(reason=str(exc), path=str(path)))
                    if fails[key] >= 3:
                        self.blocked[stage+"/"+key] = str(exc)
                        if key in partial:
                            ready[key] = partial[key]
                        del todo[key]
            wait = None
            for key in list(todo):
                if self.stop.exists() or len(self.active) >= workers:
                    break
                if key in self.active:
                    continue
                hw = resources()
                used = {c for e in self.active.values() for c in e["cpus"]}
                free = [c for c in self.cpus[1:hw["cpus"]] if c not in used]
                cpus = free[:max(1, (hw["cpus"]-1)//workers)]
                reserved = sum(e["cap"] for e in self.active.values())
                cap = min((160 if gpu else 80)*GIB, max(16*GIB, (self.budget-2*GIB)//workers),
                          self.budget-reserved-2*GIB,
                          hw["available"]-hw["reserve"]-reserved-2*GIB)
                if not cpus or cap < 16*GIB:
                    wait = "CPU/RAM"
                    break
                check_mount(self.ops)
                lease = lease_idle() if gpu else None
                if gpu and not lease:
                    wait = "idle GPU"
                    break
                if self.stop.exists():
                    if lease:
                        lease.release()
                    break
                self.launch(todo[key], cpus, cap, lease)
            self.beat(stage, wait)
            if self.stop.exists() and not self.active:
                raise InterruptedError("STOP")
            if todo or self.active:
                time.sleep(POLL)
        for key in partial:
            if key in ready and ready[key]["status"] == "partial" and stage == "fit":
                self.blocked[stage+"/"+key] = "incomplete paired fits"
        return {k: ready[k] for k in requests if k in ready}
