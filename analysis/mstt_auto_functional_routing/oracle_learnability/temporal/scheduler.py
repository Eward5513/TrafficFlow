"""One bounded admission queue across all stages, with durable worker registration."""
import errno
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
from ..frozen.inventory import SHARD, file_stamp
from ..frozen.runtime import versions
from ..frozen.store import IdentityError, checked, ref, seal, tag, unseal
from ..protocol import digest, read, require, write
from ..run import usage
from ..full_representation.design import git
from ..full_representation.scheduler import environment, live, resources, validate_sources
from . import resident
from .design import (BATCH, FIT, GPU, LIGHT, MAE, STAGES, VERSION, fingerprint, inventory, paths, plan,
                     review4, test_score_root)

GPU_WORKERS, CPU_WORKERS = plan()["gpu_workers"], 8
SHARED = ("prepare", "cache", "rebuild", *FIT, "score")
PRIVATE = 32*GIB
HEADROOM = 2*GIB
POLL = 20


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


def verify_slot(slot):
    archive = slot["archive"]
    require(set(archive) == {"history.json", "resolved_config.json", "selection.json", "source_manifest.json"},
            "archive inventory")
    checked(archive["resolved_config.json"])
    source = read(checked(archive["source_manifest.json"]))
    require(source["checkpoint_sha"] == slot["checkpoint_sha"]
            and read(checked(source["request"]))["signature"] == slot["signature"]
            and read(checked(archive["history.json"])) == slot["history"]
            and read(checked(archive["selection.json"])) == dict(best=slot["best"], resume=slot["last"],
                                                                stop=slot["stop"]), "archive provenance")
    last = checked(slot["last"])
    unseal(last.parent/"epoch.json", {k: slot[k] for k in ("signature", "method", "key", "last", "step", "init_sha")})
    require(slot["status"] == "trained" and slot["archive_verified"] and
            len(slot["history"]) == slot["step"] and slot["stop"], "incomplete training")
    if slot["method"] in LIGHT:
        require(10 <= slot["step"] <= 50, "MLP epochs")
    else:
        require(slot["step"] == 100, "TSF epochs")
    best = slot["best"][MAE]
    checked(best["file"])
    row = min(slot["history"], key=lambda r: r["validation"]["inflow_mae"])
    require(row["step"] == best["step"] and row["validation"] == best["validation"], "selection mismatch")


def verify_files(stage, files):
    for item in files.values():
        checked(item)
    if stage == "prepare":
        require(read(checked(files["prepared.json"]))["blocks"] == 40, "preparation coverage")
    elif stage == "rebuild":
        require(read(checked(files["recomputed.json"]))["verified"] == 40, "recomputation coverage")
    elif stage == "source":
        validate_sources(files["dataset.json"])
    elif stage in FIT:
        for method in (LIGHT if stage == "light" else [stage]):
            verify_slot(read(checked(files[method+".json"])))
    elif stage in ("cache", "test"):
        doc = read(checked(files["cache.json"]))
        dataset = read(checked(doc["dataset"]))
        blocks = [b for b in dataset["blocks"] if (b["split"] == "test") == (stage == "test")]
        require(len(blocks) == (25 if stage == "test" else 40) and doc["flat_archived"] is False
                and doc["checkpoint_sha"] == dataset["checkpoint_sha"] and doc["implementation"]
                and doc["tap"] == plan()["positions"][dataset["key"][0]], "cache coverage")
        for b, r in zip(blocks, doc["blocks"], strict=True):
            item = r["file"]
            require(file_stamp(Path(item["path"])) == item["gpu4_stamp"] and item["arrays"] == SHARD, item["path"])
            require(r["block"] == tag(b) and r["source"] == digest(b) and r["sequence_sha"] == b.get("sequence_sha", r["sequence_sha"])
                    and "flat" not in r and r["flat_schema"] == resident.FLAT and set(r["physical_sha"]) == set(SHARD)
                    and all(len(h) == 64 for h in (r["flat_sha"], r["sequence_sha"], *r["physical_sha"].values()))
                    and not r["qc"]["issues"], "feature evidence")
    if stage in ("score", "test"):
        doc = read(checked(files["decision_manifest.json"]))
        require((doc["split"] == "test") == (stage == "test")
                and len(doc["files"]) == (25 if stage == "test" else 20), "score coverage")
        if stage == "test":
            require(doc["cache"] == files["cache.json"], "streamed test identity")
        for entry in doc["files"]:
            item = entry["file"]
            require(file_stamp(Path(item["path"])) == item["gpu4_stamp"], item["path"])


def verify_request(req):
    stage = req["stage"]
    require(req["code"] == fingerprint(stage) and req["versions"] == versions()
            and req["plan"] == plan(), "implementation changed")
    for item in req["inputs"].values():
        if isinstance(item, dict) and {"path", "bytes", "sha256"} <= item.keys():
            checked(item)
    if stage in ("source", "audit", "report"):
        require(req["inputs"]["review"] == inventory(), "review changed")
    if "dataset" in req["inputs"]:
        validate_sources(req["inputs"]["dataset"])


def source(req, folder):
    from ..full_representation.source import prepare
    prepare(req, folder)
    ds = read(folder/"dataset.json")
    old = read(review4()/"dataset_manifest.json")[req["key"]]
    for k in ("checkpoint_sha", "dataset_sha", "constants", "daytypes", "nodes", "expert", "scaler_sha"):
        require(ds[k] == old[k], "v4 mismatch "+k)
    for a, b in zip(ds["blocks"], old["blocks"], strict=True):
        for field in ("split", "date", "seed", "observed_sha", "target_sha", "origin", "generation", "signature"):
            require(a[field] == b[field], field)
        require(a["file"]["sha256"] == b["file"]["sha256"] and
                all(v["sha256"] == b["inputs"][k]["sha256"] for k, v in a["inputs"].items()), "v4 files")
        if a["split"] != "test":
            require(a["sequence_sha"] == b["sequence_sha"] and a["gap_sha"] == b["gap_sha"], "v4 sequences")


def compute(req, folder):
    stage = req["stage"]
    import torch
    helpers = {"test": 2, "score": 1, "cache": 1, "rebuild": 1}.get(stage, 0)
    torch.set_num_threads(max(1, len(req["cpus"])-helpers))
    torch.set_num_interop_threads(1)
    if stage in GPU:
        require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == req["uuid"], "GPU mapping")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if stage == "source":
        return source(req, folder)
    if stage == "prepare":
        from .cache import prepare
        return prepare(req, folder)
    if stage in ("cache", "test", "rebuild"):
        from .cache import cache
        return cache(req, folder)
    if stage in FIT:
        from .fit import fit
        return fit(req, folder)
    if stage == "score":
        from .score import score
        return score(req, folder)
    if stage == "audit":
        from .audit import audit
        return audit(req, folder)
    if stage == "threshold":
        from .audit import threshold
        return threshold(req, folder)
    from .report import report
    return report(req, folder)


def worker(request):
    if sys.stdin.buffer.read(1) != b"+":
        return 3
    req = read(request)
    attempt, folder = request.parent, Path(req["folder"])
    stage = req["stage"]
    pid = os.getpid()
    result = {k: req[k] for k in ("signature", "stage", "generation", "key", "attempt", "folder", "uuid", "cpus")}
    result.update(pid=pid, start_ticks=start_ticks(pid), started=time.time(),
                  implementation=req["code"], commit=req["commit"], versions=req["versions"])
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
        result["request"] = registration["request"]
        verify_request(req)
        folder.mkdir(parents=True)
        partial = compute(req, folder)
        files = {str(p.relative_to(folder)): ref(p) for p in sorted(folder.rglob("*")) if p.is_file()}
        if stage == "test":
            files["decision_manifest.json"] = ref(test_score_root(req)/req["generation"]/"decision_manifest.json")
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
    result.update(usage(start, cpu), ended=time.time(), end_monotonic=time.monotonic())
    check_mount(attempt)
    seal(attempt/"receipt.json", result)
    return {"complete": 0, "partial": 0, "stopped": 3, "blocked": 2}[result["status"]]


class Queue:
    def __init__(self, session):
        self.ops, self.audit, _ = paths()
        self.session = session
        self.stop = self.ops/"STOP"
        self.shared, self.lifecycle = {}, {}
        self.todo, self.results, self.signatures = {}, {}, {}
        self.active = {}
        self.children = {}
        self.blocked = {}
        self.packages = {}
        self.registry = self.ops/"active.json"
        self.owner = dict(pid=os.getpid(), start_ticks=start_ticks(os.getpid()), session=str(session))
        hw = resources()
        self.memory_limit = hw["budget"]  # v4 host RAM allowance, in bytes
        require(self.memory_limit >= PRIVATE+HEADROOM and hw["cpus"] >= 2, "insufficient host resources")
        self.cpus = sorted(os.sched_getaffinity(0))[:hw["cpus"]]
        os.sched_setaffinity(0, self.cpus)
        self.versions = versions()
        self.commit = git("rev-parse", "HEAD")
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
              active=active, pending=list(self.todo), blocked=self.blocked, packages=self.packages,
              resources=resources(), memory_limit=self.memory_limit, shared=self.lifecycle,
              shared_allocated_bytes=sum(os.fstat(f.fileno()).st_blocks*512 for f in self.shared.values()),
              tmpfs_free_bytes=resident.capacity().free if self.shared else None,
              completed_gpu_hours=sum(r["seconds"] for r in self.results.values() if r["uuid"])/3600))
        write(self.ops/"heartbeat", str(now))

    def launch(self, name, spec, cpus, cap, lease):
        stage, key, signature = spec["stage"], spec["key"], spec["signature"]
        token = uuid4().hex
        attempt = self.ops/"attempts"/stage/key/signature/token
        folder = self.audit/stage/key/signature/token
        require(attempt.resolve() == attempt and folder.resolve() == folder, "unsafe attempt path")
        uuid = lease.uuid if lease else ""
        fd = lease.handle.fileno() if lease else None
        req = dict(spec, attempt=str(attempt), generation=token, folder=str(folder), cpus=cpus, uuid=uuid,
                   commit=self.commit,
                   fd=fd, stop=str(self.stop), memory_bytes=cap)
        inherited = [fd] if lease else []
        if stage in SHARED:
            obj = key.split(".")[0]
            ram_fd = self.shared[obj].fileno()
            stat = os.fstat(ram_fd)
            req.update(memory_bytes=cap+resident.BYTES, shared_identity=[stat.st_dev, stat.st_ino, stat.st_size])
            req["resident_log"] = str(self.session/"resident.json")
            if stage != "prepare":
                prepared = read(checked(self.results["prepare/"+obj]["files"]["prepared.json"]))
                require(prepared["shared"] == req["shared_identity"]
                        and prepared["dataset"] == self.results["source/"+obj]["files"]["dataset.json"],
                        "resident preparation identity")
            inherited.append(ram_fd)
        path = attempt/"request.json"
        write(path, req)
        env = environment(self.ops/"temp"/token, len(cpus), uuid)
        if stage in SHARED:
            env["AFR5_RAM_FD"] = str(ram_fd)
        argv = [sys.executable, "-B", "-u", "-m", __package__, "--worker", str(path)]
        with (attempt/"worker.log").open("xb") as log:
            proc = subprocess.Popen(argv, cwd=code_root(), env=env, stdin=subprocess.PIPE,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    pass_fds=tuple(inherited))
        if lease:
            lease.handle.close()
        ticks = start_ticks(proc.pid)
        require(ticks, "worker exited before registration")
        entry = dict(pid=proc.pid, start_ticks=ticks, argv=argv, request=ref(path), cpus=cpus,
                     uuid=uuid, generation=token, signature=signature, cap=cap)
        self.children[name] = proc
        self.active[name] = entry
        seal(attempt/"registered.json", entry)
        self.persist()
        proc.stdin.write(b"+")
        proc.stdin.close()

    def reuse(self, spec):
        stage, key = spec["stage"], spec["key"]
        base = self.ops/"attempts"/stage/key/spec["signature"]
        for path in sorted(base.glob("*/receipt.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            try:
                r = unseal(path, dict(stage=stage, key=key, generation=path.parent.name, signature=spec["signature"]))
                if r["status"] not in ("complete", "partial"):
                    continue
                require(checked(r["request"]) == path.with_name("request.json"), "attempt identity")
                original = read(path.with_name("request.json"))
                require(all(original[k] == v for k, v in spec.items()), "receipt request")
                verify_files(stage, r["files"])
                verify_request(original)
                return r
            except (IdentityError, ValueError, KeyError, TypeError, FileNotFoundError, IndexError) as exc:
                write(self.session/("invalid_"+uuid4().hex+".json"), dict(path=str(path), reason=repr(exc)))
        return None

    def need(self, stage, key, inputs, enabled):
        """A node is pending until its products are verified or it has a terminal blocker."""
        name = stage+"/"+key
        if name in self.results or name in self.blocked or name in self.todo:
            return self.results.get(name)
        spec = dict(key=key, stage=stage, protocol=VERSION, code=self.codes[stage],
                    versions=self.versions, inputs=inputs, plan=plan())
        spec.update(signature=digest(spec))
        self.signatures[name] = spec["signature"]
        result = None if stage in ("prepare", "rebuild") else self.reuse(spec)
        if result:
            self.results[name] = result
        elif enabled:
            self.todo[name] = spec
            obj = key.split(".")[0]
            # A durable manifest never implies that a previous process still owns RAM.
            if stage in ("cache", *FIT, "score") and "prepare/"+obj not in self.signatures:
                dataset = self.results["source/"+obj]["files"]["dataset.json"]
                self.need("prepare", obj, dict(dataset=dataset), True)
                if stage != "cache":
                    cache = self.results["cache/"+obj]["files"]["cache.json"]
                    self.need("rebuild", obj, dict(dataset=dataset, cache=cache), True)
        else:
            self.blocked[name] = "missing or invalid prerequisite"
        return result

    def poll(self):
        for name, entry in list(self.active.items()):
            proc = self.children[name]
            if proc.poll() is None:
                continue
            spec = self.todo[name]
            del self.active[name], self.children[name]
            self.persist()
            path = Path(entry["request"]["path"]).parent/"receipt.json"
            try:
                r = unseal(path, {k: entry[k] for k in ("generation", "signature", "pid", "start_ticks")})
                require(r["stage"] == spec["stage"] and r["key"] == spec["key"] and proc.returncode == 0
                        and r["status"] in ("complete", "partial"), r.get("error", "exit "+str(proc.returncode)))
                verify_files(spec["stage"], r["files"])
                verify_request(read(checked(entry["request"])))
                self.results[name] = r
                del self.todo[name]
            except (OSError, IdentityError, ValueError, KeyError, TypeError) as exc:
                write(self.session/(entry["generation"]+"_failure.json"), dict(reason=repr(exc), path=str(path)))
                self.blocked[name] = repr(exc)
                del self.todo[name]

    def release_idle(self):
        pending = {spec["key"].split(".")[0] for spec in self.todo.values()}
        for key in list(self.shared):
            if key not in pending:
                self.shared.pop(key).close()
                self.lifecycle[key].update(released=time.time(), stopped=self.stop.exists(), failed=any(
                    name.split("/")[-1].split(".")[0] == key for name in self.blocked))
                write(self.session/"resident.json", self.lifecycle)

    def dispatch(self):
        if self.stop.exists():
            if not self.active:
                self.todo.clear()
                self.release_idle()
                raise InterruptedError("STOP")
            self.beat("draining")
            time.sleep(POLL)
            return
        wait = {}
        priority = ("report", "score", "T-MAE", "T-CE", "light", "test", "cache", "rebuild",
                    "audit", "threshold", "prepare", "source")
        for name in sorted(self.todo, key=lambda n: priority.index(self.todo[n]["stage"])):
            if name in self.active or self.stop.exists():
                continue
            spec = self.todo[name]
            stage = spec["stage"]
            obj = spec["key"].split(".")[0]
            gpu = stage in GPU
            if gpu and stage in SHARED:
                deps = ["prepare/"+obj]
                if stage in (*FIT, "score") and "rebuild/"+obj in self.signatures:
                    deps.append("rebuild/"+obj)
                if any(n in self.blocked for n in deps):
                    self.blocked[name] = "resident input failed"
                    del self.todo[name]
                    continue
                if any(n not in self.results for n in deps):
                    continue
            cards = sum(bool(e["uuid"]) for e in self.active.values())
            if (gpu and cards >= GPU_WORKERS) or (not gpu and len(self.active)-cards >= CPU_WORKERS):
                continue
            # Limit simultaneous CPU2 bulk streams, independently of compute-only fits.
            bulk = ("source", "prepare", "cache", "test", "score", "audit", "threshold")
            if stage in bulk and sum(self.todo[n]["stage"] in bulk for n in self.active) >= 2:
                wait[name] = "CPU2 I/O"
                continue
            hw = resources()
            used = {c for e in self.active.values() for c in e["cpus"]}
            total = min(hw["cpus"]-1, 120)
            free = [c for c in self.cpus[1:total+1] if c not in used]
            has_gpu = any(d["stage"] in GPU for d in self.todo.values())
            has_cpu = any(d["stage"] not in GPU for d in self.todo.values())
            if gpu:
                threads = max(1, total//(8 if has_cpu else 4))
            else:
                threads = max(1, total//(16 if has_gpu else 8))
            cpus = free[:threads]
            private = HEADROOM + sum(e["cap"] for e in self.active.values()) + PRIVATE
            extra = resident.BYTES if stage == "prepare" else 0
            if extra+PRIVATE+HEADROOM > min(hw["total"]//2, hw["total"]-hw["reserve"]) or total < 1:
                self.blocked[name] = "insufficient cgroup or host memory"
                del self.todo[name]
                continue
            self.memory_limit = max(self.memory_limit, hw["budget"])
            # MemAvailable/cgroup already reflect allocated shmem. Charge it
            # once against the session ceiling, not once per mapping.
            if (not cpus or private+extra+len(self.shared)*resident.BYTES > self.memory_limit
                    or private+extra > hw["available"]-hw["reserve"]):
                wait[name] = "CPU/RAM"
                continue
            if stage == "prepare":
                capacity = resident.capacity()
                if resident.BYTES+HEADROOM > capacity.total:
                    self.blocked[name] = "tmpfs too small for one object"
                    del self.todo[name]
                    continue
                if len(self.shared) >= GPU_WORKERS or capacity.free < resident.BYTES+HEADROOM:
                    wait[name] = "resident objects/tmpfs"
                    continue
                try:
                    self.shared[obj] = resident.allocate()
                except OSError as exc:
                    if exc.errno not in (errno.ENOSPC, errno.ENOMEM):
                        raise
                    wait[name] = str(exc)
                    continue
                stat = os.fstat(self.shared[obj].fileno())
                self.lifecycle[obj] = dict(allocated=time.time(), bytes=stat.st_size,
                                           allocated_bytes=stat.st_blocks*512, device=stat.st_dev, inode=stat.st_ino)
                write(self.session/"resident.json", self.lifecycle)
            check_mount(self.ops)
            lease = lease_idle() if gpu else None
            if gpu and not lease:
                wait[name] = "idle GPU"
                continue
            if self.stop.exists():
                if lease:
                    lease.release()
                break
            self.launch(name, spec, cpus, PRIVATE, lease)
        self.beat("running", wait)
        if self.active or wait:
            time.sleep(5 if self.active else POLL)
