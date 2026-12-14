"""One CPU2 batch with durable stage receipts and an all-object test barrier."""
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

from data_root import code_root, data_root, output_root, tmp_root
from ..delivery import PART, deliver, verify_archive
from ..frozen.inventory import extraction_code
from ..frozen.runtime import versions
from ..frozen.store import KEYS, checked, ref, seal, unseal
from ..protocol import digest, paths, read, require, sha, write
from ..run import GIB, THREADS, resources, usage
from .design import BASE, BATCH, BRANCH, HERE, PLAN, STAGES, git, inventory

MEMORY = 40*GIB


def code():
    files = [*HERE.parent.rglob("*.py"), HERE/"README.md", code_root()/"data_root.py"]
    return {**extraction_code(), **{str(p.relative_to(code_root())): sha(p) for p in sorted(files)}}


def worker(request):
    req = unseal(request, {})
    folder = request.parent
    stage, key = req["stage"], req["key"]
    out = folder/"data"
    start, cpu = time.monotonic(), time.process_time()
    receipt = dict(stage=stage, key=key, generation=folder.name, signature=req["signature"],
                   request=ref(request), folder=str(out), pid=os.getpid(), cpus=req["cpus"])
    def tick(phase):
        print(time.time(), phase, flush=True)
        write(folder/"progress.json", dict(phase=phase, time=time.time(), **usage(start, cpu)))
    try:
        require(os.environ["CUDA_VISIBLE_DEVICES"] == "" and req["code"] == code()
                and req["versions"] == versions(), "worker environment")
        os.sched_setaffinity(0, req["cpus"])
        import torch
        torch.set_num_threads(len(req["cpus"]))
        torch.set_num_interop_threads(1)
        receipt["torch_threads"] = torch.get_num_threads()
        out.mkdir()
        tick(stage)
        if stage == "prepare":
            from .source import prepare
            prepare(key, out, tick)
        elif stage == "lock":
            from .rules import lock
            lock(key, Path(req["prepared"]), out, tick)
        else:
            from .score import score
            score(key, Path(req["prepared"]), Path(req["locked"]), checked(req["barrier"]), out, tick)
        tick("sealing")
        require(usage(start, cpu)["peak_rss_kib"]*1024 <= MEMORY, "worker RSS budget")
        files = {str(p.relative_to(out)): ref(p) for p in sorted(out.rglob("*")) if p.is_file()}
        require(files and code() == req["code"], "implementation drift")
        receipt.update(status="complete", files=files)
    except Exception as exc:
        traceback.print_exc()
        receipt.update(status="failed", error=repr(exc))
    seal(folder/"receipt.json", dict(receipt, **usage(start, cpu)))
    return 0 if receipt["status"] == "complete" else 2


def verify(path, signature):
    r = unseal(path, dict(status="complete", signature=signature, generation=path.parent.name))
    req = unseal(checked(r["request"]), dict(signature=signature, key=r["key"], stage=r["stage"]))
    require(checked(r["request"]) == path.parent/"request.json" and Path(r["folder"]) == path.parent/"data"
            and digest({k: v for k, v in req.items() if k not in ("cpus", "signature")}) == signature, path)
    for name, item in r["files"].items():
        require(checked(item) == Path(r["folder"])/name, name)
    return r


class Batch:
    def __init__(self, args, lock):
        self.root, self.scratch, self.archive = paths(BATCH)
        self.lock, self.args = lock, args
        self.session = self.root/"operations"/uuid4().hex
        self.session.mkdir(parents=True)
        self.done, self.active, self.errors = {}, {}, {}
        self.source = {}
        from importlib.metadata import version
        self.inputs = dict(plan=PLAN, code=code(), versions=versions(), pandas=version("pandas"),
                           matplotlib=version("matplotlib"), roots=list(map(str, (
            code_root(), data_root(), output_root(), tmp_root()))))
        self.commit = git("rev-parse", "HEAD")

    def status(self, phase, **extra):
        import psutil
        running = {}
        for key, (proc, path, cpus) in self.active.items():
            try:
                child = psutil.Process(proc.pid)
                progress = path.parent/"progress.json"
                running[key] = dict(pid=proc.pid, cpus=cpus, threads=child.num_threads(),
                    rss=child.memory_info().rss, log=str(path.parent/"worker.log"),
                    progress=read(progress) if progress.exists() else None)
            except psutil.NoSuchProcess:
                pass
        status = dict(pid=os.getpid(), session=str(self.session), phase=phase, time=time.time(),
                      completed=sorted(self.done), running=running, errors=self.errors,
                      resources=resources(), **extra)
        write(self.root/"status.json", status)
        write(self.session/"status.json", status)
        with (self.session/"events.jsonl").open("a", encoding="utf-8") as f:
            import json
            print(json.dumps(status, ensure_ascii=False), file=f)

    def stage(self, stage, barrier=None):
        queue = {}
        for key in KEYS:
            name = stage+"/"+key
            spec = dict(**self.inputs, key=key, stage=stage, source=self.source)
            for dep, field in (("prepare", "prepared"), ("lock", "locked")):
                if dep == stage:
                    break
                r = self.done.get(dep+"/"+key)
                if not r:
                    self.errors[name] = "blocked by "+dep
                    break
                spec[field] = r["folder"]
                spec[field+"_receipt"] = digest(r)
            if name in self.errors:
                continue
            if barrier:
                spec["barrier"] = barrier
            signature = digest(spec)
            parent = self.scratch/stage/key/signature
            if self.args.resume:
                for path in sorted(parent.glob("*/receipt.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
                    try:
                        self.done[name] = verify(path, signature)
                        break
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                        print("cannot reuse", path, repr(exc), flush=True)
            if name not in self.done:
                queue[name] = (parent, dict(spec, signature=signature))
        hw = resources()
        capacity = min(120, self.args.cpus, max(1, hw["cpus"]-1))
        slots = min(8, self.args.jobs, capacity, max(0, (hw["budget"]-GIB)//MEMORY))
        threads = min(15, capacity//max(1, slots))
        cpus = sorted(os.sched_getaffinity(0))[:capacity]
        while queue or self.active:
            for name, (proc, path, assigned) in list(self.active.items()):
                if proc.poll() is None:
                    continue
                del self.active[name]
                try:
                    record = unseal(path, {})
                    require(proc.returncode == 0, record.get("error", path))
                    self.done[name] = verify(path, path.parent.parent.name)
                except Exception as exc:
                    self.errors[name] = f"{path}: {exc!r}"
            while queue and len(self.active) < slots:
                now = resources()
                free = [i for i in cpus if all(i not in assigned for _, _, assigned in self.active.values())]
                if now["budget"] < MEMORY+GIB or len(free) < threads:
                    break
                name = next(iter(queue))
                parent, spec = queue.pop(name)
                attempt = parent/uuid4().hex
                attempt.mkdir(parents=True)
                assigned = free[:threads]
                seal(attempt/"request.json", dict(spec, cpus=assigned))
                env = dict(os.environ, **{k: str(threads) for k in THREADS}, CUDA_VISIBLE_DEVICES="",
                           OMP_MAX_ACTIVE_LEVELS="1", MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", TMPDIR=str(attempt))
                env.pop("MSTT_AFR_DIRECT", None)
                with (attempt/"worker.log").open("xb") as log:
                    proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", __package__, "--worker",
                        str(attempt/"request.json")], env=env, cwd=code_root(), pass_fds=(self.lock.fileno(),),
                        stdout=log, stderr=subprocess.STDOUT)
                self.active[name] = (proc, attempt/"receipt.json", assigned)
            self.status(stage, pending=list(queue))
            if self.active:
                time.sleep(10)
            elif queue:
                self.errors.update({name: "insufficient available RAM or CPU" for name in queue})
                break

    def barrier(self):
        locks = {}
        for key in KEYS:
            r = self.done.get("lock/"+key)
            if not r:
                return None
            locks[key] = r["files"]["selection.json"]
            require(read(checked(locks[key]))["parameters_sha"] == r["files"]["parameters.npz"]["sha256"], key)
        for key in KEYS[:4]:
            def identity(k):
                source = read(checked(self.done["prepare/"+k]["files"]["source.json"]))
                return source["nodes"], [(v["block"], v["inputs"], v["observed"], v["target"], v["sequence"])
                                         for v in source["days"]]
            require(identity(key) == identity("E"+key[1:]), "C/E pairing "+key)
        path = self.root/"barriers"/(digest(locks)+".json")
        if not path.exists():
            seal(path, dict(locks=locks, sealed_at=time.time()))
        unseal(path, dict(locks=locks))
        return ref(path)

    def execute(self):
        self.status("inventory")
        barrier = None
        try:
            self.source = inventory()
            for stage in STAGES:
                if stage == "score":
                    barrier = self.barrier()
                    if not barrier:
                        self.errors["score"] = "incomplete collective selection, test sealed"
                        break
                self.stage(stage, barrier)
                if self.args.until == stage:
                    self.status("partial" if self.errors else stage+"_complete")
                    return 2 if self.errors else 0
            require(self.source == inventory() and code() == self.inputs["code"], "source changed")
        except Exception as exc:
            if self.active:
                raise
            self.errors["inventory"] = repr(exc)
            traceback.print_exc()
        self.status("report")
        from .report import publish
        signature = digest(dict(inputs=self.inputs, source=self.source, done=self.done, errors=self.errors))
        index = self.root/"reports"/(signature+".json")
        if index.exists():
            raw = checked(unseal(index, {"signature": signature})["manifest"]).parent
        else:
            raw = self.root/"reports"/uuid4().hex
            raw.mkdir(parents=True)
            publish(raw, signature, self, barrier)
            seal(index, dict(signature=signature, manifest=ref(raw/"artifact_manifest.json")))
        dest = self.archive/raw.name
        deliver(raw, dest)
        passed = read(dest/"QC.json")["passed"]
        result = dict(archive=str(dest), manifest=ref(dest/"artifact_manifest.json"))
        if passed and self.args.commit_results:
            result["commit"] = commit(dest)
        self.status("complete" if passed else "partial", **result)
        print(result)
        return 0 if passed else 2


def commit(dest):
    manifest = read(dest/"artifact_manifest.json")
    verify_archive(dest, manifest["files"])
    rel = str(dest.relative_to(code_root()))
    def guard():
        staged = git("diff", "--cached", "--name-only", "--no-renames").splitlines()
        require(git("branch", "--show-current") == BRANCH and all(p.startswith(rel+"/") for p in staged),
                "branch changed or unrelated staged paths")
    guard()
    git("add", "--", rel)
    guard()
    files = sorted(p for p in dest.rglob("*") if p.is_file())
    names = {str(p.relative_to(code_root())) for p in files}
    require(set(git("ls-files", "--", rel).splitlines()) == names, "artifact index")
    for path in names:
        require(int(git("cat-file", "-s", ":"+path)) <= PART
                and git("rev-parse", ":"+path) == git("hash-object", "--no-filters", path), path)
    if git("diff", "--cached", "--name-only", "--", rel):
        guard()
        git("commit", "--only", "-m", "docs(audit): archive CPU2 AFR expert function "+dest.name, "--", rel)
    require(not git("diff", "HEAD", "--", rel), "uncommitted archive")
    return git("log", "-1", "--format=%H", "--", rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", choices=(*STAGES, "report"), default="report")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--cpus", type=int, default=120)
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(socket.gethostname().split(".")[0].lower() == "cpu2" and Path.cwd() == code_root()
            and HERE.is_relative_to(code_root()) and args.cpus > 0, "CPU2 worktree / CPU budget")
    if args.worker:
        return worker(args.worker)
    require(git("branch", "--show-current") == BRANCH and git("merge-base", "HEAD", BASE) == BASE, BRANCH)
    os.environ.update({k: "1" for k in THREADS}, CUDA_VISIBLE_DEVICES="")
    root, scratch, _ = paths(BATCH)
    for path in (root, scratch):
        require(not path.resolve().is_relative_to(code_root()), path)
        path.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(scratch).free > (40 if args.resume else 96)*GIB
            and shutil.disk_usage(root).free > 20*GIB, "CPU2 disk capacity")
    with (root/"controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.resume or not (root/"operations").exists(), "batch exists, use --resume")
        batch = Batch(args, lock)
        try:
            return batch.execute()
        except Exception as exc:
            batch.errors["controller"] = repr(exc)
            batch.status("failed")
            raise


if __name__ == "__main__":
    sys.exit(main())
