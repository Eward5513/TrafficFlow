"""CPU2-only conditional tendency audit. Workers inherit the controller's flock."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
from uuid import uuid4

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("MSTT_AFR_DIRECT", None)

from data_root import code_root, data_root, output_root, tmp_root
from analysis.mstt_auto_functional_routing.oracle_learnability.run import GIB, usage
from .capacity import Admission, LIMITS, disk, environment, process, snapshot

if "--worker" in sys.argv:
    os.sched_setaffinity(0, [int(i) for i in os.environ.pop("AFR_CPU_SET").split(",")])
else:
    os.environ.update(environment(1))

from analysis.mstt_auto_functional_routing.oracle_learnability.delivery import PART, deliver, verify_archive
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.runtime import versions
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import KEYS, SIDES, checked, ref, seal, unseal
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import digest, paths, read, require, sha, write
from .design import (ANCHOR, BATCH, EXPECTED, HERE, PLAN, STAGES, dependencies,
                     folds, inventory, old, task_id, tasks)

git = old.git


class Phase:
    """Controller IO counters are cumulative, so record deltas between stage boundaries."""

    def __init__(self):
        self.start, self.cpu = time.monotonic(), time.process_time()
        self.before = usage(self.start, self.cpu)

    def elapsed(self):
        stats = usage(self.start, self.cpu)
        for key in ("read_bytes", "logical_read_bytes", "write_bytes"):
            stats[key] -= self.before[key]
        return stats


def identity():
    root = code_root()
    files = [root/"data_root.py", root/"task_runtime.py", HERE/"README.md",
             root/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv",
             root/"reimplementation/stgcn/validation.py"]
    for folder in (HERE, old.HERE.parents[1], root/"MSTT", root/"reimplementation/common"):
        files.extend(p for p in folder.rglob("*.py") if "report" not in p.parts)
    deps = versions()
    for name in ("matplotlib", "pandas"):
        try:
            deps[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            deps[name] = None
    return dict(code={str(p.relative_to(root)): sha(p) for p in sorted(files)}, versions=deps,
                plan=digest(PLAN), roots=list(map(str, (root, data_root(), output_root(), tmp_root()))))


def verify(item, expected, task, needed=None):
    path = checked(item)
    r = unseal(path, dict(status="complete", signature=expected, generation=path.parent.name))
    req = unseal(checked(r["request"]), dict(signature=expected))
    spec = req["spec"]
    stage, key, split = spec["stage"], spec["key"], spec["split"]
    require(task_id(stage, key, split) == task and task in EXPECTED
            and (r["stage"], r["key"], r["split"]) == (stage, key, split)
            and digest(spec) == expected and r["request"]["path"] == str(path.parent/"request.json")
            and path.parent.parent == paths(BATCH)[1]/task/expected
            and r["folder"] == str(path.parent/"output") and r["files"], path)
    folder = Path(r["folder"])
    require({str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} == set(r["files"]), task)
    for name, obj in r["files"].items():
        require(obj["path"] == str(folder/name) and obj["bytes"] == (folder/name).stat().st_size, obj)
        if needed is None or needed(name):
            checked(obj)
    if stage in ("score", "cross"):
        check = read(checked(r["files"]["checks.json"]))
        require(check["key"] == key and check.get("split", "") == split, task)
        for name in check["tables" if split else "cross"]:
            require(name+".csv" in r["files"], name)
    if stage == "score":
        require(all(f"condition_cells/{layer}.npz" in r["files"] for layer in PLAN["layers"]), task)
    if stage == "cross":
        require("matched_road_hour_contrasts.csv" in r["files"] and
                all(f"within_parent/{layer}.npz" in r["files"] for layer in PLAN["layers"] if layer != "G"), task)
    if stage == "prepare":
        require(set(r["files"]) == {"source.json"} | {f"{s}-{i}.npz" for s in SIDES[:2] for i in range(20)}, task)
    r["spec"] = spec
    return r


def validate_locks(items):
    from .source import unchanged
    require(set(items) == set(KEYS), "incomplete collective barrier")
    implementation = digest(identity())
    paired = {}
    for key, group in items.items():
        prep, locked = [group[s] for s in STAGES[:2]]
        a, b = [verify(e["receipt"], e["signature"], task_id(stage, key))
                for stage, e in zip(STAGES[:2], (prep, locked), strict=True)]
        doc = read(checked(a["files"]["source.json"]))
        spec = read(checked(b["files"]["selection.json"]))
        unchanged(doc)
        request = unseal(checked(b["request"]), {})["spec"]
        require(request["deps"]["prepare"] == prep and digest(request) == locked["signature"]
                and request["implementation"] == implementation and doc["key"] == key == spec["key"]
                and spec["source"] == digest(doc) == request["identity"] and digest(spec["plan"]) == digest(PLAN)
                and spec["folds"] == folds(doc) and set(spec["parameters"]) == set(spec["folds"])
                and len(doc["layout"]) == 65 and spec["files"] ==
                {k: v["sha256"] for k, v in b["files"].items() if k != "selection.json"}, key)
        for fold, param in spec["parameters"].items():
            dates = spec["folds"][fold]["fit"]
            require(param["daytypes"] == sorted({doc["daytypes"][d] for d in dates}) and
                    param["draws"] == (1 if fold == "train" else 5), "fold calendar")
            require(set(param["layers"]) == set(PLAN["layers"] if fold == "train" else PLAN["lodo"]),
                    "missing conditional branch")
            for layer in param["layers"]:
                require(f"{fold}/{layer}.npz" in spec["files"], layer)
            if fold != "train":
                tokens = {d+"."+m for d in PLAN["directions"] for m in PLAN["scores"][key]}
                require(set(param["calibration"]) == tokens, "calibration matrix")
                for token in tokens:
                    cal = param["calibration"][token]
                    require(len(cal["values"]) == len(param["bins"][token])+1 and
                            "cal."+token in param["bins"], "calibration lock")
                    for parent in ["G", "R", "RT"]+(["RT_ORDER"] if token.startswith("hi.") else []):
                        require(f"{fold}/{token}.{parent}.npz" in spec["files"], token)
        probe = spec["probes"]
        require(not probe["problems"], (key, probe["problems"]))
        require(set(probe["bins"]) == set(probe["models"]) and
                set(probe["models"]) == {d+"."+name for d in PLAN["directions"] for name in PLAN["features"]}
                and all(set(v) >= {"p", "d"} and all(v[k]+ext in spec["files"]
                    for k in ("p", "d") for ext in (".joblib", ".npz"))
                    for v in probe["models"].values()), "probe grid")
        import numpy as np
        from analysis.mstt_auto_functional_routing.oracle_learnability.samples import array_sha
        idx = np.load(checked(b["files"]["sample.npy"]), allow_pickle=False)
        require(probe["rows"] == len(idx) == 500000 and array_sha(idx) == probe["index_sha"]
                and np.all(np.diff(idx) > 0) and np.array_equal(idx//(277*1406),
                    np.repeat(np.arange(20), PLAN["train_sample_per_day"])), "sample lock")
        require(spec["constants"] == doc["constants"] and a["spec"]["identity"] == digest(doc),
                "candidate identity")
        paired[key] = digest([doc["nodes"], doc["layout"], probe["index_sha"],
                              [[d[n] for n in ("block", "sequence", "observed", "target", "inputs")]
                               for d in doc["days"]]])
    for key in KEYS[:4]:
        require(paired[key] == paired["E"+key[1:]], key+" C/E mismatch")


def worker(path):
    req = unseal(path, {})
    spec = req["spec"]
    stage, key, split = spec["stage"], spec["key"], spec["split"]
    task = task_id(stage, key, split)
    budget = LIMITS[stage][2]*GIB
    attempt, out = path.parent, path.parent/"output"
    start, cpu = time.monotonic(), time.process_time()
    record = dict(request=ref(path), stage=stage, key=key, split=split, generation=attempt.name, pid=os.getpid(),
                  signature=req["signature"], folder=str(out), cpus=req["cpus"], available=snapshot(),
                  thread_limit=len(req["cpus"]), budget=budget)
    def tick(phase):
        state = usage(start, cpu)
        print(time.time(), phase, flush=True)
        write(attempt/"progress.json", dict(time=time.time(), phase=phase, task=task, live=process(os.getpid()), **state))
        require(state["peak_rss_kib"]*1024 <= budget, f"{task} RSS exceeds {budget}")
    try:
        root, scratch, _ = paths(BATCH)
        require(path == scratch/task/req["signature"]/attempt.name/"request.json"
                and os.path.samefile(f"/proc/self/fd/{req['fd']}", root/"controller.lock")
                and req["signature"] == digest(spec) and digest(identity()) == spec["implementation"]
                and task in EXPECTED and 0 < len(req["cpus"]) <= LIMITS[stage][1]
                and git("branch", "--show-current") == old.BRANCH, "worker identity")
        require(sorted(os.sched_getaffinity(0)) == req["cpus"], "worker affinity")
        import torch
        torch.set_num_threads(len(req["cpus"]))
        torch.set_num_interop_threads(1)
        from . import audit, source
        tick(stage)
        out.mkdir()
        deps = {}
        expected = dependencies(stage, key)
        require(set(expected) == set(spec["deps"]), task)
        if stage in ("score", "cross"):
            gate = unseal(checked(spec["barrier"]), dict(review=spec["review"]))
            require(set(gate["items"]) == set(KEYS) and
                    gate["items"][key] == {s: spec["deps"][s] for s in STAGES[:2]}, "gate dependencies")
        for name, upstream in expected.items():
            v = spec["deps"][name]

            def needed(file):
                if name == "prepare":
                    return stage == "lock" or file == "source.json" or (split and file.startswith(split+"-"))
                if name == "lock":
                    return file == "selection.json" or (stage == "score" and (
                        "/" not in file or file.startswith("train/") or
                        (split == "validation" and not file.startswith("refit/")) or
                        (split == "test" and file.startswith("refit/"))))
                return file == "checks.json" or file.startswith("condition_cells/")

            receipt = verify(v["receipt"], v["signature"], upstream, needed)
            parent = receipt["spec"]
            require(all(parent[k] == spec[k] for k in ("key", "identity", "implementation", "review")), upstream)
            if name in SIDES:
                require(parent["barrier"] == spec["barrier"] and parent["deps"] == gate["items"][key], upstream)
            deps[name] = Path(receipt["folder"])
        if stage == "prepare":
            source.prepare(key, out, dict(spec, inventory=req["inventory"]), tick)
        elif stage == "lock":
            audit.lock(key, deps["prepare"], out, tick)
        elif stage == "score":
            audit.score(key, split, deps["prepare"], deps["lock"], out, tick)
        elif stage == "cross":
            audit.cross(key, deps, out, tick)
        else:
            raise ValueError(stage)
        files = {str(p.relative_to(out)): ref(p) for p in sorted(out.rglob("*")) if p.is_file()}
        tick("sealing")
        require(files and digest(identity()) == spec["implementation"], "empty output or code drift")
        record.update(status="complete", files=files, measured_threads=process(os.getpid())["threads"])
    except Exception as exc:
        traceback.print_exc()
        record.update(status="blocked", error=repr(exc), trace=traceback.format_exc())
    seal(attempt/"receipt.json", dict(record, time=time.time(), **usage(start, cpu)))
    return 0 if record["status"] == "complete" else 2


def commit(dest):
    manifest = read(dest/"artifact_manifest.json")
    require(read(dest/"QC.json")["passed"] and manifest["status"] == "complete"
            and dest == paths(BATCH)[2]/manifest["generation"], "result scope")
    verify_archive(dest, manifest["files"])
    rel = str(dest.relative_to(code_root()))
    names = {str(p.relative_to(code_root())) for p in dest.rglob("*") if p.is_file()}
    def guard():
        staged = set(git("diff", "--cached", "--name-only", "--no-renames").splitlines())
        require(git("branch", "--show-current") == old.BRANCH and staged <= names, "branch or staged paths")
    guard()
    git("add", "--", rel)
    guard()
    require(set(git("ls-files", "--", rel).splitlines()) == names, "archive index")
    for name in sorted(names):
        require(int(git("cat-file", "-s", ":"+name)) <= PART and
                git("rev-parse", ":"+name) == git("hash-object", "--no-filters", name), name)
    verify_archive(dest, manifest["files"])
    if git("diff", "--cached", "--name-only", "--", rel):
        guard()
        git("commit", "--only", "-m", "docs(audit): archive CPU2 AFR conditional tendency "+dest.name, "--", rel)
    require(not git("diff", "HEAD", "--", rel), "archive commit")
    return git("log", "-1", "--format=%H", "--", rel)


class Controller:
    def __init__(self, args, lock):
        self.root, self.scratch, self.archive = paths(BATCH)
        self.session = self.root/"operations"/uuid4().hex
        self.session.mkdir(parents=True)
        self.args, self.lock = args, lock
        self.done, self.errors, self.active, self.documents = {}, {}, {}, {}
        self.history = {}
        self.review, self.barrier = {}, None
        self.inputs = identity()
        self.head = git("rev-parse", "HEAD")
        write(self.session/"plan.json", dict(plan=PLAN, inputs=self.inputs, head=self.head,
             limits=LIMITS, jobs=args.jobs, cpus=args.cpus, until=args.until, resume=args.resume))

    def status(self, phase, **extra):
        running = {}
        for task, (proc, folder, cpus) in self.active.items():
            path = folder/"progress.json"
            running[task] = dict(pid=proc.pid, log=str(folder/"worker.log"), cpus=cpus,
                                 live=process(proc.pid), progress=read(path) if path.exists() else {})
        state = dict(phase=phase, pid=os.getpid(), time=time.time(), resources=snapshot(), controller=process(os.getpid()),
                     barrier=self.barrier, stages=self.history,
                     disk_free=dict(scratch=shutil.disk_usage(self.scratch).free,
                                    output=shutil.disk_usage(self.root).free, checkout=shutil.disk_usage(code_root()).free),
                     session=str(self.session), errors=self.errors, running=running, completed=sorted(self.done),
                     **extra)
        for dest in (self.session, self.root):
            write(dest/"status.json", state)
        with (self.session/"events.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(state, ensure_ascii=False), file=stream)

    def accept(self, task, path):
        item = ref(path)
        sig = path.parent.parent.name
        require(verify(item, sig, task)["status"] == "complete", task)
        self.done[task] = dict(receipt=item, signature=sig)

    def stage(self, stage):
        queue = {}
        timer = Phase()
        for key, split in tasks(stage):
            if key not in self.documents:
                continue
            doc = self.documents[key]
            task = task_id(stage, key, split)
            deps = {s: self.done.get(upstream) for s, upstream in dependencies(stage, key).items()}
            if not all(deps.values()):
                self.errors[task] = "blocked by missing upstream receipt"
                continue
            spec = dict(stage=stage, key=key, split=split, deps=deps, implementation=digest(self.inputs),
                        review=self.review, identity=doc, barrier=self.barrier)
            sig = digest(spec)
            parent = self.scratch/task/sig
            if self.args.resume:
                for path in sorted(parent.glob("*/receipt.json")):
                    try:
                        self.accept(task, path)
                        break
                    except Exception as exc:
                        print("rejected", path, repr(exc), flush=True)
            if task not in self.done:
                queue[task] = (parent, spec)
        policy = Admission(stage, self.args, (self.scratch, self.root, self.archive), len(queue))
        self.history[stage] = dict(initial=policy.start, limits=policy.limits, slots=policy.slots,
                                   threads=policy.threads, dispatched={}, peak_jobs=0,
                                   reused=sum(t.startswith(stage+"/") for t in self.done))
        log = self.history[stage]
        self.status(stage, pending=list(queue))
        while queue or self.active:
            for task, (proc, folder, _) in list(self.active.items()):
                if proc.poll() is None:
                    continue
                del self.active[task]
                path = folder/"receipt.json"
                try:
                    if proc.returncode:
                        raise RuntimeError(unseal(path, {}).get("error", str(proc.returncode)))
                    self.accept(task, path)
                except Exception as exc:
                    self.errors[task] = f"blocked {folder}: {exc!r}"
            if (self.root/"STOP").exists():
                queue.clear()
            while queue and len(self.active) < max(1, policy.slots):
                if (self.root/"STOP").exists():
                    queue.clear()
                    break
                cpus = policy.allocate(self.active)
                if not cpus:
                    break
                task = next(iter(queue))
                parent, spec = queue.pop(task)
                folder = parent/uuid4().hex
                folder.mkdir(parents=True)
                request = folder/"request.json"
                seal(request, dict(signature=parent.name, spec=spec, cpus=cpus, fd=self.lock.fileno(),
                                   inventory=str(self.session/spec["key"])))
                env = dict(os.environ, **environment(len(cpus)), TMPDIR=str(folder),
                           AFR_CPU_SET=",".join(map(str, cpus)))
                try:
                    with (folder/"worker.log").open("xb") as stream:
                        child = subprocess.Popen(
                            [sys.executable, "-B", "-u", "-m", __package__, "--worker", str(request)],
                            cwd=code_root(), env=env, stdout=stream, stderr=subprocess.STDOUT,
                            pass_fds=(self.lock.fileno(),))
                except OSError as exc:
                    self.errors[task] = f"worker launch {folder}: {exc!r}"
                    continue
                self.active[task] = child, folder, cpus
                log["dispatched"][task] = dict(cpus=cpus, folder=str(folder))
            log.update(peak_jobs=policy.peak, wait=policy.wait)
            self.status(stage, pending=list(queue))
            if self.active:
                time.sleep(10)
            elif queue:
                self.errors.update({name: f"blocked by resources {policy.wait}" for name in queue})
                break
        log.update(controller=timer.elapsed(), errors={k: v for k, v in self.errors.items() if k.startswith(stage+"/")})
        write(self.session/(stage+".json"), log)

    def gate(self):
        items = {k: {s: self.done[s+"/"+k] for s in STAGES[:2]} for k in KEYS}
        timer = Phase()
        self.status("gate")
        validate_locks(items)
        require(inventory() == self.review, "review drift")
        content = dict(items=items, review=self.review)
        area = self.root/"barriers"
        for path in sorted(area.glob(digest(content)+"-*.json")):
            try:
                unseal(path, content)
                break
            except Exception as exc:
                print("rejected barrier", path, repr(exc))
        else:
            path = area/(digest(content)+"-"+uuid4().hex+".json")
            seal(path, dict(content, time=time.time()))
        unseal(path, content)
        self.barrier = ref(path)
        self.history["gate"] = timer.elapsed()
        self.status("gate_complete")

    def execute(self):
        timer = Phase()
        self.status("inventory")
        try:
            hw = snapshot()
            require(hw["cpus"] >= 1 and hw["available"] >= hw["reserve"]+8*GIB and shutil.disk_usage(self.root).free > GIB,
                    "insufficient controller memory or output space")
            self.review = inventory()
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            from .source import inspect
            for key in KEYS:
                try:
                    self.status("inventory", key=key)
                    self.documents[key] = inspect(key, self.session/key)
                except Exception as exc:
                    traceback.print_exc()
                    self.errors["inventory/"+key] = repr(exc)
                    write(self.session/key/"blocked.json", dict(error=repr(exc), trace=traceback.format_exc(),
                          recovery="Restore the exact SHA from the pinned v5 manifest on CPU2, then --resume."))
            self.history["inventory"] = timer.elapsed()
            for stage in STAGES:
                require(process(os.getpid())["peak"] <= 8*GIB, "controller exceeds 8 GiB")
                self.stage(stage)
                if (self.root/"STOP").exists():
                    self.status("stopped")
                    return 3
                if stage == "lock":
                    if self.errors:
                        self.errors["gate"] = "missing locks, test sealed"
                        break
                    self.gate()
                if stage == ("cross" if self.args.until == "score" else self.args.until):
                    if stage == "cross":
                        require(set(self.done) == EXPECTED, "missing score/cross receipts")
                    self.status("partial" if self.errors else self.args.until+"_complete")
                    return 2 if self.errors else 0
            require(self.inputs == identity() and self.review == inventory(), "input drift")
            from .source import unchanged
            for key in self.documents:
                unchanged(read(self.session/key/"source.json"))
        except Exception as exc:
            if self.active:
                raise
            traceback.print_exc()
            self.errors["pipeline"] = repr(exc)
        if self.args.until != "report":
            self.status("partial")
            return 2
        hw = snapshot()
        require(hw["cpus"] >= 1 and hw["available"] >= hw["reserve"]+32*GIB, f"report admission {hw}")
        timer = Phase()
        self.status("report")
        from .report import publish
        signature = digest([self.inputs, self.review, self.done, self.errors, self.barrier])
        reports = self.root/"reports"
        raw = None
        for index in sorted(reports.glob(signature+"-*.json")):
            try:
                saved = unseal(index, dict(signature=signature))
                path = checked(saved["manifest"])
                manifest = read(path)
                require(manifest["signature"] == signature and manifest["status"] == "complete"
                        and path.parent == reports/manifest["generation"], "unaccepted report")
                for item in manifest["files"]:
                    checked(dict(item, path=str(path.parent/item["path"])))
                raw = path.parent
                break
            except Exception as exc:
                print("damaged report", repr(exc))
        reused = raw is not None
        if raw is None:
            size = sum(f["bytes"] for task, entry in self.done.items() if not task.startswith("prepare/")
                       for f in unseal(checked(entry["receipt"]), {})["files"].values())
            shortage = disk(self.scratch, self.root, self.archive, report=int(size*1.2))
            require(not shortage, f"report space {shortage}")
            raw = reports/uuid4().hex
            raw.mkdir(parents=True)
            self.status("report", raw=str(raw))
            publish(self, raw, signature)
            require(process(os.getpid())["peak"] <= 32*GIB, "report exceeds 32 GiB")
            index = reports/(signature+"-"+raw.name+".json")
            seal(index, dict(signature=signature, manifest=ref(raw/"artifact_manifest.json")))
        self.history["report"] = dict(reused=reused, **timer.elapsed())
        if (self.root/"STOP").exists():
            self.status("stopped", raw=str(raw))
            return 3
        self.status("delivery", raw=str(raw))
        delivery = Phase()
        require(process(os.getpid())["peak"] <= 32*GIB, "report exceeds 32 GiB")
        require(self.inputs == identity(), "code drift")
        passed = read(raw/"QC.json")["passed"]
        status = dict(raw=str(raw))
        if passed:
            dest = self.archive/raw.name
            try:
                if not dest.exists():
                    size = sum(f["bytes"] for f in read(raw/"artifact_manifest.json")["files"])
                    shortage = disk(self.scratch, self.root, self.archive, archive=2*size)
                    require(not shortage, f"archive space {shortage}")
                deliver(raw, dest)
                verify_archive(dest, read(dest/"artifact_manifest.json")["files"])
            except Exception as exc:
                write(self.session/"delivery_failed.json", dict(raw=str(raw), dest=str(dest), error=repr(exc)))
                raise
            status.update(archive=str(dest))
            require(process(os.getpid())["peak"] <= 32*GIB, "delivery exceeds 32 GiB")
            if (self.root/"STOP").exists():
                self.status("stopped", **status)
                return 3
            if self.args.commit_results:
                status.update(commit=commit(dest))
        self.history["delivery"] = delivery.elapsed()
        self.history["report_and_delivery"] = timer.elapsed()
        require(self.history["report_and_delivery"]["peak_rss_kib"]*1024 <= 32*GIB, "delivery exceeds 32 GiB")
        self.status("complete" if passed else "partial", **status)
        return 0 if passed else 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--until", choices=(*STAGES[:3], "report"), default="report")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--jobs", type=int, choices=range(1, 25))
    cli.add_argument("--cpus", type=int, default=120)
    cli.add_argument("--commit-results", action="store_true")
    cli.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    require(socket.gethostname().split(".")[0].lower() == "cpu2" and Path.cwd() == code_root()
            and Path(git("rev-parse", "--show-toplevel")) == code_root() and HERE.is_relative_to(code_root())
            and args.cpus > 0 and git("branch", "--show-current") == old.BRANCH
            and git("merge-base", "HEAD", ANCHOR) == ANCHOR, "CPU2 / checkout / branch / budget")
    if args.worker:
        return worker(args.worker)
    require(not args.commit_results or args.until == "report", "commit requires report")
    root, scratch, _ = paths(BATCH)
    for path in (root, scratch):
        require(not path.resolve().is_relative_to(code_root()), path)
        path.mkdir(parents=True, exist_ok=True)
    with (root/"controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.resume or not (root/"operations").exists(), "existing batch needs --resume")
        batch = Controller(args, lock)
        try:
            return batch.execute()
        except Exception as exc:
            traceback.print_exc()
            batch.errors["controller"] = repr(exc)
            last = batch.session/"status.json"
            batch.status("partial", previous=read(last) if last.exists() else {})
            return 2


if __name__ == "__main__":
    sys.exit(main())
