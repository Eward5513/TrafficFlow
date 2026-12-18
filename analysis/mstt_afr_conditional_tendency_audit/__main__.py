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
from analysis.mstt_auto_functional_routing.oracle_learnability.run import GIB, THREADS, resources, usage

if "--worker" not in sys.argv:
    os.environ.update({k: "1" for k in THREADS})

from analysis.mstt_auto_functional_routing.oracle_learnability.delivery import PART, deliver, verify_archive
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.runtime import versions
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import KEYS, checked, ref, seal, unseal
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import digest, paths, read, require, sha, write
from .design import ANCHOR, BATCH, HERE, PLAN, STAGES, folds, inventory, old

MEMORY = 40*GIB
git = old.git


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


def verify(item, expected):
    path = checked(item)
    r = unseal(path, dict(status="complete", signature=expected, generation=path.parent.name))
    req = unseal(checked(r["request"]), dict(signature=expected))
    spec = req["spec"]
    require(digest(spec) == expected and r["request"]["path"] == str(path.parent/"request.json")
            and path.parent.parent == paths(BATCH)[1]/spec["stage"]/spec["key"]/expected
            and r["folder"] == str(path.parent/"output") and r["files"], path)
    for name, obj in r["files"].items():
        require(checked(obj) == path.parent/"output"/name, obj)
    return r


def validate_locks(items, full):
    from .source import unchanged
    require(set(items) == set(KEYS), "incomplete collective barrier")
    implementation = digest(identity())
    paired = {}
    for key, group in items.items():
        prep, locked = [group[s] for s in STAGES[:2]]
        if full:
            for entry in (prep, locked):
                verify(entry["receipt"], entry["signature"])
        a, b = [unseal(checked(e["receipt"]), dict(status="complete", signature=e["signature"]))
                for e in (prep, locked)]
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
            require(set(param["layers"]) == set(PLAN["layers"] if fold == "train" else PLAN["lodo"]),
                    "missing conditional branch")
            for layer in param["layers"]:
                require(f"{fold}/{layer}.npz" in spec["files"], layer)
            if fold != "train":
                tokens = {d+"."+m for d in PLAN["directions"] for m in PLAN["scores"][key]}
                require(set(param["calibration"]) == tokens, "calibration matrix")
                for token in tokens:
                    for parent in ["G", "R", "RT"]+(["RT_ORDER"] if token.startswith("hi.") else []):
                        require(f"{fold}/{token}.{parent}.npz" in spec["files"], token)
        probe = spec["probes"]
        require(not probe["problems"], (key, probe["problems"]))
        require(set(probe["models"]) == {d+"."+name for d in PLAN["directions"] for name in PLAN["features"]}
                and all(set(v) >= {"p", "d"} and all(v[k]+ext in spec["files"]
                    for k in ("p", "d") for ext in (".joblib", ".npz"))
                    for v in probe["models"].values()), "probe grid")
        paired[key] = digest([doc["nodes"], doc["layout"], probe["index_sha"],
                              [[d[n] for n in ("block", "sequence", "observed", "target", "inputs")]
                               for d in doc["days"]]])
    for key in KEYS[:4]:
        require(paired[key] == paired["E"+key[1:]], key+" C/E mismatch")


def worker(path):
    req = unseal(path, {})
    spec = req["spec"]
    stage, key = spec["stage"], spec["key"]
    attempt, out = path.parent, path.parent/"output"
    start, cpu = time.monotonic(), time.process_time()
    record = dict(request=ref(path), stage=stage, key=key, generation=attempt.name, pid=os.getpid(),
                  signature=req["signature"], folder=str(out), cpus=req["cpus"], available=resources())
    def tick(phase):
        state = usage(start, cpu)
        print(time.time(), phase, flush=True)
        write(attempt/"progress.json", dict(time=time.time(), phase=phase, **state))
        require(state["peak_rss_kib"]*1024 <= MEMORY, "RSS exceeds 40 GiB")
    try:
        root, scratch, _ = paths(BATCH)
        require(path == scratch/stage/key/req["signature"]/attempt.name/"request.json"
                and os.path.samefile(f"/proc/self/fd/{req['fd']}", root/"controller.lock")
                and req["signature"] == digest(spec) and digest(identity()) == spec["implementation"]
                and key in KEYS and git("branch", "--show-current") == old.BRANCH, "worker identity")
        os.sched_setaffinity(0, req["cpus"])
        import torch
        torch.set_num_threads(len(req["cpus"]))
        torch.set_num_interop_threads(1)
        from . import audit, source
        tick(stage)
        out.mkdir()
        deps = {name: Path(verify(v["receipt"], v["signature"])["folder"]) for name, v in spec["deps"].items()}
        if stage == "prepare":
            source.prepare(key, out, dict(spec, inventory=req["inventory"]), tick)
        elif stage == "lock":
            audit.lock(key, deps["prepare"], out, tick)
        elif stage == "score":
            gate = unseal(checked(spec["barrier"]), dict(review=spec["review"]))
            require(gate["items"][key] == spec["deps"], key)
            validate_locks(gate["items"], False)
            audit.score(key, deps["prepare"], deps["lock"], out, tick)
        else:
            raise ValueError(stage)
        files = {str(p.relative_to(out)): ref(p) for p in sorted(out.rglob("*")) if p.is_file()}
        tick("sealing")
        require(files and digest(identity()) == spec["implementation"], "empty output or code drift")
        record.update(status="complete", files=files)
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
        self.review, self.barrier = {}, None
        self.inputs = identity()
        self.head = git("rev-parse", "HEAD")
        write(self.session/"plan.json", dict(plan=PLAN, inputs=self.inputs, head=self.head))

    def status(self, phase, **extra):
        running = {}
        for task, (proc, folder, cpus) in self.active.items():
            path = folder/"progress.json"
            running[task] = dict(pid=proc.pid, log=str(folder/"worker.log"), cpus=cpus,
                                 progress=read(path) if path.exists() else {})
        state = dict(phase=phase, pid=os.getpid(), time=time.time(), resources=resources(),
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
        require(verify(item, sig)["status"] == "complete", task)
        self.done[task] = dict(receipt=item, signature=sig)

    def stage(self, stage):
        queue = {}
        for key, doc in self.documents.items():
            task = stage+"/"+key
            deps = {s: self.done.get(s+"/"+key) for s in STAGES[:STAGES.index(stage)]}
            if not all(deps.values()):
                self.errors[task] = "blocked by missing upstream receipt"
                continue
            spec = dict(stage=stage, key=key, deps=deps, implementation=digest(self.inputs),
                        review=self.review, identity=doc, barrier=self.barrier)
            sig = digest(spec)
            parent = self.scratch/stage/key/sig
            if self.args.resume:
                for path in sorted(parent.glob("*/receipt.json")):
                    try:
                        self.accept(task, path)
                        break
                    except Exception as exc:
                        print("rejected", path, repr(exc), flush=True)
            if task not in self.done:
                queue[task] = (parent, spec)
        hw = resources()
        cap = min(self.args.cpus, 120, max(0, hw["cpus"]-1) if hw["cpus"] > 1 else hw["cpus"])
        slots = min(self.args.jobs, cap, max(0, (hw["budget"]-2*GIB)//MEMORY))
        threads = min(15, cap//max(1, slots))
        pool = sorted(os.sched_getaffinity(0))[:cap]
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
            while queue and len(self.active) < slots:
                free = [i for i in pool if all(i not in entry[2] for entry in self.active.values())]
                now = resources()
                reserve = (len(self.active)+1)
                if (now["budget"] < MEMORY*reserve+2*GIB or len(free) < threads
                        or now["cpus"] < threads*reserve
                        or shutil.disk_usage(self.scratch).free < (6+12*reserve)*GIB):
                    break
                task = next(iter(queue))
                parent, spec = queue.pop(task)
                folder = parent/uuid4().hex
                folder.mkdir(parents=True)
                cpus = free[:threads]
                request = folder/"request.json"
                seal(request, dict(signature=parent.name, spec=spec, cpus=cpus, fd=self.lock.fileno(),
                                   inventory=str(self.session/spec["key"])))
                env = dict(os.environ, **{k: str(threads) for k in THREADS}, TMPDIR=str(folder),
                           OMP_MAX_ACTIVE_LEVELS="1", MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE")
                with (folder/"worker.log").open("xb") as log:
                    child = subprocess.Popen([sys.executable, "-B", "-u", "-m", __package__, "--worker", str(request)],
                        cwd=code_root(), env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(self.lock.fileno(),))
                self.active[task] = child, folder, cpus
            self.status(stage, pending=list(queue))
            if self.active:
                time.sleep(10)
            elif queue:
                self.errors.update({name: "blocked by available CPU, RAM or disk" for name in queue})
                break

    def gate(self):
        items = {k: {s: self.done[s+"/"+k] for s in STAGES[:2]} for k in KEYS}
        validate_locks(items, True)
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

    def execute(self):
        self.status("inventory")
        try:
            require(resources()["budget"] >= 2*GIB and shutil.disk_usage(self.root).free > GIB,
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
            for stage in STAGES:
                self.stage(stage)
                if (self.root/"STOP").exists():
                    self.status("stopped")
                    return 3
                if stage == "lock":
                    if self.errors:
                        self.errors["gate"] = "missing locks, test sealed"
                        break
                    self.gate()
                if stage == self.args.until:
                    self.status("partial" if self.errors else stage+"_complete")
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
        if raw is None:
            size = sum(f["bytes"] for task, entry in self.done.items() if not task.startswith("prepare/")
                       for f in unseal(checked(entry["receipt"]), {})["files"].values())
            require(shutil.disk_usage(self.root).free > size*1.2+GIB, "report space")
            raw = reports/uuid4().hex
            raw.mkdir(parents=True)
            self.status("report", raw=str(raw))
            publish(self, raw, signature)
            index = reports/(signature+"-"+raw.name+".json")
            seal(index, dict(signature=signature, manifest=ref(raw/"artifact_manifest.json")))
        self.status("delivery", raw=str(raw))
        require(self.inputs == identity(), "code drift")
        passed = read(raw/"QC.json")["passed"]
        status = dict(raw=str(raw))
        if passed:
            dest = self.archive/raw.name
            try:
                deliver(raw, dest)
            except Exception as exc:
                write(self.session/"delivery_failed.json", dict(raw=str(raw), dest=str(dest), error=repr(exc)))
                raise
            status.update(archive=str(dest))
            if self.args.commit_results:
                status.update(commit=commit(dest))
        self.status("complete" if passed else "partial", **status)
        return 0 if passed else 2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--until", choices=(*STAGES, "report"), default="report")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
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
