"""Run the frozen AFR-Shift audit on CPU2."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
from uuid import uuid4

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("MSTT_AFR_DIRECT", None)

from .capacity import Budget, GIB, LIMITS, disk, environment, process, snapshot
if "--worker" in sys.argv:
    os.sched_setaffinity(0, list(map(int, os.environ.pop("SHIFT_CPU_SET").split(","))))
else:
    os.environ.update(environment(1))

from data_root import code_root, data_root, output_root, tmp_root, assert_code_and_data_separated
from analysis.mstt_auto_functional_routing.oracle_learnability.delivery import PART, deliver, verify_archive
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.runtime import versions
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import checked, ref, seal, unseal
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    digest, paths, read, sha, table, write)
from analysis.mstt_auto_functional_routing.oracle_learnability.run import usage
from .design import BASE, BATCH, FREQ, HERE, PLAN, check, old
from .pipeline import axes, execute, graph, locks

git = old.git


def implementation():
    root = code_root()
    files = [root/name for name in ("data_root.py", "task_runtime.py", "reimplementation/stgcn/validation.py",
                                    "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv")]
    for folder in (HERE, old.HERE.parents[1], root/"MSTT", root/"reimplementation/common",
                   HERE.parent/"mstt_afr_conditional_tendency_audit"):
        for directory, children, names in os.walk(folder):
            children[:] = [d for d in children if d not in ("report", "__pycache__")]
            files.extend(Path(directory)/name for name in names if name.endswith(".py"))
    files.append(HERE/"README.md")
    versions_used = versions()
    for package in ("matplotlib", "pandas"):
        versions_used[package] = importlib.metadata.version(package)
    return dict(code={str(p.relative_to(root)): sha(p) for p in sorted(files)}, versions=versions_used,
                roots=list(map(str, (root, data_root(), output_root(), tmp_root()))), plan=digest(PLAN))


def inventory(out):
    return {str(p.relative_to(out)): [p.stat().st_size, sha(p)] for p in sorted(out.rglob("*")) if p.is_file()}


def fingerprint(inputs, stage):
    # Documentation and report-only edits must not invalidate previously fitted models.
    if stage == "report":
        return digest(inputs)
    report_only = {str((HERE/n).relative_to(code_root())) for n in ("report.py", "sensitivity.py", "README.md")}
    return digest(dict(inputs, code={k: v for k, v in inputs["code"].items() if k not in report_only}))


def worker(request):
    req = unseal(request, {})
    stage, task = req["stage"], req["task"]
    folder = request.parent
    out = Path(req["out"])
    start, cpu = time.monotonic(), time.process_time()
    root, scratch, archive = paths(BATCH)
    check(folder.parent.name == digest(req["binding"]) and folder.parent.parent == scratch/task
          and os.path.samefile(f"/proc/self/fd/{req['fd']}", root/"controller.lock")
          and sorted(os.sched_getaffinity(0)) == req["cpus"]
          and req["binding"]["code"] == fingerprint(implementation(), stage),
          task)
    try:
        if stage == "report":
            from .report import publish
            publish(req, out)
        else:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            from threadpoolctl import threadpool_limits
            spec = dict(req["binding"], document=req["document"], opened=time.time())
            check(digest(read(Path(spec["document"]))) == spec["identity"], task)
            with threadpool_limits(limits=len(req["cpus"]), user_api="openmp"):
                execute(spec, out)
        files = inventory(out)
        resource = usage(start, cpu)
        check(files and resource["peak_rss_kib"]*1024 <= LIMITS[stage][2]*GIB, resource)
        seal(folder/"receipt.json", dict(task=task, out=str(out), files=files, resource=resource,
             cpus=req["cpus"], signature=folder.parent.name, request=ref(request), generation=folder.name))
    except Exception:
        write(folder/"failure.json", dict(task=task, trace=traceback.format_exc(), resource=usage(start, cpu)))
        raise


def commit(dest):
    manifest = read(dest/"artifact_manifest.json")
    check(read(dest/"QC.json")["passed"] and manifest["status"] == "complete"
          and dest == paths(BATCH)[2]/manifest["generation"], dest)
    verify_archive(dest, manifest["files"])
    rel = str(dest.relative_to(code_root()))
    names = {str(p.relative_to(code_root())) for p in dest.rglob("*") if p.is_file()}

    def guard():
        staged = set(git("diff", "--cached", "--name-only", "--no-renames").splitlines())
        check(git("branch", "--show-current") == old.BRANCH and staged <= names, "staged paths", staged-names)
    guard()
    git("add", "--", rel)
    guard()
    check(set(git("ls-files", "--", rel).splitlines()) == names, "archive index")
    for name in sorted(names):
        check(int(git("cat-file", "-s", ":"+name)) <= PART
              and git("rev-parse", ":"+name) == git("hash-object", "--no-filters", name), name)
    verify_archive(dest, manifest["files"])
    if git("diff", "--cached", "--name-only", "--", rel):
        guard()
        git("commit", "--only", "-m", "docs(audit): archive CPU2 AFR-Shift "+dest.name, "--", rel)
    check(not git("diff", "HEAD", "--", rel), dest)
    return git("log", "-1", "--format=%H", "--", rel)


class Controller:
    def __init__(self, args, lock):
        self.args, self.lock = args, lock
        self.root, self.scratch, self.archive = paths(BATCH)
        self.session = self.root/"operations"/uuid4().hex
        self.session.mkdir(parents=True)
        self.done, self.active, self.errors, self.docs, self.history = {}, {}, {}, {}, {}
        self.gate = None
        self.pending = []
        self.start, self.cpu = time.monotonic(), time.process_time()
        self.inputs = implementation()
        self.source = {}
        self.tasks = {}
        write(self.session/"plan.json", dict(plan=PLAN, inputs=self.inputs, limits=LIMITS, head=git("rev-parse", "HEAD")))

    def status(self, phase, **extra):
        running = {}
        for task, (proc, attempt, cpus) in self.active.items():
            path = attempt/"output/progress.json"
            running[task] = dict(pid=proc.pid, cpus=cpus, live=process(proc.pid), log=str(attempt/"worker.log"),
                                 progress=read(path) if path.exists() else {})
        state = dict(phase=phase, pid=os.getpid(), time=time.time(), resources=snapshot(),
                     session=str(self.session), controller=usage(self.start, self.cpu), gate=self.gate,
                     running=running, completed=sorted(self.done), pending=list(self.pending), errors=self.errors,
                     **extra)
        for folder in (self.root, self.session):
            write(folder/"status.json", state)
        with (self.session/"events.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(state, ensure_ascii=False), file=file)

    def accept(self, task, folder):
        receipt = folder/"receipt.json"
        cert = unseal(receipt, dict(task=task, signature=folder.parent.name, generation=folder.name))
        request = unseal(checked(cert["request"]), dict(task=task))
        out = Path(cert["out"])
        check(request["out"] == str(out) and digest(request["binding"]) == folder.parent.name
              and inventory(out) == cert["files"], receipt)
        self.done[task] = dict(out=str(out), receipt=ref(receipt), resource=cert["resource"], cpus=cert["cpus"])

    def schedule(self, stage):
        queue = {}
        start = time.monotonic()
        check(self.inputs == implementation(), stage, "implementation drift")
        for task, spec in self.tasks.items():
            if spec["stage"] != stage:
                continue
            freq = spec["freq"]
            if stage != "report" and freq not in self.docs:
                continue
            deps = spec["parents"]
            missing = set(deps.values())-self.done.keys()
            if missing:
                self.errors[task] = "missing "+str(sorted(missing))
                continue
            binding = dict(spec, code=fingerprint(self.inputs, stage), gate=self.gate, identity=self.docs.get(freq),
                           deps={k: self.done[t]["out"] for k, t in deps.items()},
                           parents={k: self.done[t]["receipt"] for k, t in deps.items()})
            parent = self.scratch/task/digest(binding)
            if self.args.resume:
                for folder in sorted(parent.glob("*/receipt.json")):
                    try:
                        self.accept(task, folder.parent)
                        break
                    except Exception as exc:
                        print("invalid receipt", folder, repr(exc), flush=True)
            if task not in self.done:
                queue[task] = parent, binding
        self.pending = queue
        if stage == "report" and queue:
            need = self.report_space
            shortage = disk(self.scratch, self.root, self.archive, report=2*need+5*GIB, archive=3*need+5*GIB)
            check(not shortage, "report/delivery space", shortage)
        budget = Budget(stage, self.args, (self.scratch, self.root, self.archive), len(queue))
        stats = self.history[stage] = dict(start=budget.start, limits=budget.limits, slots=budget.slots,
                                          threads=budget.threads, dispatched={}, waits=[])
        while queue or self.active:
            for task, (proc, folder, _) in list(self.active.items()):
                if proc.poll() is None:
                    continue
                del self.active[task]
                try:
                    check(proc.returncode == 0, proc.returncode, folder,
                          read(folder/"failure.json") if (folder/"failure.json").exists() else "worker exited")
                    self.accept(task, folder)
                except Exception as exc:
                    self.errors[task] = f"{folder} {exc!r}"
            if self.stopping():
                queue.clear()
            while queue and len(self.active) < max(1, budget.slots) and not self.stopping():
                cpus = budget.allocate(self.active)
                if not cpus:
                    if len(stats["waits"]) < 20:
                        stats["waits"].append(budget.wait)
                    break
                task = next(iter(queue))
                parent, binding = queue.pop(task)
                folder = parent/uuid4().hex
                folder.mkdir(parents=True)
                out = self.root/"reports"/folder.name if stage == "report" else folder/"output"
                out.mkdir(parents=True)
                path = folder/"request.json"
                seal(path, dict(task=task, binding=binding, out=str(out), stage=stage, cpus=cpus,
                     session=str(self.session), document=str(self.session/(binding["freq"]+".json")),
                     fd=self.lock.fileno()))
                env = dict(os.environ, **environment(len(cpus)), TMPDIR=str(folder), MPLCONFIGDIR=str(folder/"mpl"),
                           SHIFT_CPU_SET=",".join(map(str, cpus)))
                with (folder/"worker.log").open("xb") as stream:
                    proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", __package__, "--worker", str(path)],
                                            env=env, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(self.lock.fileno(),))
                self.active[task] = proc, folder, cpus
                stats["dispatched"][task] = dict(cpus=cpus, attempt=str(folder))
            self.status(stage, peak=budget.peak, wait=budget.wait)
            if self.active:
                time.sleep(8)
            elif queue and not self.stopping():
                self.errors[stage] = f"resource admission {budget.wait}"
                break
        stats.update(peak_jobs=budget.peak, seconds=time.monotonic()-start)
        write(self.session/(stage+".json"), stats)

    def stopping(self):
        return (self.root/"STOP").exists()

    def barrier(self):
        self.status("gate")
        payload = dict(locked=locks(self.done, self.tasks), pairing=axes(self.done, ["prepare"]),
                       sources=self.docs, receipts={k: v["receipt"] for k, v in self.done.items()})
        dest = self.root/"barriers"/(digest(payload)+".json")
        if not dest.exists():
            seal(dest, dict(payload, time=time.time()))
        unseal(dest, payload)
        self.gate = ref(dest)

    def run(self):
        self.status("inventory")
        check(snapshot()["workers"] > 0, snapshot())
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from .source import index, inspect, stable
        idx = index()
        training = {}
        for f in FREQ:
            if self.stopping():
                return self.finish("stopped", 3)
            self.status("inventory", frequency=f)
            try:
                doc = inspect(f, idx, self.session)
                self.docs[f] = digest(doc)
                training[f] = doc["train"]
                self.source[f] = doc["files"]
            except Exception:
                self.errors["inventory/"+f] = traceback.format_exc()
        del idx
        self.tasks = graph(training)
        write(self.session/"tasks.json", self.tasks)
        until = dict(prepare="controls", lock="lock", score="cross", report="report")[self.args.until]
        for stage in LIMITS:
            if self.stopping():
                return self.finish("stopped", 3)
            if stage == "report":
                check(set(self.tasks) == self.done.keys() and not self.errors, self.errors)
                for items in self.source.values():
                    stable(items.values())
                self.status("report")
                write(self.session/"execution.json", dict(history=self.history, done=self.done,
                      expected=sorted(self.tasks), gate=self.gate, inputs=self.inputs, controller=usage(self.start, self.cpu)))
                bytes_needed = sum(size for v in self.done.values() for k, (size, _) in
                                   unseal(checked(v["receipt"]), {})["files"].items()
                                   if k.endswith(".csv") or k.startswith(("parameters/", "detail/")))
                self.report_space = bytes_needed
                self.tasks["report"] = dict(stage="report", freq="all", args=[], parents={k: k for k in self.done})
            self.schedule(stage)
            if self.stopping():
                return self.finish("stopped", 3)
            if stage == "lock" and not self.errors:
                self.barrier()
            if stage in ("prepare", "test") and not self.errors:
                axes(self.done, ["prepare"] if stage == "prepare" else ["prepare", "test"])
            if self.errors and stage in ("controls", "lock", "test", "cross", "report"):
                return self.finish("partial", 2)
            if stage == until and stage != "report":
                return self.finish(self.args.until+"_complete", 0)
        raw = Path(self.done["report"]["out"])
        dest = self.archive/raw.name
        check(self.inputs == implementation() and read(raw/"QC.json")["passed"], "publication identity")
        for items in self.source.values():
            stable(items.values())
        if not dest.exists() or self.args.commit_results:
            total = sum(v["bytes"] for v in read(raw/"artifact_manifest.json")["files"])
            shortage = disk(self.scratch, self.root, self.archive, archive=total*(1 if dest.exists() else 2))
            check(not shortage, "delivery space", shortage)
        self.status("delivery", originals=str(raw))
        deliver(raw, dest)
        verify_archive(dest, read(dest/"artifact_manifest.json")["files"])
        self.status("complete", destination=str(dest), commit=commit(dest) if self.args.commit_results else None)
        return 0

    def finish(self, phase, code):
        self.status(phase)
        if code:
            write(self.session/"QC.json", dict(passed=False, expected=sorted(self.tasks),
                  completed=sorted(self.done), errors=self.errors))
            write(self.session/"BLOCKERS.md", "# "+phase+"\n\n"+json.dumps(self.errors, ensure_ascii=False, indent=2))
            table(self.session/"availability.csv", [dict(freq=f, available=f in self.docs,
                  reason=self.errors.get("inventory/"+f, "")) for f in FREQ])
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", choices=("prepare", "lock", "score", "report"), default="report")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpus", type=int, default=120)
    parser.add_argument("--jobs", type=int, choices=range(1, 25))
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    check(socket.gethostname().split(".")[0].lower() == "cpu2" and Path.cwd() == code_root()
          and HERE.is_relative_to(code_root()) and Path(git("rev-parse", "--show-toplevel")) == code_root()
          and git("branch", "--show-current") == old.BRANCH and args.cpus > 0
          and git("merge-base", "HEAD", BASE) == BASE, "CPU2 checkout/branch/base/budget")
    assert_code_and_data_separated()
    if args.worker:
        return worker(args.worker)
    check(not args.commit_results or (args.resume and args.until == "report"), "commit requires resumed report")
    root, scratch, _ = paths(BATCH)
    for path in (root, scratch):
        check(not path.resolve().is_relative_to(code_root()), path)
        path.mkdir(parents=True, exist_ok=True)
    with (root/"controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(args.resume or (not any(p.name != "controller.lock" for p in root.iterdir())
                              and not any(scratch.iterdir())), "existing batch needs --resume")
        controller = Controller(args, lock)
        try:
            return controller.run()
        except Exception:
            controller.errors["controller"] = traceback.format_exc()
            traceback.print_exc()
            return controller.finish("partial", 2)


if __name__ == "__main__":
    sys.exit(main())
