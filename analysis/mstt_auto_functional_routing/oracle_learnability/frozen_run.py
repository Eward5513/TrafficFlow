"""CPU2 entry point for frozen extraction, independent optimization and the legacy appendix."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from uuid import uuid4

from data_root import code_root, data_root, output_root, tmp_root
from . import run as legacy
from .delivery import deliver
from .evidence import catalog, check, dependencies
from .frozen.inventory import SCHEMA, stamp
from .frozen.plan import classifier_plan
from .frozen.runtime import GIB, code, space, verified, versions, worker
from .frozen.store import (BATCH, KEYS, LEGACY, PROTOCOL, IdentityError, checked, quarantine, ref,
                           same_identity, seal, unseal)
from .protocol import SIZE, SOURCE, W, digest, paths, read, records, require, write

STAGES = ("extract", "fit", "evaluate", "main", "audit", "report")
AREAS = dict(extract="features", fit="classifiers", evaluate="evaluation", main="reports", report="reports")
PACKAGES = {"main": "main", "report": "combined"}


def identity(proc):
    return dict(pid=proc.pid, created=proc.create_time(),
                start_ticks=int(Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]))


def usage(proc):
    times, io = proc.cpu_times(), proc.io_counters()
    return dict(rss=proc.memory_info().rss, cpu_seconds=times.user+times.system, threads=proc.num_threads(),
                read_bytes=io.read_bytes, write_bytes=io.write_bytes)


def environment(threads, scratch):
    env = dict(os.environ, **{k: str(threads) for k in legacy.THREADS}, CUDA_VISIBLE_DEVICES="",
               OMP_MAX_ACTIVE_LEVELS="1", MKL_DYNAMIC="FALSE", OMP_DYNAMIC="FALSE", TMPDIR=str(scratch))
    env.pop("MSTT_AFR_DIRECT", None)
    return env


class Batch:
    def __init__(self, args, root, scratch, archive, lock):
        import psutil
        self.args, self.root, self.scratch, self.archive, self.lock = args, root, scratch, archive, lock
        self.session = root/"operations"/uuid4().hex
        self.session.mkdir(parents=True)
        self.stop = root/"STOP"
        self.process = psutil.Process()
        self.owner = identity(self.process)
        self.start = time.time()
        self.hw = legacy.resources()
        self.cpus = sorted(os.sched_getaffinity(0))[:min(self.hw["cpus"], args.cpu_limit)]
        require(self.cpus, "no CPU capacity")
        os.sched_setaffinity(0, self.cpus)
        self.plan = classifier_plan()
        self.schema = dict(SCHEMA, forward_batch=args.forward_batch)
        self.packages = {k: {"status": "pending"} for k in ("main", "audit", "combined")}
        self.versions = versions()
        self.ready, self.errors, self.times, self.active = {}, {}, {}, {}
        self.stage, self.last = "inventory", 0
        self.heartbeat("reading source inventory")
        self.info, self.items = catalog()
        contract = dict(protocol=PROTOCOL, source=self.info["archive_sha"], batch=args.batch_id,
                        plan_sha=digest(self.plan), schema_sha=digest(SCHEMA))
        contract_file = root/"protocol.json"
        if contract_file.exists():
            unseal(contract_file, contract)
        else:
            require(not (root/"state"/"extract").exists(), "missing batch protocol lock")
            seal(contract_file, contract)
        self.contract = ref(contract_file)
        refdir = Path(self.info["archive"])
        file = refdir/"metrics_by_date.csv"
        check(file, next(r for r in read(refdir/"artifact_manifest.json")["files"] if r["path"] == file.name))
        daily = list(records(file))
        self.daily_ref = ref(file)
        self.controls = {}
        for key in KEYS:
            item = self.items[key]
            item["daily"] = [r for r in daily if r["run_id"] == item["job"]["run_id"]]
            self.controls[key] = []
            for name, group in (("random", "B" if key[0] == "C" else "D"), ("Base", "Base")):
                rid = self.items[group+"_"+key.split("_")[1]]["job"]["run_id"]
                self.controls[key].extend(dict(r, reference=name) for r in daily if r["run_id"] == rid)
            require(len(item["daily"]) == 45 and len(self.controls[key]) == 90, "historical metrics")
            def aligned(rows):
                return {(r["split"], r["date"], r["seed"], r["target_sha"]) for r in rows
                        if int(r["support"]) == SIZE}
            expected = aligned(item["daily"])
            require(len(expected) == 45 and all(aligned(r for r in self.controls[key] if r["reference"] == name)
                    == expected for name in ("Base", "random")), "historical target alignment")
        self.storage = space(self.items, root, scratch, archive)
        self.stamps = {key: stamp(self.items[key]) for key in KEYS}
        self.sources = {s: code(s) for s in STAGES}
        self.commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        self.inventory = dict(batch=args.batch_id, protocol=PROTOCOL, legacy=LEGACY, commit=self.commit,
                              source=self.info, resource=self.hw, storage=self.storage, cli=vars(args),
                              daily_metrics=self.daily_ref, stamps=self.stamps, versions=self.versions, code=self.sources)
        write(self.session/"input_manifest.json", self.inventory)
        write(self.session/"classifier_plan.json", dict(**self.plan, extraction=self.schema, keys=KEYS,
                                                       versions=self.versions, source=SOURCE))
        self.plan_file = ref(self.session/"classifier_plan.json")

    def heartbeat(self, reason="", force=True):
        import psutil
        now = time.time()
        if not force and now-self.last < 20:
            return
        self.last = now
        tasks = {}
        for name, work in self.active.items():
            proc, attempt = work["proc"], work["attempt"]
            details = dict(**work["identity"], attempt=str(attempt))
            try:
                p = psutil.Process(proc.pid)
                if p.create_time() != details["created"]:
                    continue
                details.update(usage(p))
                if (attempt/"progress.json").exists():
                    details.update(progress=read(attempt/"progress.json"))
                if self.stage == "audit":
                    child_status = paths(self.args.batch_id+"_legacy_lodo")[0]/"status.json"
                    if child_status.exists():
                        details.update(legacy=read(child_status))
                    details["workers"] = [dict(**identity(child), **usage(child)) for child in p.children()]
                duration = now-details["created"]
                state = details.get("progress", {})
                if state.get("windows_per_second", 0) > 0:
                    remaining = state["total_windows"]-state["windows"]-state["current_windows"]
                    details["eta_seconds"] = remaining/state["windows_per_second"]
                if state.get("completed", 0) and state.get("total"):
                    details["eta_seconds"] = duration*(state["total"]-state["completed"])/state["completed"]
            except (psutil.Error, FileNotFoundError, ValueError):
                pass
            tasks[name] = details
        sample = dict(**self.owner, time=now, started=self.start, stage=self.stage, reason=reason,
                      session=str(self.session), controller=usage(self.process), active=tasks,
                      blocked=self.errors, packages=self.packages,
                      completed={s: list(d) for s, d in self.ready.items()}, times=self.times,
                      report=self.ready.get("report", {}).get("combined", {}).get("product"))
        write(self.root/"status.json", sample)
        write(self.root/"heartbeat", str(now))
        with (self.session/"resources.jsonl").open("a", encoding="utf-8") as file:
            import json
            file.write(json.dumps(sample, ensure_ascii=False)+"\n")

    def budget(self):
        hw = legacy.resources()
        cpus = min(hw["cpus"], len(self.cpus))
        threads = min(self.args.threads, cpus)
        # One GiB reserved for the controller. 48 GiB is a per-worker ceiling, not a VAS limit.
        pool = min(self.hw["budget"], hw["budget"], self.args.memory_gib*GIB)-GIB
        capacity = min(self.args.worker_gib*GIB, 48*GIB-GIB//8, pool)
        require(threads >= 1 and capacity >= 16*GIB, "insufficient memory/CPU headroom")
        return min(self.args.workers, cpus//threads, pool//capacity), threads, capacity

    def request(self, key):
        s = self.stage
        req = dict(key=key, stage=s, code=self.sources[s], protocol=PROTOCOL)
        if s == "extract":
            source_lock = self.root/"features"/key/"source.json"
            try:
                if source_lock.exists():
                    unseal(source_lock, dict(key=key, stamp=self.stamps[key], job=digest(self.items[key]["job"])))
                else:
                    require(not (self.root/"state"/s/key).exists(), "missing frozen source lock")
            except (IdentityError, OSError, ValueError, TypeError, KeyError) as exc:
                self.errors[s+"/"+key] = f"source lock {exc}"
                return None
            req.update(item=self.items[key], info=self.info, schema=self.schema, stamp=self.stamps[key],
                       environment={k: self.versions[k] for k in ("torch", "numpy", "python")})
        elif s in ("fit", "evaluate"):
            ds = self.ready["extract"].get(key)
            if not ds:
                self.errors[s+"/"+key] = "no valid extracted dataset"
                return None
            req.update(plan=self.plan, environment=self.versions)
            if s == "fit":
                req.update(fit_view_sha=ds["fit_view"]["sha256"],
                           dataset_sha=read(checked(ds["fit_view"]))["dataset_sha"])
            else:
                selection = self.ready["fit"].get(key)
                if not selection:
                    self.errors[s+"/"+key] = "no selection lock"
                    return None
                req.update(manifest=ds["product"], selection=selection["product"], controls=self.controls[key])
        else:
            req.update(plan=self.plan, upstream=self.ready.copy(), blocked=self.errors.copy(),
                       inputs=self.stamps, archive_sha=self.info["archive_sha"])
            req["upstream"].pop(s)
        req["signature"] = digest(req)
        req.update(versions=self.versions, stop=str(self.stop))
        if s == "fit":
            req["fit_view"] = ds["fit_view"]
        if s in PACKAGES:
            req.update(inventory=self.inventory, session=str(self.session), times=self.times, start=self.start,
                       checkpoint_inventory={k: self.items[k]["identity"] for k in KEYS})
        return req

    def state(self, req):
        return self.root/"state"/req["stage"]/req["key"]/(req["signature"]+".json")

    def reuse(self, req):
        path = self.state(req)
        if not path.exists():
            return False
        result = unseal(path, {k: req[k] for k in ("signature", "key", "stage")})
        if self.stage == "fit":
            same_identity(result, dict(dataset_sha=req["dataset_sha"], plan_sha=digest(req["plan"])))
        if result["status"] != "complete":
            if self.selected:
                return False
            self.errors[self.stage+"/"+req["key"]] = "incomplete prerequisite"
        repair = self.session/self.stage/req["key"] if self.selected else None
        verified(result, lambda: self.heartbeat("verifying "+req["key"], force=False), repair)
        self.ready[self.stage][req["key"]] = result
        print("verified", self.stage, req["key"], flush=True)
        return True

    def spawn(self, req, threads, capacity):
        import psutil
        key = req["key"]
        attempt = self.session/self.stage/key
        folder = self.root/AREAS[self.stage]/key/req["signature"]
        req["generation"] = self.session.name
        if self.stage in PACKAGES or self.stage == "evaluate":
            folder = folder/self.session.name
        used = {c for work in self.active.values() for c in work["affinity"]}
        affinity = [c for c in self.cpus if c not in used][:threads]
        require(len(affinity) == threads, "CPU admission")
        req.update(folder=str(folder), attempt=str(attempt), threads=threads, affinity=affinity, memory_bytes=capacity)
        file = attempt/"request.json"
        write(file, req)
        with (attempt/"worker.log").open("xb") as log:
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", __spec__.name, "--worker", str(file)],
                                    env=environment(threads, self.scratch), pass_fds=(self.lock,),
                                    stdout=log, stderr=subprocess.STDOUT)
        self.active[key] = dict(proc=proc, identity=identity(psutil.Process(proc.pid)), affinity=affinity,
                                attempt=attempt, req=req)
        print("started", self.stage, key, proc.pid, flush=True)

    def poll(self):
        for key, work in list(self.active.items()):
            proc, attempt = work["proc"], work["attempt"]
            if proc.poll() is None:
                continue
            receipt = attempt/"receipt.json"
            try:
                r = unseal(receipt, {k: work["req"][k] for k in ("key", "stage", "signature", "generation")})
                require("status" in r, receipt)
            except (FileNotFoundError, ValueError, TypeError, KeyError, IdentityError) as exc:
                r = dict(status="blocked", error=f"exit {proc.returncode} invalid receipt {exc}")
            if proc.returncode and r["status"] in ("complete", "partial"):
                r = dict(status="blocked", error=f"abnormal exit {proc.returncode} after receipt")
            if proc.returncode == 0 and r["status"] in ("complete", "partial"):
                require(r["signature"] == work["req"]["signature"], "worker signature")
                self.ready[self.stage][key] = r
                seal(self.state(work["req"]), r)
            if r["status"] not in ("complete", "stopped"):
                self.errors[self.stage+"/"+key] = f"{r.get('error', r['status'])} ({attempt})"
            print(self.stage, key, r["status"], flush=True)
            del self.active[key]

    def schedule(self):
        count, threads, cap = self.budget()
        if self.stage in PACKAGES:
            count, threads = 1, min(threads, 12)
        self.times[self.stage].update(workers=count, threads=threads, worker_memory=cap)
        pending = [PACKAGES[self.stage]] if self.stage in PACKAGES else KEYS.copy()
        while pending or self.active:
            self.poll()
            while pending and len(self.active) < count and not self.stop.exists():
                key = pending.pop(0)
                req = self.request(key)
                if not req:
                    continue
                try:
                    if self.reuse(req):
                        continue
                except (IdentityError, PermissionError) as exc:
                    self.errors[self.stage+"/"+key] = f"receipt identity or access {exc}"
                    continue
                except (ValueError, KeyError, FileNotFoundError, TypeError, IndexError) as exc:
                    if not self.selected:
                        self.errors[self.stage+"/"+key] = f"invalid prerequisite {exc}"
                        continue
                    quarantine(self.state(req), self.session/self.stage/key, exc)
                if not self.selected:
                    self.errors[self.stage+"/"+key] = "missing or obsolete prerequisite receipt"
                    continue
                if not self.stop.exists():
                    self.spawn(req, threads, cap)
            self.heartbeat("draining" if self.stop.exists() else "active", force=False)
            if self.stop.exists() and not self.active:
                return
            if self.active:
                time.sleep(2)

    def audit(self):
        import psutil
        child = self.args.batch_id+"_legacy_lodo"
        root = paths(child)[0]
        deps = self.legacy_inputs
        signature = digest([deps, self.sources["audit"], self.info["archive_sha"], legacy.versions()])
        pointer = self.root/"state"/"audit"/(signature+".json")
        if pointer.exists():
            try:
                result = unseal(pointer, dict(signature=signature, stage="audit", key="legacy"))
                verified(result, lambda: self.heartbeat("verifying appendix", force=False))
            except (FileNotFoundError, ValueError, TypeError, KeyError) as exc:
                if not self.selected:
                    raise
                quarantine(pointer, self.session/"audit", exc)
            else:
                if not self.selected or result["status"] == "complete":
                    self.ready["audit"]["legacy"] = result
                    if result["status"] != "complete":
                        self.errors["audit"] = result["status"]
                    return
        if not self.selected:
            self.errors["audit"] = "run --stage audit first"
            return
        attempt = self.session/"audit"
        attempt.mkdir(exist_ok=True)
        cmd = [sys.executable, "-B", "-u", "-m", legacy.__name__, "--stage", "all", "--resume",
               "--batch-id", child, "--defer-delivery", "--parent-stop", str(self.stop),
               "--parent-lock", str(self.lock), "--cpu-limit", str(len(self.cpus)),
               "--memory-gib", str(self.args.memory_gib-1)]
        with (attempt/"worker.log").open("xb") as log:
            proc = subprocess.Popen(cmd, env=environment(1, self.scratch), pass_fds=(self.lock,),
                                    stdout=log, stderr=subprocess.STDOUT)
        self.active["legacy"] = dict(proc=proc, attempt=attempt, identity=identity(psutil.Process(proc.pid)))
        while proc.poll() is None:
            self.heartbeat("legacy_validation_lodo_v1", force=False)
            time.sleep(2)
        self.active.clear()
        if self.stop.exists():
            return
        status = read(root/"status.json")
        if proc.returncode not in (0, 2) or not status.get("report") or status.get("pid") != proc.pid:
            self.errors["audit"] = f"legacy exit {proc.returncode} ({attempt})"
            return
        require(deps == {key: dependencies(item, True) for key, item in self.items.items()}, "legacy input changed")
        result = dict(key="legacy", stage="audit", signature=signature, status="complete" if not proc.returncode
                      else "partial", product=ref(Path(status["report"])/"artifact_manifest.json"))
        verified(result, lambda: self.heartbeat("verifying appendix", force=False))
        self.ready["audit"]["legacy"] = result
        seal(attempt/"receipt.json", result)
        seal(pointer, result)
        if proc.returncode:
            self.errors["audit"] = str(status["blocked"])

    def unchanged(self):
        checked(self.contract)
        checked(self.plan_file)
        require(versions() == self.versions, "environment changed")
        if self.stage != "fit":
            checked(self.daily_ref)
            require(catalog()[0] == self.info, "inventory changed")
        for stage in self.ready:
            require(self.sources[stage] == code(stage), f"{stage} source changed")
        for key in self.ready["extract"]:
            require(stamp(self.items[key]) == self.stamps[key], f"{key} input changed")
        if "audit" in self.ready:
            require(self.legacy_inputs == {k: dependencies(item, True) for k, item in self.items.items()},
                    "appendix inputs changed")

    def publish(self, stage):
        name = PACKAGES[stage]
        result = self.ready[stage].get(name)
        if not result:
            self.errors[stage] = "missing package"
            self.packages[name] = dict(status="blocked", session=str(self.session))
            write(self.root/("status_"+name+".json"), self.packages[name])
            return False
        folder = checked(result["product"]).parent
        passed = read(folder/"QC.json")["passed"] and not self.errors
        status = dict(status="passed" if passed else "partial", generation=result["generation"],
                      raw=str(folder), product=result["product"], session=str(self.session))
        self.packages[name] = status
        write(self.root/("status_"+name+".json"), status)
        if passed:
            destination = self.archive/name/result["generation"]
            require(destination.resolve() == destination, "archive symlink")
            self.heartbeat("archiving "+name)
            deliver(folder, destination)
            status["archive"] = str(destination)
            self.unchanged()
        else:
            self.errors[stage] = str(folder/"BLOCKERS.md")
        write(self.session/(name+".json"), status)
        write(self.root/("status_"+name+".json"), status)
        return passed

    def run(self):
        for stage in STAGES:
            self.stage = stage
            self.selected = (self.args.stage in ("all", stage) or
                             (self.args.stage == "main" and stage in ("extract", "fit", "evaluate")) or
                             (stage == "main" and self.args.stage in ("evaluate", "report")))
            if stage == "audit":
                self.legacy_inputs = {k: dependencies(item, True) for k, item in self.items.items()}
            self.ready[stage] = {}
            self.times[stage] = dict(start=time.time(), selected=self.selected)
            self.heartbeat("checking prerequisites")
            self.unchanged()
            if stage == "evaluate":
                checked(self.barrier)
                for r in self.ready["fit"].values():
                    checked(r["product"])
            if stage == "audit":
                if not self.stop.exists():
                    try:
                        self.audit()
                    except (OSError, ValueError, KeyError, TypeError, IdentityError) as exc:
                        traceback.print_exc()
                        self.errors["audit"] = repr(exc)
                    legacy_result = self.ready["audit"].get("legacy", {})
                    status = dict(status="stopped" if self.stop.exists() else legacy_result.get("status", "blocked"),
                                  product=legacy_result.get("product"),
                                  error=self.errors.get("audit"), main=self.packages["main"]["generation"],
                                  session=str(self.session))
                    self.packages["audit"] = status
                    write(self.session/"audit.json", status)
                    write(self.root/"status_audit.json", status)
            else:
                self.schedule()
            self.unchanged()
            self.times[stage]["wall_seconds"] = time.time()-self.times[stage]["start"]
            if self.stop.exists():
                self.heartbeat("stopped")
                return 3
            if stage == "fit":
                locks = {k: v["product"] for k, v in self.ready[stage].items()}
                write(self.session/"selection_lock.json", locks)
                self.barrier = ref(self.session/"selection_lock.json")
            if stage == "evaluate":
                checked(self.barrier)
                for r in self.ready["fit"].values():
                    checked(r["product"])
            if stage in PACKAGES and not self.publish(stage):
                if stage == "main":
                    self.packages["audit"] = self.packages["combined"] = dict(status="skipped", reason="main QC")
                break
            if stage == ("main" if self.args.stage == "evaluate" else self.args.stage):
                break
        self.heartbeat("blocked" if self.errors else "complete")
        return 2 if self.errors else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--batch-id", default=BATCH)
    parser.add_argument("--source-batch", choices=[SOURCE], default=SOURCE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--forward-batch", type=int, default=SCHEMA["forward_batch"], choices=range(1, W+1), metavar="N")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    for name, maximum in (("workers", 8), ("threads", 15), ("cpu-limit", 120), ("memory-gib", 384), ("worker-gib", 48)):
        parser.add_argument("--"+name, type=int, default=maximum, choices=range(1, maximum+1), metavar="N")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("MSTT_AFR_DIRECT", None)
    if args.worker:
        return worker(args.worker)
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]+", args.batch_id) and args.batch_id != SOURCE, "batch id")
    require(code_root() == Path.cwd() and all(p.is_dir() and not p.is_relative_to(code_root())
            for p in (data_root(), output_root(), tmp_root())), "TrafficFlow roots")
    root, scratch, archive = paths(args.batch_id)
    require(all(p.resolve() == p for p in (root, scratch, archive)), "symlink destination")
    root.mkdir(exist_ok=True, parents=True)
    with (root/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.resume or not any(p.name != "batch.lock" for p in root.iterdir()), "use --resume")
        try:
            return Batch(args, root, scratch, archive, lock.fileno()).run()
        except Exception as exc:
            failure = dict(reason="blocked", time=time.time(), error=repr(exc))
            write(root/"state"/"failures"/(uuid4().hex+".json"), failure)
            write(root/"status.json", failure)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
