"""CPU2 controller for the isolated cost-sensitive subprotocol."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from data_root import code_root, data_root, output_root, tmp_root
from .. import run as legacy
from ..delivery import deliver
from ..frozen.inventory import stamp
from ..frozen.runtime import GIB, versions
from ..frozen.store import (KEYS, IdentityError, checked, quarantine, ref, seal, unseal)
from ..frozen_run import Batch as FrozenBatch, environment, identity
from ..protocol import digest, paths, read, require, write
from .design import BATCH, REPAIR, VERSION, fingerprint, plan
from .runtime import verify_product, worker
from .source import controls, inventory


def capacity(root, scratch, archive):
    # 8 probability pairs + router, one worst-case full C_1h replacement and report headroom.
    disks = {}
    for path, gib in ((root, 64), (scratch, 4), (archive.parent, 8)):
        path.mkdir(exist_ok=True, parents=True)
        require(os.access(path, os.W_OK | os.X_OK), path)
        disk = disks.setdefault(str(path.stat().st_dev), dict(required=0, free=shutil.disk_usage(path).free))
        disk["required"] += gib*GIB
    require(all(d["free"] > d["required"] for d in disks.values()), disks)
    return disks


class Controller:
    # Only the bounded process accounting and sealed receipt plumbing are shared.
    budget = FrozenBatch.budget
    poll = FrozenBatch.poll
    state = FrozenBatch.state

    def heartbeat(self, reason, force=True):
        if not force and time.time()-self.last < 20:
            return
        FrozenBatch.heartbeat(self, reason)
        # Keep the latest completed epoch visible during the following epoch.
        sample = read(self.root/"status.json")
        sample["memory"] = legacy.resources()
        sample["page_cache_bytes"] = next(int(s.split()[1])*1024 for s in
            Path("/proc/meminfo").read_text().splitlines() if s.startswith("Cached:"))
        for key, task in sample["active"].items():
            work = self.active[key]
            req = work["req"]
            task.update(affinity=work["affinity"], signature=req["signature"],
                        dataset_sha=req.get("dataset_sha"), checkpoint_sha=req.get("checkpoint_sha"),
                        log=str(work["attempt"]/"worker.log"))
            if self.stage == "fit":
                task["trajectories"] = {m: read(p) for m in [*self.plan["priority"], "P_CE"]
                                        if (p := work["attempt"]/(m+".json")).exists()}
                task.pop("eta_seconds", None)
        write(self.root/"status.json", sample)

    def __init__(self, args, root, scratch, archive, lock):
        import psutil
        self.args, self.root, self.scratch, self.archive, self.lock = args, root, scratch, archive, lock
        self.session = root/"operations"/uuid4().hex
        self.session.mkdir(parents=True)
        self.stop = root/"STOP"
        self.active, self.ready, self.errors, self.packages, self.times = {}, {}, {}, {}, {}
        self.stage, self.last, self.start = "inventory", 0, time.time()
        self.process = psutil.Process()
        self.owner = identity(self.process)
        self.hw = legacy.resources()
        self.cpus = sorted(os.sched_getaffinity(0))[:min(args.cpu_limit, self.hw["cpus"])]
        require(self.cpus, "no CPU capacity")
        os.sched_setaffinity(0, self.cpus)
        self.heartbeat("inventory")
        self.plan = plan()
        self.versions = versions()
        self.history, self.items = inventory()
        self.sources = {s: fingerprint(s) for s in ("repair", "source", "fit", "evaluate", "threshold", "report")}
        self.manifest = dict(history=self.history, code=self.sources, versions=self.versions,
                             commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             resources=self.hw, storage=capacity(root, scratch, archive), args=vars(args))
        contract = dict(batch=BATCH, protocol=VERSION, review=self.history["export"]["sha256"],
                        plan_sha=digest(self.plan))
        path = root/"protocol.json"
        if path.exists():
            unseal(path, contract)
        else:
            require(not (root/"state").exists() and not (root/"classifiers").exists(), "missing v3 contract")
            seal(path, contract)
        self.contract = ref(path)
        write(self.session/"source_manifest.json", self.manifest)
        write(self.session/"plan.json", self.plan)

    def dataset(self, key):
        stage = "repair" if key == REPAIR else "source"
        require(key in self.ready[stage], f"missing {stage} prerequisite for {key}")
        return self.ready[stage][key]

    def request(self, key):
        s = self.stage
        req = dict(key=key, stage=s, protocol=VERSION, code=self.sources[s], versions=self.versions,
                   review=self.history["export"]["sha256"])
        if s in ("source", "repair"):
            req.update(item=self.items[key], info=self.history["gpu"], source_stamp=self.history["stamps"][key])
        elif s == "report":
            req.update(upstream={k: v for k, v in self.ready.items() if k != "report"}, errors=self.errors.copy(),
                       plan=self.plan, inventory=self.manifest, times=self.times, packages=self.packages.copy(),
                       session=str(self.session))
        else:
            source = self.dataset(key)
            req.update(dataset_sha=source["dataset_sha"], checkpoint_sha=source["checkpoint_sha"],
                       plan=self.plan)
            if s == "fit":
                req.update(view_sha=source["fit_view"]["sha256"])
            elif s == "evaluate":
                require(key in self.ready["fit"], "missing selection lock")
                req.update(selection=self.ready["fit"][key]["product"], controls=controls(self.items, key))
            else:
                require(key in self.ready["evaluate"], "missing hard-route scores")
                path = checked(self.ready["evaluate"][key]["product"])
                files = {r["path"]: r for r in read(path)["files"]}
                def product(name):
                    return dict(files[name], path=str(path.parent/name))
                req.update(decisions=product("decision_manifest.json"), metrics=product("classifier_metrics.csv"))
        req["signature"] = digest(req)
        if s == "fit":
            req.update(fit_view=source["fit_view"])
        if s in ("evaluate", "threshold"):
            req.update(dataset=source["product"])
        if s == "evaluate":
            req.update(barrier=self.barrier)
        return req

    def reuse(self, req, selected):
        s, k = self.stage, req["key"]
        index = self.state(req)
        if s in ("source", "report") or not index.exists():
            return False
        if s == "repair":
            require(stamp(req["item"]) == req["source_stamp"], "changed repair inputs")
        try:
            r = unseal(index, {a: req[a] for a in ("key", "stage", "signature")})
            require(unseal(Path(r["attempt"])/"receipt.json", {}) == r, "receipt index")
            if r["status"] == "partial" and selected:
                return False
            def tick():
                self.heartbeat("verifying "+k, force=False)
                if self.stop.exists():
                    raise InterruptedError("STOP")
            verify_product(req, r, tick)
            if s == "fit" and self.args.stage == "fit":
                for b in read(checked(req["fit_view"]))["blocks"]:
                    checked(b["file"])
                    tick()
        except (IdentityError, PermissionError, InterruptedError):
            raise
        except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError) as exc:
            if not selected:
                raise
            quarantine(index, self.session/s/k, exc)
            return False
        if r["status"] != "complete":
            self.errors[s+"/"+k] = "partial prerequisite"
        self.ready[s][k] = r
        return True

    def spawn(self, req, threads, cap):
        import psutil
        s, key = self.stage, req["key"]
        attempt = self.session/s/key
        generation = uuid4().hex if s == "report" else self.session.name
        if s == "report":
            folder = self.root/"reports"/generation
        elif s in ("repair", "fit"):
            folder = self.root/("features" if s == "repair" else "classifiers")/key/req["signature"]
        else:
            folder = self.root/s/key/req["signature"]/generation
        used = {c for w in self.active.values() for c in w["affinity"]}
        affinity = [c for c in self.cpus if c not in used][:threads]
        require(len(affinity) == threads and folder.resolve() == folder, "worker admission")
        req.update(attempt=str(attempt), generation=generation, folder=str(folder), threads=threads,
                   affinity=affinity, memory_bytes=cap, stop=str(self.stop))
        request = attempt/"request.json"
        write(request, req)
        with (attempt/"worker.log").open("xb") as log:
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", __package__, "--worker", str(request)],
                                    stdout=log, stderr=subprocess.STDOUT, pass_fds=(self.lock,),
                                    env=environment(threads, self.scratch))
        self.active[key] = dict(req=req, attempt=attempt, proc=proc, affinity=affinity,
                                identity=identity(psutil.Process(proc.pid)))
        print("started", s, key, proc.pid, flush=True)

    def schedule(self, stage, keys, selected):
        self.stage = stage
        self.ready.setdefault(stage, {})
        limit, threads, cap = self.budget()
        if stage == "threshold":
            limit = 1
        if stage == "report":
            limit, threads = 1, min(12, threads)
        pending = list(keys)
        timing = dict(start=time.time(), workers=min(limit, len(pending)), threads=threads, worker_memory=cap)
        self.times[stage+"_"+keys[0] if stage == "report" else stage] = timing
        while pending or self.active:
            self.poll()
            while pending and len(self.active) < limit and not self.stop.exists():
                key = pending.pop(0)
                try:
                    req = self.request(key)
                    if self.reuse(req, selected):
                        continue
                    require(selected, "missing prerequisite for "+stage)
                    if self.stop.exists():
                        break
                    hw = legacy.resources()
                    require(hw["cpus"] >= (len(self.active)+1)*threads and hw["budget"] >= cap,
                            "insufficient runtime headroom")
                    self.spawn(req, threads, cap)
                except Exception as exc:
                    self.errors[stage+"/"+key] = repr(exc)
            self.heartbeat("draining" if self.stop.exists() else "active", force=False)
            if self.stop.exists() and not self.active:
                break
            if self.active:
                time.sleep(2)
        timing["seconds"] = time.time()-timing["start"]
        checked(self.contract)
        require(all(fingerprint(s) == self.sources[s] for s in self.ready), "implementation changed mid-batch")
        if self.stop.exists():
            raise InterruptedError("STOP")

    def pair(self):
        # The seven archived datasets are authoritative if a new C_1h repair disagrees.
        for c in (k for k in KEYS if k.startswith("C_")):
            e = "E_"+c[2:]
            if c not in self.ready["repair" if c == REPAIR else "source"] or e not in self.ready["source"]:
                continue
            def alignment(key):
                return [(b["split"], b["seed"], b["date"], b["target_sha"], b["observed_sha"])
                        for b in read(checked(self.dataset(key)["product"]))["dataset"]["blocks"]]
            if alignment(c) != alignment(e):
                for key in ([c] if c == REPAIR else [c, e]):
                    self.errors["pair/"+key] = "C/E targets or observations differ"
                    self.ready["repair" if key == REPAIR else "source"].pop(key)

    def publish(self, key):
        self.schedule("report", [key], True)
        if key not in self.ready["report"]:
            return False
        r = self.ready["report"][key]
        raw = checked(r["product"]).parent
        qc = read(raw/"QC.json")
        dest = self.archive/r["generation"]
        status = dict(raw=str(raw), product=r["product"], generation=r["generation"], qc=qc,
                      session=str(self.session), archive=None,
                      evaluations={k: v["product"] for k, v in self.ready["evaluate"].items()})
        self.packages[key] = status
        write(self.root/("status_"+key+".json"), status)
        original = deliver(raw, dest)
        status.update(archive=str(original), review=str(dest))
        write(self.root/("status_"+key+".json"), status)
        return True

    def run(self):
        stage = self.args.stage
        self.schedule("repair", [REPAIR], stage in ("all", "repair_c1h"))
        if stage != "repair_c1h":
            self.schedule("source", [k for k in KEYS if k != REPAIR], True)
            self.pair()
            self.schedule("fit", KEYS, stage in ("all", "main", "fit"))
            path = self.session/"selection_lock.json"
            write(path, {k: r["product"] for k, r in self.ready["fit"].items()})
            self.barrier = ref(path)
            if stage != "fit":
                self.schedule("evaluate", KEYS, stage in ("all", "main", "evaluate"))
                checked(self.barrier)
                if stage in ("all", "main", "evaluate", "report") and not self.publish("main"):
                    self.heartbeat("main report blocked")
                    return 2
                if stage == "threshold":
                    previous = self.root/"status_main.json"
                    previous_status = read(previous) if previous.exists() else {}
                    evaluations = {k: v["product"] for k, v in self.ready["evaluate"].items()}
                    if previous_status.get("evaluations") == evaluations and previous_status.get("archive"):
                        checked(previous_status["product"])
                        self.packages["main"] = previous_status
                    elif not self.publish("main"):
                        self.heartbeat("main report blocked")
                        return 2
                if stage in ("threshold", "all", "report"):
                    self.schedule("threshold", KEYS, stage != "report")
                    self.publish("combined")
        self.heartbeat("partial" if self.errors else "complete")
        return 2 if self.errors else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "main", "repair_c1h", "fit", "evaluate", "threshold", "report"),
                        default="all")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true")
    for name, limit in (("workers", 8), ("threads", 15), ("cpu-limit", 120), ("memory-gib", 384), ("worker-gib", 48)):
        parser.add_argument("--"+name, type=int, default=limit, choices=range(1, limit+1), metavar="N")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("MSTT_AFR_DIRECT", None)
    if args.worker:
        return worker(args.worker)
    require(code_root() == Path.cwd() and all(p.is_dir() and not p.is_relative_to(code_root())
            for p in (data_root(), output_root(), tmp_root())), "TrafficFlow roots")
    root, scratch, archive = paths(BATCH)
    require(all(p.resolve() == p for p in (root, scratch, archive)), "symlink destination")
    root.mkdir(parents=True, exist_ok=True)
    with (root/"batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(args.resume or not any(p.name != "batch.lock" for p in root.iterdir()), "use --resume")
        batch = None
        try:
            batch = Controller(args, root, scratch, archive, lock.fileno())
            return batch.run()
        except InterruptedError:
            if batch is None:
                raise
            batch.heartbeat("stopped")
            return 3
        except Exception as exc:
            failure = dict(reason="blocked", time=time.time(), error=repr(exc))
            write(root/"failures"/(uuid4().hex+".json"), failure)
            write(root/"status.json", failure)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
