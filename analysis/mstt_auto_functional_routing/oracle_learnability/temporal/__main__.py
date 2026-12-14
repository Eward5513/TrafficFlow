"""AFR v5 object DAG, immutable selection barriers and review delivery."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from data_root import code_root, tmp_root
from MSTT.afr_runtime import GIB, check_mount, guard_writes
from ..delivery import PART, deliver, verify_archive
from ..frozen.store import KEYS, checked, ref, seal, unseal
from ..protocol import digest, read, require, write
from ..full_representation.design import BRANCH, git, mapping
from ..full_representation.scheduler import environment
from .design import BASE, BATCH, EXTRA, FIT, LIGHT, VERSION, inventory, methods, paths, plan
from .scheduler import Queue, verify_files, verify_slot, worker


def deliver_package(queue, package, upstream, provenance):
    request = dict(upstream=upstream, errors=queue.blocked.copy(), ledger=ref(queue.ledger.path), **provenance)
    queue.need("report", package, request, True)
    while queue.todo:
        queue.dispatch(0)
        queue.poll()
    r = queue.results.get("report/"+package)
    require(r, f"{package} report failed: {queue.blocked}")
    source = Path(r["folder"])
    dest = paths()[2]/r["generation"]
    verify_files("report", r["files"])
    check_mount(source)
    deliver(source, dest)
    verify_archive(dest, read(dest/"artifact_manifest.json")["files"])
    status = dict(generation=r["generation"], status=r["status"], raw=str(source), cpu2_original_verified=True,
                  archive=str(dest), manifest=ref(dest/"artifact_manifest.json"))
    write(queue.ops/("status_"+package+".json"), status)
    queue.packages[package] = status


def commit_results(queue):
    """Stage exactly the verified artifacts. Never clear someone else's index."""
    record = queue.ops/"commits"/(list(queue.packages.values())[-1]["generation"]+".json")
    try:
        require(git("branch", "--show-current") == BRANCH, "branch changed")
        names = []
        for package, r in queue.packages.items():
            manifest = checked(r["manifest"])
            folder = manifest.parent
            doc = read(manifest)
            qc = read(folder/"QC.json")
            require(doc["generation"] == qc["generation"] == r["generation"] and
                    doc["status"] == qc["status"] == r["status"] and qc["package"] == package
                    and qc["passed"] == (r["status"] == "complete"), "result QC mismatch")
            verify_archive(folder, doc["files"])
            names.append(str(manifest.relative_to(code_root())))
            for f in doc["files"]:
                names.extend(str((folder/p["path"]).relative_to(code_root())) for p in f.get("parts", [f]))
        staged = set(git("diff", "--cached", "--name-only", "--no-renames").splitlines())
        require(not staged.difference(names), f"unrelated staged paths {staged.difference(names)}")
        require(all((code_root()/p).stat().st_size <= PART for p in names), "artifact size")
        git("var", "GIT_AUTHOR_IDENT")
        git("var", "GIT_COMMITTER_IDENT")
        status = "partial" if any(v["status"] == "partial" for v in queue.packages.values()) else "complete"
        git("add", "--", *names)
        changed = set(git("diff", "--cached", "--name-only", "--no-renames").splitlines())
        require(changed <= set(names) and git("branch", "--show-current") == BRANCH, "index or branch changed")
        for p in names:
            require(git("rev-parse", ":"+p) == git("hash-object", "--no-filters", p), "index differs "+p)
        if changed:
            git("commit", "--only", "-m", f"docs(audit): archive {status} GPU4 AFR v5 {record.stem}", "--", *names)
        commit = git("log", "-1", "--format=%H", "--", *names)
        require(commit and not git("diff", "HEAD", "--", *names), "uncommitted artifacts")
        result = dict(status="committed", commit=commit)
    except Exception as exc:
        reason = exc.output if isinstance(exc, subprocess.CalledProcessError) else repr(exc)
        result = dict(status="commit_blocked", reason=reason)
        queue.blocked["commit_blocked"] = reason
    write(record, dict(result, packages=queue.packages))
    write(queue.ops/"commit_status.json", result)


def select(queue, key, dataset, cache, stages):
    slots = {}
    for stage in stages:
        r = queue.results.get(stage+"/"+key)
        if r:
            slots.update({m: r["files"][m+".json"] for m in (LIGHT if stage == "light" else [stage])})
        elif stage == "light":
            # A later method may have exhausted the budget. Preserve completed trajectories.
            signature = queue.signatures.get(stage+"/"+key)
            if not signature:
                continue
            for m in LIGHT:
                base = queue.audit/stage/key/signature/"epochs"/m
                for marker in sorted(base.glob("trained_*.json")):
                    try:
                        verify_slot(unseal(marker, dict(signature=signature, method=m, key=key)))
                        slots[m] = ref(marker)
                        break
                    except (OSError, KeyError, ValueError):
                        continue
    if not slots:
        return None
    trajectory = {m: read(checked(item)) for m, item in slots.items()}
    heads = {s["initial"]["mlp_sha"] for m, s in trajectory.items() if m.startswith(("F64", "T-"))}
    require(len(heads) <= 1 and len({s["initial"]["frozen_sha"] for s in trajectory.values()}) == 1,
            "paired initialization")
    for family in (LIGHT, ["T-MAE", "T-CE"]):
        active = [trajectory[m] for m in family if m in trajectory]
        for epoch in zip(*(s["history"] for s in active)):
            require(len({(v["shuffle_sha"], v["lr"]) for v in epoch}) == 1, "paired order")
    if "T-CE" in trajectory and "T-MAE" in trajectory:
        require(trajectory["T-CE"]["init_sha"] == trajectory["T-MAE"]["init_sha"], "TSF initialization")
    doc = read(checked(cache))
    lock = dict(key=key, dataset=dataset, cache=cache, methods=slots, constants=doc["constants"],
                observed_cuts=doc["observed_cuts"], inference="argmax", missing=sorted(set(methods(key))-set(slots)))
    path = queue.audit/"barriers"/key/(digest(lock)+".json")
    if not path.exists():
        write(path, lock)
    require(read(path) == lock, "selection collision")
    return ref(path)


def pipeline(queue, args):
    provenance = dict(review=inventory(), mapping=mapping())
    locks, datasets = {}, {}
    phases = ["source", "cache", "fit", "test", "score", "audit", "threshold", "report"]
    target = phases.index("report" if args.stage == "all" else args.stage)

    def enabled(stage):
        return args.stage in ("all", stage)

    def done(name):
        return name in queue.blocked or name in queue.results

    def primary_done(k):
        return ("source/"+k in queue.blocked or "cache/"+k in queue.blocked or
                all(done(stage+"/"+k) for stage in FIT[:2]))

    def advance(key):
        src = queue.need("source", key, provenance, enabled("source"))
        if not src or target == 0:
            return
        dataset = src["files"]["dataset.json"]
        if key not in datasets:
            datasets[key] = read(checked(dataset))
        cache = queue.need("cache", key, dict(dataset=dataset), enabled("cache"))
        if not cache or target == 1:
            return
        train = cache["files"]["cache.json"]
        inputs = dict(dataset=dataset, cache=train, checkpoint_sha=datasets[key]["checkpoint_sha"])
        for stage in FIT[:2]:
            queue.need(stage, key, inputs, enabled("fit"))
        if not primary_done(key):
            return
        stages = list(FIT[:2])
        if key in EXTRA:
            if not all(primary_done(k) for k in KEYS):
                return
            stages.append("T-CE")
            queue.need("T-CE", key, inputs, enabled("fit"))
            if not done("T-CE/"+key):
                return
        if key not in locks:
            try:
                locks[key] = select(queue, key, dataset, train, stages)
            except (ValueError, KeyError, OSError) as exc:
                queue.blocked["selection/"+key] = repr(exc)
                locks[key] = None
        lock = locks[key]
        if not lock or target == 2:
            return
        test = queue.need("test", key, dict(dataset=dataset, selection=lock), enabled("test"))
        if target == 3:
            return
        for split in ("train", "validation", "test"):
            if split == "test" and not test:
                continue
            name = key+"."+split
            data = test["files"]["cache.json"] if split == "test" else train
            score = queue.need("score", name, dict(selection=lock, cache=data, split=split), enabled("score"))
            if score and target >= 5:
                queue.need("audit", name, dict(decisions=score["files"]["decision_manifest.json"],
                                               review=provenance["review"]), enabled("audit"))

        if target >= 6:
            inputs = {}
            for side in ("validation", "test"):
                name = key+"."+side
                if "audit/"+name not in queue.results:
                    return
                inputs[side] = queue.results["score/"+name]["files"]["decision_manifest.json"]
                inputs[side+"_metrics"] = queue.results["audit/"+name]["files"]["classifier_metrics.csv"]
            queue.need("threshold", key, inputs, enabled("threshold"))

    while True:
        queue.poll()
        if not queue.stop.exists():
            # A second pass allows deferred supplements after the final primary receipt was reused.
            for key in (*KEYS, *EXTRA):
                advance(key)
        if not queue.todo and not queue.stop.exists():
            break
        reserve = sum(600 for key in KEYS if not done("test/"+key))
        reserve += sum(200 for key in KEYS for split in ("train", "validation", "test")
                       if not done("score/"+key+"."+split))
        queue.dispatch(reserve)
    write(queue.session/"selections.json", locks)
    if target < 7:
        return
    upstream = dict(results=queue.results.copy(), selections=locks)
    deliver_package(queue, "combined", upstream, provenance)
    if args.commit_results:
        commit_results(queue)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["source", "cache", "fit", "test", "score", "audit", "threshold", "report", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    guard_writes()
    if args.worker:
        return worker(args.worker)
    require(not args.commit_results or args.stage in ("all", "report"), "no package for this stage")
    ops, audit, archive = paths()
    require(git("branch", "--show-current") == BRANCH and git("merge-base", BASE, "HEAD") == BASE,
            "wrong worktree or baseline")
    for path in (ops, audit):
        check_mount(path)
        require(path.resolve() == path, path)
        path.mkdir(parents=True, exist_ok=True)
    if args.stop:
        require((ops/"protocol.json").exists(), "no batch")
        (ops/"STOP").touch()
        return 0
    if args.detach:
        token = uuid4().hex
        log = ops/f"launch-{token}.log"
        args_list = [a for a in sys.argv[1:] if a != "--detach"]
        env = environment(ops/"temp"/token, 1, "")
        env.pop("CUDA_VISIBLE_DEVICES")
        with log.open("xb") as stream:
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", __package__, *args_list],
                                    env=env, cwd=code_root(), stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        print(f"launcher pid={proc.pid} log={log} status={ops/'status.json'}")
        return 0
    with (ops/"controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = dict(batch=BATCH, protocol=VERSION, branch=BRANCH, code=str(code_root()), tmp=str(tmp_root()), plan=plan())
        marker = ops/"protocol.json"
        if marker.exists():
            require(args.resume, "existing batch requires --resume")
            unseal(marker, contract)
        else:
            require(not any(audit.iterdir()) and not (ops/"active.json").exists(), "missing batch contract")
            seal(marker, contract)
        if args.resume and (ops/"STOP").exists():
            os.rename(ops/"STOP", ops/("STOP."+uuid4().hex))
        need_gib = 1400 if args.stage in ("all", "cache") else (550 if args.stage == "test" else 100)
        require(shutil.disk_usage(ops).free >= need_gib*GIB and shutil.disk_usage(archive.parent).free >= 4*GIB,
                "insufficient CPU2 or checkout space")
        session = ops/"sessions"/uuid4().hex
        write(session/"plan.json", plan())
        queue = Queue(session)
        write(session/"launch.json", dict(**queue.owner, args=vars(args), implementation=queue.codes,
              commit=git("rev-parse", "HEAD"), mapping=mapping(), budget=queue.budget, cpus=queue.cpus))
        try:
            pipeline(queue, args)
        except InterruptedError:
            queue.beat("stopped")
            return 3
        except Exception as exc:
            queue.blocked["controller"] = repr(exc)
            queue.beat("blocked")
            raise
        incomplete = queue.blocked or any(v["status"] == "partial" for v in queue.packages.values())
        queue.beat("partial" if incomplete else "complete")
        return 2 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
