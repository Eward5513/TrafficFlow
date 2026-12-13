"""GPU4 entry point. Every phase drains before the next phase is admitted."""
import argparse
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

from data_root import code_root, tmp_root
from MSTT.afr_runtime import GIB, check_mount, guard_writes
from ..delivery import PART, deliver, verify_archive
from ..frozen.store import KEYS, checked, ref, seal, tag, unseal
from ..protocol import digest, read, require, write
from .design import BASE, BATCH, BRANCH, STAGES, VERSION, git, inventory, mapping, paths, plan
from .scheduler import Queue, verify_files, worker


def deliver_package(queue, package, upstream, provenance):
    request = dict(upstream=upstream, errors=queue.blocked.copy(), provenance=provenance)
    results = queue.stage("report", {package: request}, True)
    require(package in results, f"{package} report failed: {queue.blocked}")
    r = results[package]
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
            git("commit", "--only", "-m", f"docs(audit): archive {status} GPU4 AFR v4 {record.stem}", "--", *names)
        commit = git("log", "-1", "--format=%H", "--", *names)
        require(commit and not git("diff", "HEAD", "--", *names), "uncommitted artifacts")
        result = dict(status="committed", commit=commit)
    except Exception as exc:
        reason = exc.output if isinstance(exc, subprocess.CalledProcessError) else repr(exc)
        result = dict(status="commit_blocked", reason=reason)
        queue.blocked["commit_blocked"] = reason
    write(record, dict(result, packages=queue.packages))
    write(queue.ops/"commit_status.json", result)


def paired(queue, sources):
    paired_sources = sources.copy()
    for k in KEYS:
        partner = "E"+k[1:]
        if k.startswith("C") and k in sources and partner in sources:
            def identity(key):
                ds = read(checked(sources[key]["files"]["dataset.json"]))
                return [(tag(b), b["target_sha"], b["observed_sha"], b["inputs"]["all_sp_c.npz"]["sha256"])
                        for b in ds["blocks"]]
            if identity(k) != identity(partner):
                for key in (k, partner):
                    queue.blocked["source/"+key] = "C/E alignment mismatch"
                    del paired_sources[key]
    return paired_sources


def pipeline(queue, args):
    provenance = dict(review=inventory(), mapping=mapping())
    selected = lambda stage: args.stage in ("all", stage)
    sources = paired(queue, queue.stage("source", {k: provenance for k in KEYS}, selected("source")))
    if args.stage == "source":
        return
    fits = queue.stage("fit", {k: dict(view=r["files"]["fit_view.json"], source_generation=r["generation"])
                               for k, r in sources.items()}, selected("fit"))
    choices = {k: r["files"]["selection_lock.json"] for k, r in fits.items()}
    path = queue.audit/"barriers"/(digest(choices)+".json")
    if not path.exists():
        write(path, choices)
    require(read(path) == choices, "global barrier conflict")
    barrier = ref(path)
    write(queue.session/"selection_barrier.json", barrier)
    if args.stage == "fit":
        return
    scoring = {}
    for key, choice in choices.items():
        if not any(s["best"] for s in read(checked(choice))["methods"].values()):
            queue.blocked["evaluate/"+key] = "no eligible snapshots"
            continue
        scoring[key] = dict(selection=choice, barrier=barrier, dataset=sources[key]["files"]["dataset.json"],
                            provenance=provenance)
    scores = queue.stage("evaluate", scoring, selected("evaluate"))
    upstream = dict(source=sources, fit=fits, evaluate=scores)
    deliver_package(queue, "main", upstream, provenance)
    if args.stage != "evaluate":
        tasks = {k: dict(decisions=r["files"]["decision_manifest.json"], metrics=r["files"]["classifier_metrics.csv"])
                 for k, r in scores.items()}
        upstream["threshold"] = queue.stage("threshold", tasks, selected("threshold"))
        deliver_package(queue, "combined", upstream, provenance)
    if args.commit_results:
        commit_results(queue)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--commit-results", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    guard_writes()
    if args.worker:
        return worker(args.worker)
    require(not args.commit_results or args.stage not in ("source", "fit"), "no package for this stage")
    ops, audit, archive = paths()
    require(git("branch", "--show-current") == BRANCH and git("merge-base", BASE, "HEAD") == BASE,
            "wrong worktree or baseline")
    for path in (ops, audit):
        check_mount(path)
        require(path.resolve() == path, path)
        path.mkdir(parents=True, exist_ok=True)
    with (ops/"controller.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = dict(batch=BATCH, protocol=VERSION, branch=BRANCH, code=str(code_root()), tmp=str(tmp_root()))
        marker = ops/"protocol.json"
        if marker.exists():
            require(args.resume, "existing batch requires --resume")
            unseal(marker, contract)
        else:
            require(not any(audit.iterdir()) and not (ops/"active.json").exists(), "missing batch contract")
            seal(marker, contract)
        require(shutil.disk_usage(ops).free >= 64*GIB and shutil.disk_usage(archive.parent).free >= 4*GIB,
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
