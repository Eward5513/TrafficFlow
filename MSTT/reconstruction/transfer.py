"""Move authority to a verified training snapshot before releasing its local copy."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import time

import data_root as dr
import experiment_archive as ar
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from . import workspace
from .protocol import check_fields, control, immutable, product


# The scheduler and handoff pool share /proc/self/fd. A space walk must close
# its directory handles before the reader check, and stay out through unlink.
# This only coordinates controller threads. Run leases and external reader
# checks still protect each tree across processes.
LOCAL_TREE_LOCK = threading.RLock()


def receipt_dir(plan, job):
    return workspace.remote(plan)/"receipts"/job["run_id"]


def snapshot(plan, job):
    return ar.safe(workspace.remote(plan)/"training",job["result_rel"])


def staging(plan, job):
    if "storage" not in plan:
        return rt.working_result(job["run_id"],job["result_rel"])
    return ar.safe(ar.cpu_root(),Path(".trafficflow-finalize")/plan["batch"]/job["result_rel"])


def result(plan, job):
    official = rt.official_result(job["result_rel"])
    return official if official.exists() else staging(plan,job)


def binding(plan, case, job):
    return dict(batch=plan["batch"],generation=plan["generation"],plan=identifier(plan),
                case=case["key"],model_seed=case["model_seed"],sampling_seed=case["train_sampling_seed"],
                job=job,code=plan["code"],stage="weights_ready")


def resolve(plan, case, job, *, clean=True, full=False):
    """A selected local training run is never a fallback for a missing archive."""
    if "storage" not in plan:
        return rt.working_result(job["run_id"],job["result_rel"])
    folder = receipt_dir(plan,job)
    ready = read(folder/"accepted.json")
    require(ready["identity"]==binding(plan,case,job), job)
    receipt = ready["receipt"]
    dest = snapshot(plan,job)
    cpu = ar.cpu_root()
    marker = ar.safe(cpu,receipt["receipt"])
    require(dest == cpu/receipt["path"] and sha(marker)==receipt["sha256"]
            and read(marker)["identity"]==ready["identity"]
            and sha(dest/"selection.json")==ready["selection"], job["run_id"])
    if full:
        require(ar.verify(receipt)==dest, dest)
    if clean:
        ack = read(folder/"released.json")
        require(ack["accepted"]==sha(folder/"accepted.json") and ack["run_id"]==job["run_id"]
                and ack["bytes"]==receipt["bytes"] and not rt.working_result(
                    job["run_id"],job["result_rel"]).exists(), "local model not released")
    return dest


def check_training(root, plan, case, info, job):
    from . import roles
    check_fields(read(root/"owner.json"),dict(plan=identifier(plan), job=job),root)
    check_fields(read(root/"run_metadata.json"),dict(status="weights_ready",run_id=job["run_id"],
                 epochs_in_history=100,parameter_count=699464,model_seed=42,
                 train_sampling_seed=case["train_sampling_seed"],data_file_sha256=info["train_sha"]), root)
    monitor = read(root/"monitoring/summary.json")
    check_fields(monitor,dict(status="weights_ready",run_id=job["run_id"],health_epochs=list(range(100)),
                 associations_written=False), root)
    with (root/"monitoring/health.jsonl").open(encoding="utf-8") as stream:
        require([json.loads(line)["epoch_index"] for line in stream if line.strip()]==list(range(100)),root)
    first = read(root/"time_first_step.json")
    require(first["optimizer_step_completed"] and first["gpu_uuid"] in plan["storage"]["devices"]
            and all(r["max_abs_update"]>0 for r in first["tables"].values())
            and first["tables"].keys()=={"tod","jointhour"}, root)
    require(read(root/"gate_first_step.json")["gradient_norm"]>0, root)
    check_fields(read(root/"optimizer.json"),dict(total=699464,optimizer="AdamW"),root)
    require((root/"time_tables_init.npz").is_file() and (root/"input_normalization.json").is_file()
            and (root/"monitoring/manifest.json").is_file(), "missing initialization or monitoring evidence")
    require(not any((root/k).exists() for k in ("predictions","_capture","by_loss","test_metrics.json",
            "archive_acceptance.json","monitoring/associations/summary.json")), "premature finalization")
    provenance,_ = roles.qualify(case,info,job["role"],source=root)
    return provenance["selection"]


def interrupted_lags(plan, task, local, name):
    """Recognize an abandoned atomic lag-table write only at a documented worker retreat."""
    from MSTT.update_monitor import LAG_FIELDS, MOMENT_LAGS_CSV
    from .devices import RETRY

    require(re.fullmatch(r"monitoring/\."+re.escape(MOMENT_LAGS_CSV)+r"\.[a-z0-9_]{8}",name),
            f"unknown {task['name']} file {name}")
    path = ar.safe(local,name)
    st = path.stat()
    require(stat.S_IMODE(st.st_mode)==0o600 and st.st_ctime_ns==st.st_mtime_ns,path)
    state = control(plan["batch"])
    run = plan["cases"][task["case"]]["jobs"][task["role"]]["run_id"]
    matches = []
    for prior in read(state/"dispatch.json")["exits"]:
        if not (prior["name"]==task["name"] and prior["signature"]==task["signature"]
                and prior["exit"]==RETRY and prior["retreated"] and prior["ran"]
                and prior["submitted"]<=st.st_mtime<=prior["ended"]):
            continue
        folder = state/"workers"/ar.component(prior["attempt"])
        started = read(folder/"started.json")
        exit_record = read(folder/"retreat.json")
        check_fields(started,{k:prior[k] for k in ("name","attempt","process","uuid")},folder)
        log = local/"worker_logs"/ar.component(prior["log"])
        require(started["forward"]<=st.st_mtime and abs(exit_record["time"]-st.st_mtime)<=2
                and log.is_file(),path)
        text = log.read_text(encoding="utf-8")
        # An attempt can retreat in its very first epoch. Its own restore point
        # still identifies the uncommitted epoch, even without an epoch summary.
        resumed = re.findall(r"^\[MSTT\] resume (.+) at epoch (\d+)$",text,re.M)
        require(len(resumed)==text.count("[MSTT] resume ")<=1,log)
        start = 0
        if resumed:
            checkpoint,index = resumed[0]
            require(checkpoint==str(local/"last_checkpoint.pt"),log)
            start = int(index)
        epochs = [int(n) for n in re.findall(r"^\[MSTT\] .*?\bepoch=(\d+) ",text,re.M)]
        active_epoch = start+len(epochs)
        require(0<=start<=active_epoch<100 and epochs==list(range(start,active_epoch))
                and "[MSTT] first_step loss=" in text,log)
        matches.append(dict(attempt=prior["attempt"],reason=exit_record["reason"],
                            retreat=sha(folder/"retreat.json"),time=exit_record["time"],
                            resumed_at=start if resumed else None,active_epoch_index=active_epoch,
                            logged_epoch_index=epochs[-1] if epochs else None))
    require(len(matches)==1,f"unattributed monitoring write {path}")
    # The interrupted epoch may have different process-local counters and rounding on replay.
    # Require the same ordered keys throughout and byte-equivalent fields for every earlier epoch.
    target = local/"monitoring"/MOMENT_LAGS_CSV
    with path.open(encoding="utf-8",newline="") as saved, target.open(encoding="utf-8",newline="") as completed:
        rows, final = csv.reader(saved,strict=True),csv.reader(completed,strict=True)
        require(next(rows,None)==next(final,None)==list(LAG_FIELDS),path)
        keys = LAG_FIELDS.index("optimizer_step_no")
        epoch = LAG_FIELDS.index("epoch_index")
        count, last, first_change = 0,-1,None
        for row in rows:
            current = next(final,None)
            require(current and len(row)==len(current)==len(LAG_FIELDS) and row[0]==run
                    and row[:keys]==current[:keys] and last<=int(row[epoch])<100,path)
            last = int(row[epoch])
            if row!=current and first_change is None:
                first_change = last
            count += 1
        require(count and last<=matches[0]["active_epoch_index"] and
                (first_change is None or first_change==last==matches[0]["active_epoch_index"]),path)
    return dict(**matches[0],rows=count,last_epoch_index=last,sha256=sha(path),bytes=st.st_size)


def inventory(plan, local, task, logs):
    """Reject foreign files even on the first attempt, before certifying a snapshot."""
    from MSTT import update_monitor
    expected = {"owner.json", "initialization.json", "optimizer.json", "input_normalization.json",
                "adaptive_initial_spectrum.json", "config_diff_vs_reference.json", "resolved_config.json",
                "time_tables_init.npz", "gate_first_step.json", "time_first_step.json", "run_metadata.json",
                "training_finished.json", "training_history.csv", "training_history.json", "training_log.jsonl",
                "best_checkpoint.pt", "best_by_loss_checkpoint.pt", "last_checkpoint.pt",
                "committed_epoch.json", "selection.json"}
    monitor = {"manifest.json", "summary.json", "health.jsonl", "mechanisms.jsonl", "module_stats.jsonl",
               "steps.jsonl", "ffn_capacity.jsonl", "model_input_audit.json",
               update_monitor.UPDATE_SAMPLES_JSONL, update_monitor.UPDATE_SAMPLES_CSV,
               update_monitor.UPDATE_MODULES_CSV, update_monitor.UPDATE_SEGMENTS_CSV,
               update_monitor.MOMENT_LAGS_JSONL, update_monitor.MOMENT_LAGS_CSV,
               update_monitor.MOMENT_LAG_GROUPS_CSV}
    allowed = expected | {"monitoring/"+f for f in monitor} | {"worker_logs/"+p.name for p in logs}
    names = private_tree(local)
    interrupted = {}
    for name in sorted(names.keys()-allowed):
        if not re.fullmatch(r"monitoring/channels/epoch_\d{3}\.npz",name):
            interrupted[name] = interrupted_lags(plan,task,local,name)
    for directory,_,_ in os.walk(local):
        require(str(Path(directory).relative_to(local)) in (".","monitoring","monitoring/channels","worker_logs"),
                f"unknown role directory {directory}")
    return names,interrupted


def private_tree(base, *, allow_empty=False):
    """Reject links, other devices, nested mounts, unreadable paths and active local readers."""
    work = rt.private_batch()
    require(base.is_relative_to(work) and base.resolve()==base and base.is_dir(), base)
    for path in [base,*base.parents]:
        require(path.stat().st_dev==work.stat().st_dev and path.stat().st_uid==os.getuid()
                and not path.is_symlink(),path)
        if path==work:
            break
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        require(not Path(line.split()[4].replace("\\040"," ")).is_relative_to(base), "nested mount")
    entries = {}
    def fail(exc):
        raise exc
    for parent, dirs, files in os.walk(base,onerror=fail):
        for name in dirs+files:
            path = Path(parent)/ar.component(name)
            s = path.lstat()
            require(s.st_uid==os.getuid() and s.st_dev==work.stat().st_dev and
                    (stat.S_ISDIR(s.st_mode) or (stat.S_ISREG(s.st_mode) and s.st_nlink==1)),path)
            if stat.S_ISREG(s.st_mode):
                entries[str(path.relative_to(base))] = (s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    require(entries or allow_empty, base)
    with LOCAL_TREE_LOCK:
        _check_readers(base, work)
    return entries


def _check_readers(base, work):
    prefix = str(base)+"/"
    for pid in Path("/proc").glob("[0-9]*"):
        try:
            if pid.stat().st_uid != os.getuid():
                continue
            for fd in (pid/"fd").iterdir():
                try:
                    target = os.readlink(fd)
                except FileNotFoundError:
                    continue
                if (base==work and pid.name==str(os.getpid()) and
                        target==str(work/"control/controller.lock")):
                    continue
                require(not target.startswith(prefix) and target != str(base), f"live reader {fd} in {base}: {target}")
            with (pid/"maps").open() as mappings:
                require(not any(prefix in line for line in mappings), f"mapped files in {pid}")
        except (ProcessLookupError,FileNotFoundError):
            continue
        except PermissionError:
            # Other same-uid non-dumpable services cannot be inspected via /proc.
            # All actual workers must additionally release their inherited lease.
            continue


def release_files(base, files, local):
    """Only unlink checked files from the pinned local tree, including after an interrupted release."""
    entries = private_tree(base,allow_empty=True)
    require(entries.keys() <= files.keys() and entries.keys() <= local.keys(), "unknown local files")
    for name, s in entries.items():
        p = ar.safe(base,name)
        require(list(s)==list(local[name]) and s[1]==files[name]["bytes"] and sha(p)==files[name]["sha256"],p)
    with LOCAL_TREE_LOCK:
        require(entries==private_tree(base,allow_empty=True), "local files changed before cleanup")
        for name, s in entries.items():
            p = ar.safe(base,name)
            st = p.lstat()
            require((st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)==s and
                    st.st_dev==rt.private_batch().stat().st_dev, p)
            p.unlink()
        for directory, _, _ in os.walk(base,topdown=False):
            Path(directory).rmdir()


def pending(plan, task):
    """Reconcile a worker that died between selecting the winners and notifying its parent."""
    from .roles import work
    job = plan["cases"][task["case"]]["jobs"][task["role"]]
    local = work(job)
    directory = receipt_dir(plan,job)
    marker = control(plan["batch"])/"pending"/(job["run_id"]+".json")
    selected = local/"selection.json"
    if not marker.exists() and not selected.exists() and not (directory/"accepted.json").exists():
        require(not snapshot(plan,job).exists(), "unresolved snapshot, refusing to retrain")
        return False
    if not marker.exists():
        if (directory/"accepted.json").exists():
            ready = read(directory/"accepted.json")
            selection, ended = ready["selection"],ready["finished"]
        else:
            selection, ended = sha(selected),selected.stat().st_mtime
        immutable(marker,dict(task=task["name"],signature=task["signature"],selection=selection,finished=ended))
    check_fields(read(marker),dict(task=task["name"],signature=task["signature"]),marker)
    return True


def handoff(plan, task):
    from . import delivery, panels, roles, scheduler
    case = plan["cases"][task["case"]]
    info = panels.metadata(plan,case)
    job = case["jobs"][task["role"]]
    run = job["run_id"]
    state = control(plan["batch"])
    with ar.locked(state/"run-locks"/run):
        workspace.check(plan)
        require(pending(plan,task), "not selected")
        ticket = read(state/"pending"/(run+".json"))
        local, dest = roles.work(job),snapshot(plan,job)
        require(local==rt.private_batch()/"tasks"/run/job["result_rel"], "unexpected local model path")
        directory = receipt_dir(plan,job)
        accepted, released = directory/"accepted.json",directory/"released.json"
        if not accepted.exists():
            require(sha(local/"selection.json")==ticket["selection"],run)
            # Include logs of every closed attempt, even one interrupted before its exit record.
            logs = list(scheduler.log_root(plan["batch"]).glob(task["name"]+"_*.log"))
            for log in logs:
                require(re.fullmatch(re.escape(task["name"])+r"_[a-f0-9]{32}\.log",log.name),log)
                require(log.is_file() and not log.is_symlink(),log)
                copy = local/"worker_logs"/log.name
                if not copy.exists():
                    ar.atomic(copy,log.read_bytes())
                require(sha(copy)==sha(log),copy)
            require(any((local/"worker_logs").glob("*.log")), "missing worker log")
            initial,interrupted = inventory(plan,local,task,logs)
            winners = check_training(local,plan,case,info,job)
            identity = binding(plan,case,job)
            workspace.check(plan)
            receipt = delivery.retry(ar.archive, local, dest.relative_to(ar.cpu_root()), identity)
            require(ar.verify(receipt)==dest and initial==private_tree(local), "training source changed")
            require(check_training(dest,plan,case,info,job)==winners,"CPU2 selection mismatch")
            immutable(accepted,dict(identity=identity,receipt=receipt,selection=ticket["selection"],
                      finished=ticket["finished"],verified=time.time(),local=str(local),members=initial,
                      winners=winners["winners"],interrupted_writes=interrupted))
        ready = read(accepted)
        require(ready["selection"]==ticket["selection"] and ready["local"]==str(local), "wrong receipt")
        source = resolve(plan,case,job,clean=False,full=True)
        selection = check_training(source,plan,case,info,job)
        require(selection["winners"]==ready["winners"],run)
        authority = dict(path=str(source),accepted=sha(accepted))
        immutable(state/"sources"/(run+".json"),authority)
        files = read(ar.cpu_root()/ready["receipt"]["receipt"])["files"]
        for name,entry in ready.get("interrupted_writes",{}).items():
            require(files[name]=={k:entry[k] for k in ("sha256","bytes")},name)
        require(ready["members"].keys()==files.keys() and len(files)==ready["receipt"]["files"]
                and sum(v["bytes"] for v in files.values())==ready["receipt"]["bytes"], "receipt size")
        if not released.exists():
            workspace.check(plan)
            require(read(accepted)==ready and sha(accepted)==authority["accepted"], "changed acceptance")
            if local.exists():
                release_files(local,files,ready["members"])
            immutable(released,dict(**authority,run_id=run,bytes=ready["receipt"]["bytes"],
                      released=time.time(),free=shutil.disk_usage(rt.private_batch()).free))
        require(resolve(plan,case,job)==source,run)
        ack = read(released)
        immutable(state/"released"/(run+".json"),ack)
        delivery.update(plan,"snapshot_"+run,receipt=ready["receipt"],
                        detail=f"{run} · 已验收并释放 {ack['bytes']} 字节 · {released.relative_to(ar.cpu_root())}")
        immutable(state/"done"/(task["name"]+".json"),scheduler._completion(plan,task))
        print("released",run,ack["bytes"],ack["released"]-ready["finished"],flush=True)


def verify_all(plan):
    from . import panels
    expected = set()
    initialization = {}
    state = control(plan["batch"])
    for case in plan["cases"].values():
        info = panels.metadata(plan,case)
        for job in case["jobs"].values():
            run = job["run_id"]
            expected.add(run)
            root = resolve(plan,case,job,full=True)
            check_training(root,plan,case,info,job)
            if "setting" in case:
                parameters = read(root/"initialization.json")["parameters"]
                require(initialization.setdefault("parameters", parameters) == parameters,
                        f"independent m42 initialization differs at {run}")
                spec = read(root/"resolved_config.json")["model_config"]
                require(spec["observation_mode"] == ("prior" if job["role"] == "R" else "full"), run)
                signature = {k:v for k,v in spec.items() if k != "observation_mode"}
                require(initialization.setdefault("signature", signature) == signature, f"model signature {run}")
            require(read(state/"released"/(run+".json"))==read(receipt_dir(plan,job)/"released.json"),run)
    require(len(expected)==plan["counts"]["train"] and
            {p.stem for p in (state/"released").glob("*.json")}==expected==
            {p.name for p in (workspace.remote(plan)/"receipts").iterdir()}, "transfer coverage")


def start_finalization(plan,case,job):
    """Private copy on CPU2 with a canonical suffix, never linked to the frozen snapshot."""
    workspace.check(plan)
    root = staging(plan,job)
    if not root.exists():
        source = resolve(plan,case,job,full=True)
        require(not rt.official_result(job["result_rel"]).exists(), "already published")
        stage = root.with_name(root.name+".incoming")
        root.parent.mkdir(parents=True,exist_ok=True)
        require(root.parent.stat().st_dev==source.stat().st_dev and not stage.is_symlink(),root)
        files = ar.snapshot(source)
        for name,entry in files.items():
            path = ar.safe(stage,name)
            if not path.exists():
                ar.atomic(path, (source/name).read_bytes())
            require(sha(path)==entry["sha256"], path)
        require(ar.snapshot(stage)==files and not root.exists(),stage)
        stage.rename(root)
    return root


def retire(batch,commit):
    """Post-commit handoff of the stopped controller. Never delete an unverified workspace."""
    import fcntl
    import experiment_index as idx
    work = rt.private_batch()
    require(work is not None and work.name==batch and work.parent.name=="trafficflow-main_exp", batch)
    cpu = ar.cpu_root()
    base = ar.safe(cpu,Path(".trafficflow-snapshots")/batch)
    identity = read(base/"identity.json")
    remote = ar.safe(base,identity["generation"])
    plan = read(remote/"plan.json")
    require(identifier(plan)==identity["plan"] and plan["batch"]==batch, "foreign retirement")
    workspace.check(plan)
    marker = base/"retiring.json"
    with ar.locked(base/"retirement.lock"):
        lock_path = work/"control/controller.lock"
        if not marker.exists():
            require(lock_path.is_file(),lock_path)
        with (lock_path.open("rb") if lock_path.exists() else open(os.devnull,"rb")) as lock:
            if lock_path.exists():
                fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not marker.exists():
                state = work/"control"
                require(not read(state/"dispatch.json")["active"] and read(state/"plan.json")==plan,
                        "unfinished or foreign queue")
                complete = read(state/"complete.json")
                require(idx.head()==commit and idx.ref()==plan["branch"],commit)
                idx.git("merge-base","--is-ancestor",plan["code"],commit)
                paths = {str(idx.INDEX),*complete["reports"]}
                require(set(idx.git("diff-tree","--no-commit-id","--name-only","-r",commit).decode().splitlines())==paths,
                        "delivery commit scope")
                for name in paths:
                    path = ar.safe(dr.code_root(),name)
                    require(idx.blob_at(commit,name)==path.read_bytes(),path)
                    if name!=str(idx.INDEX):
                        require(sha(path)==complete["reports"][name],path)
                from .protocol import matrix
                from .workflow import jobs
                matrix(plan)
                runs = {j["run_id"] for c in plan["cases"].values() for j in c["jobs"].values() if j["train"]}
                published = {j["name"] for j in jobs(plan, "finish")}
                require(len(runs)==plan["counts"]["train"] and len(published)==plan["counts"]["finish"] and
                        {p.stem for p in (state/"released").glob("*.json")}==runs and
                        {p.stem for p in (state/"published").glob("*.json")}==published, "missing releases")
                for case in plan["cases"].values():
                    for job in case["jobs"].values():
                        resolve(plan,case,job)
                require(not any(work.rglob("*.pt")) and not any(work.rglob("*.npy")),"residual model or cache")
                members = private_tree(work)
                receipt = ar.archive(work,(remote/"controller").relative_to(cpu),
                                     dict(plan=identifier(plan),commit=commit,complete=complete))
                require(ar.verify(receipt)==remote/"controller" and members==private_tree(work),receipt)
                immutable(marker,dict(commit=commit,plan=identifier(plan),receipt=receipt,members=members))
            decision = read(marker)
            require(decision["commit"]==commit and decision["plan"]==identifier(plan),marker)
            receipt = decision["receipt"]
            require(ar.verify(receipt)==remote/"controller",receipt)
            workspace.check(plan)
            release_files(work,read(cpu/receipt["receipt"])["files"],decision["members"])
            ack = dict(batch=batch,commit=commit,controller=receipt,free=shutil.disk_usage(work.parent).free,
                       released=time.time())
            immutable(base/"retired.json",ack)
            return read(base/"retired.json")
