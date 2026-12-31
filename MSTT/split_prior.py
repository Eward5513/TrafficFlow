"""Fixed GPU4 p5_p15 split-prior controller. Run from this worktree only."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback

import psutil

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from .reconstruction import dispatch, plan as planning
from .reconstruction.protocol import (BATCH, MODULE, NEW, OLD, control, immutable, product, snapshot_root)


def configure():
    planning.environment()
    temp = rt.begin_task(BATCH)/"cache"
    for key in ("XDG_CACHE_HOME","CUDA_CACHE_PATH","TORCH_HOME","TRITON_CACHE_DIR","MPLCONFIGDIR",
                "NUMBA_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","TRAFFICFLOW_VALIDATION_CACHE","MSTT_SPLIT_WINDOWS"):
        os.environ[key] = str(temp/key)
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def local():
    return rt.scheduler_dir(MODULE)/BATCH


def heartbeat(stop):
    worker = dispatch.identity(os.getpid())
    while not stop.is_set():
        record(local()/"heartbeat.json",dict(controller=worker, time=idx.timestamp(),batch=BATCH))
        stop.wait(20)


def stage(plan,name,fn):
    path = control()/"stages"/(name+".json")
    if path.exists():
        require(read(path)["plan"]==identifier(plan),name)
        return
    from .reconstruction.transfer import register
    require(planning.environment()==plan["environment"],name)
    record(control()/"current.json",dict(stage=name,started=idx.timestamp(),code=idx.head()))
    print(idx.timestamp(),name,flush=True)
    register(plan,"progress",f"{name} 进行中")
    fn()
    immutable(path,dict(plan=identifier(plan),time=idx.timestamp(),code=idx.head()))
    register(plan,"progress",f"{name} 完成")


def parallel(plan,fn):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fn,plan["cases"].values()))
    return dict(zip(plan["cases"],results))


def prepare(plan):
    from .reconstruction import bundle, data, panels
    from .reconstruction.transfer import register
    immutable(product(plan,"validation")/"plan.json",plan)

    def one(case):
        key = case["key"]
        root = panels.area(plan,case,"validation")
        info_path = root/"data.json"
        if not info_path.exists():
            print("checking training and validation",key,flush=True)
            immutable(info_path,data.prepare(case))
        info = read(info_path)
        parent = read(planning.parent_file(plan,"validation",Path(key)/"data.json"))
        changed = [k for k in info.keys() | parent if info.get(k)!=parent.get(k)]
        require(not changed, ("parent data mismatch",key,changed))
        print("qualifying",key,info["fit_id"],flush=True)
        bundle.snapshots(plan,case,info,reuse_only=True)
        for role in OLD:
            job = case["jobs"][role]
            source = root/"sources"/(role+".json")
            proof = read(source)
            require(proof["initialization"]==job["origin"]["initialization"] and
                    proof["checkpoint"]==job["checkpoint_pin"] and proof["receipt"]["sha256"]==job["receipt_pin"],job)
            register(plan,"reuse_"+job["run_id"],
                     f'main {job["origin"]["code"]} · 只读 · {source.relative_to(ar.cpu_root())}',
                     receipt=proof["receipt"],runs=job["result_rel"])
        for role in NEW:
            delivery.remember_run(case["jobs"][role]["result_rel"])
        return info
    data.compare_inputs(plan,parallel(plan,one))


def pretest(plan):
    from .reconstruction import bundle, data, panels, transfer
    panels.closed(plan)
    def one(case):
        info = panels.metadata(plan,case)
        data.verify_inputs(case,info)
        bundle.snapshots(plan,case,info,verify_only=True)
        root = panels.area(plan,case,"validation")
        for role in NEW:
            transfer.accepted(plan,case,role)
        for mode in ("reuse","new","replay"):
            panels.isolation(plan,case,mode)
        panels.calibrate(plan,case)
        panels.evaluate(plan,case,"replay")
        return info
    data.compare_inputs(plan,parallel(plan,one))
    for name in ("seal","validation"):
        transfer.archive(plan,name)


def open_once(plan):
    from .reconstruction import bundle, transfer
    path = product(plan,"test")/"opening.json"
    if not path.exists():
        require(not (control()/"exposed.json").exists(), "opening lost, never re-open")
        for stage_name in ("seal","validation"):
            receipt = read(control()/(stage_name+"_archive.json"))
            require(ar.verify(receipt)==product(plan,stage_name),stage_name)
        for case in plan["cases"].values():
            for role in NEW:
                transfer.accepted(plan,case,role)
        body = bundle.opening_body(plan)
        require(len(body["cases"])==4, "incomplete opening")
        immutable(path,body)
    digest = bundle.verify_opening(plan)
    immutable(control()/"exposed.json",read(path))
    print("opening",path,digest,flush=True)


def workflow(plan):
    from .reconstruction import bundle, panels, report, transfer
    def gpu(phase):
        stage(plan,phase,lambda:dispatch.dispatch(plan,phase))

    stage(plan,"prepare",lambda:prepare(plan))
    gpu("reuse")
    immutable(control()/"reused.json",{k:sha(product(plan,"validation")/k/"reuse_verified.json") for k in plan["cases"]})
    gpu("train")
    immutable(control()/"trained.json",{j["run_id"]:sha(control()/"ready"/(j["run_id"]+".json"))
                                      for c in plan["cases"].values() for j in c["jobs"].values() if j["train"]})
    stage(plan,"bind",lambda:parallel(plan,lambda c:bundle.snapshots(plan,c,panels.metadata(plan,c))))
    gpu("new")
    stage(plan,"calibrate",lambda:parallel(plan,lambda c:panels.calibrate(plan,c)))
    gpu("replay")
    stage(plan,"verify",lambda:pretest(plan))
    stage(plan,"opening",lambda:open_once(plan))
    bundle.verify_opening(plan)
    gpu("finish")
    gpu("predictions")
    stage(plan,"test",lambda:report.summarize(plan))
    stage(plan,"archive",lambda:transfer.archive(plan,"test"))
    check(plan)
    receipt = read(control()/"test_archive.json")
    transfer.register(plan,"test","A 的 s42 复现及 16 格审计通过 · "+receipt["sha256"],
                      receipt=receipt,report=report.render(plan).encode())
    transfer.register(plan,"progress","全部终评、封存与原件验收通过，运行记录见 "+str(snapshot_root(plan).relative_to(ar.cpu_root())))
    immutable(control()/"delivery.json",dict(report=sha(dr.code_root()/transfer.report_path(plan)),
              plan=identifier(plan),test=receipt,dispatch=dispatch.audit(plan)))


def check(plan):
    from .reconstruction import bundle, transfer, roles
    planning.environment()
    bundle.verify_opening(plan)
    audit = dispatch.audit(plan)
    require(audit==read(product(plan,"test")/"dispatch.json"),"dispatch ledger changed")
    for name in ("seal","validation","test"):
        require(ar.verify(read(control()/(name+"_archive.json")))==product(plan,name),name)
    def one(case):
        for role,job in case["jobs"].items():
            if role in NEW:
                transfer.accepted(plan,case,role)
                receipt = read(transfer.published(plan,case,role))
                status = rt.read_publish_status(job["run_id"])
                require(status["phase"]=="published" and status["training_archive"]==receipt and
                        status["experiment_index"]=="written",job)
                require(ar.verify(receipt)==rt.official_result(job["result_rel"]),job)
                roles.verify_published(plan,case,read(product(plan,"validation")/case["key"]/"data.json"),role,receipt)
            else:
                roles.receipt_for(job)
    parallel(plan,one)


def close(plan,commit):
    from .reconstruction import delivery as final, transfer
    require(commit and idx.head()==commit and not dispatch.active(dispatch.state_now()), "delivery HEAD or workers")
    report = transfer.report_path(plan)
    final.committed(plan,commit)
    check(plan)
    root = snapshot_root(plan)
    journal = control()
    receipt = ar.archive(journal,(root/"controller").relative_to(ar.cpu_root()),
                         dict(plan=identifier(plan),commit=commit,batch=BATCH))
    require(ar.verify(receipt)==root/"controller",receipt)
    # Native scratch trees consist solely of this task's result and library caches.
    # Preserve the small recovery journal and the archived audit, snapshot and run trees.
    for case in plan["cases"].values():
        for role in NEW:
            job = case["jobs"][role]
            path = rt.task_dir(job["run_id"])
            require(planning.environment()==plan["environment"],path)
            if path.exists():
                src = rt.working_result(job["run_id"],job["result_rel"])
                require(read(src/"owner.json")==dict(plan=identifier(plan),job=job)
                        and ar.snapshot(src)==ar.snapshot(rt.official_result(job["result_rel"]))
                        and all(not p.is_symlink() and (p.is_dir() or p.is_relative_to(src) or
                                p.is_relative_to(path/"cache")) for p in path.rglob("*")),path)
                require(planning.environment()==plan["environment"],path)
                rt.cleanup_task(job["run_id"])
            require(planning.environment()==plan["environment"] and not path.exists(),path)
            status = rt.read_publish_status(job["run_id"])
            if status.get("cleanup")!="done":
                rt._write_status(job["run_id"],dict(status,cleanup="done"))
            require(rt.read_publish_status(job["run_id"])["cleanup"]=="done",job["run_id"])
    cache = journal.parent/"cache"
    if cache.exists():
        require(planning.environment()==plan["environment"] and cache.resolve()==rt.task_dir(BATCH)/"cache"
                and not dispatch.active(dispatch.state_now()) and not any(p.is_symlink() for p in cache.rglob("*")),cache)
        shutil.rmtree(cache)
    require(planning.environment()==plan["environment"] and not cache.exists(),cache)
    immutable(root/"closed.json",dict(commit=commit,plan=identifier(plan),archive=receipt,dispatch=dispatch.audit(plan),
                                      cleanup="native runs and batch caches",report=report,
                                      review=sha(journal/"reviewed.json"),report_sha256=sha(dr.code_root()/report)))
    print("closed",root/"closed.json",receipt,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("run","resume","status","review","close","worker"))
    parser.add_argument("extra",nargs="*")
    args = parser.parse_args()
    require(os.environ["TRAFFICFLOW_BATCH_ID"]==BATCH,BATCH)
    if args.mode=="status":
        state = dispatch.state_now()
        print(json.dumps(dict(batch=BATCH,active=dispatch.active(state),done=state["done"],
                              accepted=state["accepted"],first_exit=state.get("first_exit"),
                              stage=read(control()/"current.json"),heartbeat=read(local()/"heartbeat.json")),indent=2))
        return 0
    if args.mode=="worker":
        token,fd,lease = args.extra
        return dispatch.worker(token,int(fd),int(lease))
    planning.environment()
    path = local()/"controller.lock"
    path.parent.mkdir(parents=True,exist_ok=True)
    handle = dispatch.acquire(path,create=True)
    require(handle is not None,"batch controller active")
    with handle:
        if args.mode=="close":
            configure()
            close(planning.load(),*args.extra)
            return 0
        if args.mode=="review":
            from .reconstruction.delivery import review
            plan = planning.load()
            require(not (snapshot_root(plan)/"closed.json").exists(),"already delivered")
            configure()
            review(plan)
            return 0
        require(not (control()/"delivery.json").exists(), "delivery ready, use review or close")
        configure()
        stop = threading.Event()
        thread = threading.Thread(target=heartbeat,args=(stop,),daemon=True)
        thread.start()
        plan = None
        try:
            require(shutil.disk_usage(control().parent).free>150*2**30 and
                    psutil.virtual_memory().available>64*2**30,"CPU2 or GPU4 headroom")
            plan = planning.freeze(args.mode,dispatch.grants())
            require(not (snapshot_root(plan)/"closed.json").exists(),"already delivered")
            print(json.dumps({k:v for k,v in plan.items() if k!="files"},ensure_ascii=False),flush=True)
            for case in plan["cases"].values():
                print(case["key"],[(r,j["train"],j["run_id"]) for r,j in case["jobs"].items()],flush=True)
            immutable(snapshot_root(plan)/"plan.json",plan)
            record(control()/"launches"/(str(time.time_ns())+".json"),dict(time=idx.timestamp(),code=idx.head(),
                   argv=sys.argv,process=dispatch.identity(os.getpid()),free=shutil.disk_usage(control()).free,
                   memory=psutil.virtual_memory().available,mode=args.mode))
            workflow(plan)
            print("DELIVERY READY",idx.timestamp(),flush=True)
        except BaseException as exc:
            detail = traceback.format_exc()
            print(detail,flush=True)
            planning.environment()
            record(control()/"failures"/(str(time.time_ns())+".json"),dict(code=idx.head(),time=idx.timestamp(),trace=detail))
            if plan is not None:
                from .reconstruction.transfer import register
                register(plan,"progress","保留现场与恢复点",failure=str(exc)[:280])
            raise
        finally:
            stop.set()
            thread.join()
    return 0


if __name__=="__main__":
    sys.exit(main())
