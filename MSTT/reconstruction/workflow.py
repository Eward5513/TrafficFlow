"""CPU barriers, durable dependencies and resumable production stages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
import traceback

import experiment_archive as ar
from experiment_archive import identifier, read, record, require, sha
from . import bundle, data, delivery, panels, roles, scheduler, storage, transfer, workspace
from .protocol import build_plan, control, immutable, load_plan, product, matrix


def jobs(plan, stage, target=None):
    opening = bundle.verify_opening(plan,plan["cases"][target] if target else None) if stage in ("finish","predictions") else None
    cases = plan["cases"] if not target else {target:plan["cases"][target]}
    for name,case in cases.items():
        folder = bundle.package(plan,case)
        digest = sha(panels.area(plan,case,"validation")/"data.json")
        if stage=="base":
            dependency = bundle.contents(folder,case)
        elif stage in ("finish","predictions"):
            dependency = opening
        elif stage=="replay":
            dependency = sha(folder/"manifest.json")
        else:
            dependency = plan["source"]
        for role in (case["jobs"] if stage in ("train","finish") else [None]):
            if role and not case["jobs"][role]["train"]:
                continue
            key = "_".join(filter(None,(stage,name,role)))
            yield dict(name=key,case=name,role=role,stage=stage,signature=identifier([key,digest,dependency]))


class Controller:
    def __init__(self, plan, lock, args):
        self.plan = plan
        self.batch = plan["batch"]
        self.root = control(self.batch)
        self.queue = scheduler.Queue(plan,lock,args.gpus,args.limit or len(args.gpus))
        self.cases = list(plan["cases"].values())
        self.stage = "prepared"

    def progress(self, stage, detail=""):
        self.stage = stage
        record(self.root/"progress.json",dict(stage=stage,detail=detail,time=time.time(),code=self.plan["code"]))
        delivery.update(self.plan,stage,detail=detail)
        print(stage,detail,flush=True)

    def gpu(self, stage):
        todo = list(jobs(self.plan,stage))
        self.progress(stage,f"计划 {len(todo)} 项，已有验收项按依赖摘要跳过")
        self.queue.run(todo)
        self.progress(stage,f"完成 {len(todo)} 项")

    def prepare(self):
        plan = self.plan
        self.progress("prepare",str(plan["counts"]))
        def inspect(case):
            root = panels.area(plan,case,"validation")
            sealed = (bundle.package(plan,case)/"manifest.json").is_file()
            require(sealed or not any((root/name).exists() for name in ("replay.json","verified.json")),
                    f"missing sealed manifest for {case['key']}")
            if sealed or (root/"data.json").exists():
                info = panels.metadata(plan,case)
                data.verify_inputs(case,info)
            else:
                info = data.prepare(case)
                immutable(root/"data.json",info)
            immutable(self.root/"inputs"/(case["key"]+".json"), dict(data=sha(root/"data.json")))
            for role, job in case["jobs"].items():
                if job["train"]:
                    from experiment_delivery import remember_run
                    remember_run(job["result_rel"])
                    continue
                provenance,_ = roles.qualify(case,info,role)
                source = root/"sources"/(role+".json")
                if sealed:
                    require(read(source) == provenance, f"changed role source {source}")
                else:
                    immutable(source,provenance)
                delivery.update(plan,"reuse_"+case["key"]+"_"+role,
                                detail=job["result_rel"]+" · "+provenance["receipt"]["receipt"]+
                                " · 主权重 "+provenance["checkpoint"])
            return case["key"],info
        records = {}
        with ThreadPoolExecutor(max_workers=8 if "storage" in plan else 1) as pool:
            tasks = [pool.submit(inspect,case) for case in self.cases]
            for task in tasks:
                if task.exception():
                    for future in tasks:
                        future.cancel()
                name,info = task.result()
                records[name] = info
                self.progress("prepare",name+" 训练统计、面板和指定来源已复核")
        if "storage" in plan:
            data.compare_inputs(plan,records)
        storage.check(plan)
        immutable(product(plan,"validation")/"plan.json",plan)

    def assemble(self):
        plan = self.plan
        panels.closed(plan)
        self.prepare()
        self.gpu("train")
        if "storage" in plan:
            transfer.verify_all(plan)
        self.progress("weights","独立核验选轮与可移植权重")
        for case in self.cases:
            bundle.snapshots(plan,case,panels.metadata(plan,case))
        self.gpu("base")
        self.progress("calibrate","仅使用验证面板与训练总和")
        for case in self.cases:
            panels.calibrate(plan,case)
        self.gpu("replay")
        self.progress("validate","回读封存包并复核验证值")
        for case in self.cases:
            if not (panels.area(plan,case,"validation")/"verified.json").exists():
                panels.evaluate(plan,case,"validation")

    def before_test(self):
        plan = self.plan
        panels.closed(plan)
        if not all((panels.area(plan,c,"validation")/"verified.json").is_file() for c in self.cases):
            self.assemble()
        # A job marker cannot stand in for source qualification or full on-disk verification.
        self.progress("accept_validation","开测前逐条件复查原件、来源、标定、回放和评分")
        data._digest_file.cache_clear()
        if "storage" in plan:
            transfer.verify_all(plan)
            data.compare_inputs(plan,{c["key"]:panels.metadata(plan,c) for c in self.cases})
        require(read(product(plan,"validation")/"plan.json") == plan, "changed archived plan")
        for stage in ("train","base","replay"):
            require(all(scheduler._done(plan,j) for j in jobs(plan,stage)), f"incomplete {stage}")
        for case in self.cases:
            root = panels.area(plan,case,"validation")
            require(read(self.root/"inputs"/(case["key"]+".json")) == dict(data=sha(root/"data.json")),
                    f"changed input record {root}")
            info = panels.metadata(plan,case)
            data.verify_inputs(case,info)
            bundle.snapshots(plan,case,info,verify_only=True)
            require(panels.accepted_validation(plan,case), f"validation incomplete {root}")
        accepted = bundle.opening_records(plan)
        storage.check(plan)
        for stage in ("seal","validation"):
            self.progress(stage)
            delivery.freeze(plan,stage)
        self.progress("opening","全部条件已独立验收")
        body = bundle.opening_body(plan)
        require(body["cases"] == accepted, "opening evidence changed during archival")
        immutable(product(plan,"test")/"opening.json",body)
        immutable(self.root/"exposed.json",body)

    def publish(self, job):
        case = self.plan["cases"][job["case"]]
        role = job["role"]
        path = self.root/"published"/(job["name"]+".json")
        if path.is_file():
            from .checkpoints import verify_selected
            archived = ar.verify(read(path))
            require(archived == ar.cpu_root()/case["jobs"][role]["result_rel"], "training receipt")
            verify_selected(archived,read(bundle.package(self.plan,case)/(role+".json")))
            roles.verify_published(self.plan,case,panels.metadata(self.plan,case),role,read(path))
            result = read(path)
        else:
            result = delivery.retry(roles.finish,self.plan,case,panels.metadata(self.plan,case),role,publish=True)
            immutable(path,result)
        if "storage" in self.plan:
            target = transfer.receipt_dir(self.plan,case["jobs"][role])/"published.json"
            if not target.exists():
                immutable(target,dict(time=time.time(),receipt=result))
            require(read(target)["receipt"]==result,"mismatched CPU2 publication")

    def finish(self, delivery_only):
        self.progress("finish","原生终评、逐运行发布与 CPU2 验收")
        todo = list(jobs(self.plan,"finish"))
        missing = [job for job in todo if not scheduler._done(self.plan,job)]
        require(not delivery_only or not missing,"native evaluation incomplete, resume the batch")
        with ThreadPoolExecutor(max_workers=3 if "storage" in self.plan else 1) as pool:
            publications = []
            def publish_now(job):
                publications.append(pool.submit(self.publish,job))
            for job in todo:
                if job not in missing:
                    publish_now(job)
            self.queue.run(missing,on_exit=publish_now)
            for future in publications:
                future.result()
        require(len(publications)==len(todo), "partial publication")
        self.progress("finish",f"{len(todo)} 次训练均已发布和验收")

    def execute(self, command):
        plan = self.plan
        test = product(plan,"test")
        if (self.root/"complete.json").is_file() and command != "deliver":
            require(command != "calibrate", "batch already exposed")
            result = read(self.root/"complete.json")
            delivery.verify_complete(plan,result)
            return result
        if not (test/"opening.json").is_file():
            require(not (self.root/"exposed.json").exists() and command in ("run","resume","calibrate"),
                    "missing opening or attempted refit after exposure")
            if command=="calibrate":
                for stage in ("train","base"):
                    require(all(scheduler._done(plan,j) for j in jobs(plan,stage)),
                            "validation predictions required")
            self.before_test()
        else:
            require(command!="calibrate","batch already exposed")
            bundle.verify_opening(plan)
            immutable(self.root/"exposed.json",read(test/"opening.json"))
            for receipt in read(test/"opening.json")["receipts"].values():
                delivery.retry(ar.verify,receipt)
            storage.check(plan)
        if command=="score":
            require(all(scheduler._done(plan,j) for j in jobs(plan,"predictions")),
                    "incomplete test predictions")
        self.finish(command in ("deliver","score"))
        if command!="deliver":
            self.gpu("predictions")
            self.progress("score","已落盘预测与独立标签按键评分")
            for case in self.cases:
                area = panels.area(plan,case,"test")
                marker = self.root/"scores"/(case["key"]+".json")
                if not marker.exists():
                    panels.evaluate(plan,case,"test")
                    immutable(marker,read(area/"scored.json"))
        for case in self.cases:
            area = panels.area(plan,case,"test")
            require(read(self.root/"scores"/(case["key"]+".json")) == read(area/"scored.json") ==
                    panels.score_receipt(plan,case,"test"),
                    "score receipt")
        if "storage" in plan:
            storage.rolling(plan,[],evict=True)
        self.progress("delivery","联合产物验收与报告")
        result = delivery.conclude(plan)
        delivery.verify_complete(plan,result)
        self.progress("delivery","报告、索引和联合产物已验收")
        immutable(self.root/"complete.json",result)
        return result


def run(args):
    root = control(args.batch)
    lock = scheduler.lease(root/"controller.lock")
    require(lock is not None, "live controller or worker owns the batch, inspect status")
    if args.scratch_root is not None:
        require(not (ar.cpu_root()/".trafficflow-snapshots"/args.batch/"retiring.json").exists(),
                "retired controller")
    with lock, scheduler.heartbeat(root/"controller.json",dict(start=time.time(),command=args.command)):
        os.environ["TRAFFICFLOW_BATCH_ID"] = args.batch
        if args.command == "run":
            require(not (root/"plan.json").exists(), "existing batch, use resume")
            plan = build_plan(args)
            for stage in ("seal","validation","test"):
                require(not product(plan,stage).exists(),"generation collision")
            if "storage" in plan:
                workspace.reserve(plan)
            immutable(root/"identity.json",dict(plan=identifier(plan)))
            immutable(root/"plan.json",plan)
        plan = load_plan(args.batch,delivery=args.command=="deliver",repair_from=getattr(args,"repair_from",None))
        matrix(plan)
        print(plan["counts"],flush=True)
        runner = Controller(plan,lock,args)
        try:
            if "storage" in plan:
                require(args.limit is None, "matrix does not accept a card limit")
                from .devices import authorized
                if args.gpus:
                    require(set(authorized(args.gpus))==set(plan["storage"]["devices"]), "changed GPU authorization")
                storage.preflight(plan)
            return runner.execute(args.command)
        except BaseException as exc:
            failure = dict(error=traceback.format_exc(),stage=runner.stage,time=time.time())
            record(root/"failure.json",failure)
            record(root/"failures"/(str(time.time_ns())+".json"),failure)
            delivery.update(plan,runner.stage,failure=exc)
            raise
