"""CPU barriers, durable dependencies and resumable production stages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import time
import traceback

import experiment_archive as ar
from experiment_archive import identifier, read, record, require, sha
from . import bundle, data, delivery, panels, roles, scheduler
from .protocol import build_plan, control, immutable, load_plan, product


def jobs(plan, stage):
    for name,case in plan["cases"].items():
        folder = bundle.package(plan,case)
        digest = sha(panels.area(plan,case,"validation")/"data.json")
        if stage=="base":
            dependency = bundle.contents(folder,case)
        elif stage in ("finish","predictions"):
            dependency = bundle.verify_opening(plan)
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
        estimate = 0
        for case in self.cases:
            info = data.prepare(case)
            root = panels.area(plan,case,"validation")
            immutable(root/"data.json",info)
            days = sum(1 for s in ("validation","test") for _ in data.panel(case,info,s))
            estimate += days*len(info["edges"])*info["windows"]*(96+128*len(case["variants"]))
            for role, job in case["jobs"].items():
                if job["train"]:
                    from experiment_delivery import remember_run
                    remember_run(job["result_rel"])
                    continue
                provenance,_ = roles.qualify(case,info,role)
                immutable(root/"sources"/(role+".json"),provenance)
                delivery.update(plan,"reuse_"+case["key"]+"_"+role,
                                detail=job["result_rel"]+" · "+provenance["receipt"]["receipt"]+
                                " · 主权重 "+provenance["checkpoint"])
            self.progress("prepare",case["key"]+" 训练统计、面板和指定来源已复核")
        require(shutil.disk_usage(ar.cpu_root()).free > estimate, "insufficient CPU2 space for day panels")
        immutable(product(plan,"validation")/"plan.json",plan)

    def assemble(self):
        plan = self.plan
        panels.closed(plan)
        self.prepare()
        self.gpu("train")
        self.progress("weights","独立核验选轮与可移植权重")
        for case in self.cases:
            bundle.snapshots(plan,case,panels.metadata(plan,case))
        self.gpu("base")
        self.progress("calibrate","仅使用验证面板与训练总和")
        for case in self.cases:
            folder = bundle.package(plan,case)
            if not (folder/"manifest.json").exists():
                panels.calibrate(plan,case)
            else:
                manifest = read(folder/"manifest.json")
                area = panels.area(plan,case,"validation")
                require(manifest["validation"]==sha(area/"base.json") and
                        manifest["calibration"]==sha(area/"calibration.json"), "invalid fit dependency")
        self.gpu("replay")
        self.progress("validate","回读封存包并复核验证值")
        for case in self.cases:
            if not panels.accepted_validation(plan,case):
                panels.evaluate(plan,case,"validation")

    def before_test(self):
        plan = self.plan
        panels.closed(plan)
        if not all(panels.accepted_validation(plan,case) for case in self.cases):
            self.assemble()
        for stage in ("seal","validation"):
            self.progress(stage)
            delivery.freeze(plan,stage)
        self.progress("opening","全部条件已独立验收")
        body = bundle.opening_body(plan)
        immutable(product(plan,"test")/"opening.json",body)
        immutable(self.root/"exposed.json",body)

    def publish(self, job):
        case = self.plan["cases"][job["case"]]
        role = job["role"]
        path = self.root/"published"/(job["name"]+".json")
        if path.is_file():
            receipt = read(path)
            require(ar.verify(receipt) == ar.cpu_root()/case["jobs"][role]["result_rel"], "training receipt")
            return
        result = delivery.retry(roles.finish,self.plan,case,panels.metadata(self.plan,case),role,publish=True)
        immutable(path,result)

    def finish(self, delivery_only):
        self.progress("finish","原生终评、逐运行发布与 CPU2 验收")
        todo = list(jobs(self.plan,"finish"))
        if delivery_only:
            require(all(scheduler._done(self.plan,j["name"],j["signature"]) for j in todo),
                    "native evaluation not complete")
        with ThreadPoolExecutor(max_workers=1) as pool:
            publications = []
            def publish_now(job):
                publications.append(pool.submit(self.publish,job))
            for job in todo:
                if scheduler._done(self.plan,job["name"],job["signature"]):
                    publish_now(job)
            self.queue.run(todo,on_exit=publish_now)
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
                    require(all(scheduler._done(plan,j["name"],j["signature"]) for j in jobs(plan,stage)),
                            "validation predictions required")
            self.before_test()
        else:
            require(command!="calibrate","batch already exposed")
            bundle.verify_opening(plan)
            immutable(self.root/"exposed.json",read(test/"opening.json"))
            for receipt in read(test/"opening.json")["receipts"].values():
                delivery.retry(ar.verify,receipt)
        if command=="score":
            require(all(scheduler._done(plan,j["name"],j["signature"]) for j in jobs(plan,"predictions")),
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
                    immutable(marker,dict(scores=sha(area/"scores.json"),predictions=sha(area/"predictions.json")))
        for case in self.cases:
            area = panels.area(plan,case,"test")
            require(read(self.root/"scores"/(case["key"]+".json")) ==
                    dict(scores=sha(area/"scores.json"),predictions=panels.verify_panel(plan,case,"predictions")),
                    "score receipt")
        self.progress("delivery","联合产物验收与报告")
        result = delivery.conclude(plan)
        self.progress("delivery","报告、索引和联合产物已验收")
        immutable(self.root/"complete.json",result)
        return result


def run(args):
    root = control(args.batch)
    lock = scheduler.lease(root/"controller.lock")
    require(lock is not None, "live controller or worker owns the batch, inspect status")
    with lock, scheduler.heartbeat(root/"controller.json",dict(start=time.time(),command=args.command)):
        os.environ["TRAFFICFLOW_BATCH_ID"] = args.batch
        if args.command == "run":
            require(not (root/"plan.json").exists(), "existing batch, use resume")
            plan = build_plan(args)
            for stage in ("seal","validation","test"):
                require(not product(plan,stage).exists(),"generation collision")
            immutable(root/"identity.json",dict(plan=identifier(plan)))
            immutable(root/"plan.json",plan)
        plan = load_plan(args.batch,delivery=args.command=="deliver")
        print(plan["counts"],flush=True)
        runner = Controller(plan,lock,args)
        try:
            return runner.execute(args.command)
        except BaseException as exc:
            failure = dict(error=traceback.format_exc(),stage=runner.stage,time=time.time())
            record(root/"failure.json",failure)
            record(root/"failures"/(str(time.time_ns())+".json"),failure)
            delivery.update(plan,runner.stage,failure=exc)
            raise
