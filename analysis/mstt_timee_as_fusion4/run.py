"""CPU2 only. Five immutable generations, one writer per batch, no training or push entry point."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
import traceback

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from MSTT.frozen.protocol import BRANCH
from . import calibrate, review, score, sources
from .protocol import (FREQ, MODULE, PIN, PLAN, SPLITS, gate, pack, pairs, read, require, sha, stable)

PHASES = ["sources","direct","seal","score","review"]
STATUS = dict(sources="原位核验 12 项训练、五抽样、回放与类表",direct="120 个 α 锁定",
              seal="40 个 β、全验证与折外、四频联合封存",score="100 块测试及合并分位数",
              review="重读逐点、独立求解与配对、旧表复现通过")
CONDITION = ("variable_{30min,1h,2h,day}_p5_p15 · physical_independent_fcd_v1 · MSTT AllSpC2All · "
             "in_all_sp_c__out_all · p5_p15 · road_inflow_decile4_v1 · 模型/训练抽样/日程 42 · 评估42–46")


class Batch:
    def __init__(self, args):
        self.batch = ar.component(args.batch)
        self.control = ar.safe(dr.tmp_root(),Path("trafficflow/control")/MODULE/self.batch)
        self.control.mkdir(parents=True,exist_ok=True)
        self.lock = (self.control/"batch.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.base = ar.cpu_root()
        self.code = idx.head()
        self.args = args
        self.cache = {}
        self.log_lock = threading.Lock()
        self.stop = threading.Event()
        self.phase = "start"
        path = self.control/"batch.json"
        if args.action=="start":
            require(not path.exists() and args.baseline and args.initial,"existing batch or missing baseline")
            for version in (args.baseline,args.initial):
                idx.git("merge-base","--is-ancestor",version,self.code)
            stable(path,dict(batch=self.batch,generation=ar.component(args.generation),initial=args.initial,
                   baseline=args.baseline,code=self.code,branch=idx.ref(),roots=dr.runtime_roots(),utc=idx.timestamp(),
                   changes=idx.git("diff","--stat",args.initial,self.code).decode(),python=sys.executable))
        self.state = read(path)
        require(self.state["roots"]==dr.runtime_roots() and self.state["batch"]==self.batch
                and self.state["branch"]==idx.ref()==BRANCH,"batch environment changed")
        self.gen = self.state["generation"]
        self.parent = ar.RESULTS/"audits"/MODULE/self.batch/"products/report/all"
        self.work = ar.scratch(MODULE,self.batch,self.gen)
        self.receipts = {}
        self.run_id = idx.timestamp().replace(":","").split(".")[0]+"_"+str(os.getpid())
        self.attempt = self.control/"attempts"/self.run_id
        self.attempt.mkdir(parents=True)
        self.proc = dict(batch=self.batch,code=self.code,pid=os.getpid(),started=idx.timestamp(),
                         start_ticks=Path("/proc/self/stat").read_text().split()[21],command=sys.orig_argv,
                         cuda=os.environ["CUDA_VISIBLE_DEVICES"],cpu_affinity=sorted(os.sched_getaffinity(0)),
                         threads={k:os.environ[k] for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")})
        ar.record(self.attempt/"command.json",self.proc)

    def folder(self,key):
        return self.base/self.parent/(self.gen+"_"+key)

    def log(self,*args):
        line = " ".join(map(str,(idx.timestamp(),self.phase,*args)))
        with self.log_lock:
            print(line,flush=True)
            with (self.attempt/"progress.log").open("a") as stream:
                print(line,file=stream)

    def pulse(self):
        while not self.stop.is_set():
            self.status("running")
            self.stop.wait(12)

    def status(self,status):
        ar.record(self.control/"status.json",dict(self.proc,stage=self.phase,status=status,utc=idx.timestamp(),
                  io=Path("/proc/self/io").read_text(),load=os.getloadavg(),receipts=list(self.receipts)))

    def entry(self,key):
        return idx.event("audit",[MODULE,self.gen,key],self.batch)

    def update(self,key,detail,failure=None,reports=None):
        item = self.entry(key)
        item.pop("failure",None)
        if failure:
            item["failure"] = failure
        if key in self.receipts:
            item["archive"] = self.receipts[key]
        failed = sorted((self.control/"attempts").glob("*/failure.json"))
        history = " ".join(f'{read(p)["stage"]}@{read(p)["code"][:10]}' for p in failed)
        item.update(identity=f"CPU2 · {MODULE} · {self.folder(key).name}",conditions=CONDITION,
                    time=idx.timestamp(),code=self.code,scope=detail+("。异常记录 "+history if history else ""),
                    runs="E/A/S 四频各 1 项，复用路径和回执见 manifest.json 的 runs")
        if key=="sources" and self.receipts.get("sources"):
            item["runs"]="复用 12 项 · 分频路径见下列来源行"
        idx.update(item,reports=reports)

    def reuse(self,f):
        item = self.entry("reuse_"+f)
        src = self.folder("sources")
        data = read(src/f/"result.json")
        item.update(archive=self.receipts["sources"], identity=f"CPU2 · {f} · 复用已核验",
                    conditions=CONDITION.replace("{30min,1h,2h,day}",f)+" · graph "+data["graph"],
                    runs="，".join(k+" · "+v["receipt"] for k,v in data["runs"].items()),
                    scope="E/A/S 主头 I。无训练或重新前向。原件清单按 runs 中完整路径与回执 SHA-256 查找")
        idx.update(item)

    def unit(self,f,out):
        key = self.phase
        out.mkdir(parents=True,exist_ok=True)
        if key=="sources":
            return sources.authenticate(f,out,self.log)
        src = self.folder("sources")
        seal = self.folder("seal")
        with np.load(src/f/"network.npz") as v:
            road, cls = v["road_id"],v["cls"]
        if key=="review":
            checks,mae = review.frequency(f,src,seal,self.folder("score"),self.log)
            pack(out/"independent.npz",**mae)
            checks["pairs"] = {side:review.check_pairs(v[None],(self.folder("score") if side=="test"
                               else seal)/f/(side+"_pairs.npz")) for side,v in mae.items()}
            return checks
        split = "test" if key=="score" else "validation"
        if key=="seal" and f in self.cache:
            blocks,qc = self.cache.pop(f)
        else:
            blocks,qc = sources.samples(f,split,self.log,seal)
        stable(out/"pairing.json",qc)
        if key=="direct":
            self.cache[f]=(blocks,qc)
            return calibrate.direct(f,blocks,cls,self.log)
        aligned = sources.priors(f,split,blocks,cls,road,seal)
        if key=="seal":
            direct = self.folder("direct")
            require(qc==read(direct/f/"pairing.json"),f)
            alpha = read(direct/f/"result.json")["alpha"]
            fits = dict(alpha,**calibrate.shrinkage(blocks,cls))
        else:
            fits = gate(seal)["fits"][f]
        checks,tails = score.score(f,blocks,cls,fits,out,split,self.log)
        if tails:
            self.cache[f] = tails
        stable(out/"checks.json",checks)
        return dict(aligned=aligned,fits=fits if key=="seal" else None,blocks=len(blocks),
                    assessments=len(checks),passed=True)

    def units(self,root):
        def compute(f):
            path = root/f
            if not path.exists():
                stage = self.work/(self.run_id+"_"+self.phase+"_"+f)
                result = self.unit(f,stage)
                stable(stage/"result.json",result)
                stable(stage/"members.json",ar.snapshot(stage))
                stage.rename(path)
            else:
                members = ar.snapshot(path)
                members.pop("members.json")
                require(members==read(path/"members.json"),path)
            self.log("completed",f)
            return read(path/"result.json")
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {f:pool.submit(compute,f) for f in FREQ}
            results = {}
            for f,job in futures.items():
                results[f] = job.result()
                self.update(self.phase,"已完成分频原件 "+"、".join(results)+"，等待联合验收")
        return results

    def finalize(self,root,results,meta):
        key = self.phase
        src = root if key=="sources" else self.folder("sources")
        identity = {f:read(src/f/"result.json") for f in FREQ}
        runs = {k:v for entry in identity.values() for k,v in entry["runs"].items()}
        require(len(runs)==12 and len({ar.identifier(v["classes"]) for v in identity.values()})==1
                and len({v["graph"] for v in identity.values()})==1,"shared network")
        if key in ("direct","seal","score"):
            truths = [read(root/f/"pairing.json") for f in FREQ]
            days = {k.split("/")[-1] for k in truths[0]}
            for day in days:
                require(len({v["truth"] for row in truths for k,v in row.items() if k.endswith(day)})==1, day)
        if key=="seal":
            fits = {f:r["fits"] for f,r in results.items()}
            require(sum(len(v) for row in fits.values() for v in row.values())==160,"fit inventory")
            for side in ("full","oof"):
                self.pool_table(root,side)
            freeze = root/"freeze.json"
            token = stable(freeze,dict(batch=self.batch,baseline=self.state,code=self.code,plan=PLAN,fits=fits,
                sources=identity,flow12=PIN,parents=self.receipts,parameters=meta,
                validation={f:sha(root/f/"members.json") for f in FREQ},
                utc=read(freeze)["utc"] if freeze.exists() else idx.timestamp()))
            require(sha(freeze)==token and read(freeze)["fits"]==fits,"seal readback")
            opening = root/"opening.json"
            stable(opening,dict(sha256=token,batch=self.batch,generation=self.folder(key).name,
                                utc=read(opening)["utc"] if opening.exists() else idx.timestamp()))
        if key=="score":
            self.pool_table(root,"test")
            tails = []
            for f in FREQ:
                if f in self.cache:
                    tails.extend(self.cache.pop(f))
                    continue
                blocks,_ = sources.samples(f,"test",self.log,self.folder("seal"),True)
                with np.load(src/f/"network.npz") as v:
                    cls = v["cls"]
                for (day,seed),v in sorted(blocks.items()):
                    with np.load(root/f/"test"/f"{day}_{seed}.npz") as z:
                        p = z["p"]
                    x,y = v["x"],v["y"][...,0]
                    masks = score.partitions(cls,x,y,p[6])
                    tails.append((abs(np.stack([p,np.maximum(x,p)],axis=1)-y),masks[[8,11,16]]))
            require(len(tails)==100,"pooled tail coverage")
            pack(root/"tails.npz",quantiles=score.quantiles(tails))
        if key=="review":
            joint = {}
            for side in SPLITS:
                data = []
                for f in FREQ:
                    with np.load(root/f/"independent.npz") as v:
                        data.append(v[side])
                data = np.stack(data)
                ref = self.folder("score" if side=="test" else "seal")
                joint[side] = review.check_pairs(data,ref/(side+"_pairs.npz"))
                if side=="test":
                    joint["legacy"] = review.joint(data)
            require(all(r["passed"] and r["expected"]==r["actual"] for r in results.values()),"QC inventory")
            stable(root/"acceptance.json",dict(joint=joint,passed=True,expected=PLAN["counts"],
                   actual=dict(alpha=sum(k.startswith("a") for r in results.values() for k in r["fits"]),
                               beta=sum(k.startswith("b") for r in results.values() for k in r["fits"]),
                               validation=sum(k.startswith("full/") for r in results.values() for k in r["blocks"]),
                               test=sum(k.startswith("test/") for r in results.values() for k in r["blocks"]),
                               candidates=len(results)*5)))
            require(read(root/"acceptance.json")["actual"]==PLAN["counts"],"acceptance")
        manifest = dict(module=MODULE,batch=self.batch,generation=self.folder(key).name,stage=key,code=self.code,
                        runs=runs,parents=self.receipts,metadata=meta,plan=PLAN,state=self.state,
                        members={f:sha(root/f/"members.json") for f in FREQ},utc=idx.timestamp())
        for p in (self.control/"attempts").glob("*/*"):
            if p.is_file() and p.stat().st_size:
                ar.atomic(root/"logs"/p.parent.name/p.name,p.read_bytes())
        stable(root/"manifest.json",manifest)

    @staticmethod
    def pool_table(root,side):
        mae = []
        for f in FREQ:
            with np.load(root/f/(side+".npz")) as v:
                mae.append(v["mae"])
        pack(root/(side+"_pairs.npz"),**pairs(np.stack(mae)))

    def stage(self,key):
        self.phase = key
        folder = self.folder(key)
        path = self.control/"receipts"/(key+".json")
        if path.exists():
            rec = read(path)
            require(ar.verify(rec)==folder and read(folder/"manifest.json")["parents"]==self.receipts,key)
            self.receipts[key] = rec
            if self.args.action=="resume":
                if self.entry(key).get("archive")!=rec or self.entry(key).get("failure"):
                    self.update(key,STATUS[key])
                if key=="sources":
                    for f in FREQ:
                        self.reuse(f)
            self.log("verified existing",key)
            return
        self.update(key,"进行中")
        if not folder.exists():
            root = self.work/key
            root.mkdir(exist_ok=True)
            if not (root/"manifest.json").exists():
                meta = {}
                if key=="sources":
                    meta = sources.previous()
                if key=="direct":
                    meta = dict(kernel=calibrate.kernel(self.work))
                if key=="seal":
                    meta = sources.parameters()
                if key in ("score","review"):
                    gate(self.folder("seal"))
                    meta = read(self.folder("seal")/"opening.json")
                results = self.units(root)
                self.finalize(root,results,meta)
            folder.parent.mkdir(parents=True,exist_ok=True)
            require(not folder.exists() and folder.parent.stat().st_dev==root.stat().st_dev,folder)
            root.rename(folder)
        identity = read(folder/"manifest.json")
        require(identity["parents"]==self.receipts and identity["batch"]==self.batch
                and identity["generation"]==folder.name,folder)
        self.log("archive",folder)
        rec = ar.archive(folder,folder.relative_to(self.base),identity)
        require(ar.verify(rec)==folder,key)
        stable(path,rec)
        self.receipts[key] = rec
        self.update(key,STATUS[key])
        if key=="sources":
            for f in FREQ:
                self.reuse(f)
        self.log("verified",rec)

    def execute(self):
        from . import tables
        action = self.args.action
        if action in ("start","resume"):
            if self.code!=self.state["code"]:
                require(self.args.compatible_from==self.state["code"],"explicit compatible recovery required")
                idx.git("merge-base","--is-ancestor",self.state["code"],self.code)
            while True:
                free = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                                if l.startswith("MemAvailable:")))*1024
                if free>100*2**30 and shutil.disk_usage(self.base).free>100*2**30:
                    break
                self.log("capacity wait",free)
                time.sleep(30)
        else:
            require((self.control/"receipts/review.json").exists(),"missing review")
        for key in PHASES:
            self.stage(key)
        self.phase = action if action in ("deliver","confirm") else "draft"
        tables.publish(self,self.phase)

    def run(self):
        pulse = threading.Thread(target=self.pulse,daemon=True)
        pulse.start()
        result = "failed"
        try:
            self.log(self.proc)
            self.execute()
            result = "completed"
        except BaseException as exc:
            ar.record(self.attempt/"failure.json",dict(utc=idx.timestamp(),stage=self.phase,code=self.code,
                      error=traceback.format_exc(),verified=self.receipts))
            self.update(self.phase if self.phase in PHASES else "review","已保留证据，等待续接",type(exc).__name__)
            raise
        finally:
            self.stop.set()
            pulse.join()
            self.status(result)
            ar.record(self.attempt/"exit.json",dict(utc=idx.timestamp(),result=result,phase=self.phase))
            self.log(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["start","resume","draft","deliver","confirm"])
    parser.add_argument("--batch",required=True)
    for key in ("generation","baseline","initial","compatible-from"):
        parser.add_argument("--"+key)
    args = parser.parse_args()
    require(socket.gethostname().split(".")[0].lower()=="cpu2" and os.environ.get("CUDA_VISIBLE_DEVICES")==""
            and os.environ.get("TRAFFICFLOW_BATCH_ID")==args.batch and idx.ref()==BRANCH
            and dr.code_root()==Path(__file__).resolve().parents[2] and dr.output_root()==ar.cpu_root()
            and all(os.environ.get(k)=="1" for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")),
            "CPU2 environment")
    idx.git("diff","--quiet","HEAD","--",*(str(p.relative_to(dr.code_root()))
            for p in Path(__file__).resolve().parent.glob("*.py")))
    Batch(args).run()


if __name__=="__main__":
    main()
