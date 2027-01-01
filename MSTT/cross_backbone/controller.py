"""Formal preflight, persistent GPU4 controller and delivery recovery."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import time
import traceback

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from . import devices as gpu, dispatch, references
from .protocol import (BATCH, CAP, GEN, MODULE, FREQ, RECIPE, SPEC, archive, final, freeze, information, jobs,
                       load_plan, local, matrix, plan_path, product, progress, scratch, site, unit, work)


def revision(plan=None):
    require(not [p for p in idx.git("diff", "--name-only", "HEAD").decode().splitlines()
                 if p.endswith((".py", ".json", ".sh"))], "uncommitted code")
    if plan and idx.head() != plan["code"]:
        idx.git("merge-base", "--is-ancestor", plan["code"], idx.head())
        proof = scratch() / "repairs" / (idx.head()+".json")
        require(proof.exists() and read(proof)["original"] == plan["code"], "unregistered repair")


def machine():
    root = dr.output_root()
    cards = gpu.allowed()
    locks = {uid:gpu.binding(uid) for uid in cards}
    prior = read(dr.city_results_root("tartu") /
        "audits/city_reconstruction/20261231T1434Z/products/report/all/g01/plan.json")
    for uid,binding in locks.items():
        require(binding == prior["locks"][uid], "shared GPU lock mismatch")
    trees = {}
    for line in idx.git("worktree", "list", "--porcelain").decode().splitlines():
        if line.startswith("worktree "):
            path = Path(line[9:]) / "task_runtime.py"
            text = path.read_text(encoding="utf-8")
            require('tmp_root() / "trafficflow" / "control"' in text and
                    'control_dir() / "gpu_uuid_locks"' in text, path)
            trees[str(path.parent)] = sha(path)
    space = shutil.disk_usage(root)
    memory = int(next(v.split()[1] for v in Path("/proc/meminfo").read_text().splitlines()
                      if v.startswith("MemAvailable:"))) * 1024
    require(space.free > 300 * (1<<30) and memory > 48 * (1<<30), "CPU2 or RAM headroom")
    return dict(cards=cards, locks=locks, worktrees=trees, free=space.free, ram=memory,
                masks={k:os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES",
                                               "SLURM_JOB_GPUS","SLURM_STEP_GPUS")})


def prepare():
    from . import data, training
    revision()
    cases = matrix()
    root = product("plan")
    if plan_path().exists():
        freeze(scratch() / "plan_pin.json", dict(sha256=sha(plan_path())))
        plan = load_plan()
    else:
        require(not dispatch.state_path().exists(), "plan missing for active batch")
        for j in jobs(dict(cases=cases)):
            require(not work(j).exists() and not final(j).exists() and
                    not rt.read_publish_status(j["run_id"]), j)
        inventory = dict(batch=BATCH, cases=cases, recipe=SPEC, config_sha256=sha(RECIPE), site=site(),
            cap=CAP, permanent=True, pipeline=["source fingerprints", "all role trainings",
            "strict validation replay", "fit validation", "global opening", "native test",
            "immediate per-role CPU2 publication", "paired scoring", "report and verification"],
            controls=["I2I same dataset/model/s42/e42-46", "TimeE g1f5d27a p5_p15_<frequency>_m42_s42"],
            audit_paths={s:str(product(s).relative_to(dr.output_root())) for s in ("plan","seal","validation","test")})
        freeze(root / "matrix.json", inventory)
        machine_info = machine()
        progress("plan", "12 条件、48 项全新训练，核对 CPU2 对照身份和输入")
        refs = dict(native=references.inspect_native(cases), timee=references.inspect_timee())
        freeze(root / "references.json", refs)
        progress("controls", "只读复用清单已锁定 · xc26_i2i_cpu2_20270101T080058Z 12 格 · g1f5d27a s42 四格")
        def inputs(f):
            if (root / f / "data.json").exists():
                info = information(f)
                data.verify_inputs(unit(f), info)
                for split in ("train", "validation"):
                    data.load_cache(f, info, split)
                return info
            print(idx.timestamp(), "inputs", f, flush=True)
            return data.prepare(f)
        records = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for f, info in zip(FREQ, pool.map(inputs, FREQ), strict=True):
                records[f] = info
                progress("inputs", f"{f} · {len(records)}/4 输入、训练真值、图、分组和验证窗口已核验")
        data.compare_inputs(dict(cases={f:unit(f) for f in FREQ}), records)
        references.align(refs, records)
        revision()
        plan = dict(**inventory, **machine_info, code=idx.head(), references=refs,
                    time=idx.timestamp(), inputs={f:identifier(v) for f,v in records.items()})
        freeze(scratch() / "plan_pin.json", dict(sha256=freeze(plan_path(), plan)))
        plan = load_plan()
    revision(plan)
    for j in jobs(plan):
        cfg = training.configuration(plan, j, information(j["frequency"]))
        freeze(root / "resolved" / (j["name"]+".json"), cfg)
        delivery.remember_run(j["result_rel"])
    if not (scratch() / "receipts/plan.json").exists():
        archive("plan", dict(plan=sha(plan_path()), runs={j["result_rel"]:j["name"] for j in jobs(plan)}),
                "12 条件及 48 配置 · 4 个输入摘要 · 12 个 I2I 与 4 个 TimeE 来源 · 全程最多四卡")
    else:
        ar.verify(read(scratch() / "receipts/plan.json"))
    return plan


def execute(action, reason):
    from . import audit
    site()
    lock = gpu.acquire(local() / "controller.lock")
    require(lock, "controller already active")
    with lock:
        if action == "run":
            require(not (product("plan") / "matrix.json").exists() and not dispatch.state_path().exists(),
                    "existing batch, use resume")
        if (scratch() / "accepted.json").exists():
            print("already accepted", scratch() / "accepted.json")
            return
        (scratch() / "logs").mkdir(parents=True, exist_ok=True)
        rt.begin_task(BATCH)
        if reason:
            require(action == "resume", "only resume accepts repair provenance")
            original = read(plan_path())["code"] if plan_path().exists() else idx.head()
            freeze(scratch() / "repairs" / (idx.head()+".json"), dict(original=original, code=idx.head(),
                reason=reason, changes=idx.git("diff", "--name-only", original, "HEAD").decode().splitlines()))
        queue = None
        try:
            plan = prepare()
            queue = dispatch.Queue(plan)
            if not (product("test") / "opening.json").exists():
                queue.run("train")
            access = audit.before_test(plan)
            queue.run("test")
            audit.finish(plan, access, queue.state)
            print(idx.timestamp(), "accepted", scratch() / "accepted.json", flush=True)
        except BaseException as exc:
            name = str(time.time_ns())
            record(scratch() / "failures" / (name+".json"), dict(code=idx.head(), time=idx.timestamp(),
                   action=action, error=traceback.format_exc()))
            delivery.audit_failure(MODULE, exc, batch=BATCH, key=name)
            raise
        finally:
            if queue is not None:
                queue.pool.shutdown(wait=True)


def status():
    print("batch", BATCH, "code", idx.head())
    for path in [scratch() / "progress.json", local() / "controller.json"]:
        if path.exists():
            print(read(path))
    if dispatch.state_path().exists():
        state = read(dispatch.state_path())
        print("cap", state["cap"], "exits", len(state["exits"]), "first", state["first_gpu_exit"])
        for name,t in state["active"].items():
            step = dispatch.folder(t) / "step.json"
            beat = dispatch.folder(t) / "heartbeat.json"
            history = work(t["job"]) / "training_history.json"
            rows = read(history) if history.exists() else []
            print(name, t.get("process"), t["uuid"], t["token"], read(step) if step.exists() else None,
                  read(beat)["time"] if beat.exists() else "-", len(rows), rows[-1]["seconds"] if rows else "-")
        for t in state["exits"][-4:]:
            print(t["id"], t["status"], t["exit"], t["ended"])
    print("accepted", (scratch() / "accepted.json").exists())
