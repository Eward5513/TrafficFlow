"""Run or resume one independent CPU audit. The process never allocates a training device."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require

from . import B, BASE, DAYS, FREQ, GENERATION, MODULE, PHYSICAL, S, SEEDS, SOURCES, dataset
from .report import narrative
from .score import match, original_b, original_s
from .sources import input_list, joint, panel, paths, training
from .summary import aggregate, original_checks

CONDITIONS = "p5_p15 · independent_fcd_v1 · model/train=42 · eval=42–46 · test 2023-04-26–30"


def mount():
    cpu = ar.cpu_root()
    require(cpu == dr.output_root() and os.access(cpu, os.W_OK), cpu)
    return cpu


def log(work, message):
    require(work.is_relative_to(mount()), work)
    line = f"{idx.timestamp()} pid={os.getpid()} {message}"
    print(line, flush=True)
    with (work/"run.log").open("a", encoding="utf-8") as stream:
        stream.write(line+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress(item, message):
    item.update(scope=message, time=idx.timestamp(), code=idx.head())
    item.pop("failure", None)
    idx.update(item)


def reuse(batch, f, side, run):
    ref = run.receipt
    item = delivery.training_event(ref["path"], batch)
    item.update(identity=f"复用 {side} · {run.cfg['run_id']}", archive=ref, code=idx.head(),
                conditions=f"{dataset(f)} · {run.cfg['model_name']} {run.cfg['task']} · {CONDITIONS}",
                audit_status=f"{MODULE} / {GENERATION} · {run.cfg['forecast_sample_protocol']}",
                scope=f"来源 {run.cfg['batch_id']} · 主轮 {run.weight['epoch']+1} · CPU2 原位核验，无新训练")
    idx.update(item)


def plan_for(batch, work):
    jobs = {f: paths(f) for f in FREQ}
    pairs = [dict(frequency=f, dataset_id=dataset(f), seed=e, split="test",
                  S=f"predictions/seed_{e}/test.npz", B=f"{dataset(f)}/test/seed_{e}.npz")
             for f in FREQ for e in SEEDS]
    spec = dict(module=MODULE, batch=batch, generation=GENERATION, branch=idx.ref(), sources=SOURCES,
                runs=jobs, pairs=pairs, dates=DAYS, physical=PHYSICAL, version=BASE, model_seed=42,
                train_sampling_seed=42, protocols=dict(S="base_h1", B="paired_h1"), slots=[23, 287],
                log=str((work/"run.log").relative_to(mount())),
                resume=f"python -u -m MSTT.h1_same_window --batch {batch}")
    path = work/"plan.json"
    if path.exists():
        prior = read(path)
        require(prior["spec"] == spec, "plan changed")
        return prior
    plan = dict(spec=spec, code=idx.head(), start=idx.timestamp(), pid=os.getpid(), python=sys.executable,
                numpy=np.__version__, export=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"])
    record(path, plan)
    return plan


def failure(work, stage):
    message = traceback.format_exc()
    record(work/"failures"/f"{time.time_ns()}.json",
           dict(stage=stage, time=idx.timestamp(), code=idx.head(), detail=message))
    log(work, f"FAILED {stage} {message}")


def score_panel(work, plan, item):
    spec = plan["spec"]
    joints = {side: joint(side) for side in "SB"}
    sources, manifests, inputs = {}, {}, {}
    failed = []
    for f, refs in spec["runs"].items():
        try:
            runs = {side: training(f, side, rel, joints[side]) for side, rel in refs.items()}
            manifests[f] = panel(f, runs, joints["S"], joints["B"])
            inputs[f] = {str(e): input_list(f, e, runs, joints["B"]) for e in SEEDS}
            sources[f] = runs
            log(work, f"{f} published, primary epochs S={runs['S'].weight['epoch']+1} B={runs['B'].weight['epoch']+1}")
        except Exception:
            failure(work, f"inputs/{f}")
            failed.append(f)
    record(work/"input_plan.json", dict(joints={k: j.receipt for k, j in joints.items()}, files=inputs,
        runs={f: {side: r.receipt for side, r in runs.items()} for f, runs in sources.items()}))
    require(len({identifier(info["edges"]) for info in manifests.values()}) <= 1, "road order across frequencies")
    progress(item, f"已核对 {2*len(sources)}/8 个运行身份，计划 20 对测试采样")
    rows, pending = {}, {}
    # At most 20 test pairs (~3.6 GB). Retain raw arrays only until the two published panels pass.
    for f in FREQ:
        if f not in sources:
            continue
        runs = sources[f]
        for e in SEEDS:
            name = f"{f}/seed_{e}"
            stamp = identifier([inputs[f][str(e)], [runs[k].receipt for k in "SB"],
                                [joints[k].receipt for k in "SB"]])
            path = work/"pairs"/(name+".json")
            try:
                if path.exists():
                    cached = read(path)
                    require(cached["stamp"] == stamp and cached["digest"] == identifier(cached["result"]), path)
                    rows[f, e] = cached["result"]
                    log(work, f"reuse {name}")
                    continue
                s, before, native_s, archive_s = original_s(f, e, runs["S"], manifests[f])
                b, after, native_b, archive_b = original_b(f, e, runs["B"], joints["B"], manifests[f])
                rows[f, e] = dict(frequency=f, sampling_seed=e, S276=before, B=after,
                                  native={**native_s, **native_b}, archive={**archive_s, **archive_b},
                                  qc=dict(S=s[2]["qc"], B=b[2]["qc"]), code=idx.head())
                pending[f, e] = (s, b, stamp, path)
                log(work, f"original {len(rows)}/20 {name} verified")
            except Exception:
                failure(work, name)
                failed.append(name)
    original, native = original_checks(rows, sources)
    log(work, f"original displays verified {list(original)}")
    progress(item, f"已复核 {len(rows)}/20 对原始分数，按真实日期与目标槽配对")
    for f, e in list(pending):
        s, b, stamp, path = pending.pop((f, e))
        try:
            result = match(f, e, s, b, rows[f, e], sources[f]["B"].scores[SEEDS.index(e)])
            record(path, dict(stamp=stamp, digest=identifier(result), result=result))
            log(work, f"matched {f}/{e} days=5 points=1862950 truth_gap=0")
        except Exception:
            failure(work, f"match/{f}/{e}")
            failed.append(f"{f}/{e}")
    count = sum("days" in row and len(row["days"]) == 5 for row in rows.values())
    progress(item, f"逐日同窗 {count}/20 对、{5*count}/100 日块，待核对完整来源")
    require(not failed and count == 20, f"未完成 {failed}")
    # Byte-only integrity scan. No other split is decoded or scored.
    evidence = {**joints, **{f"{f}/{k}": sources[f][k] for f in FREQ for k in "SB"}}
    for key, source in evidence.items():
        log(work, f"verify in place {key} files={source.receipt['files']} bytes={source.receipt['bytes']}")
        require(ar.verify(source.receipt) == source.root, key)
        if "/" in key:
            f, side = key.split("/")
            reuse(spec["batch"], f, side, source)
    records = {f: {side: dict(**r.identity, receipt=r.receipt, primary=r.weight,
                              code=r.cfg.get("forecast_code", r.cfg.get("code")),
                              forecast_sha256=identifier(r.cfg["forecast_data"]),
                              members=r.used) for side, r in runs.items()} for f, runs in sources.items()}
    return rows, original, native, dict(
        files=inputs, runs=records, verification="full CPU2 snapshot, relative names + bytes + SHA-256",
        edges=identifier(manifests[FREQ[0]]["edges"]), failures=len(list((work/"failures").glob("*.json"))),
        joints={k: dict(report=j.report, receipt=j.receipt, members=j.used) for k, j in joints.items()})


def seal(work, plan, item):
    root = work/"product"
    marker = work/"sealed.json"
    if marker.exists():
        sealed = read(marker)
        require(ar.snapshot(root) == sealed["files"], "sealed product changed")
        return sealed["identity"]
    rows, original, native, inputs = score_panel(work, plan, item)
    progress(item, "八个训练运行及两项联合归档原位核验通过，同窗汇总中")
    root.mkdir(exist_ok=True)
    summary, qc = aggregate(root, rows, original, native)
    ar.record(root/"inputs.json", inputs)
    ar.record(root/"plan.json", plan)
    ar.record(root/"pairs.json", {f"{f}/{e}": r for (f, e), r in rows.items()})
    for path in (work/"failures").glob("*.json"):
        ar.atomic(root/"failures"/path.name, path.read_bytes())
    ar.atomic(root/"REPORT.md", narrative(summary, qc, inputs).encode())
    log(work, "QC passed 20/20 pairs 100/100 days 37259000 inflow points")
    ar.atomic(root/"run.log", (work/"run.log").read_bytes())
    runs = {}
    for records in inputs["runs"].values():
        for record_info in records.values():
            receipt = record_info["receipt"]
            runs[receipt["path"]] = {**{k: v for k, v in record_info.items() if k not in ("members", "primary")},
                                     **receipt}
    require(len(runs) == 8, "run count")
    identity = dict(module=MODULE, batch=item["batch"], generation=GENERATION, runs=runs,
                    audits={k: j["receipt"] for k, j in inputs["joints"].items()},
                    branch=idx.ref(), code=idx.head(), time=idx.timestamp(), plan=identifier(plan))
    files = ar.snapshot(root)
    files.pop("delivery.json", None)
    ar.record(root/"delivery.json", dict(identity=identity, files=files))
    record(marker, dict(identity=identity, files=ar.snapshot(root)))
    return identity


def deliver(work, plan, item, control):
    identity = seal(work, plan, item)
    rel = ar.RESULTS/"audits"/MODULE/item["batch"]/"products/report/all"/GENERATION
    log(work, f"archive {rel}")
    receipt = ar.archive(work/"product", rel, identity)
    official = ar.verify(receipt)
    require(read(mount()/receipt["receipt"])["identity"] == identity and
            ar.snapshot(official) == read(work/"sealed.json")["files"], "delivery integrity")
    item.update(archive=receipt, source=str(work/"product"), inputs=sorted(identity["runs"]),
                code=identity["code"], time=identity["time"], expected=["REPORT.md"],
                scope="20/20 对采样、100/100 日块、37,259,000 对流入点和四态真值通过，八个运行及两项联合归档均原位核验")
    item.pop("failure", None)
    idx.save(item)
    result = delivery.report_delivery(item, ["REPORT.md"])
    require(delivery.accepted(result), "report/index verification")
    done = dict(key=result["key"], archive=receipt, reports=result["reports"], code=identity["code"],
                time=idx.timestamp(), pairs=20, days=100, points=37259000, reused=8)
    record(control/"complete.json", done)
    log(work, f"complete {done}")


def run(batch, control):
    cpu = mount()
    work = rt.task_dir(batch)
    require(work.is_relative_to(cpu) and not work.is_relative_to(dr.code_root()), work)
    work.mkdir(parents=True, exist_ok=True)
    require(work.stat().st_dev == cpu.stat().st_dev and shutil.disk_usage(work).free > 64 << 20, work)
    if (control/"complete.json").exists():
        done = read(control/"complete.json")
        item = read(idx.control()/(done["key"]+".json"))
        require(done["archive"] == item["archive"] and delivery.accepted(item), "completed delivery changed")
        print("Already verified", done)
        return
    destination = f"analysis/{MODULE}/report/{batch}/{GENERATION}"
    item = idx.event("audit", [MODULE, GENERATION], batch)
    item.update(identity=f"{MODULE} / {GENERATION}", destination=destination, module=MODULE, generation=GENERATION,
                conditions=f"四频 · {CONDITIONS} · base_h1 → 每日 265 窗 · paired_h1",
                runs=f"复用 S {S}、B {B} · 各四频运行与回执分列")
    log(work, f"start {batch}/{GENERATION} code={idx.head()} CPU only plan=20 pairs log={work/'run.log'}")
    try:
        plan = plan_for(batch, work)
        record(control/"start.json", dict(pid=os.getpid(), time=idx.timestamp(), code=idx.head(), key=item["key"],
                                          log=plan["spec"]["log"], resume=plan["spec"]["resume"], pairs=20))
        if not (work/"sealed.json").exists():
            progress(item, "计划 20 对、100 日块，无新训练")
        deliver(work, plan, item, control)
    except Exception as exc:
        failure(work, "audit")
        item["failure"] = delivery.public(str(exc))[:300]
        idx.update(item)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", required=True)
    batch = rt.validate_task_id(parser.parse_args().batch)
    require(batch.startswith("sb265_") and socket.gethostname().split(".")[0] == "gpu4"
            and idx.ref() == "exp/mstt-forecast" and Path.cwd() == dr.code_root()
            and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("TRAFFICFLOW_CPU2_MOUNT_SOURCE")
            and os.environ.get("TRAFFICFLOW_CPU2_OUTPUT_ROOT") == str(dr.output_root()), "GPU4 CPU audit environment")
    dr.data_root()
    require(not idx.git("status", "--porcelain", "--", "MSTT/h1_same_window", "MSTT/reconstruction/preprocessing.py",
                        "data_root.py", "experiment_archive.py", "experiment_index.py", "experiment_delivery.py",
                        "task_runtime.py"), "commit the execution code first")
    control = ar.safe(rt.control_dir(), Path(MODULE)/batch)
    control.mkdir(parents=True, exist_ok=True)
    with (control/"audit.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(batch, control)


if __name__ == "__main__":
    main()
