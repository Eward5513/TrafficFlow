"""Seal independent A audits, then the paired frequencies and one joint report."""
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, sha, write
from ..posgen96.queue import leases
from ..posgen96.report import collect, include, mark_previous
from ..share96.parts import verify
from ..share96.scheduler import group_alive
from . import (ALIGNED, BATCH, FREQ, GROUPS, LEGACY, PAIRS, REPORT, SPEC, UNITS,
               check, digest, matrix, ops, read)


def deliver(study, out, keys, scope, joint=False):
    data = out/"product"
    generation = study.state["jobs"][study.key]["generation"]
    request = dict(batch=BATCH, generation=generation, module="c1078_aligned", scope=scope,
                   runs=sorted(study.state["runs"][k]["relative"] for k in keys),
                   reports=["REPORT.md"] if joint else [])
    write(data/"delivery_request.json", request)
    send = delivery.handoff if joint else delivery.deliver
    item = send(data, REPORT, **request)
    check(delivery.accepted(item), "CPU2 or index failure")
    write(out/"delivery.json", item)
    return dict(key=item["key"], receipt=item["archive"], generation=generation)


def archive(study, out):
    root = out/"product"
    key = study.freq+"/"+ALIGNED
    for stage in ("train","publish","replay","score"):
        collect(study, key+"/"+stage, root/stage)
    for name in ("data.json","index.csv","groups.json","inputs.json","roads.csv","slot_ids.json"):
        include(study.prep(study.freq)/name, root/"lookup"/name)
    score = study.state["jobs"][key+"/score"]["summary"]
    check(score["scientific_qc"] and score["units"] == UNITS, key)
    write(root/"QC.json", dict(passed=True, source=study.source(), score=score,
          layout="[final,raw] × window × road × state, vehicle counts", diagnostic=score["diagnostic"]))
    result = deliver(study, out, [key], f"{key}，双角色 20 个评分单元，独立初值、梯度和全窗 QC 通过")
    item = delivery.training_event(study.job(ALIGNED)["relative"], BATCH)
    item.update(audit_archive=result["receipt"], scope="100 轮和两角色已发布，训练及审计已分别核验，schedule_seed=42")
    idx.update(item)
    return result


def compare(study, out):
    from .compare import paired_results
    from MSTT.rep_evidence import ROOT
    f, root = study.freq, out/"product"
    collect(study, f+"/data/prepare", root/"input")
    for arm in (LEGACY, "E"):
        collect(study, f+"/"+arm+"/history", root/arm/"history")
    original = study.run(f+"/"+ALIGNED)/ROOT
    for name in ("identity.json", "roads.csv"):
        include(original/name, root/"initial"/name)
    audit = read(study.part("archive", ALIGNED)/"delivery.json")["archive"]
    write(root/"single_audit.json", audit)
    results = paired_results(study, root)
    check(len(results) == (6 if f == "2h" else 4), "paired coverage")
    write(root/"QC.json", dict(passed=True, units=60, diagnostic=10 if f == "2h" else 0,
          closure=["road bands","independent + shared","observed","period","date","pair triangle"]))
    result = deliver(study, out, [f+"/"+a for a in GROUPS], f"{f} 同窗三组 60 个单元，三对差异及分段闭合")
    item = idx.event("audit", ["progress", f+"/data"], BATCH)
    item.update(archive=result["receipt"], runs="同频三组输入已核验，见分频原件 input/")
    idx.update(item)
    return result


def verify_all(state, final=True):
    peak, _, initial, first = leases(state["events"], final=True)
    check(state["batch"] == BATCH and state["protocol"] == digest(SPEC)
          and state["plan"] == matrix() and state["jobs"].keys() == state["plan"].keys(), "registration")
    check(state["lifted"] and state["first_exit"] == first and first["cycle"] == state["refill"]["cycle"]
          and initial == state["initial_peak"] <= 4 and state["peak"] == peak, "phase")
    post = max([len(state["refill"]["active"])] + [len(t["concurrent"])+1 for job in state["jobs"].values()
               for t in job["attempts"] if t["uuid"] and t["started"] >= first["time"]])
    receipts, reuse, failures, counts = {}, {}, [], Counter()
    for key, job in state["jobs"].items():
        if not final and key == "joint/all/report":
            continue
        f, arm, stage = key.split("/")
        check(job["status"] == "ok" and not group_alive(job["pid"]), key)
        folder = Path(state["root"])/"evidence"/key/job["generation"]
        done = verify(folder, job["signature"])
        result = job["summary"]
        check(done["result"] == result and done["checksum"] == job["checksum"], key)
        for t in job["attempts"]:
            if not t["receipt"]["ok"]:
                failures.append(dict(key=key, token=t["token"], error=t["receipt"].get("error")))
        if stage == "train":
            check(arm == ALIGNED and result["epochs"] == 100 and result["training"] and result["evaluation"]
                  and result["run_id"] == state["runs"][f+"/"+arm]["run_id"], key)
            counts["trained"] += 1
        if stage == "history":
            check(result["reuse"] and result["run"] == SPEC["sources"][f][arm] and result["units"] == UNITS, key)
            reuse[f+"/"+arm] = result["previous"]
            ar.verify(result["previous"])
            counts["reused"] += result["units"]
        if stage in ("score", "replay"):
            check(result["units"] == UNITS and result["diagnostic"] == (10 if f == "2h" else 0), key)
            if stage == "score":
                check(result["scientific_qc"], key)
                counts["new"] += result["units"]
                counts["diagnostic"] += result["diagnostic"]
        if stage in ("publish","archive","compare","report"):
            item = read(idx.control()/(result["key"]+".json"))
            check(item["batch"] == BATCH and delivery.accepted(item) and item["archive"] == result["receipt"], key)
            if stage == "publish":
                check(result["verified"] and result["published"] and item["archive"]["path"]
                      == state["runs"][f+"/"+arm]["relative"], key)
            else:
                check(item["generation"] == job["generation"] == Path(item["archive"]["path"]).name, key)
            receipts[key] = item["archive"]
    check(counts == dict(trained=4, new=80, reused=160, diagnostic=10)
          and len(receipts) == 12+int(final) and len(reuse) == 8, counts)
    if final:
        check(delivery.for_report(REPORT)["archive"] == receipts["joint/all/report"], "current report")
        for old in state.get("superseded", []):
            if old["key"] != "joint/all/report" or old["job"]["status"] != "ok":
                continue
            prior = old["job"]["summary"]
            item = read(idx.control()/(prior["key"]+".json"))
            check(item["batch"] == BATCH and item["archive"] == prior["receipt"]
                  and not item["reports"] and item.get("archived_reports") and delivery.accepted(item),
                  "superseded report custody")
    return dict(batch=BATCH, counts=counts, verified=len(receipts), receipts=receipts, reuse=reuse,
                attempts_failed=failures, peak=peak, first_exit=first, initial=initial, post=post,
                refill=state["refill"], contention=state["contention"], resumes=state["resumes"])


def report(study, out):
    from .narrative import markdown
    from .compare import key
    qc = verify_all(study.state, final=False)
    root = out/"product"
    root.mkdir(exist_ok=True)
    summary = {}
    for f in FREQ:
        stage = study.part("compare","all",f)/"product"
        summary[f] = dict(results=read(stage/"paired.json"), resources=read(stage/"resources.json"),
                          init=read(stage/"initial/identity.json"), sources=read(stage/"sources.json"),
                          device=read(study.part("train", ALIGNED, f)/"device.json"),
                          rng=read(study.part("score", ALIGNED, f)/"rng.json"))
    def screening(split):
        values = {f:summary[f]["results"][MAIN+"/"+split]["deltas"][key(PAIRS[0])]["mean"] for f in FREQ}
        mean, worst = np.mean(list(values.values())), max(values.values())
        return dict(mean=mean, worst=worst, frequency=max(values, key=values.get),
                    passed=bool(mean <= SPEC["review_mean"] and worst <= SPEC["review_max"]))
    validation = screening("validation")
    write(root/"validation_lock.json", validation)
    test = screening("test")
    write(root/"QC.json", dict(qc, passed=True, validation=validation, test=test,
                               validation_digest=sha(root/"validation_lock.json")))
    write(root/"summary.json", summary)
    write(root/"manifest.json", dict(registration=read(ops()/"registration.json"), jobs=study.state["jobs"],
          runs=study.state["runs"], events=study.state["events"], versions=study.state["versions"],
          superseded=study.state.get("superseded", [])))
    write(root/"scheduler.json", {k: study.state[k] for k in ("lock_files","allowed","resumes","contention")})
    for failure in qc["attempts_failed"]:
        token = failure["token"]
        src = ops()/"attempts"/token
        for file in src.glob("*.json"):
            include(file, root/"failures"/token/file.name)
        attempt, = [a for a in study.state["jobs"][failure["key"]]["attempts"] if a["token"] == token]
        include(Path(attempt["log"]), root/"failures"/token/"worker.log")
    for name in ("dispatch.jsonl","resources.jsonl"):
        if not (root/name).exists():
            shutil.copyfile(ops()/name, root/name)
    text = markdown(study, summary, validation, test, qc)
    (root/"REPORT.md").write_text(text, encoding="utf-8")
    result = deliver(study, out, study.state["runs"], "四次训练，八次只读复用，240 个正式评分单元和 2h 第 82 轮诊断 10 单元，科学 QC 通过", True)
    mark_previous(study, result["generation"], batch=BATCH)
    return result
