"""Pair by exact support, seal per-model evidence, compare frequencies, then verify the batch."""
from collections import Counter
import shutil
import os
from pathlib import Path

import numpy as np

import experiment_delivery as delivery
import experiment_index as idx
from ..share96.parts import verify
from . import (ARMS, BATCH, FREQ, GROUPS, INITIAL_LIMIT, HISTORY, MAIN, PROBE, PROBES, REPORT, ROLES,
               SPEC, SPLITS, UNITS, check, digest, matrix, ops, read, sha, write)
from .compare import compare_results, PAIRS


def product(study, out, runs, scope, reports=()):
    data = out/"product"
    generation = study.state["jobs"][study.key]["generation"]
    module = "posgen96"
    request = dict(batch=BATCH, generation=generation, runs=sorted(runs), scope=scope,
                   reports=list(reports), module=module)
    write(data/"delivery_request.json", request)
    send = delivery.handoff if reports else delivery.deliver
    item = send(data, REPORT, **request)
    check(delivery.accepted(item), "unverified delivery")
    write(out/"delivery.json", item)
    return dict(key=item["key"], receipt=item["archive"], generation=generation)


def include(src, dst):
    # All staging is on one CPU2 device. Hard links only reference immutable completed files.
    if dst.exists():
        check(sha(src) == sha(dst), f"immutable member changed {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)


def collect(study, key, dest):
    source = study.path(key)
    job = study.state["jobs"][key]
    done = verify(source, job["signature"])
    check(done["checksum"] == job["checksum"], key)
    for name in (*done["files"], "done.json"):
        include(source/name, dest/name)
    for attempt in job["attempts"]:
        include(Path(attempt["log"]), dest/"logs"/(attempt["token"]+".log"))
    write(dest/"attempts.json", job["attempts"])


def archive(study, out):
    root = out/"product"
    f, a = study.freq, study.arm
    job = study.source()
    for stage in (["history"] if a in HISTORY else ["train", "publish"])+["replay", "score"]:
        collect(study, f+"/"+a+"/"+stage, root/stage)
    # Small immutable index copies allow standalone lookup by road ID, date and sample.
    for name in ("groups.json", "index.csv", "windows.csv", "test_windows.csv", "data.json", "history_check.json",
                 "slots.csv", "slot_ids.json", "calendar_hits.json", "inputs.json"):
        include(study.prep(f)/name, root/"lookup"/name)
    summary = study.state["jobs"][f+"/"+a+"/score"]["summary"]
    check(summary["units"] == UNITS, "score units")
    write(root/"QC.json", dict(passed=True, source=job, units=UNITS, probes=summary["probes"],
          layout="[final,raw] × window × road × state, CPU2 训练目录及两角色 SHA 见 source"))
    return product(study, out, [job["relative"]],
                   f"{f} {a} {job['run_id']}，双角色 {UNITS} 单元，探针 {summary['probes']} 窗，QC 通过")


def init_pairs(study, out):
    from MSTT.rep_evidence import ROOT
    from MSTT.run_contract import _torch_load
    common, initial = None, {}
    for a in ARMS:
        root = study.run(study.freq+"/"+a)/ROOT
        identity = read(root/"identity.json")
        equal = [identity[k] for k in ("rng", "input_hashes", "data", "sample", "common")]
        equal.append({k:v for k,v in identity["initial_hashes"].items() if not k.startswith("adaptive.")})
        initial[a] = _torch_load(root/"initial.pt")
        if common is None:
            common = equal
        check(equal == common and identity["matched_fresh_E"], "fresh E consistency")
    import torch
    check(torch.equal(initial["NR"]["adaptive.pe_table"], initial["NTR"]["adaptive.pe_table"]), "RPE8")
    left, right = initial["C750"], initial["C1078"]
    table, slots = "adaptive.adaptive_embedding", "adaptive.slot_ids"
    check(torch.equal(left[table], right[table][:, :752]), "Xavier prefix")
    changed = (left[table][:, left[slots]] != right[table][:, right[slots]]).any(-1).any(0)
    check(torch.equal(changed, left[slots] != right[slots]), "mapping-dependent initial values")
    write(out/"initial.json", dict(common=digest(common), changed_roads=int(changed.sum()),
                                    changed_nodes=torch.where(changed)[0].tolist()))


def compare(study, out):
    f, root = study.freq, out/"product"
    collect(study, f+"/data/prepare", root/"input")
    init_pairs(study, root)
    summaries = {a: read(study.part("score", a)/"summary.json") for a in GROUPS}
    sources = {a: read(study.part("archive", a)/"delivery.json")["archive"] for a in GROUPS}
    write(root/"archives.json", sources)
    compare_results(study, root, summaries)
    write(root/"QC.json", dict(passed=True, frequency=f, scores=len(GROUPS)*UNITS, pair_count=len(PAIRS)))
    return product(study, out, [s["source"]["relative"] for s in summaries.values()],
                   f"{f} 八组，{len(GROUPS)*UNITS} 个评分单元，初始化、同窗配对及分组贡献闭合")


def verify_all(state, final=True):
    from .queue import leases
    from ..share96.scheduler import group_alive
    peak, _, initial, first = leases(state["events"], final=True)
    check(state["first_exit"] == first and state["lifted"] and state["initial_peak"] == initial
          and state["refill"]["cycle"] == first["cycle"], "startup handoff")
    post = max([len(state["refill"]["active"])] + [
        len(t["concurrent"])+1 for job in state["jobs"].values() for t in job["attempts"]
        if t["uuid"] and t["started"] >= first["time"]])
    methods, coverage = Counter(), Counter()
    check(state["plan"] == matrix() and state["jobs"].keys() == state["plan"].keys()
          and initial <= INITIAL_LIMIT and peak == state["peak"], "matrix or peak")
    report_key = "joint/all/report"
    receipts, count, probes, failed = {}, 0, 0, []
    for key, job in state["jobs"].items():
        if key == report_key and not final:
            continue
        check(job["status"] == "ok", (key, job["status"]))
        folder = Path(state["root"])/"evidence"/key/job["generation"]
        done = verify(folder, job["signature"])
        check(done["checksum"] == job["checksum"] and done["result"] == job["summary"], key)
        stage = key.split("/")[-1]
        if stage == "train":
            result = job["summary"]
            check(result["training"] and result["evaluation"] and result["epochs"] == 100
                  and result["run_id"] == state["runs"][key.rsplit("/", 1)[0]]["run_id"], key)
        if stage == "history":
            check(job["summary"]["reuse"] and job["summary"]["run"] == SPEC["sources"][key.split("/")[0]][key.split("/")[1]], key)
        if stage in ("replay", "score"):
            arm = key.split("/")[1]
            check(job["summary"]["units"] == UNITS and job["summary"]["probes"] ==
                  (PROBES if arm in PROBE else 0), key)
            if stage == "replay":
                coverage[arm] += job["summary"]["units"]
                methods.update(job["summary"]["methods"])
        for attempt in job["attempts"]:
            if not attempt["receipt"]["ok"]:
                failed.append([key, attempt["token"], attempt["receipt"].get("error")])
        if job.get("pid"):
            check(not group_alive(job["pid"]), "live process group "+key)
        if stage == "score":
            check(job["summary"]["scientific_qc"], key)
            count += job["summary"]["units"]
            probes += job["summary"]["probes"]
        if stage in ("archive", "compare", "publish", "report"):
            item = read(idx.control()/(job["summary"]["key"]+".json"))
            check(item["batch"] == BATCH and delivery.accepted(item) and item["archive"] == job["summary"]["receipt"],
                  "unverified CPU2 product "+key)
            if stage == "publish":
                check(job["summary"]["published"] and job["summary"]["verified"]
                      and item["archive"]["path"] == state["runs"][key.rsplit("/", 1)[0]]["relative"], key)
            else:
                check(item["generation"] == job["generation"] == Path(item["archive"]["path"]).name, key)
            receipts[key] = item["archive"]
    expected = len(FREQ)*(len(ARMS)+len(GROUPS)+1)+int(final)
    check(len(receipts) == expected and count == len(FREQ)*len(GROUPS)*UNITS == sum(methods.values())
          and probes == len(FREQ)*len(PROBE)*PROBES and all(coverage[a] == len(FREQ)*UNITS for a in GROUPS),
          "coverage")
    return dict(batch=BATCH, verified=len(receipts), peak=peak, units=count, probes=probes,
                attempts_failed=failed, receipts=receipts, methods=methods, coverage=coverage,
                initial=initial, post=post, first_exit=first, refill=state["refill"])


def link_archives(study, receipts):
    """Only link products after verification. Keep the original publication receipt intact."""
    for f in FREQ:
        prep = idx.event("audit", ["progress", f+"/data"], BATCH)
        prep.update(archive=receipts[f+"/all/compare"], runs="同频八组共用输入，见分频原件 input/")
        idx.update(prep)
        for a in GROUPS:
            key = f+"/"+a
            audit = receipts[key+"/archive"]
            if a in HISTORY:
                item = idx.event("audit", ["progress", key], BATCH)
                item["archive"] = audit
            else:
                item = delivery.training_event(study.state["runs"][key]["relative"], BATCH)
                check(item["archive"] == receipts[key+"/publish"], key)
                item["audit_archive"] = audit
            idx.update(item)


def mark_previous(study, generation, *, batch=BATCH):
    # Old archives, sealed delivery.json and the hashes of their original reports stay available.
    for old in study.state.get("superseded", []):
        if old["key"] != study.key or old["job"]["status"] != "ok":
            continue
        prior = old["job"]["summary"]
        item = read(idx.control()/(prior["key"]+".json"))
        check(item["batch"] == batch == study.name and item["archive"] == prior["receipt"], prior["key"])
        if not item["reports"]:
            continue
        item["archived_reports"], item["reports"] = item["reports"], {}
        item["scope"] += f"。此版仅供追溯，后续联合报告代次为 {generation}"
        idx.update(item)


def across(root, effects):
    result = {}
    for key in effects[FREQ[0]]:
        result[key] = {}
        for a,b in PAIRS:
            records = [effects[f][key][a+b] for f in FREQ]
            row = dict(delta=np.mean([x["delta"] for x in records]))
            for axis in ("band", "peak", "observed", "cross"):
                names = [r["group"] for r in records[0][axis]]
                check(all(names == [r["group"] for r in x[axis]] for x in records), "frequency strata")
                contributions = np.mean([[r["contribution"] for r in x[axis]] for x in records], 0)
                check(abs(contributions.sum()-row["delta"]) < 1e-9, axis)
                row[axis] = dict(zip(map(str, names), contributions))
            result[key][a+b] = row
    write(root/"across.json", result)
    # Fixed-axis plot of the primary validation contrasts. Keep graphics with the raw evidence.
    bars = [(a,f,effects[f][MAIN+"/validation"][a+"E"]["delta"]) for a in ARMS for f in FREQ]
    factor = 320/max(.02, max(abs(d) for _,_,d in bars))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="640">',
           '<rect width="960" height="640" fill="white"/>',
           '<g font-family="sans-serif" font-size="16" fill="#142533">',
           '<text x="20" y="30">PosGen96 | validation inflow MAE difference from E</text>',
           '<path d="M510 45 V620" stroke="#142533"/>']
    for i,(a,f,d) in enumerate(bars):
        y = 55+i*35
        x = 510+min(0,d*factor)
        color = "#166c64" if d < 0 else "#b64d28"
        svg.extend([f'<text x="20" y="{y+16}">{a} / {f}</text>',
                    f'<rect x="{x}" y="{y}" width="{abs(d*factor)}" height="20" fill="{color}"/>',
                    f'<text x="850" y="{y+16}">{d:+.6f}</text>'])
    (root/"validation.svg").write_text("\n".join(svg+["</g></svg>"]), encoding="utf-8")


def report(study, out):
    root = out/"product"
    root.mkdir(exist_ok=True)
    qc = verify_all(study.state, final=False)
    link_archives(study, qc["receipts"])
    effects = {f: read(study.part("compare", "all", f)/"product/effects.json") for f in FREQ}
    def decision(split):
        values = {}
        for a in ARMS:
            deltas = [effects[f][MAIN+"/"+split][a+"E"]["delta"] for f in FREQ]
            mean, worst = float(np.mean(deltas)), max(deltas)
            values[a] = dict(mean=mean, worst=worst, frequency=FREQ[deltas.index(worst)],
                             passed=mean <= SPEC["review_mean"] and worst <= SPEC["review_max"])
        return values
    locked = decision("validation")
    write(root/"validation_lock.json", locked)
    validation_sha = sha(root/"validation_lock.json")
    repeat = decision("test")
    summary, geometry = {}, {}
    for f in FREQ:
        summary[f] = {a: read(study.part("score", a, f)/"summary.json") for a in GROUPS}
        geometry[f] = {a: {r: read(study.part("replay", a, f)/r/"geometry.json") for r in ROLES} for a in GROUPS}
    write(root/"QC.json", dict(qc, validation_lock=validation_sha, validation=locked, test=repeat))
    write(root/"manifest.json", dict(registration=read(ops()/"registration.json"), jobs=study.state["jobs"],
          events=study.state["events"], versions=study.state["versions"], sources=study.state["runs"],
          superseded=study.state.get("superseded", [])))
    write(root/"summary.json", summary)
    write(root/"effects.json", effects)
    across(root, effects)
    for key, job in study.state["jobs"].items():
        for a in job["attempts"]:
            if "receipt" in a and not a["receipt"]["ok"]:
                folder = ops()/"attempts"/a["token"]
                for p in folder.glob("*.json"):
                    include(p, root/"failures"/a["token"]/p.name)
                include(Path(a["log"]), root/"failures"/a["token"]/"worker.log")
    for name in ("dispatch.jsonl", "resources.jsonl"):
        if not (root/name).exists():
            shutil.copyfile(ops()/name, root/name)
    write(root/"scheduler.json", {k: study.state[k] for k in ("lock_files", "allowed", "resumes", "contention")})
    from .narrative import markdown
    text = markdown(study, summary, effects, geometry, locked, repeat, qc)
    (root/"REPORT.md").write_text(text, encoding="utf-8")
    result = product(study, out, [r["relative"] for r in study.state["runs"].values()],
                     f"16 次新训练与 16 个历史运行，{qc['units']} 个评分单元，{qc['probes']} 个模型探针窗，双角色科学 QC 通过", ["REPORT.md"])
    mark_previous(study, result["generation"])
    return result
