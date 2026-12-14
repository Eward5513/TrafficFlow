"""Assemble a review generation from verified CPU2 originals, including partial runs."""
from collections import defaultdict
from pathlib import Path
import shutil
from statistics import mean, stdev

import torch

from ..cost_sensitive.report import merge
from ..frozen.store import KEYS, SIDES, checked, ref, tag
from ..protocol import SIZE, read, records, require, table, write
from .design import HERE, LIGHT, MAE, methods
from .scheduler import verify_files, verify_slot


def training(folder, locks, errors):
    matrix, history, learning, weights = [], [], [], []
    for key in KEYS:
        for m in methods(key):
            item = locks.get(key, {}).get("methods", {}).get(m)
            spec = dict(key=key, method=m)
            if not item:
                reason = errors.get(m+"/"+key, errors.get("light/"+key) if m in LIGHT else None)
                errors[key+"/"+m] = reason or "no verified selection"
                matrix.append(dict(**spec, status=errors[key+"/"+m]))
                continue
            slot = read(checked(item))
            verify_slot(slot)
            best = slot["best"][MAE]
            init = slot["initial"]
            matrix.append(dict(**spec, status="trained", epochs=slot["step"], stop=slot["stop"],
                               best_epoch=best["step"], validation_mae=best["validation"]["inflow_mae"],
                               trainable=init["count"], mlp_sha=init["mlp_sha"], prefix_sha=init.get("prefix_sha"),
                               epoch_seconds=sum(r["seconds"] for r in slot["history"]),
                               best_sha=best["file"]["sha256"], resume_sha=slot["last"]["sha256"],
                               cpu2_verified=slot["archive_verified"]))
            for row in slot["history"]:
                base = dict(**spec, epoch=row["step"])
                history.append(dict(**base, **{k: v for k, v in row.items()
                                    if k not in ("learning", "validation", "step")}, **row["validation"]))
                for group, values in row["learning"].items():
                    g = init["groups"][group]
                    learning.append(dict(**base, group=group, count=g["count"], initial_sha=g["sha256"],
                                         optimizer_coverage=init["optimizer_coverage"], **values))
            if m.startswith("F"):
                state = torch.load(checked(best["file"]), map_location="cpu", weights_only=True)
                norms = state["mlp.0.weight"].reshape(-1, 12, 96).double().norm(dim=(0, 2))
                for t, norm in enumerate(norms):
                    weights.append(dict(**spec, epoch=best["step"], slot=t, frobenius=float(norm),
                                        share=float(norm/norms.sum()) if norms.sum() else None))
    for name, rows in (("snapshot_selection", matrix), ("classifier_history", history),
                       ("parameter_learning", learning), ("temporal_weights", weights)):
        if rows:
            table(folder/(name+".csv"), rows)
    costs = []
    by_key = {(r["key"], r["method"]): r for r in matrix if r["status"] == "trained"}
    for key in KEYS:
        for m, base in (("T-CE", "F64"), ("T-MAE", "F64-MAE")):
            if (key, m) in by_key and (key, base) in by_key:
                a, b = by_key[key, m], by_key[key, base]
                costs.append(dict(key=key, method=m, baseline=base,
                                  extra_trainable=a["trainable"]-b["trainable"],
                                  extra_seconds=a["epoch_seconds"]-b["epoch_seconds"],
                                  mean_epoch_seconds=a["epoch_seconds"]/a["epochs"],
                                  baseline_mean_epoch_seconds=b["epoch_seconds"]/b["epochs"]))
    if costs:
        table(folder/"tsf_overhead.csv", costs)
    return matrix


def summaries(folder, metrics, details, matrix, errors):
    seeds, summaries = [], defaultdict(list)
    for slot in matrix:
        key, method = slot["key"], slot["method"]
        if slot["status"] != "trained":
            continue
        def matches(r):
            return r["key"] == key and r["method"] == method
        for split in SIDES:
            rows = [r for r in metrics if matches(r) and r["split"] == split]
            grouped = [r for r in details if matches(r) and r["split"] == split]
            count = 25 if split == "test" else 20
            draws = [float(r["inflow_mae"]) for r in grouped if r["scope"] == "seed"]
            if (len(rows) != 1 or int(rows[0]["rows"]) != count*SIZE or
                    sum(r["scope"] == "daily" for r in grouped) != count or
                    len(draws) != (1 if split == "train" else 5)):
                errors[f"{key}/{method}/{split}"] = "incomplete paired scores"
                continue
            seeds.append(dict(key=key, method=method, split=split, mean=mean(draws),
                              sample_std=stdev(draws) if len(draws) > 1 else None))
            for axis, value in (("group", key[0]), ("frequency", key.split("_")[1])):
                summaries[axis, value, method, split].append(rows[0])
    if seeds:
        table(folder/"seed_summary.csv", seeds)
        rows = []
        for (axis, value, method, split), parts in summaries.items():
            cols = ("inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae", "overall_mae",
                    "raw_mae", "objective", "inflow_wape", "regret", "vs_fixed", "vs_router")
            rows.append(dict(axis=axis, value=value, method=method, split=split, objects=len(parts),
                             **{k: mean(float(r[k]) for r in parts) for k in cols if all(r.get(k) for r in parts)}))
        table(folder/"macro_metrics.csv", rows)


def narrative(qc, matrix, metrics, details, pairs):
    lines = ["# AFR v5 完整时序与独立 TSF", "",
             f"状态 {qc['status']}，训练 {qc['trained']}/50，完成分侧审计 {qc['audits']}/24。"
             f"已验收 GPU 阶段共用 {qc['gpu_hours']:.4f} 卡时，仅作统计。缺口和停止原因见 BLOCKERS.md。",
             "原 v2 仍为 partial。C_1h 沿用已验证的 56 个 v2 日块和 9 个 v3 补缺块。",
             "主结果用验证流入 MAE 选轮，logits 并列选专家 0。差值为当前减对照，负值表示误差更低。",
             f"阈值附录完成 {qc['thresholds']}/8 个对象，只用验证选择阈值。",
             "五次采样共享模型与日期。历史测试已查看，本次仅作探索性比较。", "",
             "|对象|方法|最佳轮/实训|参数|训练/验证/测试流入 MAE|测试流入 BA|生产 BA|专家1比例|减固定|减融合|减原路由|减 TimeE|优于固定的测试日|",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    index = {(r["key"], r["method"], r["split"]): r for r in metrics}
    def fmt(value):
        return "缺" if value in ("", None) else f"{float(value):.6f}"
    for slot in matrix:
        if slot["status"] != "trained":
            continue
        key, m = slot["key"], slot["method"]
        side = [index.get((key, m, s), {}) for s in SIDES]
        days = [r for r in details if r["scope"] == "date" and r["split"] == "test"
                and r["key"] == key and r["method"] == m]
        lines.append("|"+"|".join([key, m, f"{slot['best_epoch']}/{slot['epochs']}", str(slot["trainable"]),
            " / ".join(fmt(r.get("inflow_mae")) for r in side),
            *[fmt(side[-1].get(k)) for k in ("inflow_balanced_accuracy", "production_balanced_accuracy", "route1",
                                             "vs_fixed", "vs_blend", "vs_router", "vs_Base")],
            f"{sum(float(r['vs_fixed']) < 0 for r in days)}/{len(days)}" if days else "缺"])+"|")
    lines.extend(["", "## 测试配对", ""])
    grouped = defaultdict(list)
    for row in pairs:
        if row["split"] == "test" and row["scope"] == "pooled" and row["baseline"] in methods(row["key"]):
            grouped[row["method"], row["baseline"]].append(float(row["delta_inflow_mae"]))
    for (m, base), values in grouped.items():
        lines.append(f"- {m} 减 {base} 平均 {mean(values):.6f}，{sum(v < 0 for v in values)}/{len(values)} 个对象降低。")
    lines.extend(["", "## 判读限制", "",
                  "Flatten 同时增加首层参数，需连同宽度对照阅读。权重范数不等于因果重要性，均值替换可能偏离训练分布。",
                  "独立 TSF 增加参数与计算，差值不能单独归因于路由。训练时间见 snapshot_selection，卡时见 gpu_hours。",
                  "ST 是代理梯度。MAE 训练的分数不保证校准。专家比例变化和 Oracle 上界都不能证明可路由性。",
                  "高代价按 v3 验证 q75 严格划分。收益以全部行数为分母，缺类 BA 和无有效分母的比率留空。",
                  "部署固定专家和融合在验证集锁定。posthoc_fixed 仅作事后诊断。"])
    return "\n".join(lines)


def report(req, folder):
    inp = req["inputs"]
    errors = inp["errors"].copy()
    upstream = inp["upstream"]
    results = upstream["results"]
    lifetime = dict(session=inp["resident"], original={})
    sources, caches, decisions, tables, resources = {}, {}, {}, defaultdict(list), []
    thresholds = {}
    for name, result in sorted(results.items()):
        stage, key = name.split("/")
        files = result["files"]
        verify_files(stage, files)
        resources.append({k: v for k, v in result.items() if k not in ("files", "implementation", "versions")})
        if stage == "source":
            sources[key] = read(checked(files["dataset.json"]))
        elif stage in ("cache", "test"):
            caches[name] = read(checked(files["cache.json"]))
            if stage == "cache":
                doc = caches[name]
                record = read(Path(doc["resident_log"]))[key]
                require([record[k] for k in ("device", "inode", "bytes")] == doc["shared_identity"],
                        "resident log identity")
                lifetime["original"][key] = record
            else:
                decisions[key+".test"] = read(checked(files["decision_manifest.json"]))
        elif stage == "score":
            decisions[key] = read(checked(files["decision_manifest.json"]))
        elif stage in ("audit", "threshold"):
            if stage == "threshold":
                thresholds[key] = read(checked(files["threshold_lock.json"]))
            for filename, item in files.items():
                if filename.endswith(".csv"):
                    tables[filename].append(checked(item))
    locks = {k: read(checked(v)) for k, v in upstream["selections"].items() if v}
    for key, ds in sources.items():
        other = "E"+key[1:]
        if key.startswith("C") and other in sources:
            def alignment(v):
                return [(tag(b), b["target_sha"], b["observed_sha"], b["inputs"]["all_sp_c.npz"]["sha256"])
                        for b in v["blocks"]]
            if alignment(ds) != alignment(sources[other]):
                errors[key] = "C/E window mismatch"
    for filename, paths in tables.items():
        merge(paths, folder/filename)
    def rows(name):
        return list(records(folder/name)) if name in tables else []
    metrics = rows("classifier_metrics.csv")
    details = rows("metrics_by_day_seed.csv")
    matrix = training(folder, locks, errors)
    summaries(folder, metrics, details, matrix, errors)
    trained = sum(r["status"] == "trained" for r in matrix)
    audits = sum(name.startswith("audit/") for name in results)
    for key, doc in decisions.items():
        k, split = key.split(".")
        require(doc["selection"] == upstream["selections"][k] and doc["split"] == split, "barrier identity")
    gpu = [dict(generation=r["generation"], stage=r["stage"], key=r["key"], uuid=r["uuid"],
                seconds=r["seconds"], hours=r["seconds"]/3600, peak_bytes=r["gpu_peak_bytes"])
           for r in resources if r["uuid"]]
    hours = sum(r["hours"] for r in gpu)
    passed = not errors and trained == 50 and audits == len(decisions) == 24 and len(caches) == 16 and len(thresholds) == 8
    qc = dict(generation=req["generation"], package=req["key"], status="complete" if passed else "partial",
              passed=passed, trained=trained, audits=audits, thresholds=len(thresholds), gpu_hours=hours, blockers=errors)
    write(folder/"QC.json", qc)
    write(folder/"REPORT.md", narrative(qc, matrix, metrics, details, rows("paired_comparisons.csv")))
    write(folder/"BLOCKERS.md", "# "+qc["status"]+"\n\n"+("\n".join(f"- {k} {v}" for k, v in errors.items()) or "无"))
    write(folder/"plan.json", req["plan"])
    write(folder/"source_manifest.json", dict(**inp, code=req["code"], versions=req["versions"]))
    write(folder/"dataset_manifest.json", sources)
    write(folder/"cache_manifest.json", caches)
    write(folder/"selection_lock.json", {k: dict(lock, methods={m: read(checked(v)) for m, v in lock["methods"].items()})
                                         for k, lock in locks.items()})
    write(folder/"decision_manifest.json", decisions)
    write(folder/"threshold_lock.json", thresholds)
    write(folder/"gpu_hours.json", dict(completed_hours=hours, workers=gpu))
    write(folder/"resident.json", lifetime)
    if resources:
        table(folder/"resources.csv", resources)
    if gpu:
        table(folder/"gpu_hours.csv", gpu)
    if caches:
        table(folder/"replay_qc.csv", [dict(task=k, block=row["block"], seconds=row["seconds"],
              mean_max=row["qc"]["mean_max"], flips=row["qc"]["flips"], adjudication_issues=row["qc"]["issues"],
              **row["qc"]["point"]) for k, doc in caches.items() for row in doc["blocks"]])
    shutil.copyfile(HERE/"README.md", folder/"README.md")
    entries = [dict(ref(p), path=p.name) for p in sorted(folder.iterdir())]
    write(folder/"artifact_manifest.json", dict(generation=req["generation"], signature=req["signature"],
                                               status=qc["status"], package=req["key"], files=entries))
    return not passed
