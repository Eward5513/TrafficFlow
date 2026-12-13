"""Publish the available evidence even when some model slots are blocked."""
from collections import defaultdict
import csv
from pathlib import Path
import shutil

from ..frozen.store import KEYS, checked
from ..protocol import SIZE, digest, read, records, require, table, write
from .design import BA, MAE, NEW, REFERENCE, REPAIR, archive

MAIN = ("classifier_metrics", "metrics_by_day_seed", "confusion_matrices", "route_regret", "gap_cost_bins")
APPENDIX = ("threshold_selection", "threshold_metrics", "score_gap_bins")


def merge(paths, dest):
    fields = {}
    for path in paths:
        with path.open(encoding="utf-8", newline="") as f:
            fields.update(dict.fromkeys(next(csv.reader(f))))
    with dest.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        for path in paths:
            writer.writerows(records(path))


def collect(result, names, files):
    manifest = checked(result["product"])
    entries = {e["path"]: e for e in read(manifest)["files"]}
    for name in names:
        path = manifest.parent/(name+".csv")
        checked(dict(entries[path.name], path=str(path)))
        files[name].append(path)
    return manifest.parent


def histories(locks, folder):
    slots, history = [], []
    for key in KEYS:
        lock = locks.get(key)
        for method in [REFERENCE, *NEW]:
            slot = lock["methods"][method] if lock else {}
            meta = dict(key=key, method=method, origin=slot.get("origin"), status=slot.get("status", "blocked"),
                        objective=method, stop=slot.get("stop"), last=slot.get("step"), error=slot.get("error"),
                        dataset_sha=lock and lock["dataset_sha"], checkpoint_sha=lock and lock["checkpoint_sha"],
                        scale=lock and lock["constants"]["scale"], init_sha=slot.get("init_sha"))
            slots.append(dict(**meta, selected=bool(lock and lock["deployment"] == method),
                              **{s: slot.get("best", {}).get(s, {}).get("step") for s in (MAE, BA)}))
            if "history" not in slot:
                continue
            for row in read(checked(slot["history"])):
                common = {k: v for k, v in row.items() if k not in ("train", "validation")}
                for split in ("train", "validation"):
                    extra = common if split == "train" else {k: v for k, v in common.items()
                            if k not in ("online_loss", "gradient_norm", "update_norm")}
                    history.append(dict(**meta, **extra, split=split, **row[split]))
    table(folder/"snapshot_selection.csv", slots)
    if history:
        table(folder/"classifier_history.csv", history)
    return slots


def compare(metrics):
    rows = []
    for r in metrics:
        if r["method"] not in NEW or r["snapshot"] != MAE:
            continue
        reference = REFERENCE if r["method"] == "I_CE" else "I_CE"
        other = next((v for v in metrics if v["method"] == reference and v["snapshot"] == MAE and
                      v["key"] == r["key"] and v["split"] == r["split"]), None)
        row = dict(r, contrast=reference)
        if other:
            for field in ("inflow_mae", "production_balanced_accuracy", "inflow_balanced_accuracy",
                          "route1", "high_contribution", "recovery"):
                if r.get(field) and other.get(field):
                    row["change_"+field] = float(r[field])-float(other[field])
        rows.append(row)
    return rows


def fmt(v):
    return "NA" if v in (None, "") else f"{float(v):.5f}"


def markdown(qc, metrics, locks, threshold):
    lines = ["# 冻结专家上的代价敏感硬路由", "",
             f"主实验 {qc['main']['status']}，完成评分 {len(qc['main']['evaluated'])}/8 个对象，"
             f"新损失实际训练 {qc['main']['trained']}/24 条。阈值附录 {qc['threshold']['status']}。",
             "历史 v2 主 QC 仍为 partial。C_1h 补缺仅允许按实测代价解释的离散翻转，"
             "候选通过数值容差时仍可能存在部署差异。原失败记录与本次补缺证据见 repair。",
             "", "下表按验证流入 MAE 快照比较。三项依次为训练、验证、测试。其余列为测试侧。"
             "高代价贡献以全部道路窗口为分母，差值为方法减对照。双快照和各采样详见 CSV。", "",
             "|对象|方法|步数|流入 MAE|production BA|流入 BA|高代价贡献|减固定|减 TimeE|兑现率|",
             "|---|---|---:|---|---|---|---:|---:|---:|---:|"]
    lookup = {(r["key"], r["method"], r["snapshot"], r["split"]): r for r in metrics}
    for key in KEYS:
        for method in [REFERENCE, *NEW]:
            val = [lookup.get((key, method, MAE, side), {}) for side in ("train", "validation", "test")]
            last = val[-1]
            def triple(field):
                return " / ".join(fmt(v.get(field)) for v in val)
            cells = [key, method, last.get("step", "NA"), triple("inflow_mae"),
                     triple("production_balanced_accuracy"), triple("inflow_balanced_accuracy")]
            cells.extend(fmt(last.get(k)) for k in ("high_contribution", "vs_fixed", "vs_Base", "recovery"))
            lines.append("|"+"|".join(cells)+"|")
    lines.extend(["", "## 验证预选与高代价差异", "",
                  "预选只比较三种新损失。差值的负号表示流入误差或高 gap 贡献下降。"])
    for key, lock in locks.items():
        name = lock["deployment"]
        if not name:
            lines.append(f"- {key} 无完整三方法预选。")
            continue
        r = lookup.get((key, name, MAE, "test"))
        if r:
            lines.append(f"- {key} 预选 {name}。测试流入 MAE 减 P_CE 为 {fmt(r.get('vs_P_CE'))}，"
                         f"减 I_CE 为 {fmt(r.get('vs_I_CE'))}。高 gap 对固定专家的全量收益为 {fmt(r['high_gain'])}。")
    if threshold:
        lines.extend(["", "## 验证阈值附录", "", "按原分数排序，每组同分样本整体移动。下表只使用验证锁定的阈值。",
                      "", "|对象|方法|测试默认 MAE|验证 MAE 阈值下测试 MAE|验证 BA 阈值下测试 MAE|",
                      "|---|---|---:|---:|---:|"])
        by_method = defaultdict(dict)
        for r in threshold:
            if r["split"] == "test":
                by_method[r["key"], r["method"]][r["purpose"]] = r["inflow_mae"]
        for (key, m), row in by_method.items():
            lines.append("|"+"|".join([key, m]+[fmt(row.get(k)) for k in ("default", MAE, "best_inflow_ba")])+"|")
    lines.extend(["", "I_CE 与 P_CE 比较标签变化。两个代价目标各与 I_CE 比较。"
                  "阈值调整单列，代价训练的分数不保证校准。测试此前已查看，五个采样共享日期和模型种子。"
                  "结论仅限本批权重、mean96、固定 MLP 和训练预算。性能下降、早停或用完预算本身不构成 QC 失败。"])
    return "\n".join(lines)


def report(req, folder, usage):
    upstream, errors = req["upstream"], req["errors"].copy()
    files, datasets, locks, decisions, thresholds = defaultdict(list), {}, {}, {}, {}
    inputs = {**upstream.get("source", {}), **upstream.get("repair", {})}
    for key, result in inputs.items():
        datasets[key] = read(checked(result["product"]))["dataset"]
    for key, result in upstream["fit"].items():
        locks[key] = read(checked(result["product"]))
        for name, slot in locks[key]["methods"].items():
            if slot["status"] == "blocked":
                errors[key+"/"+name] = slot["error"]
    metrics = []
    for key in KEYS:
        if key not in upstream["evaluate"]:
            continue
        result = upstream["evaluate"][key]
        path = collect(result, MAIN, files)
        decision = read(path/"decision_manifest.json")
        require(decision["dataset_sha"] == digest(datasets[key]) == locks[key]["dataset_sha"] and
                read(checked(decision["selection"])) == locks[key] and len(decision["files"]) == 65, key)
        decisions[key] = decision
        rows = list(records(path/"classifier_metrics.csv"))
        expected = {(m, purpose) for m, slot in locks[key]["methods"].items() for purpose in slot["best"]}
        for split, days in (("train", 20), ("validation", 20), ("test", 25)):
            subset = [r for r in rows if r["split"] == split]
            require(expected <= {(r["method"], r["snapshot"]) for r in subset}
                    and all(int(r["rows"]) == days*SIZE for r in subset), key+" support")
        metrics.extend(rows)
    annex = []
    for key in KEYS:
        if key not in upstream.get("threshold", {}):
            continue
        result = upstream["threshold"][key]
        path = collect(result, APPENDIX, files)
        thresholds[key] = read(path/"threshold_lock.json")
        require(thresholds[key]["selection"] == decisions[key]["selection"], "threshold selection")
        annex.extend(records(path/"threshold_metrics.csv"))
    for name, paths in files.items():
        merge(paths, folder/(name+".csv"))
    slots = histories(locks, folder)
    pairs = compare(metrics)
    if pairs:
        table(folder/"objective_comparison.csv", pairs)
    repair = folder/"repair"
    shutil.copytree(archive()/"failures/C_1h", repair/"original")
    attempt = Path(inputs[REPAIR]["attempt"]) if REPAIR in inputs else Path(req["session"])/"repair"/REPAIR
    if attempt.exists():
        for path in [*attempt.glob("*.json"), *attempt.glob("replay/*.json")]:
            if path.name != "request.json":
                dest = repair/"current"/path.relative_to(attempt)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, dest)
    resources = [dict(stage="report", key=req["key"], **usage)]
    for stage, results in upstream.items():
        for key, result in results.items():
            resources.append({k: v for k, v in result.items() if k not in ("product", "fit_view")})
    table(folder/"resources.csv", resources)
    main_errors = {k: v for k, v in errors.items() if not k.startswith("threshold/")}
    main_ok = set(decisions) == set(KEYS) and not main_errors
    audit_ok = set(thresholds) == set(KEYS) and not any(k.startswith("threshold/") for k in errors)
    if any(slot["status"] == "blocked" for slot in slots):
        audit_ok = False
    qc = dict(generation=req["generation"], package=req["key"], historical_v2="partial",
              main=dict(passed=main_ok, status="complete" if main_ok else "partial", evaluated=list(decisions),
                        trained=sum(s["method"] in NEW and s["status"] == "trained" for s in slots),
                        complete_comparisons=[k for k, v in locks.items() if v["complete_comparison"]]),
              threshold=dict(passed=audit_ok if "threshold" in upstream else None, evaluated=list(thresholds),
                             status=("complete" if audit_ok else "partial") if "threshold" in upstream else "pending"),
              blockers=errors, passed=main_ok and (req["key"] == "main" or audit_ok))
    write(folder/"QC.json", qc)
    write(folder/"BLOCKERS.md", "# 缺口\n\n"+("\n".join(f"- {k} {v}" for k, v in errors.items()) or "无"))
    write(folder/"REPORT.md", markdown(qc, metrics, locks, annex))
    shutil.copyfile(Path(__file__).with_name("README.md"), folder/"README.md")
    write(folder/"plan.json", req["plan"])
    write(folder/"source_manifest.json", dict(**req["inventory"], upstream=upstream, times=req["times"],
                                             session=req["session"], prior_packages=req["packages"]))
    write(folder/"dataset_manifest.json", datasets)
    write(folder/"selection_lock.json", locks)
    write(folder/"decision_manifest.json", decisions)
    if "threshold" in upstream:
        write(folder/"threshold_lock.json", thresholds)
