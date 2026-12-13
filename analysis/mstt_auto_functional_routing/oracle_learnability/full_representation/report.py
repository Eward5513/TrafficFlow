"""Build a complete or explicitly partial review package from sealed evidence."""
from collections import defaultdict
import shutil
from statistics import mean, stdev

from ..cost_sensitive.report import merge
from ..frozen.store import KEYS, checked, ref
from ..protocol import SIZE, read, records, require, table, write
from .design import BA, MAE, METHODS, HERE
from .scheduler import verify_files

TABLES = ("classifier_metrics", "metrics_by_day_seed", "confusion_matrices",
          "gap_cost_bins", "score_gap_bins", "conditional")


def trajectories(folder, locks, errors):
    matrix, epochs, learning = [], [], []
    for key in KEYS:
        for m in METHODS:
            slot = locks.get(key, {}).get("methods", {}).get(m, {})
            status = slot.get("status", "blocked")
            meta = dict(key=key, method=m)
            matrix.append(dict(**meta, status=status, actual_epochs=slot.get("step"), stop=slot.get("stop"),
                               deployed=locks.get(key, {}).get("deployment") == m,
                               **{s: slot.get("best", {}).get(s, {}).get("step") for s in (MAE, BA)}))
            if status != "trained":
                errors[key+"/"+m] = slot.get("error", status)
                continue
            for r in slot["history"]:
                base = dict(**meta, epoch=r["step"])
                for group, stats in r["learning"].items():
                    g = slot["initial"]["groups"][group]
                    learning.append(dict(**base, group=group, **stats,
                                         **{k: v for k, v in g.items() if k != "tensors"}))
                for split in ("train", "validation"):
                    row = r[split]
                    epochs.append(dict(**base, split=split, init_sha=r["init_sha"], shuffle_sha=r["shuffle_sha"],
                        seconds=r["seconds"], eta=r["eta_seconds_to_budget"], peak_gpu=r["gpu_peak_bytes"],
                        rss_kib=r["rss_kib"], online_loss=r["online_loss"] if split == "train" else None,
                        **{k: row[k] for k in ("inflow_mae", "objective_loss", "saturation", "weighted_error", "regret")},
                        production_ba=row["balanced_accuracy"], inflow_ba=row["inflow"]["balanced_accuracy"],
                        route1=row["inflow"]["route1"], inflow_ce=row["inflow"]["ce"], rows=row["inflow"]["support"],
                        **{"gate_"+k: v for k, v in r["gate"].items()}, **r["best"]))
    table(folder/"snapshot_selection.csv", matrix)
    if epochs:
        table(folder/"classifier_history.csv", epochs)
        table(folder/"parameter_learning.csv", learning)
    return sum(r["status"] == "trained" for r in matrix)


def fmt(x):
    return f"{float(x):.6f}" if x not in ("", None) else "缺"


def narrative(qc, locks, metrics, details, appendix):
    lines = ["# 独立完整表征与专家选择", "",
             f"本包 {qc['package']}，状态 {qc['status']}。训练 {qc['trained']}/16，"
             f"评分 {len(qc['evaluated'])}/8，阈值附录 {len(qc['threshold'])}/8。缺口见 BLOCKERS.md。",
             "历史 v2 仍为 partial。原专家按验证流入 MAE 选定，C_1h 沿用 v3 的 56 个旧块与 9 个补缺块。",
             "测试集此前已查看，本轮是探索性比较。五次采样共享日期和模型种子，方向一致不能代替独立训练重复。",
             "输入、时序保留、参数量及训练方式同时变化，不能把差异归因于单一层或时间平均。",
             "", "## 验证流入 MAE 快照", "",
             "星号标记验证预选。三侧按训练、验证、测试排列，BA 以流入赢家为准。其余为测试值。",
             "差值为新方法减对照。高、低代价收益为固定专家减新方法，均除以全部行数。高代价严格超过验证 q75。",
             "", "|对象|损失|最佳轮/实训|三侧 MAE|三侧 BA|专家1比例|高代价收益|其余收益|减同损失 mean96|减固定|减融合|减 B/D|减 TimeE|",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lookup = {(r["key"], r["method"], r["split"]): r for r in metrics if r["snapshot"] == MAE}
    summary = []
    for m in METHODS:
        old = m.removeprefix("FULL_")
        rows = [lookup[k, m, "test"] for k in KEYS if (k, m, "test") in lookup]
        if not rows:
            continue
        for r in rows:
            k = r["key"]
            slot = locks[k]["methods"][m]
            sides = [lookup[k, m, s] for s in ("train", "validation", "test")]
            lines.append("|"+"|".join([k, m+("*" if locks[k]["deployment"] == m else ""),
                f"{r['best_epoch']}/{r['epochs']} ({slot['stop']})",
                *[" / ".join(fmt(x[f]) for x in sides) for f in ("inflow_mae", "inflow_balanced_accuracy")],
                *[fmt(r[f]) for f in ("route1", "high_gain", "low_gain", "vs_"+old, "vs_fixed",
                                       "vs_blend", "vs_random", "vs_Base")]])+"|")
        wins = lambda field: sum(float(r[field]) < 0 for r in rows)
        avg = lambda field: mean(float(r[field]) for r in rows)
        summary.append(f"- {m} 在 {len(rows)} 个可评分对象中有 {wins('vs_'+old)} 个优于同损失 mean96，"
                       f"平均差 {fmt(avg('vs_'+old))}，高代价错分贡献平均差 {fmt(avg('high_vs_'+old))}。"
                       f"优于原路由、固定专家、固定融合、B/D 和 TimeE 的对象数依次为 "
                       + "、".join(str(wins("vs_"+s)) for s in ("router", "fixed", "blend", "random", "Base"))+"。"
                       f"相对固定的平均收益，高代价 {fmt(avg('high_gain'))}，其余 {fmt(avg('low_gain'))}。")
    lines += ["", "## 收益与学习证据", "", *summary]
    promising = 0
    for key in KEYS:
        for m in METHODS:
            if (key, m, "test") not in lookup:
                continue
            r = lookup[key, m, "test"]
            slot = locks[key]["methods"][m]
            last = slot["history"][-1]
            sides = [lookup[key, m, s] for s in ("train", "validation", "test")]
            ba = [float(x["inflow_balanced_accuracy"]) if x["inflow_balanced_accuracy"] else None for x in sides]
            decisions = sum(float(d["vs_fixed"]) < 0 for d in details if d["scope"] == "date"
                            and d["split"] == "test" and d["key"] == key and d["method"] == m and d["snapshot"] == MAE)
            changed = sum(v["displacement"] > 0 for v in last["learning"].values())
            signal = "训练 BA 高于 0.5" if ba[0] and ba[0] > .5 else "训练 BA 未显示区分优势"
            share = float(r["route1"])
            mixed = "单一专家" if share in (0, 1) else "两支均使用"
            lines.append(f"- {key} {m} {signal}，验证和测试 BA 为 {fmt(ba[1])}、{fmt(ba[2])}。"
                         f"末轮 {changed}/{len(last['learning'])} 组有位移，门值相对 1 的平均绝对变化 "
                         f"{fmt(last['gate']['mean_abs_change'])}。{mixed}，{decisions}/5 个测试日优于固定。"
                         f"相对同占比随机分配的期望 MAE 节省 {fmt(r['gain_over_same_mix'])}。")
            if r["deployed"] == "True" and float(r["high_gain"]) > 0 and float(r["vs_Base"]) < 0:
                promising += 1
    lines += ["", f"验证预选中，测试同时超过 TimeE 且高代价相对固定净收益为正的对象有 {promising} 个。",
              ("这些对象值得用独立训练重复核实。" if promising else "当前证据不足以支持按这一标准追加投入。"),
              "专家占比变化本身不能证明有效分组。结合高代价净收益、分组表及逐日结果判断，"
              "Oracle 空间只给出上界。早停与用完预算均不代表协议失败，budget_limit 不代表收敛。"]
    if appendix:
        lines += ["", "## 验证锁定阈值后的测试结果", "",
                  "|对象|方法|规则|阈值|MAE|流入 BA|准确率|专家1比例|", "|---|---|---|---|---|---|---|---|"]
        for r in appendix:
            if r["split"] == "test":
                lines.append("|"+"|".join([r[k] for k in ("key", "method", "purpose", "threshold")]
                             + [fmt(r[k]) for k in ("inflow_mae", "balanced_accuracy", "accuracy", "route1")])+"|")
    return "\n".join(lines)


def report(req, folder):
    inp = req["inputs"]
    upstream = inp["upstream"]
    errors = inp["errors"].copy()
    files = defaultdict(list)
    resources = []
    for stage, results in upstream.items():
        for key, result in results.items():
            verify_files(stage, result["files"])
            resources.append({k: v for k, v in result.items() if k != "files"})
            names = TABLES if stage == "evaluate" else (("threshold_metrics",) if stage == "threshold" else ())
            for name in names:
                files[name].append(checked(result["files"][name+".csv"]))
    for name, sources in files.items():
        merge(sources, folder/(name+".csv"))
    if resources:
        table(folder/"resources.csv", resources)

    def collect(stage, name):
        return {k: read(checked(v["files"][name+".json"])) for k, v in upstream.get(stage, {}).items()}

    def rows(name):
        return list(records(folder/(name+".csv"))) if name in files else []

    datasets = collect("source", "dataset")
    locks = collect("fit", "selection_lock")
    decisions = collect("evaluate", "decision_manifest")
    thresholds = collect("threshold", "threshold_lock")
    metrics, details, appendix = rows("classifier_metrics"), rows("metrics_by_day_seed"), rows("threshold_metrics")
    trained = trajectories(folder, locks, errors)
    seeds = []
    for key, decision in decisions.items():
        lock = locks[key]
        require(decision["dataset_sha"] == datasets[key]["dataset_sha"] == lock["dataset_sha"]
                and read(checked(decision["selection"])) == lock and len(decision["files"]) == 65, key)
        for method, slot in lock["methods"].items():
            for snap in slot["best"]:
                def matches(r):
                    return r["key"] == key and r["method"] == method and r["snapshot"] == snap
                pooled = [r for r in metrics if matches(r)]
                require({r["split"]: int(r["rows"]) for r in pooled} ==
                        dict(train=20*SIZE, validation=20*SIZE, test=25*SIZE), "pooled support")
                daily = [r for r in details if matches(r)]
                require(sum(r["scope"] == "daily" for r in daily) == 65, "paired daily coverage")
                for split in ("validation", "test"):
                    scores = [float(r["inflow_mae"]) for r in daily if r["split"] == split and r["scope"] == "seed"]
                    require(len(scores) == 5, "five draws")
                    seeds.append(dict(key=key, method=method, snapshot=snap, split=split,
                                      mean=mean(scores), sample_std=stdev(scores)))
            if key in thresholds and slot["best"]:
                rules = thresholds[key]["thresholds"][method]
                require(thresholds[key]["decisions"] == upstream["evaluate"][key]["files"]["decision_manifest.json"]
                        and set(rules) == {"default", MAE, "best_inflow_ba", "force0", "force1"}
                        and all(any(r["key"] == key and r["method"] == method and r["split"] == split
                                    and r["purpose"] == purpose for r in appendix)
                                for split in ("validation", "test") for purpose, t in rules.items() if t is not None),
                        "threshold coverage")
    if seeds:
        table(folder/"seed_summary.csv", seeds)
    main = trained == 16 and set(decisions) == set(KEYS) and all(v["deployment"] for v in locks.values())
    passed = main and not errors and (req["key"] == "main" or set(thresholds) == set(KEYS))
    qc = dict(generation=req["generation"], package=req["key"], status="complete" if passed else "partial",
              passed=passed, trained=trained, evaluated=list(decisions), threshold=list(thresholds), blockers=errors)
    write(folder/"QC.json", qc)
    write(folder/"REPORT.md", narrative(qc, locks, metrics, details, appendix))
    write(folder/"BLOCKERS.md", "# "+qc["status"]+"\n\n"+("\n".join(f"- {k} {v}" for k, v in errors.items()) or "无"))
    write(folder/"plan.json", req["plan"])
    write(folder/"source_manifest.json", dict(**inp, code=req["code"], versions=req["versions"]))
    write(folder/"dataset_manifest.json", datasets)
    write(folder/"selection_lock.json", locks)
    write(folder/"decision_manifest.json", decisions)
    write(folder/"threshold_lock.json", thresholds)
    shutil.copyfile(HERE/"README.md", folder/"README.md")
    shutil.copyfile(HERE/"MACHINE_CONTEXT_GPU4.md", folder/"MACHINE_CONTEXT_GPU4.md")
    entries = [dict(ref(p), path=p.name) for p in sorted(folder.iterdir())]
    write(folder/"artifact_manifest.json", dict(generation=req["generation"], signature=req["signature"],
                                               status=qc["status"], package=req["key"], files=entries))
    return not passed
