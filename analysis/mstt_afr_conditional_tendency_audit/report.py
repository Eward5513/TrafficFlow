"""Stream the partitioned review tables and derive the Chinese report from paired evidence."""
from collections import defaultdict
import csv
import os
import shutil
import traceback

import numpy as np

from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import (
    KEYS, SIDES, checked, ref, unseal)
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    FREQ, SIZE, read, records, require, sha, table, write)
from .design import DIRECTIONS, EXPECTED, HERE, LAYERS, PLAN, STAGES, task_id
from .statistics import draws

ORDER = [g+"_"+f for f in FREQ for g in "CE"]
REQUIRED = {"geometry", "conditional_replication", "probability_metrics", "reliability_bins",
            "decision_cost", "metrics_by_date_seed", "paired_effects", "sensitivity", "fallback",
            "cell_disagreement", "sampling_summary", "cost_groups", "replay_qc", "regression",
            "non_near", "activation", "activation_gain", "fallback_sources", "probability_gain", "bin_summary", "deviation_spread"}


def merge(parts, dest, counts):
    columns = {}
    for part in parts:
        with part.open(encoding="utf-8", newline="") as f:
            columns.update(dict.fromkeys(next(csv.reader(f))))
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for part in parts:
            key, split, expected = counts[part]
            n = 0
            for row in records(part):
                require(row["key"] == key and row["split"] == split, part)
                writer.writerow(row)
                n += 1
            require(n == expected, (part, n, expected))


def collect(batch, raw):
    parts = defaultdict(list)
    docs, specs, checks, usage = {}, {}, {}, []
    counts = {}
    order = [task_id(stage, key, split) for key in KEYS for stage in STAGES
             for split in (SIDES if stage == "score" else ("",))]
    require(set(order) == EXPECTED and set(batch.done) <= EXPECTED, "receipt names")
    for task in order:
        if task not in batch.done:
            continue
        item = batch.done[task]
        receipt = unseal(checked(item["receipt"]), dict(status="complete", signature=item["signature"]))
        stage, key, split = (receipt[k] for k in ("stage", "key", "split"))
        require(task_id(stage, key, split) == task, "receipt identity")
        batch.status("report", collecting=task, raw=str(raw))
        usage.append({k: v for k, v in receipt.items() if k not in ("request", "files", "folder")})
        files = receipt["files"]
        if stage == "prepare":
            docs[key] = read(checked(files["source.json"]))
            continue
        if stage == "lock":
            specs[key] = read(checked(files["selection.json"]))
            if specs[key]["probes"]["problems"]:
                batch.errors["probes/"+key] = str(specs[key]["probes"]["problems"])
        if stage in ("score", "cross"):
            result = read(checked(files["checks.json"]))
            check = checks.setdefault(key, dict(sides={}, cross={}))
            if stage == "score":
                check["sides"][split] = result
                tables = result["tables"]
            else:
                check.update(result)
                tables = check["cross"]
        for name, entry in files.items():
            if name.endswith(".joblib") or name == "selection.json":
                continue
            path = checked(entry)
            if name.endswith(".csv"):
                counts[path] = (key, split or "cross", tables.get(path.stem, 0))
                parts[path.name].append(path)
            else:
                target = raw/("parameters" if stage == "lock" else "detail")/key/split/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                require(sha(target) == entry["sha256"], name)
    for name, files in parts.items():
        merge(files, raw/name, counts)
    if usage:
        table(raw/"resources.csv", usage)
    write(raw/"execution.json", batch.history)
    write(raw/"plan.json", PLAN)
    write(raw/"source_manifest.json", dict(commit=batch.head, identity=batch.inputs, review=batch.review,
          objects=docs, receipts=batch.done))
    write(raw/"selection_lock.json", specs)
    write(raw/"fold_manifest.json", {k: v["folds"] for k, v in specs.items()})
    if batch.barrier:
        shutil.copyfile(checked(batch.barrier), raw/"barrier.json")
    shutil.copyfile(HERE/"README.md", raw/"README.md")
    return checks


def coverage(raw, checks):
    require(set(checks) == set(KEYS), "eight scores required")
    blocks = rows = count = 0
    for key, check in checks.items():
        require(set(check["sides"]) == set(SIDES) and
                {"cross_split", "matched_summary"} <= set(check["cross"]), key)
        require(sum(r["blocks"] for r in check["sides"].values()) == 65, key)
        for name in set(LAYERS)-{"G"}:
            require((raw/"detail"/key/"within_parent"/(name+".npz")).is_file(), name)
        for side, r in check["sides"].items():
            blocks += r["blocks"]
            rows += r["rows"]
            need = REQUIRED if side == "train" else REQUIRED | {"within_road", "alignment_controls", "calibration_gain", "fold_support"}
            require(r["rows"] == r["blocks"]*SIZE == SIZE*(25 if side == "test" else 20)
                    and sorted(r["methods"]) == sorted(PLAN["scores"][key]) and need <= set(r["tables"]), (key, side))
            for name in LAYERS:
                require((raw/"detail"/key/side/"condition_cells"/(name+".npz")).is_file(), name)
        count += len(check["sides"]["test"]["methods"])
    require(count == 58 and blocks == 520 and rows == 202520240, "58 routes, 520 blocks")
    for name in REQUIRED | {"within_road", "alignment_controls", "matched_summary", "cross_split",
                             "matched_road_hour_contrasts", "calibration_gain"}:
        require((raw/(name+".csv")).stat().st_size > 0, name)


def macro(raw):
    """Each object contributes one ratio under the same resampling of whole dates."""
    dimensions = ("split", "direction", "fit", "method", "policy", "metric", "baseline")
    groups = defaultdict(lambda: defaultdict(dict))
    for r in records(raw/"paired_effects.csv"):
        if r["date"] and r["split"] != "train":
            group = groups[tuple(r[k] for k in dimensions)][r["key"]]
            require(r["date"] not in group, "duplicate effect")
            group[r["date"]] = (float(r["numerator"]), float(r["n"]))
    rows = []
    for token, objects in groups.items():
        dates = sorted(next(iter(objects.values())))
        require(all(sorted(v) == dates for v in objects.values()) and len(dates) in (4, 5), token)
        totals = np.array([[v[d] for d in dates] for v in objects.values()])
        ok = (totals[:, :, 1] > 0).all(1)
        data = totals[ok]
        stats = {}
        if len(data):
            pooled = data.sum(1)
            effects = pooled[:, 0]/pooled[:, 1]
            sample = data[:, draws(len(dates))].sum(2)
            bootstrap = (sample[:, :, 0]/sample[:, :, 1]).mean(0)
            stats.update(mean=effects.mean(), favorable=(effects > 0).sum(),
                         low=np.quantile(bootstrap, .025), high=np.quantile(bootstrap, .975))
        rows.append(dict(zip(dimensions, token), objects=len(objects), valid=len(data), **stats))
    table(raw/"macro.csv", rows)


def summary(raw):
    def select(file, accept, keys):
        result = {}
        for r in records(raw/(file+".csv")):
            if accept(r):
                k = tuple(r[x] for x in keys)
                require(k not in result, k)
                result[k] = r
        return result

    pair = ("key", "split")
    def direction(r):
        return r["split"] != "train" and r["direction"] in DIRECTIONS
    def pooled(r):
        return direction(r) and r["date"] == ""
    effects = select("paired_effects", lambda r: pooled(r) and r["fit"] in ("train", "lodo"),
                     (*pair, "direction", "fit", "method", "policy", "metric", "baseline"))
    matched = select("matched_summary", lambda r: r["weighting"] == "min_train", ("key", "side", "direction", "scope"))
    cells = select("cross_split", lambda r: r["comparison"] == "within_parent" and r["layer"] == "RTO",
                   ("key", "direction"))
    token = (*pair, "direction", "fit", "method")
    dates = select("alignment_controls", lambda r: r["axis"] == "date" and r["group"] == "all", token)
    ranks = select("within_road", lambda r: r["scope"] == "cross_date", token)
    direct = select("calibration_gain", pooled, (*pair, "direction", "method", "metric"))
    def active(r):
        return direction(r) and r["scope"] == "pooled" and r["fit"] in ("train", "lodo")
    activation = select("activation", active, (*token, "baseline", "kind"))
    daytypes = select("activation", lambda r: direction(r) and r["scope"] == "daytype" and
                      r["fit"] == "lodo" and r["method"] == "RTO", (*pair, "direction", "daytype", "kind"))
    subset = select("activation_gain", lambda r: active(r) and r["metric"] == "BS", (*token, "baseline"))
    aligned = select("alignment_controls", lambda r: r["axis"] == "hour" and r["group"] == "01-23",
                     (*pair, "direction", "fit", "method"))
    roads = select("within_road", lambda r: r["scope"] == "road", (*pair, "direction", "fit", "method"))
    cost = select("decision_cost", lambda r: direction(r) and r["scope"] == "pooled" and
                  r["fit"] == "train" and r["method"] == "PRE", (*pair, "direction", "policy", "baseline"))
    hard = select("decision_cost", lambda r: direction(r) and r["scope"] == "pooled" and
                  r["policy"] == "original" and r["baseline"] == "fixed", (*pair, "method"))
    old_rows = []
    residual = select("sensitivity", lambda r: pooled(r) and r["fit"] == "train" and
                      r["group"] == "remaining" and r["metric"] == "BS" and r["baseline"] == "PRE",
                      (*pair, "direction", "method"))
    rows = []
    for split in ("validation", "test"):
        for key in ORDER:
            for side in DIRECTIONS:
                def effect(method, base, fit="train", metric="BS", policy="probability"):
                    return effects[key, split, side, fit, method, policy, metric, base]
                def gain(method, base, fit="train"):
                    return effect(method, base, fit)["effect"]
                e = effect("PRE", "ROAD-COST", metric="MAE", policy="cost")
                v = effect("PRE", "fixed", metric="MAE", policy="cost")
                obs = effect("RTO", "RT")
                m = matched[key, split, side, "side"]
                common = matched[key, split, side, "common"]
                parent = cells[key, side]
                def usage(method, base, fit="lodo", kind="p"):
                    return activation[key, split, side, fit, method, base, kind]
                use = usage("RTO", "RT")
                before = len(old_rows)
                a = aligned[key, split, side, "train", "PRE"]
                c = cost[key, split, side, "cost", "ROAD-COST"]
                for method in PLAN["scores"][key]:
                    original = "raw."+method
                    route = hard[key, split, original]
                    bs, ll = [direct[key, split, side, "cal."+method, metric] for metric in ("BS", "LL")]
                    require(bs["n"] == ll["n"] == obs["n"] and
                            all(np.isclose(float(r["cal_numerator"]), float(effect("cal."+method, "RT",
                                "lodo", r["metric"])["numerator"]), atol=1e-8, rtol=1e-8) for r in (bs, ll)),
                            "same RT denominator")
                    old_rows.append(dict(key=key, split=split, direction=side, method=method,
                        n=obs["n"], rows=e["n"], keep=route["keep"], keep_rate=1-float(route["rate"]),
                        direct_bs=bs["delta"], direct_ll=ll["delta"], raw_same_rt=bs["raw_vs_rt"],
                        score_source=bs["score_source"], usage=usage("RT."+method, "RT")["valid_usage"],
                        order_usage=usage("RT_ORDER."+method, "RT_ORDER")["valid_usage"] if side == "hi" else None,
                        road_pairs=roads[key, split, side, "train", original]["pairs"],
                        cross_auc=ranks[key, split, side, "train", original]["weighted"],
                        cross_pairs=ranks[key, split, side, "train", original]["pairs"],
                        date_loss=dates[key, split, side, "train", original]["bs_loss"],
                        order_omit=effect("RT_ORDER."+method, "RT_ORDER", "lodo").get("omit_min")
                            if side == "hi" else None,
                        order_share=effect("RT_ORDER."+method, "RT_ORDER", "lodo").get("largest_share")
                            if side == "hi" else None,
                        rt_omit=effect("RT."+method, "RT", "lodo").get("omit_min"),
                        rt_share=effect("RT."+method, "RT", "lodo").get("largest_share"),
                        raw=gain(original, "RT"), road_auc=roads[key, split, side, "train", original]["equal"],
                        calibrated=gain("cal."+method, "RT", "lodo"),
                        score_R=gain("R."+method, "R", "lodo"), score_RT=gain("RT."+method, "RT", "lodo"),
                        score_order=gain("RT_ORDER."+method, "RT_ORDER", "lodo") if side == "hi" else None,
                        fixed_gain=route["delta"], cal_vote=effect("cal."+method, "fixed", "lodo", "MAE", "vote")["effect"],
                        bin_cost=effect("G."+method, "fixed", "lodo", "MAE", "cost")["effect"]))
                road, overall = gain("R", "G"), gain("RTO", "G")
                row = dict(key=key, split=split, direction=side, n=obs["n"], rows=e["n"],
                    road=road, time=gain("RT", "R"), obs=obs["effect"],
                    static_fraction=float(road)/float(overall) if overall and float(overall) > 1e-10 else None,
                    obs_ll=effect("RTO", "RT", metric="LL")["effect"],
                    pre_ll=effect("PRE", "CLOCK", metric="LL")["effect"],
                    obs_days=obs.get("favorable"), obs_usage=usage("RTO", "RT", "train")["valid_usage"],
                    obs_used=usage("RTO", "RT", "train")["valid_used"],
                    validation_source=use["score_source"], validation_usage=use["valid_usage"],
                    validation_used=use["valid_used"], validation_d_usage=usage("RTO", "RT", kind="d")["usage"],
                    validation_changed=use["valid_changed_rate"], validation_switch=use["switch_rate"],
                    unseen_type=use["unseen_daytype"], rpto_usage=usage("RPTO", "RPT")["valid_usage"],
                    activated_bs=subset[key, split, side, "lodo", "RTO", "RT"]["used_delta"],
                    coarse=gain("RPTO", "RPT"), coarse_ll=effect("RPTO", "RPT", metric="LL")["effect"],
                    coarse_validation=gain("RPTO", "RPT", "lodo"),
                    common=common["paired"], common_n=common["directional"], common_signed=common["signed"],
                    common_agreement=common["agreement"], common_weight=common["denominator"],
                    parent_cells=parent["cells"], parent_corr=parent["correlation"],
                    parent_n=parent["oriented"], parent_agreement=parent["agreement"],
                    parent_coverage=parent[split+"_coverage"], parent_strict=parent[split+"_strict_cell_sum"],
                    lodo=gain("RTO", "RT", "lodo"), signed=m["signed"], agreement=m["agreement"],
                    pairs=m["paired"], eligible=m["eligible"], pre=gain("PRE", "CLOCK"),
                    order=gain("RTO_ORDER", "RTO"), geometry=gain("FULL", "RTO_ORDER"),
                    post=gain("POST", "PRE"), residual=residual[key, split, side, "POST"]["effect"],
                    alignment=a["bs_loss"], score=gain("raw.T-MAE", "RT"),
                    calibration=gain("cal.T-MAE", "RT", "lodo"), extra=gain("RT.T-MAE", "RT", "lodo"),
                    ordered=gain("RT_ORDER.T-MAE", "RT_ORDER", "lodo") if side == "hi" else None,
                    auc=roads[key, split, side, "train", "raw.T-MAE"]["equal"],
                    vote=effect("PRE", "ROAD-COST", metric="MAE", policy="vote")["effect"],
                    net=e["effect"], fixed=v["effect"], switches=c["rate"], benefit=c["benefit_mae"],
                    harm=c["harm_mae"], favorable=e.get("favorable"), days=4 if split == "validation" else 5,
                    low=e.get("low"), high=e.get("high"), omit=e.get("omit_min"),
                    fixed_omit=v.get("omit_min"), largest=e.get("largest_share"))
                for kind in ("0", "1"):
                    for target in ("p", "d"):
                        group = daytypes.get((key, split, side, kind, target), {})
                        for field in ("valid", "valid_used", "valid_usage", "unseen_daytype", "few_days"):
                            row[f"daytype{kind}_{target}_{field}"] = group.get(field)
                for method in ("RTO", "RPTO", "PRE", "CLOCK", "POST"):
                    idx = key, split, side, "train", method
                    r, t = ranks[idx], dates[idx]
                    row.update({method+"_auc": r["weighted"], method+"_pairs": r["pairs"],
                                method+"_shift": t["bs_loss"], method+"_targets": t["strict"]})
                for method in ("RTO", "RPTO"):
                    idx = key, split, side, "lodo", method
                    row.update({method+"_val_auc": ranks[idx]["weighted"],
                                method+"_val_pairs": ranks[idx]["pairs"],
                                method+"_val_shift": dates[idx]["bs_loss"],
                                method+"_val_targets": dates[idx]["strict"],
                                method+"_val_reason": dates[idx]["reason"]})
                for method, base in (("PRE", "CLOCK"), ("RTO", "RT"), ("RPTO", "RPT")):
                    z = effect(method, base)
                    row[method+"_omit"] = z.get("omit_min")
                    row[method+"_share"] = z.get("largest_share")
                for policy in ("vote", "cost"):
                    for base in PLAN["defaults"]:
                        decision = cost[key, split, side, policy, base]
                        stats = effect("PRE", base, metric="MAE", policy=policy)
                        prefix = policy+"_"+base+"_"
                        row.update({prefix+k: decision[k] for k in ("delta", "rate", "benefit_mae", "harm_mae")})
                        row.update({prefix+k: stats.get(k) for k in
                                    ("omit_min", "omit_max", "largest_abs", "largest_share", "favorable")})
                legacy = old_rows[before:]
                example = next(x for x in legacy if x["method"] == PLAN["score_example"])
                row.update(direct_bs=example["direct_bs"], direct_ll=example["direct_ll"],
                           same_rt=example["raw_same_rt"], legacy_total=len(legacy),
                           legacy_pairs=example["road_pairs"], legacy_usage=example["usage"])
                for k in ("direct_bs", "direct_ll", "score_RT", "score_order"):
                    field = "order_usage" if k == "score_order" else "usage"
                    supported = [x for x in legacy if x[k] not in (None, "") and
                                 (k.startswith("direct") or positive(x, field))]
                    row[k+"_supported"] = len(supported)
                    row[k+"_positive"] = sum(positive(x, k) for x in supported)
                rows.append(row)
    require(len(old_rows) == 58*2*2, "legacy comparison matrix")
    table(raw/"legacy_summary.csv", old_rows)
    table(raw/"summary.csv", rows)
    return rows


def positive(row, key, threshold=1e-10):
    return row.get(key) not in ("", None) and float(row[key]) > threshold


def stable(row, prefix):
    share = row.get(prefix+"share")
    return positive(row, prefix+"omit") and share not in (None, "") and float(share) < .5


def fmt(x):
    return f"{float(x):.6g}" if x not in (None, "") else "—"


def narrative(raw, rows):
    lines = ["# 宣城冻结专家的条件胜率与路由收益", "",
             "历史探索。候选、旧分数权重、fixed 和 blend 用过验证，旧测试也曾被研究。"
             "验证和测试分别有四日和五日，同日五采样共享真值。训练侧仅作样本内描述。"
             "Δ 为基准损失减当前损失。— 表示该条件下无法判断或不适用。", "",
             "首页取 hi 严格胜率。新拟合为验证整日留一或验证四日重拟合后冻结评测试。"
             "未见日型按行动全行计。启用为有效行上的直接查表。"
             "子表完全回退时全面板仍有数值，不能据此推断动态信号不存在。见 summary 与 activation_gain。"]

    def line(*cols):
        lines.append("|"+"|".join(map(str, cols))+"|")

    def header(*cols):
        lines.append("")
        line(*cols)
        line(*(["---"]*len(cols)))

    def grid(fields, data=rows):
        header("对象", "侧", "方向", *fields.values())
        for r in data:
            line(r["key"], r["split"], r["direction"], *(fmt(r[k]) for k in fields))

    grid(dict(n="严格行", obs_usage="训练 RTO 启用率", validation_used="新拟合 RTO 启用行",
              validation_usage="启用率", validation_d_usage="D 全行启用率", unseen_type="未见日型行",
              obs="训练 ΔBS", lodo="新拟合 ΔBS", activated_bs="仅启用 ΔBS", rpto_usage="新拟合 RPTO 启用率"),
         [r for r in rows if r["direction"] == "hi"])
    lines += ["", "新拟合 RTO 按清单日型拆开。日数不足含同时低支持的已见格。无启用表示该条件下无法判断。"]
    grid(dict(daytype0_p_valid="工作严格行", daytype0_p_valid_used="工作启用行",
              daytype0_p_few_days="工作日数不足全行", daytype0_d_valid_usage="工作 D 启用率",
              daytype1_p_valid="休息严格行", daytype1_p_valid_used="休息启用行",
              daytype1_p_few_days="休息日数不足全行", daytype1_d_valid_usage="休息 D 启用率"),
         [r for r in rows if r["direction"] == "hi"])
    lines += ["", "## 1 同路同小时同日型的差异是否复现", "",
              "matched_summary 按较小训练支持加权。共同集在两侧都能读到训练锁定双档。"
              "有符号差为高档减低档再乘训练预期方向。cross_split 的 within_parent 在各侧分别中心化，"
              "方向率只含双方可定向格。共享训练父预测的偏移单列，仅作描述。"]
    grid(dict(eligible="训练单元", pairs="本侧双档", common="共同双档", common_n="共同有训练方向",
              common_weight="方向权重", common_signed="有符号差", common_agreement="方向率",
              parent_cells="RTO 共同子格", parent_strict="本侧严格行", parent_coverage="严格覆盖",
              parent_corr="父内相关", parent_n="双向非零格", parent_agreement="父内方向率"))
    lines += ["", "按训练支持取首例，括号内为严格行数。无训练合格单元时无例可列。"]
    header("对象", "道路", "小时", "休息日", "档位", "训练低→高", "验证低→高", "测试低→高")
    seen = set()
    for r in records(raw/"matched_road_hour_contrasts.csv"):
        if r["direction"] == "hi" and r["key"] not in seen:
            seen.add(r["key"])
            def both(s):
                return "→".join(fmt(r[s+"_"+j+"_rate"])+"("+r[s+"_"+j+"_n"]+")" for j in ("low", "high"))
            line(r["key"], r["road_id"], r["hour"], r["rest"], r["low"]+"→"+r["high"], *map(both, SIDES))

    lines += ["", "## 2 观测能否预测倾向", "",
              "训练拟合后冻结。按严格行给出 RTO 对 RT、RPTO 对 RPT、PRE 对 CLOCK 的 ΔBS 和 ΔLL。"
              "POST 对 PRE、RTO_ORDER 对 RTO、FULL 对 RTO_ORDER 以及排除下界已确定行后的 POST 增量分列。"
              "见 paired_effects、sensitivity 和 geometry。"]
    grid(dict(n="严格行", obs="RTO", obs_ll="RTO LL", coarse="RPTO", coarse_ll="RPTO LL",
              pre="PRE", pre_ll="PRE LL", post="POST", order="顺序", geometry="几何", residual="排除边界"))
    lines += ["", "同路同 slot 同日型同 seed 跨日异胜对排序。日期损失为轮移 BS 减真实 BS，"
              "各方法共享目标掩码。CLOCK 给出同配对时间对照。小时错位仅补充。"
              "见 within_road、alignment_controls。验证 LODO 禁止跨折，测试 refit 保留。"]
    grid(dict(PRE_pairs="异胜对", PRE_targets="日期严格行", RTO_auc="RTO AUC", RPTO_auc="RPTO AUC",
              PRE_auc="PRE AUC", CLOCK_auc="CLOCK AUC", RTO_shift="RTO 日期", RPTO_shift="RPTO 日期",
              PRE_shift="PRE 日期", CLOCK_shift="CLOCK 日期", alignment="PRE 小时",
              RTO_val_pairs="新拟合对数", RTO_val_auc="新拟合 RTO AUC", RTO_val_shift="新拟合日期"))
    lines += ["", "## 3 旧分数有多少增量", "",
              "固定例 T-MAE。原始对训练 RT，校准对新拟合 RT。同源原始也对新拟合 RT。"
              "直接增益按相同严格行计算 raw 减 cal。加箱以同源父表为参照。hi 变换需要候选次序。"
              "全部 58 组逐项见 legacy_summary、calibration_gain 和 activation。"]
    grid(dict(n="严格行", legacy_pairs="路内对数", auc="路等权 AUC", score="原始", same_rt="同源原始",
              calibration="校准", direct_bs="直接 BS", direct_ll="直接 LL", legacy_usage="RT 加箱启用率",
              extra="RT 加箱", ordered="RT_ORDER 加箱"))
    lines += ["", "各对象完整方法集的正增益数 / 有支持数。加箱分母排除完全回退，"
              "RT_ORDER 仅适用 hi。方法间共享数据，计数不作独立重复。"]
    header("对象", "侧", "方向", "方法数", "直接 BS", "直接 LL", "RT 加箱", "RT_ORDER 加箱")
    for r in rows:
        line(r["key"], r["split"], r["direction"], r["legacy_total"],
             *(str(r[k+"_positive"])+"/"+str(r[k+"_supported"]) if r[k+"_supported"] else "—"
               for k in ("direct_bs", "direct_ll", "score_RT", "score_order")))
    lines += ["", "## 4 行动是否降低物理流入 MAE", "",
              "训练冻结 PRE。投票与 D 分别对两个默认行动，含平局全行。hi 转编号需要本行候选次序。"
              "获益和损害均除以全行数，最大贡献取单日绝对净值除以全行数。见 decision_cost 与 paired_effects。"]
    header("对象", "侧", "方向", "全行", "策略", "基准", "净收益", "切换率", "获益", "损害",
           "去一日下限", "上限", "最大贡献", "占比")
    for r in rows:
        for policy in ("vote", "cost"):
            for base in PLAN["defaults"]:
                prefix = policy+"_"+base+"_"
                line(r["key"], r["split"], r["direction"], r["rows"], policy, base,
                     *(fmt(r[prefix+k]) for k in ("delta", "rate", "benefit_mae", "harm_mae",
                                                  "omit_min", "omit_max", "largest_abs", "largest_share")))
    lines += ["", "## 分项复核", "",
              "下表仅提示两侧同向且有支持的描述。观测项并看细粗表、PRE、跨日配对、错位和新拟合，"
              "旧分数逐方法复核同路排序与同源加箱。行动沿用 PRE、小时对照及两个基准的保守条件，另核跨日。"
              "日期效应去一日下限须为正且最大日占比低于一半。覆盖不足、单日驱动、反向或来源冲突均保留判断。"
              "同步日期重采样见 macro 和 paired_effects，不能外推长期可靠性、完整条件分布或不可约噪声。"]
    header("对象", "方向", "共同条件差异", "观测倾向", "旧分数同向组数 / 全部", "PRE 投票", "PRE 代价")
    legacy = list(records(raw/"legacy_summary.csv"))
    for key in ORDER:
        for side in DIRECTIONS:
            both = [r for r in rows if r["key"] == key and r["direction"] == side]
            def supported(keys):
                return all(positive(r, k) for k in keys for r in both)
            def verdict(flag):
                return "两侧同向，待独立日期验证" if flag else "证据不足"
            paired = supported(("common_signed", "parent_corr")) and all(
                positive(r, k, .5) for k in ("parent_agreement", "common_agreement") for r in both)
            dates_ok = all(positive(r, "PRE_auc", .5) and positive(r, "PRE_shift")
                           and r["CLOCK_shift"] and float(r["PRE_shift"]) > float(r["CLOCK_shift"]) for r in both)
            dynamics = dates_ok and supported(("obs", "coarse", "pre", "obs_ll", "coarse_ll", "pre_ll",
                                              "lodo", "coarse_validation", "activated_bs", "validation_usage",
                                              "rpto_usage", "RTO_shift", "RPTO_shift")) and all(
                stable(r, m+"_") for m in ("RTO", "RPTO", "PRE") for r in both)
            dynamics = dynamics and all(positive(r, m+"_auc", .5) for r in both for m in ("RTO", "RPTO"))
            dynamics = dynamics and all(positive(both[-1], m+"_val_shift") and
                                        positive(both[-1], m+"_val_auc", .5) for m in ("RTO", "RPTO"))
            def action(policy):
                for r in both:
                    for base in PLAN["defaults"]:
                        prefix = policy+"_"+base+"_"
                        share = r[prefix+"largest_share"]
                        if not positive(r, prefix+"omit_min") or not share or float(share) >= .5:
                            return False
                return dates_ok and supported(("alignment", "pre"))
            def incremental(x):
                return (positive(x, "road_auc", .5) and positive(x, "cross_auc", .5) and
                        positive(x, "date_loss") and positive(x, "score_RT") and stable(x, "rt_")
                        and (side == "id" or (positive(x, "score_order") and stable(x, "order_"))))
            groups = PLAN["scores"][key]
            count = sum(all(incremental(x) for x in legacy if x["key"] == key and
                            x["direction"] == side and x["method"] == method) for method in groups)
            line(key, side, verdict(paired), verdict(dynamics), f"{count}/{len(groups)}" if count else "证据不足",
                 verdict(action("vote")), verdict(action("cost")))
    return "\n".join(lines)


def figures(raw, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images = {}
    def draw(name, title, source, data, plot):
        folder = raw/"figures"
        folder.mkdir(exist_ok=True)
        values = folder/(name+".csv")
        table(values, data)
        fig, axes = plt.subplots(4, 2, figsize=(12, 14), constrained_layout=True)
        fig.suptitle(title+" | test | "+source)
        for ax, key in zip(axes.flat, ORDER, strict=True):
            selected = [r for r in data if r["key"] == key]
            require(selected, (name, key))
            plot(ax, selected)
            ax.set_title(key+"   n="+str(selected[0]["support"]))
        path = folder/(name+".png")
        fig.savefig(path, dpi=140)
        plt.close(fig)
        images[name] = dict(source=source, csv=sha(values), png=sha(path))
    def pooled(file, **criteria):
        return [r for r in records(raw/(file+".csv")) if r["split"] == "test"
                and all(r[k] == v for k, v in criteria.items())]
    def xy(ax, data, x, y):
        ax.plot([float(r[x]) for r in data if r[x] and r[y]], [float(r[y]) for r in data if r[x] and r[y]], "o-")
        ax.set(xlabel=x, ylabel=y)
    n = {r["key"]: r["n"] for r in rows if r["split"] == "test" and r["direction"] == "hi"}
    rep = pooled("conditional_replication", direction="hi", layer="RTO", kind="histogram")
    def condition(ax, data):
        ax.bar([int(r["group"]) for r in data], [int(r["n"]) for r in data], alpha=.35)
        ax.set(xlabel="train p decile (fixed width)", ylabel="strict rows")
        xy(ax.twinx(), data, "group", "rate")
    draw("condition", "High win rate by train RTO forecast", "conditional_replication.csv",
         [dict(r, support=n[r["key"]]) for r in rep], condition)
    rel = pooled("reliability_bins", date="", direction="hi", method="raw.T-MAE", kind="width")
    def calibration(ax, data):
        ax.plot([0, 1], [0, 1], "--", color="grey")
        xy(ax, data, "mean", "rate")
        ax.set(xlim=(0, 1), ylim=(0, 1))
    def histogram(ax, data):
        ax.bar([float(r["upper"])-.05 for r in data], [int(float(r["n"])) for r in data], width=.09)
        ax.set(xlabel="p_high", ylabel="strict rows")
    for name, fun in (("reliability", calibration), ("histogram", histogram)):
        draw(name, "High / raw T-MAE", "reliability_bins.csv",
             [dict(r, support=n[r["key"]]) for r in rel], fun)
    gain = pooled("probability_gain", fit="train", metric="BS", direction="hi", scope="pooled")
    gain = [dict(r, support=r["n"]) for r in gain if (r["method"], r["baseline"]) in
            (("RTO", "RT"), ("RPTO", "RPT"), ("PRE", "CLOCK"), ("POST", "PRE"))]
    def increment(ax, data):
        ax.bar([r["method"]+"/"+r["baseline"] for r in data], [float(r["delta"] or "nan") for r in data])
        ax.set(ylabel="baseline BS - method BS")
        ax.tick_params(axis="x", labelrotation=25)
    draw("gain", "High / train fit / method vs reference", "probability_gain.csv", gain, increment)
    daily = pooled("paired_effects", fit="train", direction="id", policy="cost", metric="MAE", baseline="ROAD-COST")
    daily = [dict(r, support=r["n"]) for r in daily if r["date"] and r["method"] in ("RTO", "PRE", "POST")]
    def heat(ax, data):
        dates = sorted(set(r["date"] for r in data))
        methods = ["RTO", "PRE", "POST"]
        values = {(r["method"], r["date"]): float(r["effect"]) for r in data}
        limit = max(1e-10, max(map(abs, values.values())))
        im = ax.imshow([[values[m, d] for d in dates] for m in methods], aspect="auto", cmap="RdBu",
                       vmin=-limit, vmax=limit)
        ax.set_xticks(range(len(dates)), [d[-5:] for d in dates])
        ax.set_yticks(range(3), methods)
        ax.figure.colorbar(im, ax=ax)
    draw("daily", "ID / ROAD-COST MAE - policy MAE / n per date", "paired_effects.csv", daily, heat)
    def conflict(ax, data):
        ax.axvline(.5, color="grey")
        ax.axhline(0, color="grey")
        xy(ax, data, "rate", "D")
    draw("conflict", "High / raw T-MAE bins, D = low loss - high loss", "reliability_bins.csv",
         [dict(r, support=n[r["key"]]) for r in rel], conflict)
    def benefits(ax, data):
        ax.bar(["benefit", "harm"], [float(data[0][k]) for k in ("benefit", "harm")])
        ax.set(ylabel="vehicles / row")
    draw("benefit", "ID / PRE cost vs ROAD-COST", "summary.csv",
         [dict(r, support=r["rows"]) for r in rows if r["split"] == "test" and r["direction"] == "id"], benefits)
    def coverage_plot(ax, data):
        r = data[0]
        names = ("obs_usage", "validation_usage", "validation_d_usage", "parent_coverage")
        ax.bar(["train p", "refit p", "refit D", "common p"], [float(r[k] or "nan") for k in names])
        ax.set(ylim=(0, 1), ylabel="fraction of strict p / full D rows")
    draw("coverage", "RTO activation and common within-parent support / high", "summary.csv",
         [dict(r, support=r["n"]) for r in rows if r["split"] == "test" and r["direction"] == "hi"], coverage_plot)
    write(raw/"figures.json", images)


def publish(batch, raw, signature):
    os.environ["MPLCONFIGDIR"] = str(batch.scratch/"matplotlib")
    checks = {}
    report = "# 条件胜率审计未完成\n\n见 BLOCKERS.md 和阶段收据。"
    try:
        checks = collect(batch, raw)
        if not batch.errors:
            require(batch.barrier and set(batch.done) == EXPECTED, "stage coverage")
            coverage(raw, checks)
            macro(raw)
            rows = summary(raw)
            report = narrative(raw, rows)
            figures(raw, rows)
    except Exception as exc:
        batch.errors["report"] = repr(exc)
        traceback.print_exc()
        write(raw/"report_error.txt", traceback.format_exc())
    passed = not batch.errors
    status = "complete" if passed else "partial"
    write(raw/"QC.json", dict(status=status, passed=passed, generation=raw.name, checks=checks,
                               signature=signature, blockers=batch.errors, expected=sorted(EXPECTED),
                               completed=sorted(batch.done)))
    write(raw/"REPORT.md", report)
    write(raw/"BLOCKERS.md", "# "+status+"\n\n"+("\n".join(
        f"- {k} {v}" for k, v in batch.errors.items()) or "无"))
    files = [dict(ref(p), path=str(p.relative_to(raw))) for p in sorted(raw.rglob("*")) if p.is_file()]
    write(raw/"artifact_manifest.json", dict(generation=raw.name, signature=signature, status=status,
        files=files, reassemble="Concatenate listed parts in order outside Git. Verify original bytes and SHA-256."))
