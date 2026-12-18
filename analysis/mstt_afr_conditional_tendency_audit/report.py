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
from .design import DIRECTIONS, HERE, LAYERS, PLAN
from .statistics import draws

ORDER = [g+"_"+f for f in FREQ for g in "CE"]
REQUIRED = {"geometry", "conditional_replication", "probability_metrics", "reliability_bins",
            "decision_cost", "metrics_by_date_seed", "paired_effects", "sensitivity", "fallback",
            "cell_disagreement", "sampling_summary", "cost_groups", "replay_qc", "regression",
            "non_near", "probability_gain", "bin_summary", "deviation_spread"}


def merge(parts, dest):
    columns = {}
    for part in parts:
        with part.open(encoding="utf-8", newline="") as f:
            columns.update(dict.fromkeys(next(csv.reader(f))))
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for part in parts:
            writer.writerows(records(part))


def collect(batch, raw):
    parts = defaultdict(list)
    docs, specs, checks, usage = {}, {}, {}, []
    for task, item in sorted(batch.done.items()):
        receipt = unseal(checked(item["receipt"]), dict(status="complete", signature=item["signature"]))
        stage, key = task.split("/")
        usage.append({k: v for k, v in receipt.items() if k not in ("request", "files", "folder")})
        files = receipt["files"]
        if stage == "prepare":
            docs[key] = read(checked(files["source.json"]))
            continue
        if stage == "lock":
            specs[key] = read(checked(files["selection.json"]))
            if specs[key]["probes"]["problems"]:
                batch.errors["probes/"+key] = str(specs[key]["probes"]["problems"])
        if stage == "score":
            checks[key] = read(checked(files["checks.json"]))
        for name, entry in files.items():
            if name.endswith(".joblib") or name == "selection.json":
                continue
            path = checked(entry)
            if name.endswith(".csv"):
                parts[path.name].append(path)
            else:
                target = raw/("parameters" if stage == "lock" else "detail")/key/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                require(sha(target) == entry["sha256"], name)
    for name, files in parts.items():
        merge(files, raw/name)
    if usage:
        table(raw/"resources.csv", usage)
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
    count = 0
    for key, check in checks.items():
        require(set(check["sides"]) == set(SIDES) and
                {"cross_split", "matched_summary"} <= set(check["cross"]), key)
        for side, r in check["sides"].items():
            need = REQUIRED if side == "train" else REQUIRED | {"within_road", "alignment_controls"}
            require(r["rows"] == r["blocks"]*SIZE == SIZE*(25 if side == "test" else 20)
                    and set(r["methods"]) == set(PLAN["scores"][key]) and need <= set(r["tables"]), (key, side))
            for name in LAYERS:
                require((raw/"detail"/key/side/"condition_cells"/(name+".npz")).is_file(), name)
        count += len(check["sides"]["test"]["methods"])
    require(count == 58, "58 routes")
    for name in REQUIRED | {"within_road", "alignment_controls", "matched_summary", "cross_split"}:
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
    matched = select("matched_summary", lambda r: r["weighting"] == "min_train", ("key", "side", "direction"))
    aligned = select("alignment_controls", lambda r: r["axis"] == "hour" and r["group"] == "01-23",
                     (*pair, "direction", "fit", "method"))
    roads = select("within_road", lambda r: r["scope"] == "road", (*pair, "direction", "fit", "method"))
    fallback = select("fallback", lambda r: r["fit"] == "train" and r["kind"] == "p" and r["option"] == "0",
                      (*pair, "direction", "method"))
    cost = select("decision_cost", lambda r: direction(r) and r["scope"] == "pooled" and
                  r["fit"] == "train" and r["baseline"] == "ROAD-COST", (*pair, "direction", "method", "policy"))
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
                m = matched[key, split, side]
                a = aligned[key, split, side, "train", "PRE"]
                c = cost[key, split, side, "PRE", "cost"]
                for method in PLAN["scores"][key]:
                    original = "raw."+method
                    route = hard[key, split, original]
                    old_rows.append(dict(key=key, split=split, direction=side, method=method,
                        n=obs["n"], rows=e["n"], keep=route["keep"], keep_rate=1-float(route["rate"]),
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
                    obs_days=obs.get("favorable"), obs_usage=fallback[key, split, side, "RTO"]["usage"],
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
                rows.append(row)
    require(len(old_rows) == 58*2*2, "legacy comparison matrix")
    table(raw/"legacy_summary.csv", old_rows)
    table(raw/"summary.csv", rows)
    return rows


def fmt(x):
    return f"{float(x):.6g}" if x not in (None, "") else "—"


def narrative(raw, rows):
    lines = ["# 宣城冻结专家的条件胜率与路由收益", "",
        "历史探索。每格依次为验证、测试。主方向是高侧严格胜率，行动取原生编号全行 MAE。"
        "ΔBS 和 ΔMAE 均为基准减当前。旧分数在首页固定展示八对象都有的 T-MAE。", "",
        "|对象|严格行数|道路 R−G|路内 RTO−RT|RTO 使用率|旧分数增量|PRE 代价收益|有利日数|去边界 POST 增量|",
        "|---|---|---|---|---|---|---|---|---|"]
    def line(*cols):
        lines.append("|"+"|".join(map(str, cols))+"|")
    def pair(key, col, side="hi"):
        return " / ".join(fmt(r[col]) for r in rows if r["key"] == key and r["direction"] == side)
    for key in ORDER:
        line(key, *(pair(key, k) for k in ("n", "road", "obs", "obs_usage", "extra")),
             pair(key, "net", "id"), pair(key, "favorable", "id"), pair(key, "residual"))
    lines.extend(["", "首页依据 summary.csv 的 n、road、obs、obs_usage、extra、net、favorable 和 residual。"
        "验证 4 日、测试 5 日，五次采样共享真值。分母 rows 包含平局。— 表示无有效支持或不可识别。",
        "", "## 1 同路同一时段的倾向", "",
        "R 对 G 度量道路差异，RT 对 R 度量日历增量。RTO 对 RT 再加末步观测。"
        "LODO 列在验证为三日拟合留一日，在测试为四日冻结。方向复现按训练双档较小支持加权。"
        "见 conditional_replication、matched_summary、paired_effects 和 fallback。", "",
        "|对象|侧|方向|RT−R|RTO−RT|LODO|双档覆盖|方向复现|有符号差|PRE−CLOCK|ORDER|几何|POST−PRE|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"])
    for r in rows:
        line(r["key"], r["split"], r["direction"], *(fmt(r[k]) for k in ("time", "obs", "lodo")),
             r["pairs"]+"/"+r["eligible"], *(fmt(r[k]) for k in ("agreement", "signed", "pre", "order", "geometry", "post")))
    lines += ["", "每对象只取训练支持首例。括号为严格行数。全部锁定对照见 matched_road_hour_contrasts.csv。",
              "", "|对象|道路|小时|休息日|档位|训练低→高|验证低→高|测试低→高|", "|---|---|---|---|---|---|---|---|"]
    seen = set()
    path = raw/"matched_road_hour_contrasts.csv"
    if path.exists():
        for r in records(path):
            if r["direction"] == "hi" and r["key"] not in seen:
                seen.add(r["key"])
                def both(s):
                    return "→".join(fmt(r[s+"_"+j+"_rate"])+"("+r[s+"_"+j+"_n"]+")" for j in ("low", "high"))
                line(r["key"], r["road_id"], r["hour"], r["rest"], r["low"]+"→"+r["high"], *map(both, SIDES))
    lines += ["", "## 2 既有分数", "",
        "T-MAE 的原始分数和单调校准分别对各自拟合日的 RT。最后两列是在 RT 或 RT 加顺序内再加分数箱。"
        "原 CE 对准四状态 production，ST-MAE 没有概率校准保证。高侧翻转使用 POST。"
        "全部 58 组的原生与高侧增量、维持固定编号的比例和行动收益见 legacy_summary.csv。"
        "分数分布、路内排序、同侧分箱见 probability_metrics、within_road、reliability_bins、probability_gain。",
        "", "|对象|侧|方向|严格行|路等权 AUC|原始|校准|加箱|控制次序后|", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        line(r["key"], r["split"], r["direction"], *(fmt(r[k]) for k in ("n", "auc", "score", "calibration", "extra", "ordered")))
    lines += ["", "## 3 行动和代价", "",
        "PRE 编号投票与 D 决策相对训练 ROAD-COST。后四列为 D 决策的切换率、每行获益和损害及相对 fixed 净值。"
        "详见 decision_cost、cost_groups、cell_disagreement。融合只比较连续误差。", "",
        "|对象|侧|行数|投票净值|代价净值|切换率|获益|损害|对 fixed|", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["direction"] == "id":
            line(r["key"], r["split"], *(fmt(r[k]) for k in ("rows", "vote", "net", "switches", "benefit", "harm", "fixed")))
    lines += ["", "## 4 稳定性和限制", "",
        "日期为复核单位。paired_effects 含每日效应、同号日数和逐日剔除范围。macro 为同步日期抽样下的对象等权结果。"
        "alignment_controls 只移动分数。小时错位损失为错位 BS 减真实 BS。sensitivity、geometry 拆开近似平局、零标签与边界效应。"
        "训练日候选为样本内。第一阶段和路由器曾使用验证选权重，旧测试已研究，4 月 28–29 日与 1h、day 仅为历史关注点。"
        "五日区间仅供小样本敏感性检查，不能外推长期可靠性、完整条件分布或不可约噪声。", "",
        "### 是否值得继续做专家路由", "",
        "预设保守判据要求两侧 PRE 编号代价决策相对两个基准的逐日剔除均值下限均为正，"
        "且 PRE 对 CLOCK 和小时错位对照均有利。稀疏、单日主导或方向反转时保留判断。", "",
        "|对象|小时错位损失|测试有利日|测试区间|最大日占比|判断|", "|---|---|---|---|---|---|"]
    for key in ORDER:
        a, b = [r for r in rows if r["key"] == key and r["direction"] == "id"]
        def pos(row, k):
            return row[k] not in (None, "") and float(row[k]) > 1e-10
        stable = all(all(pos(r, k) for k in ("omit", "fixed_omit", "pre", "alignment"))
                     and r["largest"] and float(r["largest"]) < .5 for r in (a, b))
        if stable:
            message = "可继续独立日期验证"
        elif pos(b, "pre") and not pos(b, "net"):
            message = "当前证据不足，检查"+("动作几乎不变" if float(b["switches"]) < .01 else "错选损害抵消")
        elif pos(b, "post") and not pos(b, "pre"):
            message = "候选几何值得复核，PRE 证据不足"
        elif pos(b, "pre") and not pos(b, "extra"):
            message = "分离原表示、监督和校准，收益证据不足"
        elif pos(b, "road") and not pos(b, "obs"):
            message = "道路贡献占 RTO 相对 G 改善的 "+fmt(b["static_fraction"])+"，动态证据不足"
        else:
            message = "当前证据不足或受支持限制"
        line(key, pair(key, "alignment", "id"), fmt(b["favorable"])+"/5",
             fmt(b["low"])+" 至 "+fmt(b["high"]), fmt(b["largest"]), message)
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
        ax.plot([float(r[x]) for r in data if r[y]], [float(r[y]) for r in data if r[y]], "o-")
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
    gain = [dict(r, support=r["n"]) for r in gain if r["baseline"] in ("R", "RT")
            and r["method"] in ("RTO", "PRE", "POST")]
    def increment(ax, data):
        ax.bar([r["method"]+"/"+r["baseline"] for r in data], [float(r["delta"]) for r in data])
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
         [dict(r, support=n[r["key"]]) for r in rel if r["rate"]], conflict)
    def benefits(ax, data):
        ax.bar(["benefit", "harm"], [float(data[0][k]) for k in ("benefit", "harm")])
        ax.set(ylabel="vehicles / row")
    draw("benefit", "ID / PRE cost vs ROAD-COST", "summary.csv",
         [dict(r, support=r["rows"]) for r in rows if r["split"] == "test" and r["direction"] == "id"], benefits)
    write(raw/"figures.json", images)


def publish(batch, raw, signature):
    os.environ["MPLCONFIGDIR"] = str(batch.scratch/"matplotlib")
    checks = {}
    report = "# 条件胜率审计未完成\n\n见 BLOCKERS.md 和阶段收据。"
    try:
        checks = collect(batch, raw)
        if not batch.errors:
            require(batch.barrier and len(batch.done) == 24, "stage coverage")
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
                               signature=signature, blockers=batch.errors))
    write(raw/"REPORT.md", report)
    write(raw/"BLOCKERS.md", "# "+status+"\n\n"+("\n".join(
        f"- {k} {v}" for k, v in batch.errors.items()) or "无"))
    files = [dict(ref(p), path=str(p.relative_to(raw))) for p in sorted(raw.rglob("*")) if p.is_file()]
    write(raw/"artifact_manifest.json", dict(generation=raw.name, signature=signature, status=status,
        files=files, reassemble="Concatenate listed parts in order outside Git. Verify original bytes and SHA-256."))
