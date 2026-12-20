"""Streaming assembly, synchronized paired contrasts and an evidence-first Chinese report."""
import csv
from collections import defaultdict
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd

from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import checked, unseal
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import read, records, sha, table, write
from .design import (CONTRASTS, DATES, FOLDS, FREQ, HERE, LOO, PLAN, SIZE, TABLES, old,
                     TEST, VAL, check, removed)
from .coverage import AXES, CONFIG, FACTORS, MODEL, REASONS, complete, planned_models, q4, reasons, require_rows
from .pipeline import axes, locks
from .sensitivity import diagnostics, influence

MEASURES = ["effect", "n", "base", "mae", "full_mae", "contribution", "benefit", "harm", "net",
            "gain_under", "gain_over", "bias", "bias_before", "changed"]


def merge(parts, dest):
    headers = []
    for path in parts:
        with path.open(encoding="utf-8") as file:
            headers.extend(next(csv.reader(file)))
    fields = list(dict.fromkeys(headers))
    n = 0
    with dest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for path in parts:
            for row in records(path):
                writer.writerow(row)
                n += 1
    return n


def collect(session, out, run):
    parts, counts, resources, columns = defaultdict(list), {}, [], {}
    for task, item in sorted(run["done"].items()):
        path = Path(item["out"])
        receipt = unseal(checked(item["receipt"]), dict(task=task, out=str(path)))
        resources.append(dict(task=task, cpus=item["cpus"], **item["resource"]))
        for name, (size, checksum) in receipt["files"].items():
            file = path/name
            if name.endswith(".csv"):
                parts[name].append(file)
            elif name.startswith(("parameters/", "detail/")) or (
                    task.startswith("history/") and file.suffix in (".npy", ".json")):
                base = "detail" if name.startswith("detail/") else "parameters"
                relative = Path(name).relative_to(base) if name.startswith(base+"/") else Path(name)
                dest = out/base/task/relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
                check(dest.stat().st_size == size and sha(dest) == checksum, dest)
                if dest.name == "selection_lock.json":
                    doc = read(dest)
                    columns[task+"/"+doc["arm"]] = doc["columns"]
    for name, sources in parts.items():
        counts[name] = merge(sources, out/name)
    table(out/"resources.csv", resources)
    write(out/"feature_manifest.json", dict(allowed=PLAN["columns"], sources=PLAN["sources"], order=columns))
    write(out/"source_manifest.json", {f: read(session/(f+".json")) for f in FREQ})
    write(out/"fold_manifest.json", FOLDS)
    for name in ("execution.json", "plan.json", "tasks.json"):
        shutil.copyfile(session/name, out/name)
    write(out/"selection_lock.json", unseal(checked(run["gate"]), {}))
    shutil.copyfile(HERE/"README.md", out/"README.md")
    return counts


def quality(out, run):
    done = run["done"]
    tasks = read(out/"tasks.json")
    check(set(done) == set(tasks) == set(run["expected"]), "task matrix")
    barrier = read(out/"selection_lock.json")
    check(barrier["locked"] == locks(done, tasks), "parameter lock")
    matrix = axes(done, ("prepare", "test"))
    pairing = pd.read_csv(out/"pairing_qc.csv")
    test = pairing[pairing.split == "test"]
    check(len(pairing) == 520 and len(test) == 200 and test.opened.min() > barrier["time"]
          and pairing.rows.sum() == 202520240 and pairing[pairing.split != "train"].rows.sum() == 140206320,
          "test opening or row counts")
    ref = list(records(LOO/"main.csv"))
    rows = []
    base = pd.read_csv(out/"baseline.csv")
    check(len(base) == 180*4 and not base.duplicated(["freq", "split", "date", "seed", "target"]).any(), "baseline")
    for (f, split), part in base[base.target == "ALL"].groupby(["freq", "split"]):
        baseline, = [r for r in ref if (r["frequency"], r["split"], r["group"], r["level"], r["scheme"])
                == (f, split, "all", "0", "E")]
        actual = part.mae.mean()
        diff = abs(actual-float(baseline["I"]))
        check(diff <= 2e-5, f, split, diff)
        rows.append(dict(freq=f, split=split, actual=actual, expected=baseline["I"], maximum=diff, field="LOO.main.E.I"))
    if (out/"old_decisions.csv").exists():
        lookup = {(r["key"], r["split"], r["date"], r["seed"], r["method"]): r
                  for r in records(old.review()/"metrics_by_day_seed.csv") if r["scope"] == "daily"}
        for r in records(out/"old_decisions.csv"):
            key = (r["arm"]+"_"+r["freq"], r["split"], r["date"], r["seed"], r["method"])
            for name, field in (("mae", "inflow_mae"), ("route1", "route1")):
                diff = abs(float(r[name])-float(lookup[key][field]))
                check(diff <= 1e-8, key, field, diff)
                rows.append(dict(r, field=field, maximum=diff, expected=lookup[key][field], actual=r[name]))
    path = out/"replay_qc.csv"
    table(path, [*records(path), *rows])
    return dict(matrix=matrix, first_test=float(test.opened.min()), gate=barrier["time"],
                pairing_rows=len(pairing), physical_test_per_frequency=5*SIZE, shared_scored=180,
                unavailable_decision=int((~pairing.decision).sum()), missing_projection=int(
                    pd.read_csv(out/"availability.csv").query("split != 'train'").projection_missing.notna().sum()))


def data(out):
    action = pd.read_csv(out/"by_date_seed.csv", low_memory=False)
    action = action[action.kind != "negative"].copy()
    action["metric"], action["effect"] = "gain", action.delta_mae
    risk = pd.read_csv(out/"risk.csv")
    risk = risk[risk.kind == "visible"].copy()
    risk["metric"], risk["effect"] = risk.task, -risk.loss
    risk["target"], risk["source"], risk["probe"] = "ALL", "groups", "tree"
    rank = pd.read_csv(out/"equal_budget.csv", low_memory=False)
    coverage = q4(out, rank)
    rank = rank[rank.scope == "daily"].copy()
    rank["metric"], rank["effect"] = "cover"+rank.budget, rank.cover
    rank["target"], rank["source"], rank["kind"] = "ALL", "groups", "ranking"
    rank["level"] = rank.score.str.replace(".event", "", regex=False)
    # Continuous predictions retain their own score names.
    frames = []
    for df in (action, risk, rank):
        df["seed"] = df.seed.astype(int).astype(str)
        for k in AXES:
            if k not in df:
                df[k] = "-"
        frames.append(df.reindex(columns=AXES+MEASURES))
    frame = pd.concat(frames, ignore_index=True)
    for k in AXES:
        frame[k] = frame[k].astype(str)
    frame = complete(out, frame)
    # Shared 3-action square root rows are repeated only to support paired joins.
    mask = ((frame.family == "sqrt") & (frame.level == "B1") & (frame.probe == "ridge")
            & (frame["count"] == "3") & frame.source.isin(["HML", "groups"]) & (frame.kind == "visible"))
    common = frame[mask & (frame.arm == "T")]
    for arm in "CE":
        actual = frame[mask & (frame.arm == arm)]
        match = actual.merge(common, on=AXES[1:], validate="one_to_one")
        check(len(actual) == len(match) == len(common) and
              np.allclose(match.effect_x, match.effect_y, atol=1e-8, rtol=1e-8, equal_nan=True), arm, "shared sqrt")
    return frame, frame[~mask | (frame.arm == "T")], coverage


def pair(frame):
    models = planned_models()
    results = []
    for axis, pairs in (("source", [*CONTRASTS[:2], CONTRASTS[-1]]),
                        ("level", [*CONTRASTS[2:-4], ("MW", "MW@H"), ("W", "W@H"), ("M", "M@H"),
                                   ("D", "b"), ("Da", "b"), ("MW.mean", "M.mean"), ("MW.median", "M.median")]),
                        ("family", CONTRASTS[-4:-1])):
        for new, old in pairs:
            # Match only designs with a planned comparator. Require every physical cell of each design.
            references = models[models[axis] == old]
            if axis == "level" and old == "B1":
                shared = references[references.arm == "T"]
                references = pd.concat([references, *(shared.assign(arm=arm) for arm in "CE")])
            if axis == "family" and old == "sqrt":
                references = pd.concat([references, references.assign(kind="transfer")])
            valid = references.assign(**{axis: new}).drop_duplicates()
            a = frame[frame[axis] == new].merge(valid, on=MODEL, validate="many_to_one")
            b = frame[frame[axis] == old]
            on = [k for k in AXES if k != axis]
            # For expert additions use the shared T control when an arm-specific copy is absent.
            if axis == "level" and old == "B1" and new != "B0":
                common = b[b.arm == "T"]
                b = pd.concat([b, *(common.assign(arm=arm) for arm in "CE")]).drop_duplicates(on)
            if axis == "family" and old == "sqrt":
                # A frozen transfer uses precisely the visible sqrt action in this arm and cell.
                b = pd.concat([b, b[b.kind == "visible"].assign(kind="transfer")])
            match = a.merge(b[on+["effect", "n", *REASONS]], on=on, how="left",
                            suffixes=("", "_ref"), validate="one_to_one")
            check(len(match), new, old)
            require_rows(match, match.n != match.n_ref, "missing or mismatched reference "+old)
            for flag in REASONS:
                match[flag] |= match.pop(flag+"_ref")
            match["reference_kind"] = "visible" if axis == "family" and old == "sqrt" else match.kind
            match["reference_value"] = old
            match["contrast"] = new+"-"+old
            match["absolute"] = match.effect
            match["effect"] -= match.effect_ref
            results.append(match)
    plain = frame[(frame.metric == "gain") & (frame.kind == "visible") & (frame.family == "sqrt")
                  & (((frame.level == "B1") & (frame.arm == "T")) | (frame.level == "MW"))]
    results.append(plain.assign(contrast=plain.level+"-keep", effect_ref=0., absolute=plain.effect,
                                reference_kind="keep", reference_value="keep"))
    result = pd.concat(results, ignore_index=True)
    result["reason"] = reasons(result)
    return result


def aggregate(df, dimensions, measures):
    groups = df.groupby(dimensions, sort=False, observed=True)
    result = groups[measures].mean()
    if "cells" in df:
        result[["support", "cells"]] = groups[["support", "cells"]].sum()
    else:
        result["support"] = groups.effect.count()
        result["cells"] = groups.size()
    result["fraction"] = result.support/result.cells
    result[REASONS] = groups[REASONS].any()
    result["reason"] = reasons(result)
    result.loc[result.support != result.cells, measures] = np.nan
    return result.reset_index()


def scopes(df, factors, measures):
    # The cube is rectangular, so an arithmetic mean over complete cells is the nested macro.
    pieces = []
    for scope, columns in (("day", CONFIG+["date"]),
                           ("seed", CONFIG+["seed"]), ("config", CONFIG), ("frequency", ["freq"]),
                           ("macro", []), ("macro_day", ["date"]), ("macro_seed", ["seed"])):
        if scope in ("frequency", "macro", "macro_day", "macro_seed"):
            for name, part in families(df):
                rows = aggregate(part, columns+factors, measures)
                pieces.append(rows.assign(scope=scope, arm=name))
        else:
            pieces.append(aggregate(df, columns+factors, measures).assign(scope=scope))
    return pd.concat(pieces, ignore_index=True)


def families(df):
    for arm in ("T", "C", "E", "CE"):
        part = df[df.arm.isin(list(arm))]
        if not part.empty:
            yield arm, part


def summarize(out):
    frame, unique, coverage = data(out)
    summary = scopes(unique, FACTORS, MEASURES)
    summary.to_csv(out/"summary.csv", index=False)
    matched = pair(frame)
    factors = FACTORS+["contrast", "reference_kind", "reference_value"]
    measures = ["effect", "absolute", "effect_ref", "n"]
    stats = scopes(matched, factors, measures)
    by_day = stats[stats.scope == "macro_day"]
    keys = ["arm", *factors]
    def support(scope, name):
        part = stats[stats.scope == scope].copy()
        part["positive"] = part.effect > 0
        return part.groupby(keys, sort=False).positive.sum().rename(name)
    robust = pd.concat([support("macro_day", "positive_dates"), support("frequency", "positive_frequencies"),
                        stats[stats.scope == "macro_seed"].groupby(keys).effect.min().rename("seed_min"),
                        stats[stats.scope == "macro_seed"].groupby(keys).effect.max().rename("seed_max"),
                        by_day.assign(magnitude=by_day.effect.abs()).groupby(keys).magnitude.max().rename("max_abs_day")], axis=1)
    conf = stats[stats.scope == "config"].copy()
    conf = conf[conf.arm.isin(["C", "E"])].assign(arm="CE")
    extra = conf.assign(pos=conf.effect > 0).groupby(keys).pos.sum().rename("positive_configs")
    robust = robust.join(extra)
    full = stats[stats.scope == "macro"].set_index(keys).fraction
    robust.loc[full.reindex(robust.index) != 1, :] = np.nan
    stats = stats.merge(robust.reset_index(), on=keys, how="left")
    detail = matched[AXES+["contrast", "reference_kind", "reference_value", "reason", *measures]]
    pd.concat([detail.assign(scope="date_seed", cells=1, support=detail.effect.notna().astype(int)), stats],
              ignore_index=True).to_csv(out/"paired_effects.csv", index=False)
    drops = []
    for scope in ("day", "macro_day"):
        days = stats[stats.scope == scope]
        for split in ("validation", "test"):
            sub = days[days.split == split]
            for omit in removed(DATES[split]):
                part = sub[~sub.date.isin(omit)]
                dims = keys+(["freq"] if scope == "day" else [])
                result = aggregate(part, dims, measures)
                drops.append(result.assign(removed="+".join(omit), scope=scope))
    drop = pd.concat(drops, ignore_index=True)
    drop.to_csv(out/"drop_day.csv", index=False)
    direction = pd.read_csv(out/"direction.csv", low_memory=False)
    cols = CONFIG+["split", "fit", "date", "seed", "kind", "target", "source", "level", "probe", "family",
                   "scale", "count", "donor"]
    actual = direction[(direction.probe == "ridge") & direction.source.isin(["HML", "groups"])
                       & direction.level.isin(["B1", "MW"]) & (direction.kind != "negative")]
    pd.concat([pd.read_csv(out/"candidate_comparison.csv"), actual[cols+[
        "delta_mae", "group_oracle", "point_oracle", "random_mae", "two_oracle", "duplicates", "effective"]]],
        ignore_index=True).to_csv(out/"candidate_comparison.csv", index=False)
    return stats, drop, summary, coverage


def select(rows, **filters):
    for k, v in filters.items():
        rows = rows[rows[k] == v]
    return rows


def narrative(out, stats, drop, summary, checks, coverage):
    main = dict(metric="gain", family="sqrt", probe="ridge", scale="0.25", count="3", post="raw", kind="visible")
    sources = (("H", "HM"), ("H", "HML"), ("ALL", "groups"))
    lines = ["# AFR-Shift 探索性审计", "", "## 方向与专家增量", "",
             "目标 H 每窗 422 路，ALL 每窗 1406 路。主表固定 ridge、raw、开方三动作、λ=0.25。"
             "净降和配对改善的单位为辆／道路／5 分钟，正值有利。验证整日留出，测试固定四日重拟合。"
             "T 为共享基准，C 为 FFN，E 为输出头，CE 对二者等权。", "",
             "B1−keep 是实际净降，B1−B0 是新增观测收益。M 加中点位移，W 加间距 D，MW 同时加两者。"
             "MW−M 衡量已有中点时的间距增量。HM 的 MW 使用 H 和中组专家，MW@H 仅使用 H 专家，"
             "HML 与 groups 均使用低、中、高三组专家。", ""]
    rows = stats[stats.scope == "macro"]
    frequencies = stats[(stats.scope == "frequency") & (stats.fit == "val_refit")]
    deletions = drop[(drop.scope == "macro_day") & (drop.fit == "val_refit") &
                     ~drop.removed.str.contains("+", regex=False)]
    diagnostics = []
    header = ["|目标／来源|arm|问题|配对|验证|测试|有效格 验／测|测试有利频率|逐一删日最小值|去 28 日|判断|",
              "|---|---|---|---|---:|---:|---|---:|---:|---:|---|"]

    def add(query, contrast, title, multiplier=1):
        keys = dict(query, contrast=contrast)
        both = select(rows, **keys)
        val, test = select(both, fit="val_lodo"), select(both, fit="val_refit")
        singles = select(deletions, **keys)
        freq = select(frequencies, **keys)
        check(len(val) == len(test) == 1 and set(singles.removed) == set(TEST) and len(singles) == len(TEST)
              and len(freq) == len(FREQ) and set(freq.freq) == set(FREQ), keys, len(val), len(test), len(singles))
        v, t = val.iloc[0], test.iloc[0]
        ok = (t.fraction == v.fraction == 1 and (singles.fraction == 1).all() and (freq.fraction == 1).all()
              and np.isfinite([t.effect, v.effect, *singles.effect, *freq.effect]).all())
        minimum = singles.effect.min(skipna=False)
        stable = ok and min(t.effect, v.effect, minimum) > 0 and t.positive_frequencies >= 3
        verdict = "方向稳定" if stable else ("未见稳定改善" if ok else "证据不足")
        without = singles[singles.removed == TEST[2]].effect.iloc[0]
        label = f"{t.target}／{t.source}|{t.arm}|{title}|{contrast}"
        favorable = f"{t.positive_frequencies:.0f}/4" if ok else "NA"
        lines.append(f"|{label}|{multiplier*v.effect:.7g}|{multiplier*t.effect:.7g}|"
                     f"{v.support}/{v.cells} · {t.support}/{t.cells}|{favorable}|"
                     f"{multiplier*minimum:.7g}|{multiplier*without:.7g}|{verdict}|")
        dates = ",".join(singles.loc[singles.effect <= 0, "removed"]) or "无"
        weak = ",".join(freq.loc[freq.effect <= 0, "freq"]) or "无"
        detail = (f"删后非正日期 {dates}，非正频率 {weak}，采样范围 {multiplier*t.seed_min:.6g} 至 "
                  f"{multiplier*t.seed_max:.6g}" if ok else f"缺项 {v.reason} {t.reason}")
        diagnostics.append(f"- {label.replace('|', ' ')}，{detail}。")
        return stable

    lines.extend(header)
    conclusions = []
    def status(ok):
        return "稳定" if ok else "未获稳定支持"

    for target, src in sources:
        base = dict(main, source=src, target=target, arm="T", level="B1")
        net = add(base, "B1-keep", "基础策略净降")
        obs = add(base, "B1-B0", "观测增量")
        if src == "HM":
            add(base, "HM-H", "中组供体")
            add(base, "HM-HL", "中组相对低组")
        evidence = {}
        for arm in ("C", "E", "CE"):
            for contrast, title in (("M-B1", "中点增量"), ("W-B1", "单加间距"), ("MW-M", "给定中点再加间距"),
                                    ("MW-B1", "联合增量"), ("MW-keep", "联合策略净降")):
                evidence[arm, contrast] = add(dict(base, arm=arm, level=contrast.split("-")[0]), contrast, title)
            if src == "HM":
                add(dict(base, arm=arm, level="MW"), "MW-MW@H", "增加中组专家")
        row = select(summary, scope="macro", fit="val_refit", **base).iloc[0]
        conclusions.append(f"- {target}／{src} 的 B1 测试 MAE 从 {row.base:.7g} 到 {row.mae:.7g}，"
                           f"折算全网 {row.full_mae:.7g}。低估、高估净贡献为 {row.gain_under:.7g}、{row.gain_over:.7g}。"
                           f"B1 净降{status(net)}，观测增量{status(obs)}。"
                           f"CE 联合策略净降{status(evidence['CE', 'MW-keep'])}，相对 B1 的改善"
                           f"{status(evidence['CE', 'MW-B1'])}，间距相对 M 的增量{status(evidence['CE', 'MW-M'])}。")
        if target == "ALL":
            network = evidence

    lines += ["", "## 风险与覆盖", "", "ΔBS 为 Brier 降幅。覆盖差单位为百分点。概率只在同折内排序。", "", *header]
    risk = dict(target="ALL", source="groups", arm="CE", level="MW", probe="tree", metric="event")
    event = add(risk, "MW-M", "大误差 ΔBS")
    budget = add(dict(risk, probe="-", metric="cover25%"), "MW-M", "逐日逐采样前 25% 覆盖", 100)
    add(dict(risk, level="M_Da"), "M_Da-M", "间距异常 ΔBS")
    lines += ["", "实际 Q4 数量下 D 相对同数量 b 的误差覆盖差。全侧按原始量统一排名，逐日逐采样先配对再等权。"
              "数量为各配置所选行数合计，CE 合计含两个 arm。", "",
              "|侧|arm|预算范围|Q4 数量|覆盖差（百分点）|有效格|原因|", "|---|---|---|---:|---:|---|---|"]
    for r in coverage[coverage.fit != "train_fit"].itertuples():
        scope = "全侧" if r.scope == "side" else "逐日逐采样"
        lines.append(f"|{r.split}|{r.arm}|{scope}|{r.D_selected:.0f}|{r.effect:.7g}|{r.support}/{r.cells}|{r.reason}|")
    lines += ["", "width_strata 的 b_bin 为折内描述，左右边界为左开右闭。matched 仅用共同切点，"
              "验证用纯训练 b，缺失时标 cross_fold_not_comparable。父格和同路同 slot 的原始 b 容差配对保留。", "",
              "## 幅度比较", "", "固定 B1、三动作和 λ=0.25。重拟合与冻结迁移分列，迁移参照同键 visible 开方动作。", "", *header]
    for target, src in sources[1:]:
        for kind, method in (("visible", "重拟合"), ("transfer", "冻结迁移")):
            for contrast in ("current-sqrt", "current-history", "endpoints-current"):
                add(dict(main, target=target, source=src, arm="CE", level="B1", kind=kind,
                         family=contrast.split("-")[0]), contrast, method)

    joint = network["CE", "MW-B1"] and network["CE", "MW-keep"]
    width = network["CE", "MW-M"]
    if joint and width:
        decision = "联合策略净降、相对 B1 和给定中点后的间距改善均稳定，建议独立复核间距对方向纠偏的贡献。"
    elif joint:
        decision = "联合策略有稳定净降与相对收益，尚难单独归因于间距。建议用普通第二模型复核中点收益。"
    else:
        decision = "联合策略的实际净降与相对 B1 的改善未同时稳定，暂不足以建议引入双专家做方向纠偏。"
    lines += ["", "## 综合判断", "", *conclusions, "",
              f"全网 CE 的 Brier 改善{status(event)}，等预算风险覆盖改善{status(budget)}。{decision}",
              "稳定要求计划格完整、验证和测试均正、测试至少三频正且同步逐一删测试日仍正。删日不重拟合。", ""]
    high = pd.read_csv(out/"high_influence.csv")
    changes = high[high.split == "test"].groupby("contrast").after.mean()
    lines += ["各配置事后删去贡献最大的五条 H 路，测试平均差见 high_influence.csv。",
              "、".join(f"{name} 为 {value:.7g}" for name, value in changes.items()),
              "", "## 复核索引与限制", "",
              "paired_effects.csv 取 scope=macro，验证 val_lodo、测试 val_refit。summary.csv 同键给绝对量，"
              "drop_day.csv 取 macro_day。Q4 见 q4_coverage.csv，图中实际净降和组 Oracle 净降分列。", "",
              *diagnostics, "", "训练内 train_fit 仅供敏感性对照。历史模型用验证选权，测试已参与研究设计。"
              "四个验证日、五个测试日，五抽样共享真值和日程。微小同向变化不代表实用突破。"
              "TimeE 已有空间混合，来源消融只衡量附加摘要。空间隔离不能排除共享车辆路径。"
              "供体真值、错日和 Oracle 不可部署。宽度不代表方差，覆盖无保证。", "",
              f"缺可选旧决策 {checks['unavailable_decision']} 块，缺投影 {checks['missing_projection']} 块。见 availability.csv。"]
    write(out/"REPORT.md", "\n".join(lines).replace("nan|", "NA|"))


def figures(out, stats, drop):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot(name, rows, axis, labels, fields, title=None):
        check(len(rows), name)
        rows.to_csv(out/(name+".csv"), index=False)
        fig, axs = plt.subplots(len(fields), 1, figsize=(10, 3.8*len(fields)), squeeze=False)
        for ax, field in zip(axs[:, 0], fields):
            for value, section in rows.groupby(labels):
                part = section.groupby(axis)[field].mean()
                ax.plot(part.index.astype(str), part, marker="o", label=str(value))
            ax.axhline(0, color="grey", lw=.8)
            ax.set_ylabel({"delta_mae": "Actual MAE reduction", "group_oracle": "Group oracle MAE reduction"}.get(field, field))
            ax.tick_params(axis="x", labelrotation=25)
            ax.legend(fontsize=8)
        if title:
            fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out/(name+".png"), dpi=150)
        plt.close(fig)
    core = dict(fit="val_refit", arm="T", source="HM", level="B1", probe="ridge", scale="0.25",
                post="raw", kind="visible", count="3", family="sqrt")
    plot("donor_by_day", select(stats, scope="macro_day", **core).query("contrast in ['HM-H','HM-HL']"),
         "date", "contrast", ["effect"])
    plot("deletion", select(drop, scope="macro_day", **core), "removed", "contrast", ["effect"])
    rank = pd.read_csv(out/"equal_budget.csv", low_memory=False)
    plot("coverage", select(rank, fit="val_refit", scope="daily").query(
         "score in ['b','D','B1.event','M.event','MW.event']"), "budget", "score", ["pp"])
    actions = pd.read_csv(out/"direction.csv", low_memory=False)
    for target, src in (("H", "HML"), ("ALL", "groups")):
        part = select(actions, fit="val_refit", target=target, source=src, probe="ridge", level="B1",
                      count=3, scale=.25).query("arm != 'T' and kind != 'negative'").copy()
        part["post"] = "raw"
        check(len(part) == 2*7*len(FREQ)*len(TEST)*len(PLAN["seeds"]) and not part.duplicated(
              CONFIG+["date", "seed", "kind", "family"]).any(), target, src, "amplitude coverage")
        plot(f"amplitude_{target}_{src}", part, "family", ["arm", "kind"], ["delta_mae", "group_oracle"],
             f"Target {target} / source {src}   B1 ridge, 3 actions, lambda=0.25, raw, val_refit")


def publish(req, out):
    session = Path(req["session"])
    run = read(session/"execution.json")
    try:
        counts = collect(session, out, run)
        check(all(counts.values()), "empty task table", counts)
        checks = quality(out, run)
        diagnostics(out)
        influence(out)
        stats, drop, summary, coverage = summarize(out)
        narrative(out, stats, drop, summary, checks, coverage)
        figures(out, stats, drop)
        missing = [k for k in TABLES if not (out/(k+".csv")).is_file()]
        check(not missing, missing)
        sources = read(out/"source_manifest.json")
        checks["unverified_selection_epochs"] = {
            f: doc["selection"]["unavailable_epochs"] if doc["selection"] else "static_files_unavailable"
            for f, doc in sources.items()}
        absent = [f for f, doc in sources.items() if not doc["train"]]
        write(out/"BLOCKERS.md", "# 可用范围\n\ntrain_timee_unavailable 频率为 "+(", ".join(absent) or "无")+
              "。待补对应正式 run 的 predictions/seed_42/train.npz 和 train.identity.json。"
              "权重见 availability.csv 的 best。可选源缺失见 pairing_qc.csv 与 availability.csv。")
        write(out/"QC.json", dict(passed=True, generation=out.name, expected=run["expected"],
              completed=sorted(run["done"]), **checks))
        files = []
        for p in sorted(out.rglob("*")):
            if not p.is_file():
                continue
            entry = dict(path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha(p))
            if p.suffix == ".csv":
                with p.open(encoding="utf-8") as file:
                    reader = csv.reader(file)
                    entry.update(schema=next(reader), rows=sum(1 for _ in reader))
                    check(entry["rows"], p)
            elif p.suffix == ".npz":
                import zipfile
                with zipfile.ZipFile(p) as z:
                    check(z.testzip() is None, p)
                    entry.update(arrays=len(z.namelist()), schema="NumPy .npy headers; README.md")
            files.append(entry)
        write(out/"artifact_manifest.json", dict(generation=out.name, status="complete", files=files,
              reassemble="Concatenate parts in listed order outside Git and verify bytes and SHA-256."))
    except Exception:
        write(out/"QC.json", dict(passed=False, error=traceback.format_exc(), expected=run["expected"],
                                  completed=sorted(run["done"])))
        write(out/"BLOCKERS.md", traceback.format_exc())
        raise
