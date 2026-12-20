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
from .pipeline import axes, locks
from .sensitivity import diagnostics, influence

CONFIG = ["arm", "freq"]
FACTORS = ["split", "fit", "kind", "target", "source", "level", "probe", "family", "scale",
           "count", "post", "metric"]
MEASURES = ["effect", "n", "base", "mae", "full_mae", "contribution", "benefit", "harm", "net",
            "gain_under", "gain_over", "bias", "bias_before", "changed"]
AXES = CONFIG+FACTORS+["date", "seed"]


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
    rank = rank[rank.scope == "daily"].copy()
    rank["metric"], rank["effect"] = "cover"+rank.budget, rank.cover
    rank["target"], rank["source"], rank["kind"] = "ALL", "groups", "ranking"
    rank["level"] = rank.score.str.replace(".event", "", regex=False)
    # Continuous predictions retain their own score names.
    frames = []
    for df in (action, risk, rank):
        for k in AXES:
            if k not in df:
                df[k] = "-"
        frames.append(df.reindex(columns=AXES+MEASURES))
    frame = pd.concat(frames, ignore_index=True)
    for k in AXES:
        frame[k] = frame[k].astype(str)
    check(not frame.duplicated(AXES).any(), "duplicate cells")
    # Shared 3-action square root rows are repeated only to support paired joins.
    mask = ((frame.family == "sqrt") & (frame.level == "B1") & (frame.probe == "ridge")
            & (frame["count"] == "3") & frame.source.isin(["HML", "groups"]) & (frame.kind == "visible"))
    common = frame[mask & (frame.arm == "T")]
    for arm in "CE":
        actual = frame[mask & (frame.arm == arm)]
        match = actual.merge(common, on=AXES[1:], validate="one_to_one")
        check(len(actual) == len(match) == len(common) and
              np.allclose(match.effect_x, match.effect_y, atol=1e-8, rtol=1e-8), arm, "shared sqrt")
    return frame, frame[~mask | (frame.arm == "T")]


def pair(frame):
    results = []
    for axis, pairs in (("source", [*CONTRASTS[:2], CONTRASTS[-1]]),
                        ("level", [*CONTRASTS[2:-4], ("MW", "MW@H"), ("W", "W@H"), ("M", "M@H"),
                                   ("D", "b"), ("Da", "b"), ("MW.mean", "M.mean"), ("MW.median", "M.median")]),
                        ("family", CONTRASTS[-4:-1])):
        for new, old in pairs:
            a = frame[frame[axis] == new]
            b = frame[frame[axis] == old]
            on = [k for k in AXES if k != axis]
            # For expert additions use the shared T control when an arm-specific copy is absent.
            if axis == "level" and old == "B1" and new != "B0":
                common = b[b.arm == "T"]
                b = pd.concat([b, *(common.assign(arm=arm) for arm in "CE")]).drop_duplicates(on)
            match = a.merge(b[on+["effect", "n"]], on=on, suffixes=("", "_ref"), validate="one_to_one")
            check(len(match) and (match.n == match.n_ref).all(), new, old)
            match["contrast"] = new+"-"+old
            match["absolute"] = match.effect
            match["effect"] -= match.effect_ref
            results.append(match)
    plain = frame[(frame.metric == "gain") & (frame.kind == "visible") & (frame.level == "B1")
                  & (frame.family == "sqrt") & (frame.arm == "T")]
    results.append(plain.assign(contrast="B1-keep", effect_ref=0., absolute=plain.effect))
    return pd.concat(results, ignore_index=True)


def aggregate(df, dimensions, measures):
    groups = df.groupby(dimensions, sort=False, observed=True)
    result = groups[measures].mean()
    result["support"] = groups.effect.count()
    result["cells"] = groups.size()
    result["fraction"] = result.support/result.cells
    result["reason"] = np.where(result.support == result.cells, "", "missing denominator")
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
                if "freq" not in columns:
                    sizes = part.groupby(columns+factors, sort=False).freq.nunique().to_numpy()
                    rows = rows[sizes == 4]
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
    frame, unique = data(out)
    summary = scopes(unique, FACTORS, MEASURES)
    summary.to_csv(out/"summary.csv", index=False)
    matched = pair(frame)
    factors = FACTORS+["contrast"]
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
    stats = stats.merge(robust.reset_index(), on=keys, how="left")
    pd.concat([matched[AXES+["contrast", *measures]].assign(scope="date_seed"), stats],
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
    return stats, drop, summary


def select(rows, **filters):
    for k, v in filters.items():
        rows = rows[rows[k] == v]
    return rows


def narrative(out, stats, drop, summary, checks):
    main = dict(metric="gain", family="sqrt", probe="ridge", scale="0.25", count="3", post="raw", kind="visible")
    h = dict(main, target="H", source="HM", arm="T", level="B1")
    all_net = dict(h, target="ALL", source="groups")
    risk = dict(target="ALL", source="groups", arm="CE", level="MW", probe="tree", metric="event")
    questions = [
        ("中组补充 H", h, "HM-H"), ("中组相对低组", h, "HM-HL"),
        ("只改 H", h, "B1-keep"), ("全网统一", all_net, "B1-keep"),
        ("全网观测增量", all_net, "B1-B0"), ("全网中点", dict(all_net, arm="CE", level="M"), "M-B1"),
        ("全网间距", dict(all_net, arm="CE", level="MW"), "MW-M"),
        ("大误差 ΔBS", risk, "MW-M"),
        ("同预算覆盖", dict(risk, probe="-", metric="cover25%"), "MW-M"),
        ("Q4 相对 b", dict(risk, level="D", probe="-", metric="coverQ4"), "D-b"),
        ("间距异常 ΔBS", dict(risk, level="M_Da"), "M_Da-M"),
        ("半宽相对开方", dict(all_net, arm="CE", family="current"), "current-sqrt"),
        ("半宽相对历史", dict(all_net, arm="CE", family="current"), "current-history"),
        ("移动中心", dict(all_net, arm="CE", family="endpoints"), "endpoints-current")]
    lines = ["# AFR-Shift 探索性审计", "", "## 可见输入的证据", "",
             "收益单位为辆／道路／5 分钟。正值为改善。概率列为 Brier 降幅，覆盖为份额差。"
             "验证使用整日留出，测试固定四日重拟合。删日不重拟合。", "",
             "|问题|配对|分组·输入|验证|测试|有效格|有利频率|逐一删日最小值|去 28 日|判断|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    findings = {}
    diagnostics = []
    for title, query, contrast in questions:
        keys = dict(query, contrast=contrast)
        main_rows = select(stats, scope="macro", **keys)
        val = select(main_rows, fit="val_lodo")
        test = select(main_rows, fit="val_refit")
        deleted = select(drop, scope="macro_day", fit="val_refit", **keys)
        singles = deleted[~deleted.removed.str.contains("+", regex=False)]
        check(len(val) == len(test) == 1 and len(singles) == 5, title, len(val), len(test), keys)
        v, t = val.iloc[0], test.iloc[0]
        ok = t.fraction == v.fraction == 1 and np.isfinite(t.effect) and np.isfinite(v.effect)
        stable = ok and min(t.effect, v.effect, singles.effect.min()) > 0 and t.positive_frequencies >= 3
        findings[title] = stable
        verdict = "方向稳定，值得独立复核" if stable else ("未见稳定增量" if ok else "证据不足")
        without = singles[singles.removed == TEST[2]].effect.iloc[0]
        lines.append(f"|{title}|{contrast}|{query['source']}·{query['level']}|{v.effect:.7g}|{t.effect:.7g}|"
                     f"{t.support}/{t.cells}|{t.positive_frequencies:.0f}/4|{singles.effect.min():.7g}|{without:.7g}|{verdict}|")
        dates = ",".join(singles.loc[singles.effect <= 0, "removed"]) or "无"
        freq = select(stats, scope="frequency", fit="val_refit", **keys)
        weak = ",".join(freq.loc[freq.effect <= 0, "freq"]) or "无"
        diagnostics.append(f"- {title}，删后非正日期 {dates}，非正频率 {weak}，采样范围 {t.seed_min:.6g} 至 {t.seed_max:.6g}。")
    lines += ["", "中组相对两对照"+("均支持继续。" if findings["中组补充 H"] and findings["中组相对低组"] else "未见一致优势。")]
    for title, query in (("只改 H", h), ("全网统一", all_net)):
        row = select(summary, scope="macro", fit="val_refit", **query).iloc[0]
        lines.append(f"{title}，目标 MAE 从 {row.base:.7g} 到 {row.mae:.7g}，折算全网 {row.full_mae:.7g}。"
                     f"低估、高估的净贡献分别为 {row.gain_under:.7g}、{row.gain_over:.7g}。")
    lines.append("单用 TimeE 与观测"+("已有稳定方向收益，优先保留该方案。" if findings["全网统一"]
                 else "未见稳定全网收益，不能据此推断双专家必需。"))
    if findings["大误差 ΔBS"] and findings["同预算覆盖"] and findings["全网间距"]:
        lines.append("间距同时改善风险与误差，支持继续独立复核冻结尺度头或残差修正。")
    elif findings["大误差 ΔBS"] and not findings["全网间距"]:
        lines.append("间距只支持风险预警，尚无稳定的方向纠偏证据。")
    elif findings["全网中点"] and not findings["全网间距"]:
        lines.append("中点有增量，应另用普通第二模型排除集成收益。")
    else:
        lines.append("间距证据不足，保留分项判断。")
    high = pd.read_csv(out/"high_influence.csv")
    changes = high[high.split == "test"].groupby("contrast").after.mean()
    lines += ["", "各配置事后删去收益贡献最大的五条 H 路后，测试平均差如下。见 high_influence.csv。",
              "、".join(f"{name} 为 {value:.7g}" for name, value in changes.items()),
              "", "## 复核索引与限制", "",
              "paired_effects.csv 取 scope=macro，验证 val_lodo、测试 val_refit。方向取 T，专家取 CE，"
              "ridge、raw、三动作、0.25、sqrt（幅度行按配对左项）。风险取 event 和 cover25%，Q4 取 coverQ4。"
              "summary.csv 同键给绝对量，drop_day.csv 取 macro_day。风险和预算覆盖按逐日逐采样比较。", "",
              *diagnostics, "", "训练内 train_fit 仅供敏感性对照。历史模型用验证选权，测试已参与研究设计。"
              "四个验证日、五个测试日，五抽样共享真值和日程。微小同向变化不代表实用突破。"
              "TimeE 已有空间混合，来源消融只衡量附加摘要。空间隔离不能排除共享车辆路径。"
              "供体真值、错日和 Oracle 不可部署。宽度不代表方差，覆盖无保证。", "",
              f"缺可选旧决策 {checks['unavailable_decision']} 块，缺投影 {checks['missing_projection']} 块。见 availability.csv。"]
    write(out/"REPORT.md", "\n".join(lines).replace("|nan|", "|NA|"))


def figures(out, stats, drop):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot(name, rows, axis, labels, fields):
        check(len(rows), name)
        rows.to_csv(out/(name+".csv"), index=False)
        fig, axs = plt.subplots(len(fields), 1, figsize=(10, 3.8*len(fields)), squeeze=False)
        for ax, field in zip(axs[:, 0], fields):
            for value, section in rows.groupby(labels):
                part = section.groupby(axis)[field].mean()
                ax.plot(part.index.astype(str), part, marker="o", label=str(value))
            ax.axhline(0, color="grey", lw=.8)
            ax.set_ylabel(field)
            ax.tick_params(axis="x", labelrotation=25)
            ax.legend(fontsize=8)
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
    plot("amplitude", select(actions, fit="val_refit", kind="visible", probe="ridge", level="B1",
         source="groups", count=3, scale=.25).query("arm != 'T'"), "family", "arm", ["delta_mae", "group_oracle"])


def publish(req, out):
    session = Path(req["session"])
    run = read(session/"execution.json")
    try:
        counts = collect(session, out, run)
        check(all(counts.values()), "empty task table", counts)
        checks = quality(out, run)
        diagnostics(out)
        influence(out)
        stats, drop, summary = summarize(out)
        narrative(out, stats, drop, summary, checks)
        figures(out, stats, drop)
        missing = [k for k in TABLES if not (out/(k+".csv")).is_file()]
        check(not missing, missing)
        sources = read(out/"source_manifest.json")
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
