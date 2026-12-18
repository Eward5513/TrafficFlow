"""Rebuild the review package only from verified frequency receipts."""
import hashlib
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from MSTT.run_observation_correction import (BATCH, FREQ, OPS, PACKAGE, read, receipt, require,
                                              sha256_file, sources, write)
from .statistics import BANDS


def deliver(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = src.stat().st_size
    sha = sha256_file(src)
    if size <= 90_000_000:
        shutil.copyfile(src, dst)
        require(sha256_file(dst) == sha, dst)
        return
    parts, check = [], hashlib.sha256()
    with src.open("rb") as stream:
        while buf := stream.read(89_999_999):
            path = dst.with_name(dst.name + f".part{len(parts):04d}")
            path.write_bytes(buf)
            parts.append(dict(name=path.name, size=len(buf), sha256=sha256_file(path)))
            check.update(path.read_bytes())
    require(check.hexdigest() == sha, dst)
    write(dst.with_suffix(dst.suffix+".parts.json"), dict(filename=src.name, size=size, sha256=sha,
                                                         parts=parts, restore="Concatenate in manifest order."))


def plot(folder, main, group):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("mae", "benefit", "innovation"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
        for ax, split in zip(axes, ("validation", "test")):
            ax.set_title(split.capitalize(), loc="left", fontweight="bold")
            ax.grid(axis="y", alpha=.2)
            if name == "mae":
                frame = main[main.split == split].pivot(index="freq", columns="model", values="mae")
                frame.reindex(FREQ).plot.bar(ax=ax, rot=0, color=["#22577a", "#d79030", "#218380", "#a64253"])
                ax.set_ylabel("Inflow MAE (vehicles / 5 min)")
                ax.set_xlabel("Schedule frequency")
            elif name == "benefit":
                frame = group[(group.split == split) & (group.group == "observed")]
                for f in FREQ:
                    part = frame[frame.freq == f].sort_values("value")
                    ax.plot([BANDS[int(v)] for v in part.value], part.gain, "o-", label=f)
                ax.axhline(0, c="black", lw=.7)
                ax.set_xlabel("Observed inflow")
                ax.set_ylabel("MAE(A) − MAE(C)")
                ax.legend()
            else:
                frame = group[(group.split == split) & (group.group == "innovation")]
                for f in FREQ:
                    part = frame[frame.freq == f].sort_values("innovation")
                    line, = ax.plot(part.innovation, part.residual, "o-", label=f)
                    ax.plot(part.innovation, part.correction, "--", color=line.get_color())
                ax.set_xlabel("Inflow innovation (vehicles)")
                ax.set_ylabel("Residual (solid) / correction (dashed)")
                ax.legend()
        fig.savefig(folder/(name+".png"), dpi=160)
        plt.close(fig)


def weighted_groups(rows):
    keys = ["freq", "split", "group", "value"]
    cols = ["innovation", "residual", "correction", "mae_A", "mae_C"]
    rows[cols] = rows[cols].multiply(rows.n, axis=0)
    summary = rows.groupby(keys)[[*cols, "n", "net"]].sum().reset_index()
    summary[cols] = summary[cols].divide(summary.n, axis=0)
    summary["gain"] = summary.net/summary.n
    summary["share"] = summary.n / summary.groupby(keys[:-1]).n.transform("sum")
    summary["low"] = summary.n < 100
    return summary


def history_section(folder):
    lines = ["## A 组验证子面板的历史响应", "",
             "前三项固定时间标识和全网末步，只换前 11 步。时段对照固定全部动态量，只换同日时段。"
             "流入变化为投影后预测绝对变化的均值，ΔMAE 为干预后减原始值，正数表示误差增大。"
             "两者单位均为辆/5 分钟。", "",
             "|频率|置换项|有效道路窗口|无效面板|hidden 最大变化|流入变化|ΔMAE|历史正对照|",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    labels = {"history_states": "四状态", "history_aux": "速度与计数",
              "history_all": "历史六通道", "time_only": "日内时段"}
    changed, unchanged, missing = [], [], []

    def number(x):
        return "NA" if x is None else f"{x:.6g}"

    for f in FREQ:
        summary = read(folder/f/"history_summary.json")
        for key, label in labels.items():
            row = summary[key]["overall"]
            status = "—"
            if key == "history_all":
                valid = row["panels"] - row["invalid_panels"]
                status = f'{valid-row["failed_panels"]}/{valid} 通过' if valid else "无有效干预"
                if not valid:
                    missing.append(f)
                elif row["final_pred"]["maximum"] > 0:
                    changed.append(f)
                else:
                    unchanged.append(f)
            lines.append(f'|{f}|{label}|{row["effective"]}/{row["total"]}|{row["invalid_panels"]}|'
                         f'{number(row["hidden"]["maximum"])}|{number(row["final_inflow"]["mean"])}|'
                         f'{number(row["final_mae"]["delta_mae"])}|{status}|')
    lines.append("")
    for freqs, text in ((changed, "固定时段后，置换全部历史动态量仍改变了最终预测。"),
                        (unchanged, "固定时段后，未观察到最终预测变化。"), (missing, "缺少有效的全历史置换。")):
        if freqs:
            lines.append("、".join(freqs) + " 在本面板上" + text)
    lines.extend(["历史正对照按有效面板分别检查历史六通道置换的 hidden 最大绝对变化是否超过 1e-6。"
                  "隐藏层变化本身不能证明预测改善。部分通道置换可能破坏物理关联，四项差值不可相加，也不能解释为独立因果贡献。"
                  "该诊断不参与训练、选轮或正式测试评分。", ""])
    return lines


def report(batch, folder):
    generation = folder.name
    base = PACKAGE / "report/gpu4" / BATCH
    dest = base if not base.exists() else base / "rebuilds" / generation
    tmp = folder / "review"
    tmp.mkdir()
    audit = sources()
    blocks, counts, costs, edges, configs, paths = [], {}, [], {}, {}, {}
    for f in FREQ:
        record = read(receipt(f, "audit"))
        require(record["request"]["sources"]["audit"] == audit["audit"], "stale audit "+f)
        blocks.extend(f+" "+v for v in record["blockers"])
        paths[f] = Path(record["tables"])
        for name, sha in record["manifest"].items():
            src = paths[f]/name
            require(sha256_file(src) == sha, src)
            deliver(src, tmp/f/name)
        configs[f] = read(paths[f]/"weights.json")
        edges[f] = batch["data"][f]["edges"]
        parent = configs[f].get("E", {}).get("config", batch["controls"][f]["config"])
        for arm, item in configs[f].items():
            cfg = item["config"]
            diff = {k: [parent.get(k), cfg.get(k)] for k in sorted(parent.keys() | cfg.keys())
                    if parent.get(k) != cfg.get(k)}
            write(tmp/f/(arm+"_diff.json"), diff)
            cost = item["cost"]
            costs.append(dict(freq=f, model=arm, **cost, roads_per_second=17525790/cost["replay_seconds"],
                              cumulative_seconds=cost["seconds"]+(configs[f]["A"]["cost"]["seconds"] if arm == "C" else 0)))
        counts[f] = read(paths[f]/"data.json")
    for path in (OPS / "receipts").glob("*/*.json"):
        if path.parent.name != "combined":
            deliver(path, tmp/"receipts"/path.parent.name/path.name)
    deliver(OPS/"batch.json", tmp/"batch.json")
    write(tmp/"implementation.json", audit)
    pd.DataFrame(costs).to_csv(tmp/"cost.csv", index=False)

    def table(name):
        return pd.concat([pd.read_csv(path/(s+"_"+name+".csv"), dtype={"value": str})
                          for path in paths.values() for s in ("validation", "test")], ignore_index=True)

    main = table("metrics")
    keys = ["freq", "split", "model"]
    means = main.groupby(keys).mean(numeric_only=True).reset_index()
    deviations = main.groupby(keys).std(numeric_only=True).reset_index()
    for (f, s, a), part in main.groupby(keys):
        require(len(part) == 5 and part.n.sum() == (7789240 if s == "validation" else 9736550), (f, s, a))
    means.to_csv(tmp/"means.csv", index=False)
    deviations.to_csv(tmp/"sample_sd.csv", index=False)
    overall = means.groupby(["split", "model"]).filter(lambda x: len(x) == 4)
    overall.groupby(["split", "model"]).mean(numeric_only=True).to_csv(tmp/"overall.csv")
    pairs = table("paired")
    daily = pairs[pairs.date != "all"].groupby(["freq", "split", "pair", "date"]).agg(
        left=("left", "mean"), right=("right", "mean"), difference=("difference", "mean"),
        seed_wins=("win", "sum"), seed_ties=("tie", "sum")).reset_index()
    g = daily.groupby(["freq", "split", "pair"]).difference
    daily["loo"] = (g.transform("sum")-daily.difference)/(g.transform("size")-1)
    daily["relative"] = daily.difference/daily.right
    daily["win"] = daily.difference < 0
    daily.to_csv(tmp/"daily.csv", index=False)
    daily.groupby(["freq", "split", "pair"]).agg(wins=("win", "sum"), days=("win", "size"),
        difference=("difference", "mean"), low=("loo", "min"), high=("loo", "max")).to_csv(tmp/"sensitivity.csv")
    group = weighted_groups(table("groups"))
    group.to_csv(tmp/"groups.csv", index=False)
    roads = table("roads").groupby(["freq", "split", "road_index"]).net.sum().reset_index()
    roads["edge_id"] = [edges[f][j] for f, j in zip(roads.freq, roads.road_index)]
    roads.sort_values("net").to_csv(tmp/"roads.csv", index=False)
    plot(tmp, means, group)
    direction = table("direction").groupby(["split", "kind"]).sum(numeric_only=True)
    lines = ["# 宣城路段流入重建", "", "每个频率一个训练种子。表内为五次观测采样等权平均的物理流入 MAE，单位为辆/5 分钟。差值为负时 C 更优。", ""]
    for s, label in (("validation", "验证"), ("test", "测试")):
        lines.extend(["## "+label, "", "|频率|A|B|C|TimeE|C−A|C−TimeE|", "|---|---:|---:|---:|---:|---:|---:|"])
        grid = means[means.split == s].pivot(index="freq", columns="model", values="mae").reindex(columns=list("ABCE"))
        grid.loc["均值"] = grid.mean(skipna=False)
        for f in (*FREQ, "均值"):
            a, b, c, e = grid.loc[f]
            lines.append("|"+f+"|"+"|".join("NA" if pd.isna(x) else f"{x:.5f}" for x in (a,b,c,e,c-a,c-e))+"|")
        top = group[(group.split == s) & (group.group == "observed") & ~group.low]
        worst = top.loc[top.net.idxmin()]
        best = top.loc[top.net.idxmax()]
        road = roads[roads.split == s].nsmallest(1, "net").iloc[0]
        day = daily[(daily.split == s) & (daily.pair == "CA")].nlargest(1, "difference").iloc[0]
        dr = direction.loc[s]
        lines.extend(["", f"四频中 C 同时低于 A 和 TimeE 的有 {int(((grid.C < grid.A) & (grid.C < grid.E)).iloc[:-1].sum())} 档。"
                      f"按累计绝对误差减少量，贡献最大的是 {best.freq} 观测 {BANDS[int(best.value)]} 档（{best.net:.0f}，每行 {best.gain:.4f}），"
                      f"最小的是 {worst.freq} 观测 {BANDS[int(worst.value)]} 档（{worst.net:.0f}）。",
                      f"道路净改善最低为 {road.freq} 的 {road.edge_id}（{road.net:.1f}）。"
                      f"日均 C−A 最大为 {day.freq} 的 {day.date}（{day.difference:+.5f}）。"
                      f"反向修正累计损害 {dr.loc['opposite','damage']:.1f}，同向过冲损害 {dr.loc['overshot','damage']:.1f}。", ""])
    lines.extend(history_section(tmp))
    lines.extend(["![四频比较](mae.png)", "![观测分档](benefit.png)", "![新息曲线](innovation.png)",
                  "## 解释范围", "",
                  "A 仅移除当前片显式输入。前片末存量与当前初存量的相等比例见各频 data.json。"
                  "C 的先验在训练日内拟合，留出日存在分布偏移。C 只看到当前本路，TimeE 可看当前全网。架构、可见范围与额外训练预算的各自效应未识别。",
                  "抽样日程按车辆出发段生成，不能解释为路段局部渗透率。五次采样共享真值，日期敏感性见 daily.csv。"
                  "验证凸融合为表观成绩，Oracle 使用真值不可部署。查表与 B 的差包含模型形式。条件均值只给点估计。"])
    (tmp/"REPORT.md").write_text("\n".join(lines)+"\n")
    (tmp/"BLOCKERS.md").write_text("# 阻断项\n\n"+("\n".join(blocks) or "无")+"\n")
    write(tmp/"QC.json", dict(blockers=blocks, batch=BATCH, audited=list(paths),
                              boundary={f: counts[f]["train"]["boundary_equal"] for f in FREQ},
                              windows=dict(train=7789240, validation=7789240, test=9736550)))
    shutil.copyfile(PACKAGE/"README.md", tmp/"FIELDS.md")
    files = [p for p in tmp.rglob("*") if p.is_file()]
    require(shutil.disk_usage(PACKAGE).free > 3*sum(p.stat().st_size for p in files), "checkout space")
    require(not dest.exists(), dest)
    for p in files:
        deliver(p, dest/p.relative_to(tmp))
    manifest = {str(p.relative_to(dest)): [p.stat().st_size, sha256_file(p)] for p in dest.rglob("*") if p.is_file()}
    write(dest/"manifest.json", manifest)
    return dict(report=str(dest), blockers=blocks, manifest_sha256=sha256_file(dest/"manifest.json"))
