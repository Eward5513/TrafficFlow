"""Chinese interpretation, unclipped figures, and verified publication."""
import hashlib
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from .common import ATOL, BINS, FREQ, RTOL, STATES, require, save, sha
from .tables import JUMPS, aggregate

LIMIT = 90_000_000


def select(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def num(value):
    return f"{value:.7g}" if np.isfinite(value) else "NA"


def ci(row, field="H_pct"):
    return f"[{num(row[field+'_lo'])}, {num(row[field+'_hi'])}]"


def estimate(row, field="H_pct"):
    return num(row[field])+" "+ci(row, field)


def verdict(r, field="H_pct"):
    lo, hi = r[field+"_lo"], r[field+"_hi"]
    if not np.isfinite(hi):
        return "无有效区间"
    if hi < 0:
        return "显著偏负，列为统计异常"
    if lo <= 0:
        return f"在当前样本下无法分辨，上端 {num(hi)}%"
    return "检出局部期望差异"


def contrast(r):
    if r["H_lo"] > 0:
        return "前者较高"
    if r["H_hi"] < 0:
        return "前者较低"
    if not np.isfinite(r["H_hi"]):
        return "缺少共同支持"
    return "在当前样本下无法分辨"


def figures(folder, tables, main):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(ax, rows, field, ticks, label, color):
        x = np.arange(len(rows))
        y = np.array([r[field] for r in rows])
        lo, hi = ([r[field+s] for r in rows] for s in ("_lo", "_hi"))
        ax.axhline(0, color="#596574", lw=.8, ls="--")
        ax.plot(x, y, "o-", color=color, lw=1.4, ms=4)
        ax.vlines(x, lo, hi, colors=color, lw=2)
        ax.set_xticks(x, [f"{t}\n{int(r['valid']):,}" for t, r in zip(ticks, rows)], fontsize=8)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)

    for name, fields, unit in (("shares", ("H_pct", "N_pct"), "% of total"),
                                ("absolute", ("H", "N"), "fraction squared")):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for ax, field, color in zip(axes, fields, ("#00796b", "#a44416")):
            series(ax, main, field, FREQ, field[0]+" ("+unit+")", color)
        fig.suptitle("Inflow | 29 days, 5 seeds | 95% paired day intervals | valid cells below")
        fig.savefig(folder / f"{name}.png", dpi=180)
        plt.close(fig)
    for name, ticks, xlabel in (("flow_bins", BINS, "inflow per cell"),
                                ("events", range(-2, 6), "5-minute offset from change")):
        freqs = list(FREQ) if name == "flow_bins" else list(FREQ)[:-1]
        fig, axes = plt.subplots(len(freqs), 2, figsize=(13, 3*len(freqs)), layout="constrained")
        for i, f in enumerate(freqs):
            rows = select(tables[name], freq=f, state="inflow")
            if name == "events":
                rows = select(rows, jump="all", direction="all")
            for ax, field, color in zip(axes[i], ("H_pct", "H"), ("#00796b", "#38558e")):
                series(ax, rows, field, ticks, f+" | "+("H (%)" if field == "H_pct" else "H (fraction²)"), color)
                if name == "events":
                    ax.axvline(2, lw=.9, color="#ab6730", ls=":")
        fig.suptitle(f"Inflow by {xlabel} | 29 days, 5 seeds | 95% day intervals | valid cells below")
        fig.savefig(folder / f"{name}.png", dpi=165)
        plt.close(fig)


def markdown(folder, tables, run, qc):
    scope = dict(scope="all", axis="all288", weight="Y")
    summary = tables["summary"]
    main = select(summary, **scope, state="inflow")
    require([r["freq"] for r in main] == list(FREQ), "report order")
    figures(folder / "figures", tables, main)
    lines = ["# 全日 inflow 相对同次全城比例的均方偏离（全量事件加权）", "",
             "|频率|有效格数|局部期望差异 %|95% 日期区间 %|剩余抽样噪声 % 与区间|局部 RMS (pp)|噪声 RMS (pp)|未校正 %|扣减 pp|判断|",
             "|---|---:|---:|---|---|---:|---:|---:|---:|---|"]
    for r in main:
        lines.append(f"|{r['freq']}|{int(r['valid']):,}|{num(r['H_pct'])}|{ci(r)}|{estimate(r,'N_pct')}|"
                     f"{num(r['H_rms_pp'])}|{num(r['N_rms_pp'])}|{num(r['naive_pct'])}|"
                     f"{num(r['correction_pp'])}|{verdict(r)}|")
    lines += ["", "同日同路同格固定全量和发车日程，只换抽中车辆。假设五个种子条件独立同分布。"
              "原均值平方多计单次抽样方差的 1/5。表中 pp 为百分点，RMS 不可相加。负估计保留符号，"
              "不代表真实负方差。总体按事件或存量暴露加权，一辆车可有多次暴露。",
              "", "![四频占比](figures/shares.png)", "", "![绝对量](figures/absolute.png)",
              "", "## 分区、对照时间轴和通道", "",
              "H、N 均值单位为比例平方。括号区间按整日配对重抽 2000 次，取 2.5% 和 97.5% 分位。"
              "验证和测试仅 4 和 5 日，优先参阅 dates.csv 和 leave_date.csv。两种存量共享相邻快照，分别报告。",
              "", "|通道|频率|范围|H 与区间|N 与区间|H % 与区间|N % 与区间|判断|",
              "|---|---|---|---|---|---|---|---|"]
    for state in STATES:
        for r in select(summary, state=state, weight="Y"):
            if state != "inflow" and (r["axis"] != "all288" or r["scope"] != "all"):
                continue
            lines.append(f"|{state}|{r['freq']}|{r['axis']} / {r['scope']}|{estimate(r,'H')}|"
                         f"{estimate(r,'N')}|{estimate(r)}|{estimate(r,'N_pct')}|{verdict(r)}|")
    lines += ["", "## 权重、共同噪声与时空分解", "",
              "每项先加总再除。Y² 的占比也等于计数残差等权占比，计数平方均值另除有效格数。"
              "原始噪声由局部剩余和全城共同抽样噪声组成，替代占比分母为 TH 加原始噪声和，不含跨时片全城变化。",
              "", "|频率|有效格等权 H %|计数 H %|计数 H、N、T（计数²）|原始、局部、共同噪声（比例²）|替代 H %|",
              "|---|---|---|---|---|---|"]
    for r in main:
        f = r["freq"]
        _, one, squared = select(summary, freq=f, axis="all288", scope="all", state="inflow")
        count = " / ".join(num(squared[c+"_count2"]) for c in "HNT")
        noise = " / ".join(num(r[k]) for k in ("raw", "N", "common"))
        lines.append(f"|{f}|{estimate(one)}|{estimate(squared)}|{count}|{noise}|{num(r['alternate_H_pct'])}|")
    lines += ["", "三项以当次范围的 TT 为分母，配合剩余噪声合计 100%。道路均值描述本批日期的持久偏离，"
              "迁移性仍需另验。每次重抽均按日期重数重新拟合。", "",
              "|频率|道路 U %|跨日 V %|日内 L %|噪声 %|", "|---|---|---|---|---|"]
    spatial = select(tables["spatial"], **scope, state="inflow")
    for r in spatial:
        lines.append(f"|{r['freq']}|{estimate(r,'U_pct')}|{estimate(r,'V_pct')}|{estimate(r,'L_pct')}|{num(r['N_pct'])}|")
    lines += ["", "## 日程切换与流量", "",
              "首段单列，日内各时段互斥。事件曲线的 −2 至 +5 格可在相邻事件重复出现。"
              "第 0 格的期初存量取切换前一秒。全城滞后只描述 R 与新名义 p 的差，不能替代 H。"
              "30min 没有 ≥30 分钟的切换后窗口。", "",
              "|频率|时段（分钟）|格数|H（比例²）|N（比例²）|H % 与区间|",
              "|---|---|---|---|---|---|"]
    for r in select(tables["bands"], state="inflow"):
        lines.append(f"|{r['freq']}|{r['band']}|{int(r['valid'])}|{num(r['H'])}|{num(r['N'])}|{estimate(r)}|")
    lines += ["", "![流量](figures/flow_bins.png)", "", "![切换](figures/events.png)", "",
              "下表比较共同的切换后 0–9 分钟。各跳幅档单位为百分点。日程各异，频率差也受暴露与跳幅构成影响。"
              "每日逐段 p、跳幅与暴露见 schedule.csv，同档配对差见 paired.csv。", "",
              "|频率|名义 p 范围|平均绝对跳幅 pp|各跳幅档暴露（从小到大）|各档 H % 与区间|",
              "|---|---|---|---|---|"]
    for f in FREQ:
        seg = select(tables["schedule"], freq=f)
        ps = [s["p"] for s in seg]
        jumps = [abs(s["delta"])*100 for s in seg if np.isfinite(s["delta"])]
        shares, exposure = [], []
        for jump in (JUMPS if jumps else ()):
            early, = select(tables["early"], freq=f, state="inflow", jump=jump)
            exposure.append(str(int(early["W"])))
            shares.append(estimate(early))
        lines.append(f"|{f}|{num(min(ps))}–{num(max(ps))}|{num(np.mean(jumps)) if jumps else 'NA'}|"
                     f"{' / '.join(exposure) or 'NA'}|{' / '.join(shares) or 'NA'}|")
    lines += ["", "## 负对照与配对敏感性", "",
              "day 在完整等概率抽样下期望 H 为零，未校正占比约 20%。首段在空网起步且按实际出发抽样下"
              "也无跨组混合，按同钟点对照 day。不强制归零或扣减 day。", "",
              "|频率|首段按哪套时钟|H % 与区间|未校正 %|N %|判断|", "|---|---|---|---|---|---|"]
    flags = []
    for r in tables["controls"]:
        unusual = r["H_pct_lo"] > 0 or r["H_pct_hi"] < 0
        if unusual:
            flags.append([r["freq"], r["state"], r["clock"], estimate(r)])
        if r["state"] == "inflow":
            lines.append(f"|{r['freq']}|{r['clock']}|{estimate(r)}|{num(r['naive_pct'])}|{num(r['N_pct'])}|"
                         f"{'偏离零，需核查' if unusual else verdict(r)}|")
    qc["control_alerts"] = flags
    qc["negative_intervals"] = [
        dict(source=name, row=i+1, upper_pct=float(r["H_pct_hi"]))
        for name, rows in tables.items() for i, r in enumerate(rows)
        if "TH" in r and r.get("H_pct_hi", np.nan) < 0]
    lines += ["", f"四通道负对照中有 {len(flags)} 项区间排除零，明细见 QC.json。"
              "已核对日程哈希、节点与时钟、五份来源、全量上下界、空网起点和逐种子零和。"
              f"有 {sum(bool(v) for v in run['vehicles'].values())} 套发布抽车记录可查组数与取整。"
              "control_days.csv 按日、种子追踪全城暴露比例与组内实现率的差，paired.csv 给同钟点配对差。"
              "计数无法独立证明每辆车的总体归属。异常时需核查抽样总体与发车分组、增加重抽样并考虑多重比较。"
              f"含重叠切片在内有 {len(qc['negative_intervals'])} 行 H 占比区间全负，已按表名与行号列入 QC.json。",
              "", "|配对（左减右）|ΔH（比例²）|ΔN（比例²）|ΔH 占比 pp|", "|---|---|---|---|"]
    for r in select(tables["paired"], group="main"):
        lines.append(f"|{r['left']} − {r['right']}|{estimate(r,'H')}|{estimate(r,'N')}|{estimate(r)}|")
    lines += ["", "## 结论", ""]
    for r, sp in zip(main, spatial):
        f = r["freq"]
        variants = select(summary, freq=f, scope="all", axis="all288", state="inflow")
        agree = len({(x["H_lo"] > 0, x["H_hi"] < 0) for x in variants}) == 1
        changes = [x["change_H_pct"] for x in select(tables["leave_seed"], freq=f)]
        ordered = sorted("UVL", key=lambda c: sp[c+"_pct"], reverse=True)
        largest = {"U": "固定道路", "V": "跨日", "L": "日内"}[ordered[0]]
        text = (f"- **{f}** 局部 {num(r['H_pct'])}%，噪声 {num(r['N_pct'])}%，"
                f"校正扣减 {num(r['correction_pp'])} pp。留一种子变化 {num(min(changes))} 至 {num(max(changes))} pp。"
                f"三种权重的区间对零判断{'一致' if agree else '不一致'}。{verdict(r)}。")
        if r["H_pct_lo"] > 0:
            text += f"按 TT 计，{largest}项点估计最大，排序仍有不确定性。"
        for group, label in (("road_groups", "长期高流量路"), ("flow_bins", "单格 ≥50")):
            diff = select(tables["concentration"], freq=f, grouping=group)[0]
            text += f"{label}与其余相比，H 差 {estimate(diff,'H')}，{contrast(diff)}。"
        for diff in select(tables["boundary_differences"], freq=f, state="inflow"):
            if diff["contrast"] == "0-9 minus 20-29" or diff["jump"] == "extremes":
                label = "切换后前两格与第 4–5 格" if diff["jump"] == "all" else "前两格大跳与小跳"
                text += f"{label}的 H 差 {estimate(diff,'H')}，{contrast(diff)}。"
        if any(x[0] in (f, "day") and x[1] == "inflow" and x[2] in (f, "day") for x in flags):
            text += "先核查偏离零的负对照，再判断机制。"
        elif f == "day":
            text += "等概率对照下优先研究抽样可靠性。"
        elif not np.isfinite(r["H_pct_hi"]):
            text += "缺少有效区间，暂不判断。"
        elif r["H_pct_lo"] > 0:
            text += "可继续检验局部有效比例能否由实际可用输入预测。"
        elif r["H_pct_hi"] >= 0:
            text += "优先估计抽样可靠性，增加独立车辆抽样后再判。"
        else:
            text += "先追查负向异常，复核总体与种子。"
        lines.append(text)
    lines += ["", "若剩余噪声占优，即使检出局部差异，也应同时量化单次观测的可靠性。"
              "本轮只使用离线真值，未检验可预测性。相同日期和种子的车辆排列可能跨频相关。"
              "十对乘积和路时格均不充当独立实验。区间仅刻画当前日期和固定日程的敏感性。"
              "要分离频率效应，还需多套独立日程和匹配跳幅的复核。这些占比不能分摊预测 MAE 或承诺模型收益。"]
    (folder / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def deliver(work, dest, run, verify):
    folder = work / ("package_" + uuid.uuid4().hex)
    for name in ("details", "tables", "figures"):
        (folder / name).mkdir(parents=True)
    for key in run["tasks"]:
        name = f"{key}.npz"
        shutil.copyfile(work / "details" / name, folder / "details" / name)
    qc = dict(atol=ATOL, rtol=RTOL, tasks=len(run["tasks"]), seed_days=len(run["tasks"])*5,
              source_counts={kind: sum(s.get("kind") == kind for s in run["sources"].values())
                             for kind in ("partial", "full", "full_raw")},
              checks=["source stability", "schedule and identity", "integer counts and X<=Y",
                      "snapshots and alignment", "distinct aligned seed inputs", "shard digests"],
              task_errors={key: s["qc"]["errors"] for key, s in run["shards"].items()},
              aggregate_errors={})
    tables = aggregate(folder, run, qc["aggregate_errors"])
    qc["rows"] = {name: len(rows) for name, rows in tables.items()}
    require(len(tables["summary"]) == 4*4*2*4*3 and len(tables["roads"]) == 4*1406
            and len(tables["leave_seed"]) == 20 and len(select(tables["paired"], group="main")) == 6,
            "incomplete report")
    markdown(folder, tables, run, qc)
    shutil.copyfile(Path(__file__).with_name("FIELDS.md"), folder / "FIELDS.md")
    verify()
    run["seconds_to_qc"] = time.time()-run["started"]
    save(folder / "run_manifest.json", run)
    save(folder / "QC.json", dict(qc, technical="PASS"))
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in files)
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(dest.parent).free > size + (32 << 20), "checkout space")
    stage = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}")
    stage.mkdir()
    manifest = {}
    for path in files:
        name = str(path.relative_to(folder))
        entry = dict(size=path.stat().st_size, sha256=sha(path), parts=[])
        manifest[name] = entry
        combined = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(LIMIT):
                suffix = f".part{len(entry['parts'])+1:04d}" if entry["size"] > LIMIT else ""
                target = stage / (name+suffix)
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(block)
                copied = target.read_bytes()
                require(block == copied, name)
                combined.update(copied)
                entry["parts"].append(dict(path=name+suffix, size=len(copied),
                                           sha256=hashlib.sha256(copied).hexdigest()))
        require(entry["size"] > 0 and combined.hexdigest() == entry["sha256"], name)
    save(stage / "manifest.json", dict(files=manifest, bytes_before_split=size,
                                      rebuild="Concatenate parts in listed order and verify size and SHA-256."))
    require((stage / "manifest.json").stat().st_size <= LIMIT and not dest.exists(), str(dest))
    stage.rename(dest)
