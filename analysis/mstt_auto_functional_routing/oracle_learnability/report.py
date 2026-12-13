"""Cross-model checks, paired interpretation and a reviewable, unrounded result bundle."""
from collections import defaultdict
import csv
from pathlib import Path
import shutil
import time
from uuid import uuid4

import numpy as np

from .protocol import (DAYS, FREQ, SEEDS, SIZE, VAL, digest, read, records, require, sha,
                       table, write)


def merge(files, out):
    counts = {}
    for filename, inputs in sorted(files.items()):
        columns = ["key", "group", "frequency"]
        for key, path in inputs:
            for field in next(records(path)):
                if field not in columns:
                    columns.append(field)
        count = 0
        with (out/filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, lineterminator="\n")
            writer.writeheader()
            for key, path in inputs:
                g, freq = key.split("_")
                for row in records(path):
                    writer.writerow(dict(key=key, group=g, frequency=freq, **row))
                    count += 1
        counts[filename] = count
    return counts


def aligned(sources, tasks, errors):
    targets, observations, bits = defaultdict(set), defaultdict(set), defaultdict(set)
    for key, source in sources.items():
        freq = source["job"]["frequency"]
        for r in source["alignment"]:
            targets[r["split"]].add(r["target_sha"])
            observations[freq, r["split"], r["seed"]].add(r["x_sha"])
            if r["fixed_sha"]:
                bits[r["split"]].add(r["fixed_sha"])
    for kind, groups in (("y", targets), ("x", observations), ("fixed", bits)):
        for name, hashes in groups.items():
            if len(hashes) != 1:
                errors.append(f"{kind} misalignment {name}")
    rows = []
    if errors:
        return rows
    for freq in FREQ:
        keys = [g+"_"+freq for g in "CE"]
        if not all(k in tasks for k in keys):
            continue
        swap = False
        for split in DAYS:
            left, right = [Path(tasks[k]["cache"])/f"{split}_winners.npz" for k in keys]
            with np.load(left) as a, np.load(right) as b:
                for encoding in ("native", "high"):
                    x, y = a[encoding], b[encoding]
                    valid = (x >= 0) & (y >= 0)
                    same = (x[valid] == y[valid]).mean() if valid.any() else None
                    if encoding == "native" and split == "validation":
                        swap = bool(same < .5)
                    used = encoding == "native" and swap
                    rows.append(dict(frequency=freq, split=split, encoding=encoding, support=valid.sum(),
                                     raw=same, swap=used, aligned=1-same if used else same))
    return rows


def mean(rows, field):
    values = [float(r[field]) for r in rows if r[field] != ""]
    return float(np.mean(values)) if values else None


def fmt(number):
    return "NA" if number is None else f"{number:.5f}"


def interval_plot(out):
    """All road windows, no sampled points. Average the five seed-specific quantiles."""
    data = defaultdict(list)
    for r in records(out/"candidate_geometry.csv"):
        if r["subset"] == "all" and r["split"] == "test":
            data[r["key"]].append(r)
    values = {k: [mean(data[k], f) for f in ("q05", "q25", "median", "q75", "q95")] for k in sorted(data)}
    scale = 275/max(1e-10, max(abs(q) for row in values.values() for q in row))
    height = 100+30*len(values)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="860" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="20" y="24">Test inflow p1 − p0 | mean of 5 full-seed quantiles (5, 25, 50, 75, 95%)</text>',
           f'<path d="M430 40 V{height-32}" stroke="#87959e"/>']
    for i, (k, row) in enumerate(values.items()):
        y = 55+30*i
        a, b, m, c, d = [430+q*scale for q in row]
        color = "#006759" if k[0] in "CE" else "#5b708d"
        svg += [f'<text x="20" y="{y+5}">{k}</text>',
                f'<path d="M{a} {y} H{d}" stroke="{color}" stroke-width="2"/>',
                f'<path d="M{b} {y} H{c}" stroke="{color}" stroke-width="10"/>',
                f'<circle cx="{m}" cy="{y}" r="4" fill="#ed9433"/>',
                f'<text x="730" y="{y+5}">{row[2]:+.4f}</text>']
    for x in (155, 430, 705):
        svg.append(f'<text x="{x}" y="{height-12}" text-anchor="middle">{(x-430)/scale:.2f}</text>')
    write(out/"inflow_spread.svg", "\n".join(svg+["</svg>"]))


def narrative(out, passed, selections, info, folds):
    lines = ["# 两个候选的条件损失差能否由输入识别？", ""]
    if not passed:
        lines += ["**证据不全或 QC 未通过。以下仅列可核查的子集，不能给出全量科学结论或据此追加训练。**", ""]
    lines += ["## 冻结选择的可利用价值", ""]
    wins, strong = [], set()
    for key, selected in selections.items():
        g, freq = key.split("_")
        def subset(name):
            return [r for r in records(out/(name+".csv")) if r["key"] == key]
        scores = {(r["split"], r["method"]): float(r["inflow_mae"]) for r in subset("probe_metrics")}
        daily = subset("probe_by_date_seed")
        chosen = selected["selected"]
        def value(method, split="test"):
            return scores.get((split, method))
        def beats(ref):
            return all(value(ref, s) is not None and value(chosen, s) < value(ref, s) for s in DAYS)
        if beats("fixed"):
            wins.append(key)
            if beats("Base"):
                strong.add(freq)
        paired = subset("probe_paired")
        def random(s):
            return mean([r for r in paired if r["method"] == chosen and r["reference"] == "random"
                         and r["split"] == s], "baseline")
        def per_day(method, day):
            return mean([r for r in daily if r["date"] == day and r["method"] == method], "inflow_mae")
        fixed, oracle, base = value("fixed"), value("oracle_inflow"), value("Base")
        space = fixed-oracle
        recovery = (fixed-value(chosen))/space if space > 0 else None
        required = (fixed-base)/space if base is not None and space > 0 else None
        repeat = [m for m in selected["order"] if all(value(m, s) < value("fixed", s) for s in DAYS)]
        raw_inputs = [m for m in repeat if m.startswith(("stat_", "F0_", "F1_"))]
        repeat_random = all(random(s) is not None and value(chosen, s) < random(s) for s in DAYS)
        test_days = sum(per_day(chosen, d) < per_day("fixed", d) for d in DAYS["test"])
        lines += [f"### {key}，LODO 选定 {chosen}", "",
                  f"相对校准固定专家，验证与测试{'均降低' if beats('fixed') else '未同时降低'}流入 MAE。"
                  f"测试兑现率 {fmt(recovery)}，超过 Base 所需阈值 {fmt(required)}。"
                  f"测试逐日胜固定 {test_days}/5，验证与测试均胜随机和 Base 的情况分别为"
                  f" {'是' if repeat_random else '否或缺项'}、{'是' if beats('Base') else '否或缺项'}。"
                  f"全部预定义探针中，两侧均胜固定的有 {len(repeat)} 项，其中只用静态、时间和末步观测的有"
                  f" {'、'.join(raw_inputs) or '无'}。该计数不改变选择。"
                  f"配对随机组 {'B' if g == 'C' else 'D'} 验证 / 测试为 {fmt(random('validation'))} / {fmt(random('test'))}，"
                  f"容量组 A 历史测试为 {fmt(mean([r for r in info['A'] if r['frequency'] == freq and r['split'] == 'test'], 'final_inflow_mae'))}。", "",
                  "|方案|留日 MAE|测试 MAE|测试减固定|测试减随机|测试减 Base|",
                  "|---|---:|---:|---:|---:|---:|"]
        rnd = random("test")
        for method in sorted({m for _, m in scores}):
            v = value(method)
            cells = [value(method, "validation"), v, v-fixed, v-rnd if rnd is not None else None,
                     v-base if base is not None else None]
            lines.append("|"+method+"|"+"|".join(map(fmt, cells))+"|")
        lines += ["", "逐日 MAE 差（选定方案减固定，五采样共同成组）为 " +
                  "，".join(f"{d} {per_day(chosen,d)-per_day('fixed',d):+.5f}" for d in sum(DAYS.values(), []))+"。", ""]
        def contrast(a, b):
            if value(a) is None or value(b) is None:
                return f"{a}−{b} 缺项"
            diffs = [value(a, s)-value(b, s) for s in DAYS]
            note = "两侧改善" if max(diffs) < 0 else "未同向改善"
            return f"{a}−{b} {diffs[0]:+.5f}/{diffs[1]:+.5f}（{note}）"
        lines += ["监督目标与输入消融（留日 / 测试）。"+"，".join(contrast(a, b) for a, b in (
            ("F2_P2", "F2_P1"), ("F2_P3", "F2_P2"), ("F2_P4", "F2_P3"), ("F2_P4HL", "F2_P4"),
            ("F2_P4", "F1_P4"), ("F2logits_P4", "F2_P4"), ("F3_P4", "F2_P4")))+"。", ""]
        gaps = [r for r in subset("probe_regret_bins") if r["dimension"] == "gap"]
        for fold in folds[key]:
            edges = fold["bins"]["gap"]
            top = len(edges)
            cells = [r for r in gaps if r["fold"] == fold["id"] and int(r["value"]) == top]
            label = f"{fold['id']} 最高 gap 箱 {top}，区间 ({edges[-1]}, +∞)"
            support = sum(int(r["support"]) for r in cells if r["method"] == chosen)
            if not support:
                lines.append(f"- {label}，该箱支持为 0。")
                continue
            def high_gap(method):
                group = [r for r in cells if r["method"] == method]
                weights = [int(r["support"]) for r in group]
                require(sum(weights) == support, "high-gap support")
                return "/".join(fmt(np.average([float(r[k]) for r in group], weights=weights))
                                for k in ("accuracy", "regret"))
            lines.append(f"- {label}，支持 {support} 行，准确率 / 后悔值为 {high_gap(chosen)}，"
                         f"固定为 {high_gap('fixed')}。")
        lines.append("")
    if passed:
        decision = ("多个频率同时优于 Base，建议以独立模型种子与新评估协议复核。" if len(strong) >= 2 else
                    "暂缓大规模联合训练。先复核输入信息、监督口径和日间迁移。")
        lines[2:2] = [f"按留日误差预选的方案有 {len(wins)}/8 在留日和测试均胜过固定专家"
                     f"（{'、'.join(wins) or '无'}），其中同时超过 Base 的频率数为 {len(strong)}。"
                     + ("有局部可利用的条件差异，证据仍不足以确认稳定的两个功能类别。" if wins else
                        "可见的候选差异尚未转化为所选输入规则的跨日收益，缺少两个可识别功能类别的证据。")
                     + decision, ""]
    if (out/"candidate_geometry.csv").exists():
        interval_plot(out)
        lines += ["## 候选几何与负对照", "", "![测试流入预测差的全量分位数](inflow_spread.svg)", "",
                  "下表为测试均值。偏移列用四个校准日的绝对残差中位数，保留负值。"
                  "末列为各日合并五采样后，真实 Oracle 优于中点常数偏移的天数。", "",
                  "|组别|中点|真实 Oracle|中点偏移|Base 偏移|间距收益|中点常数解释比例|native 一致/置换|高低一致/置换|道路小时方向保持|优于中点偏移天数|",
                  "|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|"]
        def test(name):
            return [r for r in records(out/(name+".csv")) if r["split"] == "test"]
        offsets, stable, transfer = map(test, ("oracle_offset_controls", "oracle_stability",
                                                "condition_preference_transfer"))
        for key in sorted({r["key"] for r in offsets}):
            controls = [r for r in offsets if r["key"] == key and r["rule"] == "median"]
            mid = [r for r in controls if r["center"] == "m"]
            base = [r for r in controls if r["center"] == "b"]
            better = sum(mean([r for r in mid if r["date"] == d], "control_minus_real") > 0 for d in DAYS["test"])
            def pair(enc):
                st = [r for r in stable if r["key"] == key and r["encoding"] == enc]
                return "/".join(fmt(mean(st, k)) for k in ("pairwise", "permuted"))
            rate = mean([r for r in transfer if r["key"] == key and r["rule"] == "delta"], "agreement")
            cells = [mean(mid, "center_mae"), mean(mid, "real_oracle"), mean(mid, "control_oracle"),
                     mean(base, "control_oracle"), mean(mid, "mid_to_oracle")]
            cells.append(mean(mid, "offset_gain")/cells[-1] if cells[-1] > 0 else None)
            lines.append("|"+key+"|"+"|".join(map(fmt, cells))+f"|{pair('native')}|{pair('high')}|{fmt(rate)}|{better}/5|")
        lines += ["", "解释比例为中点常数偏移的误差改善除以真实间距的误差改善，仅对正分母定义。"
                  "一致率为五采样两两比较，方向保持按有支持的道路小时统计。", ""]
        preference = test("preference_disagreement")
        for g, control in ("CB", "ED"):
            for f in FREQ:
                def structure(group):
                    key = f"{group}_{f}"
                    rate = mean([r for r in transfer if r["key"] == key and r["rule"] == "delta"], "agreement")
                    gap = mean([r for r in preference if r["key"] == key and r["dimension"] == "road_hour"], "cost")
                    return rate, gap
                rate, cost = structure(g)
                other, baseline = structure(control)
                if rate is not None and other is not None:
                    lines.append(f"- {f} {g} 相对 {control} 的道路小时方向保持率差 {rate-other:+.4f}，"
                                 f"按多数选择相对条件 MAE 最优的代价分别为 {fmt(cost)} / {fmt(baseline)}。")
    lines += ["", "## 解释边界", "",
              "若中点加减常数也接近真实 Oracle，H2 的残差覆盖可以解释相应空间。真实间距更有效也不能说明输入能判断方向。"
              "共享目标会抬高跨采样一致性。大间距配合低兑现率与 H3 相容，无法单独归因于竞争训练。"
              "H1 需看跨日选择是否降低真实损失。只胜固定却落后 Base 只支持局部可利用性。"
              "任务 CE 与流入 CE 的同容量差异提示监督口径影响，加入候选或 logits 的差异反映增量信息，均非因果识别。",
              "这是探索性冻结审计。验证四天已参与选 checkpoint，测试五天曾被查看。只有一个模型种子，"
              "五个采样和道路窗口均不能视作独立实验，不作显著性推断。未保存的隐藏表征无法从 logits 还原。"
              "有限探针失败不排除其它信息或方法。两种 Oracle 使用真实标签，融合可产生新预测，均不计入探针选择。"]
    return "\n".join(lines)


def report(request, out, usage):
    tasks, info = request["deps"], request["info"]
    sources, selections, folds, calibrations = {}, {}, {}, {}
    files = defaultdict(list)
    errors, notes = [], []
    blocked = request["blocked"]
    if not request["plan"]["versions"]["scikit-learn"]:
        errors.append("未安装 scikit-learn，缺少 P5。")
    for name, result in tasks.items():
        key = name.removeprefix("probe_")
        folder = Path(result["out"])
        if result["stage"] == "probe":
            lock = read(folder/"selection.json")
            logs = read(folder/"folds.json")
            require(lock["plan_sha"] == digest(request["plan"]) and lock["folds_sha"] == digest(logs[:-1])
                    and lock["selected"] == min(lock["order"], key=lock["lodo"].get), "selection evidence")
            require(len(logs) == 5 and all(not set(r["fit"]).intersection(r["holdout"]) and
                    set(r["fit"]) <= set(VAL) and all(s["seeds"] == list(SEEDS) for s in r["sample"])
                    for r in logs), "fit groups")
            selections[key], folds[key] = lock, logs
        else:
            sources[key] = read(folder/"source.json")
            if result["stage"] == "base" and sources[key]["f3"] != "available":
                notes.append(key+" F3 "+sources[key]["f3"])
            if result["stage"] == "describe":
                calibrations[key] = read(folder/"calibration.json")
        for path, (size, sha256) in result["files"].items():
            file = folder/path
            require(file.stat().st_size == size and sha(file) == sha256, file)
            if file.suffix == ".csv":
                files[file.name].append((key, file))
            elif file.suffix != ".json":
                dst = out/"details"/key/path
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dst)
                require(sha(dst) == sha256, dst)
    counts = merge(files, out)
    matches = aligned(sources, tasks, errors)
    if matches:
        table(out/"ce_alignment.csv", matches)
    if len(sources) != 20 or len(calibrations) != 16 or len(selections) != 8:
        errors.append("缺少必需的来源、描述或探针任务。")
    if len(sources) == 20:
        for name, expected in dict(reproduction=4*10+16*80, candidate_geometry=16*10*6,
                                   signed_error_bins=16*10*8, winner_target_alignment=16*10*3,
                                   blend_metrics=16*45*13, oracle_offset_controls=16*45*6,
                                   oracle_stability=16*9*2, condition_preference_transfer=16*45*2,
                                   gap_weighted_stability=16*9*6).items():
            if counts.get(name+".csv") != expected:
                errors.append(f"{name} coverage")
    for key in selections:
        if not folds[key][-1]["f3"]:
            notes.append(f"{key} 未使用 F3。")
    metadata = {k: dict(job=v["job"], audit=v["audit"], expected=v["entries"], identity=v["identity"])
                for k, v in request["items"].items() if k not in sources}
    write(out/"input_manifest.json", dict(**info, verified=sources, missing=metadata, blocked=blocked,
                                         implementation=request["code"], commit=request["commit"],
                                         receipts={k: dict(signature=v["signature"], out=v["out"])
                                                   for k, v in tasks.items()}))
    write(out/"probe_plan.json", request["plan"])
    write(out/"probe_selection.json", selections)
    write(out/"fold_manifest.json", dict(folds=folds, calibration=calibrations))
    passed = not errors and not blocked
    write(out/"BLOCKERS.md", "# 阻塞与可选缺项\n\n" + ("\n".join(
        "- "+s for s in [*(f"{k} {v}" for k, v in blocked.items()), *errors, *notes]) or "无"))
    write(out/"REPORT.md", narrative(out, passed, selections, info, folds))
    shutil.copyfile(Path(__file__).with_name("README.md"), out/"README.md")
    resources = [{k: v for k, v in r.items() if k not in ("files", "cached")}
                 for r in [*tasks.values(), *request["failed"].values()]]
    resources.extend(dict(stage=s, kind="stage", **values) for s, values in request["times"].items())
    resources.append(dict(stage="report", kind="before_manifest", threads=request["threads"],
                          session_seconds=time.time()-request["start"], **usage()))
    table(out/"resources.csv", resources)
    counts["resources.csv"] = len(resources)
    for path in out.glob("*.csv"):
        actual = sum(1 for _ in records(path))
        require(actual > 0 and actual == counts.get(path.name, len(matches)), path)
        counts[path.name] = actual
    write(out/"QC.json", dict(passed=passed, errors=errors, blocked=blocked, optional=notes,
                             sources=len(sources), descriptions=len(calibrations), probes=len(selections),
                             tables=counts, physical_per_day=SIZE, hardware=request["resources"],
                             verification="source.json evidence and reproduction.csv, fit and scoring assertions",
                             atol=1e-5, rtol=1e-5))
    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            entries.append(dict(path=str(path.relative_to(out)), bytes=path.stat().st_size,
                                sha256=sha(path), rows=counts.get(path.name)))
    write(out/"artifact_manifest.json", dict(generation=uuid4().hex, signature=request["signature"],
                                            files=entries))
