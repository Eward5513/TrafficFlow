"""Reconcile the full evidence graph before making a checkout delivery visible."""

from collections import defaultdict
import hashlib
from itertools import combinations
import os
import shutil
import uuid

import numpy as np
from sklearn.metrics import adjusted_rand_score

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, csv_table, read, rows, sha, write
from MSTT.run_temporal_mix_e_stage2 import GIB

from . import BATCH, D, FREQUENCIES, H, HERE, N, REPORT, SIGNALS, SPEC, T
from .classification import FOLDS, GRID, partitions
from .gradients import FIELDS, verify_daily_qc
from .machine import identity, mounts
from .statistics import mean
from .storage import bind, chain, control, guard, record, seal, unseal


def tensor_index(root, freq, expected=None):
    base = root / freq
    index = read(base / "bind/train_source/index.json")
    dates = [d["date"] for d in index["dates"]]
    check(len(set(dates)) == len(dates) == D and len(set(index["road_ids"])) == N, base)
    for d, day in enumerate(dates):
        window = read(base / "extract" / day / "windows.json")
        check(window["sample_index"] == list(range(d*T, (d+1)*T))
              and window["window_start_slot"] == list(range(T)) and window["target_slot"] == list(range(11, 288))
              and window["date"] == day and window["sampling_seed"] == 42, (freq, day))
    result = {}
    for name, width in {**FIELDS, "delta": H, "magnitude": 4}.items():
        stage = "describe" if name in ("delta", "magnitude") else "extract"
        parts = [base / stage / day / (name+".npy") for day in dates]
        h = hashlib.sha256()
        total = 0
        for part in parts:
            arr = np.load(part, mmap_mode="r", allow_pickle=False)
            check(arr.dtype == np.float32 and arr.shape == (T, N, width) and arr.flags.c_contiguous, part)
            h.update(memoryview(arr).cast("B"))
            total += arr.nbytes
        check(total == D*T*N*width*4 and (width != H or total == 498511360), (name, total))
        result[name] = dict(parts=[str(p.relative_to(root)) for p in parts], data_bytes=total,
                            shape=[D, T, N, width], dtype="float32", order="C", data_sha256=h.hexdigest())
    if expected is not None:
        check(expected == result, f"reassembled tensor mismatch {freq}")
    return result


def cross_frequency(evidence, out):
    entries = []
    for name in SIGNALS:
        fits = {freq: partitions(evidence / freq / "classify", name, "all") for freq in FREQUENCIES}
        for a, b in combinations(FREQUENCIES, 2):
            for view in ("raw", "equal"):
                def values(freq):
                    return np.load(evidence / freq / "describe" / name /
                                   f"road_all_{view}_similarity.npy")[np.triu_indices(T, k=1)]
                x, y = values(a), values(b)
                keep = np.isfinite(x) & np.isfinite(y)
                corr = None
                if keep.sum() >= 2 and x[keep].std() > 0 and y[keep].std() > 0:
                    corr = float(np.corrcoef(x[keep], y[keep])[0, 1])
                for k in GRID:
                    row = dict(signal=name, a=a, b=b, view=view, k=k, valid_pairs=int(keep.sum()), correlation=corr,
                               partition_view=None, partition_status="not_fitted",
                               ari=None, shared=None, union=None, jaccard=None)
                    entries.append(row)
                    if view == "equal":
                        continue
                    left, right = [fits[f]["all", "learned", k] for f in (a, b)]
                    row.update(partition_view="road_all_raw", partition_status="unsupported")
                    if "labels" in left and "labels" in right:
                        u, v = set(left["boundaries"]), set(right["boundaries"])
                        row.update(partition_status="fitted", ari=adjusted_rand_score(left["labels"], right["labels"]),
                                   shared=len(u & v), union=len(u | v),
                                   jaccard=len(u & v)/len(u | v) if u or v else 1.)
    csv_table(out / "cross_frequency.csv", entries)
    return entries


def number(value):
    return "NA" if value is None else f"{float(value):.5f}"


def average(records, key):
    return mean(np.array([float(r[key]) for r in records if r.get(key) not in ("", None)]))


def fold_summary(base, signal):
    root = base / "classify"
    records = defaultdict(list)
    for fold in range(FOLDS):
        for row in rows(root / f"{signal}_{fold}/curve.csv"):
            if row["status"] == "ok":
                records[row["group"], row["method"], int(row["k"])].append(row)
    aris = list(rows(root / f"{signal}_stability/ari.csv"))
    for (group, method, k), items in sorted(records.items()):
        dates = {r["date"] for r in items}
        check(len(dates) == len(items), (base, signal, group, method, k))
        stable = [r for r in aris if r["group"] == group and int(r["k"]) == k] if method == "learned" else []
        valid = [r for r in items if r["relative"] and r["null_relative"]]
        yield dict(frequency=base.name, signal=signal, group=group, method=method, k=k,
                   days=len(dates), supported=len(valid), wins=sum(float(r["relative"]) < float(r["null_relative"])
                   for r in valid), ari=average(stable, "ari"), jaccard=average(stable, "boundary_jaccard"),
                   **{key: average(items, key) for key in ("cosine", "relative", "null_cosine", "null_relative",
                                                          "within", "between")})


def figure(base, out, curves):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    sim = np.load(base / "describe/delta/road_all_raw_similarity.npy")
    image = left.imshow(sim, origin="lower", vmin=-1, vmax=1, cmap="RdBu_r", extent=(11, 287, 11, 287))
    fig.colorbar(image, ax=left)
    left.set(title=f"{base.name}   centered correction", xlabel="Target slot", ylabel="Target slot")
    for method in ("learned", "equal", "smooth"):
        data = [r for r in curves if r["group"] == "all" and r["method"] == method and r["signal"] == "delta"]
        right.plot([r["k"] for r in data], [r["relative"] for r in data], "o-", label=method)
    right.set(xlabel="K / effective degrees of freedom", ylabel="Held-date relative error", xticks=GRID)
    right.legend()
    fig.savefig(out / (base.name+".png"), dpi=150)


def quality(base):
    dates = read(base / "bind/train_source/index.json")["dates"]
    records, splits = [], {}
    for index, item in enumerate(dates):
        date = item["date"]
        folder = base / "extract" / date
        daily = list(rows(folder / "qc.csv"))
        check(daily and all(r["date"] == date and not int(r["failures"]) for r in daily), folder)
        if index in SPEC["qc_date_indices"]:
            flow = np.asarray(read(folder / "windows.json")["road_mean_inflow"])
            splits[date] = verify_daily_qc(daily, date, index, flow)
        records.extend(daily)
    scalar = [r for r in records if r["check"].endswith("_scalar") and r["source"] == "extract"]
    expected = {dates[i]["date"] for i in SPEC["qc_date_indices"]}
    check({r["date"] for r in scalar} == {r["date"] for r in scalar if int(r["slot"]) == 287} == expected, base)
    return dict(max_abs=max(float(r["max_abs"]) for r in records),
                max_relative=max(float(r["max_relative"]) for r in records),
                min_cosine=min((float(r["min_cosine"]) for r in records if r.get("min_cosine")), default=None),
                multi_window_checks=splits, sign_changes=sum(int(r.get("sign_changes") or 0) for r in records),
                scalar_checks=len(scalar), comparisons=len(records), failures=0)


def analysis_text(base, curves):
    summary = read(base / "finish/scores/summary.json")
    by_family = {item["family"]: item for item in summary}
    budget = read(base / "classify/templates/plans.json")
    lines = [f"## {base.name}", "", "|方案|生效 K|强度|测试流入 MAE|样本标准差|同窗 ΔMAE|",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"|{row['family']}|{row['effective_k'] or 'NA'}|{row['strength']}|{number(row['mean'])}|"
                     f"{number(row['sd'])}|{number(row['delta_mae'])}|")
    lines += ["", "静态与逐 TOD 为固定对照。留出复现按日期等权，仅以验证中实际启用的 K 作摘要。"
              "各训练折的完整 K 曲线、折间 ARI 与错移结果见 date_transfer.csv。", ""]
    for family, candidates in budget["shortlist"].items():
        if not candidates:
            signal = "I_unit" if family == "direction" else "delta"
            method = "learned" if family in ("delta", "direction") else family
            full = partitions(base / "classify", signal, "all")
            support = {r["k"]: r["supported"] for r in curves if r["signal"] == signal
                       and r["method"] == method and r["group"] == "all"}
            detail = [f"K={k} 有 {support.get(k, 0)}/{D} 日支持" +
                      ("，全训练日拟合无支持" if full["all", method, k]["status"] != "ok" else "")
                      for k in GRID[1:]]
            lines.append(f"- {family} 自身无完整候选，未进入验证。" + "。".join(detail) + "。")
        elif budget["per_family"] == 0:
            missing = "、".join(budget["unsupported"])
            lines.append(f"- {family} 有完整候选，但 {missing} 缺少支持，统一预算为 0，未进入验证。")
        elif not by_family[family]["correction_enabled"]:
            lines.append(f"- {family} 强度为 0，沿用原表，验证未确定有效 K。")
    for name, family in (("delta", "delta"), ("I_unit", "direction")):
        if family not in by_family or not by_family[family]["k_selected"]:
            continue
        k = by_family[family]["effective_k"]
        matches = [r for r in curves if r["signal"] == name and r["k"] == k and r["group"] == "all"]
        row = next(r for r in matches if r["method"] == "learned")
        smooth = next(r for r in matches if r["method"] == "smooth")
        lines.append(f"- {name} 的 K={k} 在 {row['supported']} 个有支持的日期中有 {row['wins']} 天优于错移。"
                     f"原配对和错移余弦分别为 {number(row['cosine'])}、{number(row['null_cosine'])}，"
                     f"折间 ARI 为 {number(row['ari'])}。相对重构误差为 {number(row['relative'])}，"
                     f"同自由度平滑为 {number(smooth['relative'])}。")
        groups = [r for r in curves if r["signal"] == name and r["method"] == "learned" and
                  r["k"] == k and r["group"] != "all"]
        lines.append("- 分流量组折间 ARI 为 " + "，".join(f"{r['group']} {number(r['ari'])}" for r in groups)
                     + "。组内重拟合与统一划分见 learned、unified 两行。")
    effects = [r for r in rows(base / "describe/delta/effects.csv") if r["variant"] == "raw"]
    all_roads = next(r for r in effects if r["group"] == "all")
    lines += ["", f"修正交互能量占比 {number(all_roads['interaction'] or None)}，前后半训练日交互余弦 "
              f"{number(all_roads['interaction_split_cos'] or None)}。分层的交互余弦为 " +
              "，".join(r["group"]+" "+number(r.get("interaction_split_cos") or None) for r in effects[1:]) + "。"]
    if "delta" in by_family and by_family["delta"]["k_selected"]:
        discrete = by_family["delta"]
        for family in ("static", "smooth"):
            gap = discrete["mean"] - by_family[family]["mean"]
            if not by_family[family]["correction_enabled"]:
                lines.append(f"{family} 沿用原表，离散修正相对原表的测试差为 {gap:+.6f}。")
                continue
            lines.append(f"离散修正相对 {family} 的冻结测试差为 {gap:+.6f}，"
                         + ("该频率观察到更低误差。" if gap < 0 else "该频率未观察到优势。"))
    lines += ["", "|目标|自身范数|全网范数|交叉范数|夹角 °|冲突率|抵消率|排除数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    dates = read(base / "bind/train_source/index.json")["dates"]
    conflicts = [r for day in dates for r in rows(base / "describe" / day["date"] / "conflict.csv")]
    for label in ("I", "J"):
        values = [r for r in conflicts if r["loss"] == label]
        lines.append(f"|{label}|" + "|".join(number(average(values, key)) for key in
                     ("norm_self", "norm_net", "norm_cross", "degrees", "conflict", "cancellation")) +
                     f"|{sum(int(r['excluded']) for r in values)}|")
    panels = [r for day in dates for r in rows(base / "panel" / day["date"] / "single_road.csv")
              if float(r["strength"]) == 1]
    joint = [r for day in dates for r in rows(base / "panel" / day["date"] / "all_roads.csv")
             if float(r["strength"]) == 1]
    lines += ["", f"单路满强度诊断的线性、自身实际及他路平均绝对误差变化分别为 "
              f"{number(average(panels, 'linear_delta_ae'))}、{number(average(panels, 'own_delta_ae'))}、"
              f"{number(average(panels, 'others_delta_mae'))}。单路干预的全网变化为 "
              f"{number(average(panels, 'network_delta_mae'))}。全路同时干预时，仅计自身导数的估计和实际全网变化"
              f"分别为 {number(average(joint, 'diagonal_only_delta_mae'))}、{number(average(joint, 'network_delta_mae'))}。"
              "两种面板均使用同窗真值，仅供诊断。",
              "", f"![{base.name} 时间结构]({base.name}.png)", ""]
    return lines


def evidence_summary(base, curves):
    """Directional checks specified before test. No model choice or significance test here."""
    scores = {s["family"]: s for s in read(base / "finish/scores/summary.json")}
    diagnostic = base / "describe/delta"
    effects = {r["group"]: r for r in rows(diagnostic / "effects.csv") if r["variant"] == "raw"}
    boundaries = list(rows(diagnostic / "road_boundaries.csv"))
    result = dict(frequency=base.name, k=None, strength=None, k_selected=False, days=None, wins=None,
                  cv_gap=None, null_gap=None, test_smooth=None, test_static=None,
                  interaction=effects["all"]["interaction_split_cos"],
                  boundary_corr=average(boundaries, "correlation"),
                  boundary_support=sum(bool(r["correlation"]) for r in boundaries))
    for view in ("raw", "equal"):
        cross = np.load(diagnostic / f"road_all_{view}_cross.npy")
        result[view+"_same_minus_other"] = mean(cross.diagonal()-np.roll(cross, 72, axis=1).diagonal())
    if "delta" not in scores:
        return result
    selected = scores["delta"]
    result.update(k=selected["effective_k"], strength=selected["strength"], k_selected=selected["k_selected"])
    if not selected["k_selected"]:
        return result
    candidate = {(r["group"], r["method"]): r for r in curves
                 if r["signal"] == "delta" and r["k"] == selected["effective_k"]}
    main, smooth = candidate["all", "learned"], candidate["all", "smooth"]
    result.update(days=main["supported"], wins=main["wins"],
                  cv_gap=main["relative"]-smooth["relative"], null_gap=main["relative"]-main["null_relative"])
    for family in ("smooth", "static"):
        if scores[family]["correction_enabled"]:
            result["test_"+family] = selected["mean"]-scores[family]["mean"]
    for group in ("flow0", "flow1", "flow2", "flow3", "flow4"):
        common = candidate.get((group, "unified"))
        custom = candidate.get((group, "learned"))
        if common and custom and common["supported"] == custom["supported"] == D:
            result[group] = custom["relative"]-common["relative"]
    return result


def judgments(records):
    lines = ["## 各频率的证据方向", "", "以下为描述性比较。日期折共享训练数据，方向计数不表示显著性。",
             "", "|频率|留出日优于错移|离散减平滑，折内同 K|离散减平滑，冻结测试|离散减静态，冻结测试|"
             "交互分半余弦|边界分半相关及支持路数|原量 / 等路权分半同刻优势|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in records:
        days = f"{item['wins']}/{item['days']}" if item["k_selected"] else "NA"
        values = "|".join(number(item.get(k) or None) if k == "interaction" else number(item.get(k))
                          for k in ("cv_gap", "test_smooth", "test_static", "interaction"))
        lines.append(f"|{item['frequency']}|{days}|{values}|{number(item['boundary_corr'])} "
                     f"({item['boundary_support']})|{number(item['raw_same_minus_other'])} / "
                     f"{number(item['equal_same_minus_other'])}|")
    def show(predicate):
        return "、".join(r["frequency"] for r in records if predicate(r)) or "无"
    lines += ["", "前三项仅纳入验证启用了 delta 修正的频率。冻结差还要求对照启用了修正。", "",
              "- 多数留出日优于错移且平均相对误差更小的频率为 " +
              show(lambda r: r["k_selected"] and r["days"] == D and r["wins"] > D//2 and r["null_gap"] < 0) + "。",
              "- 同 K 留出误差和冻结测试误差均优于连续平滑且强度非零的频率为 " +
              show(lambda r: r["test_smooth"] is not None and r["cv_gap"] < 0 and r["test_smooth"] < 0) + "。",
              "- 冻结测试优于静态修正且强度非零的频率为 " +
              show(lambda r: r["test_static"] is not None and r["test_static"] < 0) + "。",
              "- 交互和逐路边界分半方向均为正的频率为 " +
              show(lambda r: r["interaction"] and float(r["interaction"]) > 0 and (r["boundary_corr"] or 0) > 0) +
              "。接近零的数值证据弱，需对照各组支持。分半同刻优势为同槽余弦减循环错开 72 个有效槽的余弦。"
              "等路权后优势消失提示流量或向量尺度影响。evidence.csv 的 flow 列为组内重拟合减统一划分的留出误差，"
              "负数支持按组划分。空白表示未启用、未评估或日期支持不足。", ""]
    return lines


def build(root, out, reg, jobs, history):
    evidence = root / "evidence"
    check(set(p.name for p in evidence.iterdir()) == set(FREQUENCIES), evidence)
    tensors, qc, all_curves = {}, {}, []
    lines = ["# 道路 NID16 的时间结构与冻结回放", "",
             "仅分析四个独立道路表，计算尺度为车辆数。正残差表示低估，负 ΔMAE 表示改善。"
             "五个观测抽样种子共用一次训练。完整训练日留出只检验模板复现，基础模型训练时见过这些日期。",
             "", "局部修正是单个标量对 16 维表征的正则化一阶解，不能唯一识别真实表征。"
             "跨日重复需结合错移、流量分层和等路权对照。若离散分类在留出日期或冻结回放中与平滑结论冲突，"
             "不据此推荐统一 K。缺失支持用 NA 或空值表示。", ""]
    ids, conclusions = None, []
    for freq in FREQUENCIES:
        base = evidence / freq
        check(set(p.name for p in base.iterdir()) == set(jobs[freq]["completed"]), base)
        current = read(base / "bind/train_source/index.json")
        if ids is None:
            ids = current
        check(ids == current, f"road/date alignment {freq}")
        tensors[freq] = tensor_index(evidence, freq)
        qc[freq] = quality(base)
        curves = [row for signal in SIGNALS for row in fold_summary(base, signal)]
        all_curves.extend(curves)
        conclusions.append(evidence_summary(base, curves))
        figure(base, out, curves)
        lines.extend(analysis_text(base, curves))
    lines.extend(judgments(conclusions))
    csv_table(out / "evidence.csv", conclusions)
    csv_table(out / "date_transfer.csv", all_curves)
    cross = cross_frequency(evidence, out)
    lines.extend(["## 训练集跨频率复核", "", "以下逐 K 比较各频全训练日去道路均值的 delta，独立于验证选参。"
                  "cross_frequency.csv 的 raw 和 equal 分别记录原量和等路权相似矩阵的相关。"
                  "只有 raw 对应独立拟合的划分。equal 未拟合，ARI 和边界指标留空。"])
    for k in GRID[1:]:
        selected = [r for r in cross if r["view"] == "raw" and r["partition_view"] == "road_all_raw"
                    and r["signal"] == "delta" and r["k"] == k]
        fitted = [r for r in selected if r["partition_status"] == "fitted"]
        lines.append(f"- K={k} 的六组频率对中有 {len(fitted)} 组可比较划分。"
                     f"时间相似矩阵平均相关 {number(average(selected, 'correlation'))}，"
                     f"平均 ARI {number(average(fitted, 'ari'))}，边界 Jaccard {number(average(fitted, 'jaccard'))}。")
    lines.extend(["", "## 证据索引", "", "tensors.json 按频率列出每个张量的有序日期块及拼接哈希。"
                  "各频目录下 bind 保存来源与索引，extract 保存前向、梯度和逐批核验，describe 保存修正和相似性，"
                  "classify 保存折内划分与候选，panel 保存诊断，freeze 和 finish 保存验证与测试对账。"
                  "各列定义、查询和复核方法见 [README](../../README.md)。"])
    (out / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write(out / "QC.json", dict(by_frequency=qc, train_windows=D*T, road_windows=D*T*N,
                                status="verified", run_history=history))
    write(out / "tensors.json", tensors)
    write(out / "protocol.json", SPEC)
    write(out / "registration.json", reg)
    write(out / "jobs.json", jobs)
    write(out / "freeze_barrier.json", unseal(root / "frozen.json"))
    write(out / "devices.json", unseal(control() / "devices.json"))
    shutil.copyfile(root / "logs/controller.log", out / "resources.jsonl")


def verify_delivery(path, reg):
    check(path.resolve() == path, path)
    manifest = unseal(path / "manifest.json")
    check(reg == manifest["registration"], path)
    known = manifest["files"]
    actual = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    check(actual == set(known) | {"manifest.json"}, f"unexpected or missing files at {path}")
    for file, expected in known.items():
        check(record(path / file) == expected, path / file)
    tensors = read(path / "tensors.json")
    for freq in FREQUENCIES:
        tensor_index(path, freq, tensors[freq])
    return dict(path=str(REPORT), sha256=sha(path / "manifest.json"), files=len(actual), status="verified")


def deliver(root, reg, jobs, history):
    from .sources import verify_sources

    guard(root)
    for freq in FREQUENCIES:
        check(chain(root / "evidence", reg, freq) == jobs[freq]["completed"], freq)
        verify_sources(root / "evidence" / freq)
    if REPORT.exists():
        result = verify_delivery(REPORT, reg)
    else:
        check(not (control() / "accepted.json").exists(), "lost accepted report")
        summary = root / "pending" / uuid.uuid4().hex
        summary.mkdir(parents=True)
        build(root, summary, reg, jobs, history)
        files = {str(p.relative_to(base)): p for base in (root / "evidence", summary)
                 for p in base.rglob("*") if p.is_file()}
        data = dict(registration=reg, files={key: record(p) for key, p in sorted(files.items())})
        seal(summary / "manifest.json", data)
        files["manifest.json"] = summary / "manifest.json"
        record(files["manifest.json"])
        pending = REPORT.parent / ("."+BATCH+".pending")
        check(pending.resolve() == pending, pending)
        owner = control() / "delivery.json"
        check(not pending.exists() or owner.exists(), f"unowned staging directory {pending}")
        bind(owner, dict(registration=reg, destination=str(REPORT)))
        needed = {}
        for key, src in files.items():
            target = pending / key
            check(target.resolve() == target, target)
            expected = data["files"][key]["sha256"] if key != "manifest.json" else sha(src)
            if not target.exists() or sha(target) != expected:
                needed[target] = src
        stats = os.statvfs(HERE)
        check(stats.f_bavail*stats.f_frsize > sum(p.stat().st_size for p in needed.values()) + 2*GIB
              and stats.f_favail > len(needed)*2, "insufficient checkout space or inodes")
        for target, src in needed.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix+".tmp")
            check(tmp.resolve() == tmp, tmp)
            shutil.copyfile(src, tmp)
            os.replace(tmp, target)
        result = verify_delivery(pending, reg)
        mounts()
        check(identity() == reg["identity"] and not REPORT.exists(), "delivery identity or destination changed")
        os.rename(pending, REPORT)
    bind(control() / "accepted.json", result)
    return result
