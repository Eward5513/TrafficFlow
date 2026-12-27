"""Reconcile all split panels and deliver one cross-condition H1 comparison."""
from __future__ import annotations

import numpy as np

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from MSTT import forecast_layer as layer, forecast_fusion as fusion
from MSTT.data import base_h1 as h1
from MSTT.forecast_report import CHANNELS, table
from MSTT.reconstruction.protocol import immutable

OLD = ["2.639047", "2.600715", "2.604994", "2.558866", "2.600906"]


def mean(values):
    return float(np.mean(values))


def signed(x):
    return f"{x:+.6f}"


def spread(values):
    return f"{np.mean(values):.6f} ± {np.std(values, ddof=1):.6f}"


def overview(groups):
    # First average corresponding draws across the requested frequencies.
    def draws(fn):
        return np.array([[fn(r) for r in rows] for rows in groups]).mean(axis=0)
    t = draws(lambda r: r["T"]["inflow_mae"])
    p = draws(lambda r: r["P"]["inflow_mae"])
    delta = t-p
    high = draws(lambda r: r["halves"]["H"]["contribution"])
    low = draws(lambda r: r["halves"]["L"]["contribution"])
    require(np.max(np.abs(delta-high-low)) < 1e-12, "mean contribution mismatch")
    return dict(T=t, P=p, delta=delta, percent=100*delta.mean()/t.mean(), H=high.mean(), L=low.mean())


def report(plan, scores, models, reviews, attempts, qc):
    lines = ["# TimeE 与 High703、Low703 的下一片预测", "",
             "比较同一条件的全网 TimeE（T）和按道路半区融合的预测（P）。Δ = MAE(T) − MAE(P)，正值为改善。"
             "流入 MAE 和 RMSE 的单位为辆/道路/5 分钟，全网含零流量。高、低半对全网的贡献分别为各半 Δ 的一半。",
             "", "## 测试全网流入", ""]
    for key, title in zip(h1.KEYS, ("5%–15%", "5%–35%")):
        data = [scores[f"variable_{f}_{key}"] for f in h1.FREQUENCIES]
        rows = [v["test"] for v in data]
        groups = [overview([r]) for r in rows]
        overall = overview(rows)
        if key == "p5_p15":
            require([f"{s['T'].mean():.6f}" for s in [*groups, overall]] == OLD, "previous T reconciliation")
        lines += [f"### {title}", "",
                  "| 间隔 | T ± SD | P ± SD | Δ | 相对改善 | α 高 | α 低 | 高贡献 | 低贡献 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for i, v in enumerate([*groups, overall]):
            freq = h1.FREQUENCIES[i] if i < 4 else "四频等权"
            weights = [f"{data[i]['fits'][r]['weight']:.8f}" if i < 4 else "—" for r in "HL"]
            lines.append(f"| {freq} | {spread(v['T'])} | {spread(v['P'])} | {signed(v['delta'].mean())} "
                         f"| {v['percent']:+.4f}% | {weights[0]} | {weights[1]} | {signed(v['H'])} | {signed(v['L'])} |")
        gains = [v["delta"].mean() for v in groups]
        losses = [f for f, g in zip(h1.FREQUENCIES, gains) if g < 0]
        val = overview([v["validation"] for v in data])
        boundary = [f+" "+r for f, d in zip(h1.FREQUENCIES, data) for r, fit in d["fits"].items() if fit["boundary"]]
        lines += ["", f"测试改善 {sum(g > 0 for g in gains)}/4 个频率，退化频率为{'、'.join(losses) or '无'}。"
                  f"30min 的 Δ 为 {signed(gains[0])}，day 为 {signed(gains[3])}。四频等权验证 Δ 为 "
                  f"{signed(val['delta'].mean())}，测试为 {signed(overall['delta'].mean())}，"
                  f"配对采样中 {int((overall['delta'] > 0).sum())}/5 改善。边界系数为{'、'.join(boundary) or '无'}。", ""]
    lines += ["每频先算各采样的指标再等权平均。标准差使用 ddof=1。四频先按同一采样号求均值，再算五个均值的标准差。"
              "相对改善按两组均值的差除以 T 均值计算。五次评估只反映车辆抽样波动，无法判断初始化稳定性。"
              "四频汇总没有共用系数。", "", "## 责任区流入 MAE 与配对贡献", "",
              "| 条件 | 划分 | T 全网 | P 全网 | 全网 Δ | T 高 | H 高 | P 高 | 高贡献 | T 低 | L 低 | P 低 | 低贡献 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, item in scores.items():
        for split in fusion.POINTS:
            rows = item[split]
            v = overview([rows])
            parts = [f"{v[k].mean():.6f}" for k in "TP"] + [signed(v["delta"].mean())]
            for role in "HL":
                parts += [f"{mean([r['halves'][role][m]['inflow_mae'] for r in rows]):.6f}"
                          for m in ("T", "expert", "P")]
                parts.append(signed(v[role]))
            lines.append(f"| {dataset} | {split} | " + " | ".join(parts) + " |")
    lines += ["", "## 五采样配对 Δ", "",
              "| 条件 | 划分 | 42 | 43 | 44 | 45 | 46 | 改善数 | 最差采样与 Δ |",
              "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for dataset, item in scores.items():
        for split in fusion.POINTS:
            d = [r["delta"] for r in item[split]]
            lines.append(f"| {dataset} | {split} | " + " | ".join(map(signed, d)) +
                         f" | {sum(g>0 for g in d)}/5 | {h1.SEEDS[int(np.argmin(d))]} · {signed(min(d))} |")
    lines += ["", "## 测试逐日 Δ", "", "每日在五个采样上等权。最小 Δ 非负时记为无退化。", "",
              "| 条件 | 4 月 26 日 | 27 日 | 28 日 | 29 日 | 30 日 | 最大退化日 |", "|---|---:|---:|---:|---:|---:|---|"]
    for dataset, item in scores.items():
        d = {day: mean([r["daily"][day] for r in item["test"]]) for day in h1.DAYS["test"]}
        worst = min(d, key=d.get) if min(d.values()) < 0 else "无"
        lines.append(f"| {dataset} | " + " | ".join(map(signed, d.values())) + f" | {worst} |")
    lines += ["", "## 其他全网指标", "", "WAPE 为流入绝对误差和除以流入真值绝对值和，分母为零记 NA。", "",
              "| 条件 | 划分 | 模型 | 流入 RMSE | 流入 WAPE | 流出 MAE | 期初 MAE | 期末 MAE |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for dataset, item in scores.items():
        for split in fusion.POINTS:
            for model in "TP":
                values = [r[model] for r in item[split]]
                w = [v["inflow_wape"] for v in values]
                wape = "NA" if None in w else f"{mean(w):.4f}%"
                other = [f"{mean([v[k+'_mae'] for v in values]):.6f}" for k in CHANNELS[1:]]
                lines.append(f"| {dataset} | {split} | {model} | {mean([v['inflow_rmse'] for v in values]):.6f} "
                             f"| {wape} | " + " | ".join(other) + " |")
    lines += ["", "## 数据、训练与验证封存", "",
              f"GPU4 批次 `{plan['batch']}`，代次 {plan['generation']}，实现起点 `{plan['code']}`。"
              f"复用 `xuancheng26/training_data_3s/forecast_h1/base_h1/{layer.VERSION}/` 的 8 套视图。"
              "宣城 3 秒相位 independent_fcd_v1，4 月 1–21 日去掉 9 日训练，22–25 日验证，26–30 日测试。"
              "每日 276 个起点，0–11 预测 12，直到 275–286 预测 287。每采样各 5520、1104、1380 窗。"
              "只输入截至 t 的部分四态、均速和观测计数。共享训练期目标 scaler，各套使用自己的冻结输入 scaler。", "",
              "按训练 20 日完整 288 槽的全量平均流入稳定排序，原序打破并列。核对 road_inflow_decile4_v1 的 "
              "421、282、281、422 条道路。H 监督 C2+C3，L 监督 C0+C1，各 703 条。"
              "三者均在全部 1406 条道路上前向、做空间注意力和守恒投影。"
              "模型沿用 TimeE 的速度与计数门控、Value32、NID16、TOD8、调休标签 JointHour8、相对位置 Adaptive32、"
              "单层共享 TSF、4 头、SwiGLU 176 和 Flatten，共 699464 个参数。", "",
              "模型、身份初始化、训练车辆采样、日程和 scaler 拟合各用种子 42。独立从头训练 16 个专家和 4 个 T，"
              "每项 100 轮，每轮 345 批，批量 16/32，AdamW 0.001，衰减 0.0001，预热 5 轮后余弦调度，"
              "梯度裁剪 5，三处 dropout 0.1，关闭 AMP、TF32 和早停。"
              "责任区物理四态投影后 MAE 加 0.5 倍投影前 MAE 为训练目标。五采样验证责任区投影后流入 MAE "
              "和训练目标分别选最早最小主轮和副轮。仅主轮用于融合。原生终评在单模锁定后产生测试文件。"
              f"5%–15% 的四个 T 来自 `{layer.SOURCE}`，其测试文件早已存在。封存后四频及总体均与上轮显示精度一致。", "",
              "旧 T 的通用 run_metadata.json 沿用当前片默认标签。保留该原件，依据 resolved_config、主副权重、"
              "H1 清单及逐窗真值确认实际预测 t+1。本批新训的元数据显式记录下一片口径。", "",
              "两个半区各以 3880560 个验证流入点合并拟合一个系数。FP64 下按专家与 T 的预测差绝对值加权，"
              "取下中位数并约束在 [0,1]。无有效方向取 0。原式回算并核对 0、0.5、1。"
              "在各半区将同一个系数用于四态，P = T + α × (专家 − T)。验证回放通过后再读对应测试预测。"
              "无历史先验、观测修正或额外后处理。", "",
              "| 条件 | T 主/副轮 | H 主/副轮 | L 主/副轮 | 高半有效点 | 低半有效点 |",
              "|---|---:|---:|---:|---:|---:|"]
    for dataset, item in scores.items():
        epochs = []
        for r in "THL":
            selected = models[plan["cases"][dataset]["roles"][r]]["selection"]
            epochs.append("/".join(str(selected[k]["epoch"]+1) for k in (fusion.contract.BEST, fusion.contract.LOSS)))
        lines.append(f"| {dataset} | " + " | ".join(epochs + [str(item["fits"][r]["votes"]) for r in "HL"]) + " |")
    lines += ["", "轮次从 1 起。每个划分有 100 份新模型、20 份复用模型和 40 份融合结果，未剔除采样。"
              "从归档 pred_raw 与 y_raw 第 0 通道独立复算，T 按全网、H/L 按各自半区核对。"
              f"流入 MAE 与原生最大偏差为 {qc['mae_gap']:.3g}，原生全网与 P 的最大守恒残差分别为 "
              f"{qc['native_residual']:.3g} 和 {qc['fusion_residual']:.3g}。原序、时间轴与真值逐元素一致，"
              "无错位、重复、缺失或非有限预测。初始化和百轮顺序摘要一致。", "",
              "联合原件的 summary.json 列出 24 个来源、逐项审计和数据回执。各条件目录内有系数、验证回放、"
              "各划分评分与按采样保存的全网预测，含日期、窗口、目标片和道路 ID。", "", "## 运行记录", ""]
    failures = [v for v in attempts if v["exit"] != 0]
    for e in failures:
        lines.append(f"- {e['stage']} · {e['key']} · `{e['code']}` · 退出码 {e['exit']} · `{e['log']}`，已恢复。")
    if not failures:
        lines.append("工作进程无失败。")
    first = next(v for v in attempts if v["ran"])
    lines += ["", f"首次完成前向并退出的是 {first['key']}，于 {first['ended']} 释放 `{first['uuid']}`，"
              "初始四卡限制随即解除。"]
    if "gpu_limit" in qc:
        limit = qc["gpu_limit"]
        lines.append(f"按后续调度要求，{limit['at']} 持久登记整批并发上限 4 卡，"
                     f"保留当时已启动的 {len(limit['retained'])} 项。此后每次新派发均核对并发数。")
    lines.append(f"共 {len(reviews)} 份单模审计回执，全部通过。")
    return "\n".join(lines)+"\n"


def deliver(plan):
    batch = plan["batch"]
    root, work = layer.control(batch), layer.work(batch)
    source = work/"joint"
    dispatch = read(root/"dispatch.json")
    require(dispatch["lifted"] and not dispatch["active"], "GPU release incomplete")
    first = next(v for v in dispatch["exits"] if v["ran"])
    require(dispatch["first_exit"] == first["attempt"], "incorrect GPU cap release")
    for key in plan["queue"]:
        require(any(e["key"] == key and e["ran"] for e in dispatch["exits"]), key)
    inputs = {d: layer.gate(plan, d) for d in layer.DATASETS}
    require(len({i["targets"] for i in inputs.values()}) == 1, "H1 labels differ")
    for item in inputs.values():
        ar.verify(item["receipt"])
    models, reviews, native_rows = {}, {}, []
    for key, job in plan["jobs"].items():
        model = fusion.model_record(plan, key)
        ar.verify(model["receipt"])
        if job["train"]:
            require(read(root/"published"/(key+".json")) == model["receipt"], key)
        else:
            require(plan["reused"][key] == model["receipt"], key)
        receipt = read(root/"audited"/(key+".json"))
        folder = ar.verify(receipt)
        require(read(folder/"review.json") == model, key)
        models[key], reviews[key] = model, receipt
        for split in fusion.POINTS:
            native_rows.extend(read(folder/(split+".json")))
    require(len(native_rows) == 240 and len(models) == 24 and len(reviews) == 24
            and len({m["initialization"] for m in models.values()}) == 1
            and len({m["order"] for m in models.values()}) == 1
            and sum(m["epochs"] for m in models.values() if m["job"]["train"]) == 2000, "matrix/initialization")
    scores, flat = {}, []
    for dataset in h1.DATASETS:
        lock = fusion.certified(plan, dataset)
        folder = source/dataset
        proof = read(root/"scored"/(dataset+".json"))
        require(proof["plan"] == identifier(plan) and proof["lock"] == identifier(lock)
                and proof["test"] == identifier(ar.snapshot(folder/"test")), dataset)
        item = scores[dataset] = dict(fits=lock["fits"])
        for split in fusion.POINTS:
            body = read(folder/split/"scores.json")
            rows = item[split] = body["rows"]
            require(body["lock"] == identifier(lock) and [r["seed"] for r in rows] == h1.SEEDS, dataset)
            for role, key in plan["cases"][dataset]["roles"].items():
                require([r["sha256"] for r in read(work/"models"/key/(split+".json"))]
                        == body["inputs"]["predictions"][role], key)
            for row in rows:
                require(row["prediction"] == sha(folder/split/f"seed_{row['seed']}.npz"), dataset)
                flat.append(dict(dataset=dataset, split=split, seed=row["seed"], T=row["T"]["inflow_mae"],
                                 P=row["P"]["inflow_mae"], delta=row["delta"], percent=row["percent"],
                                 high=row["halves"]["H"]["contribution"], low=row["halves"]["L"]["contribution"]))
    require(len(flat) == 80, "incomplete fusion panel")
    qc = dict(mae_gap=max(v["native_gaps"]["inflow_mae"] for v in native_rows),
              native_residual=max(v["residual"]["maximum"] for v in native_rows),
              fusion_residual=max(r["residual"]["maximum"] for v in scores.values()
                                  for s in fusion.POINTS for r in v[s]))
    if (root/"gpu_limit.json").exists():
        limit = read(root/"gpu_limit.json")
        require(limit["plan"] == identifier(plan) and limit["max_gpus"] == 4, "GPU limit identity")
        gpu = [e for e in dispatch["exits"] if e["uuid"]]
        require(limit["retained"] == {e["attempt"]: e["uuid"] for e in gpu
                                      if e["started"] <= limit["at"] < e["ended"]}, "original GPU reservations")
        for e in gpu:
            if e["started"] > limit["at"]:
                cards = [a["uuid"] for a in gpu if a["started"] <= e["started"] < a["ended"]]
                require(len(cards) == len(set(cards)) <= limit["max_gpus"], "dispatch after GPU limit")
        qc["gpu_limit"] = limit
        immutable(source/"gpu_limit.json", limit)
    immutable(source/"summary.json", dict(plan=plan, inputs=inputs, models=models, reviews=reviews, qc=qc))
    immutable(source/"groups.json", read(work/"groups.json"))
    table(source, flat)
    for entry in dispatch["exits"]:
        attempt = entry["attempt"]
        for path in (root/"attempts"/attempt).glob("*.json"):
            immutable(source/"attempts"/attempt/path.name, read(path))
        log = work/"logs"/entry["log"]
        if log.exists():
            ar.atomic(source/"logs"/log.name, log.read_bytes())
    immutable(source/"dispatch.json", dispatch)
    if not (source/"progress.json").exists():
        for path in (root/"controllers").glob("*.json"):
            immutable(source/"controllers"/path.name, read(path))
        immutable(source/"space.json", read(root/"space.json"))
        immutable(source/"progress.json", read(root/"progress.json"))
    ar.atomic(source/"REPORT.md", report(plan, scores, models, reviews, dispatch["exits"], qc).encode())
    item = delivery.deliver(source, layer.destination(plan), batch=batch, generation=plan["generation"],
                            module=layer.MODULE, runs=[j["result_rel"] for j in plan["jobs"].values()],
                            reports=["REPORT.md"], scope="两区间四频，20 项新训、4 项复用、16 个验证系数，"
                            "验证和测试各 160 份，责任区与全网复核通过")
    require(delivery.accepted(item), "joint report/index verification")
    for dataset in layer.DATASETS:
        folder = source/dataset
        layer.event(plan, "validation", dataset, receipt=item["archive"],
                    scope=f"五采样验证已回放，系数封存 {sha(folder/'coefficients.json')}")
        layer.event(plan, "test", dataset, receipt=item["archive"],
                    scope="沿用验证封存，测试五采样、逐日和半区贡献均通过")
    for entry in dispatch["exits"]:
        if entry["exit"] != 0:
            layer.event(plan, "failure_"+entry["attempt"], entry["key"], receipt=item["archive"],
                        scope=f"{entry['stage']} 历史失败已恢复，现场 {entry['log']}，有效版本见联合回执")
    return dict(archive=item["archive"], reports=item["reports"], key=item["key"], qc=qc)
