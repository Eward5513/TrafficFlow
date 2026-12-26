"""Independent, prediction-only checks of all H1 endpoints and paired reporting."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, record, require, sha
from . import h1_data as h1
from .h1_data import BANDS, COUNTS, DAYS, FREQ, MODULE, NATIVE, PRIMARY, SEEDS, fields, pin

SPLITS = ("validation", "test")
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
GENERATION = "v1"


def destination(batch):
    return dr.code_root()/"analysis"/MODULE/"report"/batch/GENERATION


def update_index(cfg, scope, *, audit=None, failure=None, report=False):
    item = delivery.training_event(cfg["result_rel"], cfg["batch_id"])
    item["conditions"] = (f"{cfg['dataset_id']} · {cfg['frequency']} · {cfg['observation_key']} · independent_fcd_v1 "
                          f"· STAEformer all_sp_c→all H1 · {cfg['forecast_data']['version']} · "
                          "model/train/schedule/fit=42 · eval=42–46")
    if scope != item.get("scope") or failure:
        item["time"] = idx.timestamp()
    item["scope"] = scope
    if failure:
        item["failure"] = delivery.public(str(failure))[:260]
    else:
        item.pop("failure", None)
    if audit:
        item["audit_status"] = f"已核验 {audit['path']} · {audit['receipt']}"
    if report:
        report_path = destination(cfg["batch_id"])/"REPORT.md"
        require(report_path.is_file(), report_path)
        item["reports"] = {str(report_path.relative_to(dr.code_root())): sha(report_path)}
    return idx.update(item)


def contract(run, cfg):
    rt.metadata_complete(run)
    fields(read(run/"run_metadata.json"), dict(**h1.MODE, run_id=cfg["run_id"], batch_id=cfg["batch_id"],
           checkpoint_selection=PRIMARY, sample_counts=COUNTS, config=cfg), run)
    require(read(run/"resolved_config.json") == cfg and read(run/"preflight.json")["status"] == "passed", run)
    selection = read(run/"selection.json")
    for role in (PRIMARY, NATIVE):
        require(sha(run/selection[role]["path"]) == selection[role]["sha256"], role)
    require(sha(run/"last_checkpoint.pt") == selection["last_checkpoint_sha256"]
            and sha(run/"training_history.json") == selection["history_sha256"]
            and read(run/"evaluation_complete.json")["checkpoint"] == selection[PRIMARY], run)
    for split in SPLITS:
        report = read(run/f"{split}_sampling_metrics.json")
        require(report["sampling_seeds"] == SEEDS and report["std_ddof"] == 1
                and read(run/f"{split}_metrics.json") == report["mean"], split)
        for seed in SEEDS:
            path = run/"predictions"/f"seed_{seed}"/f"{split}.npz"
            fields(read(path.with_suffix(".identity.json")), dict(prediction_sha256=sha(path), split=split,
                   checkpoint_sha256=selection[PRIMARY]["sha256"], checkpoint_selection=PRIMARY,
                   sampling_seed=seed, metrics=report["per_seed"][str(seed)], run_id=cfg["run_id"]), path)


def publish(cfg, run, control):
    official = rt.official_result(cfg["result_rel"])
    if not official.exists() and not (run/"run_metadata.json").is_file():
        for launch in sorted((control/"attempts").glob("*/launch.json")):
            details = read(launch)
            if details["dataset"] == cfg["dataset_id"] and details["stage"] in ("verify", "fit"):
                for path in launch.parent.iterdir():
                    if path.is_file():
                        ar.atomic(run/"logs"/launch.parent.name/path.name, path.read_bytes())
        meta = read(run/"evaluation_complete.json")
        meta.update(h1.MODE, status="completed", config=cfg, run_id=cfg["run_id"], dataset_id=cfg["dataset_id"],
                    model_name="staeformer", batch_id=cfg["batch_id"], result_rel=cfg["result_rel"],
                    model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=SEEDS,
                    experiment_id=h1.EXPERIMENT, early_stop_monitor=NATIVE,
                    parameter_count=read(run/"initialization.json")["parameter_count"])
        record(run/"run_metadata.json", meta)
    require(ar.cpu_root() == dr.output_root(), "unexpected output mount")
    final = rt.publish_result(cfg["run_id"], cfg["result_rel"], contract=lambda p: contract(p, cfg), cleanup=False)
    status = rt.read_publish_status(cfg["run_id"])
    fields(status, dict(phase="published", experiment_index="written", result_rel=cfg["result_rel"]), final)
    receipt = status["training_archive"]
    require(ar.verify(receipt) == official == final and ar.snapshot(run) ==
            read(ar.cpu_root()/receipt["receipt"])["files"], "publication/receipt mismatch")
    update_index(cfg, "训练和终评已发布，CPU2 完整原件原位验收通过，待独立复算")
    return receipt


def score(pred, truth):
    diff = pred.astype(np.float64) - truth.astype(np.float64)
    errors = np.abs(diff)
    result = {f"{key}_mae": float(errors[..., i].mean()) for i, key in enumerate(CHANNELS)}
    result.update(mae=float(errors.mean()), inflow_rmse=float(np.sqrt(np.mean(diff[..., 0]**2))),
                  inflow_wape=float(100*errors[..., 0].sum()/np.abs(truth[..., 0]).sum(dtype=np.float64)))
    return result


def compare(gaps, label, metrics, native):
    for key, value in metrics.items():
        delta = abs(value-native[key])
        require(np.isfinite(delta) and delta < 2e-5, (label, key, delta))
        gaps[f"{label}/{key}"] = delta


def check_endpoint(path, cfg, info, split, seed, weight, native, gaps):
    count = COUNTS[split]
    rows = [r for r in info["rows"] if r["seed"] == seed and r["split"] == split]
    require([r["date"] for r in rows] == DAYS[split], path)
    expected = dict(**h1.MODE, dataset_id=info["dataset_id"], observation_key=info["observation_key"],
                    model_name="staeformer", run_id=cfg["run_id"], batch_id=cfg["batch_id"], version=info["version_id"],
                    forecast_sha256=identifier(cfg["forecast_data"]), sources=identifier(rows), split=split,
                    sampling_seed=seed, sample_count=count, checkpoint_selection=PRIMARY,
                    checkpoint_sha256=weight["sha256"], epoch=weight["epoch"])
    checksum = sha(path)
    fields(read(path.with_suffix(".identity.json")), dict(**expected, prediction_sha256=checksum, metrics=native), path)
    with np.load(path, allow_pickle=False) as z:
        h1.scalars(z, expected, path)
        pred, truth = z["pred_raw"], z["y_raw"]
        norm, y = z["y_pred_normalized"], z["y_true_normalized"]
        require(all(a.shape == (count, 1, 1406, 4) and np.isfinite(a).all()
                    for a in (pred, truth, norm, y)) and native["sample_count"] == count, path)
        for row in rows:
            day = h1.read_day(info, row)
            positions = day["sample_index"]
            for k, values in day.items():
                actual = truth if k == "y_raw" else y if k == "y" else z[k]
                require(np.array_equal(actual[positions], values), (path, row["date"], k))
            for k in ("source", "index"):
                require(np.all(z[k+"_sha256"][positions] == row[k]["sha256"]), (path, k))
        mean, std = np.asarray(info["target_scaler"], dtype=np.float32)
        gap = float(np.max(np.abs(norm*std+mean-pred)))
        require(gap < 2e-5, (path, gap))
    scores = score(pred, truth)
    compare(gaps, f"{split}/{seed}", scores, native)
    points = truth[..., 0].size
    require(points == {"validation": 1552224, "test": 1940280}[split], points)
    return dict(split=split, seed=seed, points=points, zeros=int(np.sum(truth[..., 0] == 0)),
                negative_predictions=int(np.sum(pred[..., 0] < 0)), **scores, raw_max_gap=gap,
                prediction_sha256=checksum, pred_digest=h1.digest(pred), checkpoint_sha256=weight["sha256"])


def table(source, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    ar.atomic(source/"scores.csv", stream.getvalue().encode())


def review(cfg, receipt):
    from .h1_engine import check_history, load_bound

    run = ar.verify(receipt)
    require(run == rt.official_result(cfg["result_rel"]), run)
    contract(run, cfg)
    info = h1.manifest(cfg)
    require(read(run/"source_manifest.json") == info, run)
    qc = read(run/"preflight.json")
    require(qc["config"] == identifier(cfg) and len(qc["days"]) == 145 and qc["counts"] == info["by_seed"], run)
    init, first = read(run/"initialization.json"), read(run/"first_batch.json")
    require(first["optimizer_step_completed"] and first["initial"] == init and init["from_scratch"]
            and first["sha256"] == sha(run/"first_batch.npz") and len(first["records"]) == cfg["batch_size"], run)
    with np.load(run/"first_batch.npz", allow_pickle=False) as z:
        x, history = z["x"], z["history"]
        mean, std = np.asarray(info["input_scaler"], dtype=np.float32)
        require(np.array_equal(x, (z["x_raw"]-mean)/std) and np.array_equal(history[..., :6], x), run)
        for n, sample in enumerate(first["records"]):
            day, s = divmod(sample["sample_index"], 276)
            row = info["rows"][day]
            require(row["seed"] == 42 and row["date"] == sample["date"] and row["source"] == sample["source"]
                    and s == sample["input_row"] and sample["history"] == list(range(s, s+12))
                    and sample["target_slot"] == s+12, sample)
            labels = h1.read_day(info, row)
            require(np.array_equal(z["y_raw"][n], labels["y_raw"][s])
                    and np.array_equal(z["y"][n], labels["y"][s])
                    and np.all(history[n, ..., 6] == (np.arange(s, s+12, dtype=np.float32)/288)[:, None])
                    and np.all(history[n, ..., 7] == labels["day_index"][s]), sample)
    history = read(run/"training_history.json")
    selection = read(run/"selection.json")
    winners = check_history(history, cfg, complete=True)
    fields(selection, winners, run)
    last = load_bound(run/"last_checkpoint.pt", cfg)
    require(last["history"] == history and last["best"] == winners and last["wait"] == selection["wait"], run)
    for field, winner in winners.items():
        saved = load_bound(run/winner["path"], cfg)
        require(saved["epoch"] == winner["epoch"] and field in saved["roles"]
                and saved["parameter_sha256"] == winner["parameters"], winner)
    weight = winners[PRIMARY]
    fields(read(run/"evaluation_weight.json"), dict(**weight, checkpoint_selection=PRIMARY,
           selection_sha256=sha(run/"selection.json")), run)
    rows, gaps, summaries = [], {}, {}
    for split in SPLITS:
        report = read(run/f"{split}_sampling_metrics.json")
        for seed in SEEDS:
            path = run/"predictions"/f"seed_{seed}"/f"{split}.npz"
            rows.append(check_endpoint(path, cfg, info, split, seed, weight, report["per_seed"][str(seed)], gaps))
        block = rows[-5:]
        require(len({r["pred_digest"] for r in block}) == 5, f"repeated prediction {split}")
        metrics = ["mae", "inflow_rmse", "inflow_wape", *(k+"_mae" for k in CHANNELS)]
        summaries[split] = {}
        for stat, fn in (("mean", np.mean), ("std", lambda a: np.std(a, ddof=1))):
            summary = {k: float(fn([r[k] for r in block])) for k in metrics}
            compare(gaps, split+"/"+stat, summary, report[stat])
            summaries[split][stat] = summary
        if split == "validation":
            for r in block:
                native = history[weight["epoch"]]["validation"][str(r["seed"])]
                compare(gaps, "replay/"+str(r["seed"]), {m: r[m] for m in ("inflow_mae", "mae")}, native)
            require(abs(summaries[split]["mean"]["inflow_mae"]-weight["value"]) < 2e-5, run)
    evaluation = read(run/"evaluation_complete.json")
    return dict(training=receipt, dataset_id=cfg["dataset_id"], run_id=cfg["run_id"], selection=selection,
                evaluation=evaluation, initialization=init, rows=rows, summary=summaries, max_gap=max(gaps.values()),
                gap_location=max(gaps, key=gaps.get), gaps=gaps, data=cfg["forecast_data"],
                order=[r["order_sha256"] for r in history], qc_sha256=sha(run/"preflight.json"))


def audit(cfg, receipt):
    batch, ds = cfg["batch_id"], cfg["dataset_id"]
    source = rt.task_dir(cfg["run_id"])/"audit"/GENERATION
    if not (source/"review.json").exists():
        result = review(cfg, receipt)
        table(source, result["rows"])
        record(source/"qc.json", dict(status="passed", max_gap=result["max_gap"], location=result["gap_location"],
                                     cells=len(result["gaps"]), points=sum(r["points"] for r in result["rows"])))
        pin(source/"review.json", result)
    result = read(source/"review.json")
    require(result["training"] == receipt and result["data"] == cfg["forecast_data"], ds)
    item = delivery.deliver(source, destination(batch), batch=batch, module=MODULE, generation=GENERATION,
                            reports=[], runs=[cfg["result_rel"]], scope=f"{ds} · {cfg['forecast_data']['version']} · "
                            f"model/train/schedule/fit=42 · eval=42–46 · 双选轮与十份终评预测通过，运行 {cfg['run_id']}")
    require(delivery.accepted(item), ds)
    update_index(cfg, f"训练、发布和独立复算通过，主轮 {result['selection'][PRIMARY]['epoch']+1}，十份预测",
                 audit=item["archive"])
    return item["archive"]


def timee_pairs(cfg, result):
    """Compare only already archived and independently verified runs from the same release."""
    ds, key, freq = cfg["dataset_id"], cfg["observation_key"], cfg["frequency"]
    exp = dr.experiment_dir(ar.RESULTS, ds, dr.PHYSICAL_DEFINITION_VERSION, "MSTT", "all_sp_c", "all",
                            key, "timee_forecast_h1_direct")
    root = ar.cpu_root()
    pairs = []
    for path in sorted((root/exp/"audit").glob(f"mstt_timee_forecast_{freq}/*/*/review.json")):
        review_receipt = h1.receipt_for(path.parent.relative_to(root))
        ar.verify(review_receipt)
        obj = read(path)
        if obj["data"] != cfg["forecast_data"]:
            continue
        run = ar.verify(obj["training"])
        other = read(run/"resolved_config.json")
        fields(other, dict(**h1.MODE, forecast_data=cfg["forecast_data"], dataset_id=ds, model_seed=42,
               train_sampling_seed=42, evaluation_sampling_seeds=SEEDS, experiment_id="timee_forecast_h1_direct",
               task="AllSpC2All", penetration=key), run)
        require(run.is_relative_to(root/exp/"training") and read(run/"run_metadata.json")["sample_counts"] == COUNTS
                and len(obj["rows"]) == 10, run)
        for split in SPLITS:
            native = read(run/f"{split}_sampling_metrics.json")
            for seed in SEEDS:
                ref = next(r for r in obj["rows"] if r["seed"] == seed and r["split"] == split)
                row = next(r for r in result["rows"] if r["seed"] == seed and r["split"] == split)
                npz = run/"predictions"/f"seed_{seed}"/f"{split}.npz"
                require(sha(npz) == ref["prediction_sha256"] and ref["max_gap"] < 2e-5
                        and abs(ref["inflow_mae"]-native["per_seed"][str(seed)]["inflow_mae"]) < 2e-5, npz)
                pairs.append(dict(dataset=ds, split=split, seed=seed, stae=row["inflow_mae"],
                                  timee=ref["inflow_mae"], delta=row["inflow_mae"]-ref["inflow_mae"],
                                  run=run.name, receipt=review_receipt, training=obj["training"]))
    return pairs


def report(plan, results, audits, pairs, failures):
    lines = ["# STAEformer 直接预测下一片全网交通状态", ""]
    notes = []
    for key, title in zip(BANDS, ("5%–15%", "5%–35%")):
        lines.extend([f"## {title}", "", "| 波动间隔 | 主轮 | 验证 Inflow MAE | 测试 Inflow MAE ± 标准差 | 测试 Inflow RMSE | 测试 WAPE |",
                      "|---|---:|---:|---:|---:|---:|"])
        cases = [results[f"variable_{f}_{key}"] for f in FREQ]
        def matrix(split, metric):
            return np.array([[r[metric] for r in case["rows"] if r["split"] == split] for case in cases])
        val = matrix("validation", "inflow_mae")
        test = matrix("test", "inflow_mae")
        rmse, wape = (matrix("test", k) for k in ("inflow_rmse", "inflow_wape"))
        for i, f in enumerate((*FREQ, "四频等权均值")):
            epoch = cases[i]["selection"][PRIMARY]["epoch"]+1 if i < 4 else "—"
            v, t, r, w = (m[i] if i < 4 else m.mean(0) for m in (val, test, rmse, wape))
            lines.append(f"| {f} | {epoch} | {v.mean():.6f} | {t.mean():.6f} ± {t.std(ddof=1):.6f} "
                         f"| {r.mean():.6f} | {w.mean():.5f}% |")
        lines.append("")
        means, sd = test.mean(1), test.std(1, ddof=1)
        best, worst = means.argmin(), means.argmax()
        notes.append(f"{title} 的最低和最高测试流入 MAE 分别出现在 {list(FREQ)[best]} 和 {list(FREQ)[worst]}，"
                     f"相差 {np.ptp(means):.6f}。前者在 {np.sum(test.argmin(0)==best)}/5 个采样上最低。"
                     f"采样标准差范围为 {sd.min():.6f}–{sd.max():.6f}，{list(FREQ)[sd.argmax()]} 波动最大。")
        if key == BANDS[0]:
            low = test
        else:
            notes.append(f"上界从 15% 提至 35% 后，四频平均测试 MAE 变化 {test.mean()-low.mean():+.6f}，"
                         f"配对四频均值的采样标准差变化 {test.mean(0).std(ddof=1)-low.mean(0).std(ddof=1):+.6f}。"
                         f"按表中频率顺序，各频 MAE 变化为 {'、'.join(f'{x:+.6f}' for x in (test-low).mean(1))}。")
    lines += ["## 结果解读", "", *[x+"\n" for x in notes],
              "流入和流出按辆/道路/5 分钟计，存量按辆/道路计。全网包含零流量点，保留负预测。"
              "每个采样分别计算绝对误差均值、均方误差平方根和 WAPE（绝对误差总和除以真值绝对值总和再乘 100%）。"
              "五采样等权，四频等权。末行先按同一采样号汇总四频，再对五个均值求样本标准差（ddof=1）。"
              "每组只初始化一次，标准差只反映评估车辆抽样变化。一个月和一个模型种子不足以推断其他月份或初始化的表现。",
              "", "## 设计和复核", "",
              f"批次 `{plan['batch']}`，分支 `{plan['branch']}`，起始实现 `{plan['code']}`。"
              f"GPU3 按物理卡独立训练，读取生产批次 `{plan['producer']}` 的 "
              f"`xuancheng26/training_data_3s/forecast_h1/base_h1/{plan['version']}/`。"
              "八套 independent_fcd_v1，原序 1,406 条道路，1,160 个数据集、采样和日期组合，共 320,160 窗。"
              "2023 年 4 月 1–21 日去掉 9 日训练，22–25 日验证，26–30 日测试。每采样分别 5,520、1,104、1,380 窗。",
              "", "每天 276 窗，从 0–11 → 12 到 275–286 → 287。原包第 s 行保留完整 12 片部分观测，"
              "直接读取已对齐的 H1 第 s 行。全量标签逐格等于同日 full_raw 第 s+12 片和原包第 s+1 行。"
              "六通道为流入、流出、期初和期末存量、平均速度及速度观测计数。按数据集冻结输入和共享目标尺度标准化。"
              "历史 TOD 和星期（周一为 0）各加入一次。三层时间和三层空间注意力、80 维自适应嵌入和混合投影直接输出下一片四态。",
              "", "模型、训练采样、时段计划和尺度拟合种子均为 42。各组从头拟合，Adam 初始学习率 0.001、"
              "权重衰减 0.0005，MultiStepLR 在 15、30、50 轮乘 0.1，批量 6，四态原量纲 Huber（δ=1），无裁剪。"
              "最多 300 轮，五采样四态验证 MAE 连续 20 轮无改善即停。主轮取已训练轮中五采样验证流入 MAE 最低的最早轮。"
              "下表轮次从 1 开始，原件从 0 开始。主权重重载并通过验证复核后才做测试。",
              "", "## 运行与选轮", "", "| 数据集 | 总轮 | 主轮 | 原生轮 | 拟合小时（含逐轮验证） | 终评秒 | 峰值显存 GiB | 停止原因 |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for ds, obj in results.items():
        s, t = obj["selection"], obj["evaluation"]
        lines.append(f"| {ds} | {s['epochs']} | {s[PRIMARY]['epoch']+1} | {s[NATIVE]['epoch']+1} | "
                     f"{t['fit_seconds']/3600:.3f} | {t['evaluation_seconds']:.1f} | {t['peak_allocated_bytes']/2**30:.3f} "
                     f"| {s['stop_reason']} |")
    worst = max(results.values(), key=lambda v: v["max_gap"])
    lines += ["", f"独立回读 40 份验证和 40 份测试预测，每份分别覆盖 1,552,224 和 1,940,280 个流入点。"
              f"逐日标签、日期、源行、种子、归一化、权重和两条选轮曲线均通过。float64 逐格复算与原生值的最大差异 "
              f"{worst['max_gap']:.9g}，位置 `{worst['dataset_id']}/{worst['gap_location']}`，阈值为严格小于 2e-5。",
              "", "## 各采样原量纲指标", "", "| 数据集 | 划分 | 采样 | 流入 MAE | 流入 RMSE | 流入 WAPE | 流出 MAE | 期初 MAE | 期末 MAE |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ds, obj in results.items():
        for r in obj["rows"]:
            lines.append(f"| {ds} | {r['split']} | {r['seed']} | {r['inflow_mae']:.6f} | {r['inflow_rmse']:.6f} "
                         f"| {r['inflow_wape']:.5f}% | {r['outflow_mae']:.6f} | {r['accumulation_start_mae']:.6f} "
                         f"| {r['accumulation_end_mae']:.6f} |")
    lines += ["", "## TimeE 同采样对照", ""]
    if pairs:
        lines += ["只列同版、同任务且已验收的交集。差值为 STAEformer 减 TimeE 的流入 MAE。TimeE 使用 100 轮、"
                  "训练/评估批量 16/32、AdamW、预热及余弦计划，监督投影后四态 MAE 加 0.5 倍投影前 MAE。"
                  "两者按同一五采样验证流入 MAE 选轮，训练规则不同。", "",
                  "| 数据集 | TimeE 运行 | 划分 | 采样 | STAEformer | TimeE | 差值 |",
                  "|---|---|---|---:|---:|---:|---:|"]
        for p in pairs:
            lines.append(f"| {p['dataset']} | {p['run']} | {p['split']} | {p['seed']} | {p['stae']:.6f} "
                         f"| {p['timee']:.6f} | {p['delta']:+.6f} |")
        lines += ["", *[f"- `{p['run']}` 的审计清单 `{p['receipt']['receipt']}`" for p in pairs
                        if p["split"] == "test" and p["seed"] == 42]]
    else:
        lines.append("汇总时未发现同一发布版本且有可核验终评原件的 TimeE H1 结果。")
    lines += ["", "## 异常与追溯", "", *(failures or ["本批无进程失败，未剔除采样。"]), "",
              "路径相对于 CPU2 正式输出根。每项训练保留全部权重、首批、历史、日志与逐采样预测。"
              "独立审计的 review.json 按预测文件摘要引用原件，含每格核验误差。"]
    for ds, obj in results.items():
        s = obj["selection"]
        lines += ["", f"### {ds}", "", f"- 运行 `{obj['run_id']}`，终评代码 `{obj['evaluation']['code']}`",
                  f"- 主权重 SHA-256 `{s[PRIMARY]['sha256']}`，原生权重 SHA-256 `{s[NATIVE]['sha256']}`",
                  f"- 训练 `{obj['training']['path']}`，清单 `{obj['training']['receipt']}`",
                  f"- 审计 `{audits[ds]['path']}`，清单 `{audits[ds]['receipt']}`"]
    return "\n".join(lines)+"\n"


def finish(plan, control):
    batch = plan["batch"]
    source = rt.task_dir(batch)/"summary"/GENERATION
    results, audits = {}, {}
    for cfg in plan["jobs"]:
        ds = cfg["dataset_id"]
        receipt = read(control/ds/"training.json")
        ar.verify(receipt)
        audits[ds] = read(control/ds/"audit.json")
        results[ds] = read(ar.verify(audits[ds])/"review.json")
        fields(results[ds], dict(training=receipt, dataset_id=ds, run_id=cfg["run_id"], data=cfg["forecast_data"]), ds)
    require(list(results) == h1.DATASETS and len({r["initialization"]["parameter_sha256"] for r in results.values()}) == 1,
            "initialization or matrix mismatch")
    for i in range(max(len(r["order"]) for r in results.values())):
        require(len({r["order"][i] for r in results.values() if len(r["order"]) > i}) == 1, ("shuffle", i))
    if not (source/"REPORT.md").exists():
        pairs = [pair for cfg in plan["jobs"] for pair in timee_pairs(cfg, results[cfg["dataset_id"]])]
        failures = []
        for path in sorted((control/"attempts").glob("*/launch.json")):
            entry = read(path)
            status = path.parent/"exit.json"
            exit_code = read(status)["exit"] if status.exists() else "中断"
            if exit_code not in (0, 75):
                failures.append(f"- {entry['dataset']} 的 {entry['stage']} 进程退出码 {exit_code}，"
                                f"代码 `{entry['code']}`，已按原运行身份恢复并验收。")
            for file in path.parent.iterdir():
                if file.is_file():
                    ar.atomic(source/"attempts"/path.parent.name/file.name, file.read_bytes())
        record(source/"summary.json", dict(plan=plan, results=results, audits=audits, pairs=pairs, failures=failures))
        table(source, [dict(dataset_id=ds, **r) for ds, obj in results.items() for r in obj["rows"]])
        ar.atomic(source/"REPORT.md", report(plan, results, audits, pairs, failures).encode())
    item = delivery.deliver(source, destination(batch), batch=batch, generation=GENERATION, module=MODULE,
                            runs=[cfg["result_rel"] for cfg in plan["jobs"]], reports=["REPORT.md"],
                            scope=f"{plan['version']} · 八组训练和审计通过，40 份验证和 40 份测试 · model/train/schedule/fit=42 · eval=42–46")
    require(delivery.accepted(item), "summary not accepted")
    for cfg in plan["jobs"]:
        ds = cfg["dataset_id"]
        training = update_index(cfg, "发布、归档和独立复算通过，十份预测", audit=audits[ds], report=True)
        require(delivery.accepted(training), ds)
    return dict(archive=item["archive"], reports=item["reports"], training=8, audits=8, validation=40, test=40)
