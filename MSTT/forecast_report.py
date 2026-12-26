"""Verify the locked native endpoints against the published H1 targets, with no new inference."""
from __future__ import annotations

import csv
import io

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
from experiment_archive import identifier, read, require, sha
from MSTT import run_contract as contract
from MSTT.data import base_h1 as h1
from MSTT.reconstruction.protocol import check_fields, immutable
from MSTT.time_tables import shapes

MODULE = "mstt_timee_forecast"
SPLITS = ("validation", "test")
CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def score(path, info, cfg, split, seed, weight, native):
    columns = ("window_start_slot", "history_end_slot", "target_slot", "sample_index", "day_index", "day_type", "y_raw")
    check_fields(read(path.with_suffix(".identity.json")), dict(run_id=cfg["run_id"], checkpoint_sha256=weight,
                 checkpoint_role="inflow", forecast_sha256=identifier(cfg["forecast_data"]), split=split,
                 seed=seed, sample_count=h1.COUNTS[split]), path)
    count = h1.COUNTS[split]
    with np.load(path) as z:
        pred, truth = z["pred_raw"], z["y_raw"]
        require(pred.shape == truth.shape == (count, 1, 1406, 4) and np.isfinite(pred).all(), path)
        values = {k: z[k] if k != "y_raw" else truth for k in columns}
        for row in info["rows"]:
            if row["seed"] != seed or row["split"] != split:
                continue
            day = h1.read_day(h1.root(info["version_id"]), info, row)
            indices = day["sample_index"]
            require(all(np.array_equal(v[indices], day[k]) for k, v in values.items()), (path, row["date"]))
        mean, std = np.asarray(info["target_scaler"], dtype=np.float32)
        require(np.allclose(z["y_pred_normalized"]*std + mean, pred, rtol=1e-6, atol=1e-5), path)
    diff = pred.astype(np.float64) - truth
    scores = {key+"_mae": float(np.abs(diff[..., i]).mean()) for i, key in enumerate(CHANNELS)}
    err = diff[..., 0]
    scores.update(inflow_rmse=float(np.sqrt(np.square(err).mean())),
                  inflow_wape=float(100*np.abs(err).sum()/np.abs(truth[..., 0]).sum(dtype=np.float64)))
    gaps = {k: abs(v-native[k]) for k, v in scores.items()}
    require(all(v < 2e-5 for v in gaps.values()) and native["sample_count"] == count
            and err.size == {"test": 1940280, "validation": 1552224}[split], (path, gaps))
    return dict(split=split, seed=seed, points=err.size, zero=int(np.count_nonzero(truth[..., 0] == 0)),
                **scores, native_inflow_mae=native["inflow_mae"], mae_gap=gaps["inflow_mae"],
                max_gap=max(gaps.values()), prediction_sha256=sha(path), checkpoint_sha256=weight)


def check_run(plan, job, receipt, dataset):
    run = ar.verify(receipt)
    require(run == dr.output_root()/job["result_rel"], run)
    status = contract.assess_run(run)
    require(status["phase"] == "complete", status)
    cfg = read(run/"resolved_config.json")
    check_fields(cfg, dict(**h1.MODE, run_id=job["run_id"], result_rel=job["result_rel"], batch_id=plan["batch"],
                 dataset_id=job["dataset_id"], forecast_data=dataset["binding"], experiment_id=h1.EXPERIMENT,
                 task="AllSpC2All", penetration=h1.KEYS[0], monitor_level=4), run)
    info = h1.manifest(cfg["forecast_data"])
    check_fields(read(run/"run_metadata.json"), dict(sample_counts=h1.COUNTS, status="completed"), run)
    require(read(run/"config_diff_vs_reference.json")["reference_sha256"] == plan["parent"], run)
    init, step = read(run/"forecast_init.json"), read(run/"time_first_step.json")
    check_fields(init, dict(parameter_count=699464, supervised_roads=1406, from_scratch=True,
                            identity_init_seed=42, model_seed=42), run)
    require(step["optimizer_step_completed"] and step["gpu_uuid"] == step["cuda_visible_devices"]
            and step["gpu_uuid"].startswith("GPU-") and step["calendar_sha256"] == info["calendar_sha"]
            and step["day_type_sha256"] == info["day_type_sha256"]
            and len(read(run/"first_batch.json")["records"]) == 16, run)
    for k, shape in shapes("tod_jointhour").items():
        entry = step["tables"][k]
        require(tuple(entry["shape"]) == shape and entry["requires_grad"] and entry["max_abs_update"] > 0, entry)
    history = contract.history_rows(run)
    require(len(history) == 100 and contract.continuous(history), run)
    for row in history:
        require(row["train_samples"] == 5520 and row["train_batches"] == 345
                and row["train_inflow_count"] == 5520*1406, run)
        h1.check_validation({str(s): {k: row[f"validation_seed_{s}_{k}"] for k in
                            ("inflow_mae", "objective_loss", "sample_count")} for s in h1.SEEDS}, row)
    selection = read(run/"forecast_selection.json")
    for name, field in ((contract.BEST, "selection_value"), (contract.LOSS, "val_objective_loss")):
        winner = min(history, key=lambda r: (r[field], r["epoch"]))
        payload = contract._torch_load(run/name)
        h1.check_checkpoint(payload, cfg)
        require(payload["epoch"] == winner["epoch"] == selection[name]["epoch"]
                and sha(run/name) == selection[name]["sha256"], name)
    weight = selection[contract.BEST]["sha256"]
    rows = []
    for split in SPLITS:
        report = read(run/f"{split}_sampling_metrics.json")
        for seed in h1.SEEDS:
            path = run/"predictions"/f"seed_{seed}"/f"{split}.npz"
            rows.append(score(path, info, cfg, split, seed, weight, report["per_seed"][str(seed)]))
        group = rows[-5:]
        native = [v["native_inflow_mae"] for v in group]
        require(report["sampling_seeds"] == h1.SEEDS and report["std_ddof"] == 1
                and abs(np.mean(native)-report["mean"]["inflow_mae"]) < 1e-12
                and abs(np.std(native, ddof=1)-report["std"]["inflow_mae"]) < 1e-12, split)
        if split == "validation":
            require(abs(np.mean(native)-selection[contract.BEST]["value"]) < 2e-5, run)
    return dict(job=job, selection=selection, training=receipt, rows=rows, stages=status["stages"],
                initialization=identifier(init["parameters"]), order=identifier([r["order_sha256"] for r in history]),
                data=cfg["forecast_data"], gpu=step["gpu_uuid"])


def table(source, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    ar.atomic(source/"scores.csv", stream.getvalue().encode())


def report(plan, checks, datasets, failures):
    def values(split, field="inflow_mae"):
        return np.array([[r[field] for r in checks[f]["rows"] if r["split"] == split] for f in h1.FREQUENCIES])

    val, test = values("validation"), values("test")
    rmse, wape = values("test", "inflow_rmse"), values("test", "inflow_wape")
    lines = ["# TimeE 单模型预测下一片全网流入", "",
             "| 5%–15% 波动间隔 | 主轮 | 验证流入 MAE | 测试流入 MAE ± 采样标准差 | 测试流入 RMSE | 测试流入 WAPE |",
             "|---|---:|---:|---:|---:|---:|"]
    for i, f in enumerate((*h1.FREQUENCIES, "四频等权")):
        epoch = str(checks[f]["selection"][contract.BEST]["epoch"]+1) if f in checks else "—"
        v, t, r, w = (a[i] if f in checks else a.mean(0) for a in (val, test, rmse, wape))
        lines.append(f"| {f} | {epoch} | {v.mean():.6f} | {t.mean():.6f} ± {t.std(ddof=1):.6f} "
                     f"| {r.mean():.6f} | {w.mean():.4f}% |")
    means = test.mean(1)
    best, worst = int(means.argmin()), int(means.argmax())
    wins = int((test.argmin(0) == best).sum())
    lines += ["", "轮次从 1 开始。MAE 和 RMSE 的单位是辆/道路/5 分钟。全网含零流量，WAPE 按绝对误差总和除以真值绝对值总和计算。",
              "每频先等权平均五个车辆采样，四频再等权平均。标准差用 ddof=1，末行先按同一采样号对四频求均值。只反映评估时车辆抽样波动，模型只各训练一次。",
              "", f"测试均值最低的是 {h1.FREQUENCIES[best]}，最高的是 {h1.FREQUENCIES[worst]}，"
              f"相差 {means[worst]-means[best]:.6f}。前者在 {wins}/5 个采样中误差最低。"
              f"四频各自的五采样极差为 {'、'.join(f'{v:.6f}' for v in np.ptp(test, axis=1))}，顺序同首表。"]
    for title, data in (("测试", test), ("验证", val)):
        lines += ["", f"## {title}流入 MAE", "", "| 波动间隔 | 42 | 43 | 44 | 45 | 46 |", "|---|---:|---:|---:|---:|---:|"]
        for f, row in zip(h1.FREQUENCIES, data):
            lines.append(f"| {f} | " + " | ".join(f"{x:.6f}" for x in row) + " |")
    lines += ["", "## 其余三态的五采样平均 MAE", "",
              "| 波动间隔 | 划分 | 流出 | 期初存量 | 期末存量 |", "|---|---|---:|---:|---:|"]
    for f, result in checks.items():
        for split in SPLITS:
            other = [np.mean([r[c+"_mae"] for r in result["rows"] if r["split"] == split]) for c in CHANNELS[1:]]
            lines.append(f"| {f} | {split} | " + " | ".join(f"{x:.6f}" for x in other) + " |")
    rows = [row for result in checks.values() for row in result["rows"]]
    lines += ["", "## 数据、选轮和复核", "",
              f"批次 `{plan['batch']}`，实现起点 `{plan['code']}`。GPU4 完成 CPU 备数、挂载回读、训练和复核。CPU2 存放数据、临时原件和正式归档。",
              f"数据位于 `xuancheng26/training_data_3s/forecast_h1/base_h1/{plan['version']}/`。"
              f"共 {len(datasets)} 套，{sum(d['combinations'] for d in datasets.values()):,} 个数据集、采样与日期组合，"
              f"{sum(d['windows'] for d in datasets.values()):,} 个逻辑窗口。逐日双源标签最大绝对差 {max(d['label_max'] for d in datasets.values()):g}，"
              "无缺失、重复或越界。5%–35% 仅备数，未训练或评分。",
              "数据来自 independent_fcd_v1，沿用 1,406 路原序和训练期冻结的 scaler。4 月 1–21 日去掉 9 日训练，22–25 日验证，26–30 日测试。"
              "各采样依次为 5,520、1,104、1,380 窗。每日 0–11 预测 12，直到 275–286 预测 287。"
              "聚合始终为 5 分钟，频率仅控制渗透率变化。每采样流入验证点 1,552,224 个，测试点 1,940,280 个。",
              "", "AllSpC2All 用历史 12 片部分四态、平均速度和计数直接预测下一片全量四态。"
              "TimeE 沿用 TOD8、调休标签 JointHour8、Value32、NID16、Adaptive32、单层共享 TSF 和动态投影，共 699,464 个参数。"
              "模型、训练车辆、日程和拟合采样种子各为 42。100 轮，批量 16/32，AdamW 和父配置预热、余弦计划。"
              "全路损失为物理四态投影后 MAE 加 0.5 倍投影前 MAE。未使用重建权重、专家、融合或额外后处理。"
              "重建与预测的可见信息不同，本次仅比较四个频率。",
              "", "主权重取五采样验证投影后流入 MAE 最低的最早轮，副权重按同次验证的训练目标选轮。锁定后才测试。"
              "主表逐采样从主权重归档的 pred_raw 和 y_raw 第 0 通道以 float64 复算。"
              f"验证和测试共 {len(rows)} 格，与原生流入 MAE 最大绝对偏差 {max(r['mae_gap'] for r in rows):.3g}。"
              "原生按批以 float32 计算误差并分块求和，复核在相同归档上提高归约精度。", "",
              "| 频率 | 副轮 | 运行号 | 主权重 SHA-256 |", "|---|---:|---|---|"]
    for f, v in checks.items():
        lines.append(f"| {f} | {v['selection'][contract.LOSS]['epoch']+1} | `{v['job']['run_id']}` "
                     f"| `{v['selection'][contract.BEST]['sha256']}` |")
    lines += ["", "## 运行记录", "", *failures] if failures else ["", "本批无工作进程失败，未剔除采样结果。"]
    return "\n".join(lines)+"\n"


def deliver(plan, control, work, datasets):
    batch = plan["batch"]
    destination = dr.code_root()/"analysis"/MODULE/"report"/batch/"v1"
    checks, receipts = {}, {}
    for f in h1.FREQUENCIES:
        job = plan["jobs"][f]
        check = check_run(plan, job, read(control/"published"/(f+".json")), datasets[job["dataset_id"]])
        checks[f] = check
        source = work/"accuracy"/f
        immutable(source/"review.json", check)
        table(source, check["rows"])
        item = delivery.deliver(source, destination, batch=batch, generation="v1", module=MODULE+"_"+f,
                                runs=[job["result_rel"]], reports=[], scope=f"{f} · 主副选轮、监控、验证和测试各五采样通过")
        receipts[f] = item["archive"]
        print("accuracy verified", f, receipts[f], flush=True)
    require(len({v["initialization"] for v in checks.values()}) == len({v["order"] for v in checks.values()}) == 1,
            "frequency runs diverged in initialization or training order")
    source = work/"accuracy"/"all"
    immutable(source/"summary.json", dict(plan=plan, datasets=datasets, checks=checks, receipts=receipts))
    table(source, [dict(frequency=f, **r) for f, v in checks.items() for r in v["rows"]])
    failures = []
    for path in sorted((control/"attempts").iterdir()):
        start = read(path/"launch.json")
        end = read(path/"exit.json") if (path/"exit.json").exists() else {"exit": None}
        if end["exit"] != 0:
            failures.append(f"- {start['stage']} {start['frequency']}，代码 `{start['code']}`，退出码 {end['exit']}。"
                            f"保留日志 `{start['log']}`。恢复沿用原批次。")
        for file in path.glob("*.json"):
            immutable(source/"attempts"/path.name/file.name, read(file))
        log = work/"logs"/start["log"]
        if log.exists():
            ar.atomic(source/"logs"/log.name, log.read_bytes())
    ar.atomic(source/"REPORT.md", report(plan, checks, datasets, failures).encode())
    item = delivery.deliver(source, destination, batch=batch, generation="v1", module=MODULE,
                            runs=[j["result_rel"] for j in plan["jobs"].values()], reports=["REPORT.md"],
                            scope="四频 TimeE 直接 H1，主模型验证 20 格、测试 20 格，四项训练和八套数据已核验")
    return dict(archive=item["archive"], reports=item["reports"], reviews=receipts)
