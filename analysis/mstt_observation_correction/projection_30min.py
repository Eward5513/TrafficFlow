"""Paired physical MAEs from primary archives. Only missing epoch-100 test scores need inference."""
import numpy as np
import torch

import experiment_archive as ar
import experiment_index as idx
from MSTT.config import STATE_CHANNELS
from MSTT.model.conservation import conservation_residual, project_conservation
from MSTT.projection_protocol import (AUDIT, BATCH, MODES, OPS, OUT, RATE, SEEDS, TASK,
                                      product, read, require, scored, write)
from MSTT.run_contract import history_rows
from MSTT.train import resolve_output_root
from MSTT.trainer import (TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches,
                          model_config, train_data_sha256)
from reimplementation.common.data.sampling_seeds import iter_sampling_loaders
from reimplementation.common.utils.checkpoint import load_checkpoint

POINTS = dict(validation=7789240, test=9736550)
PAIRS = ("AB", "BC", "BD", "CD")
ATOL = 1e-4


def check_run(run, job, data, train_sha):
    arm, cfg = job["arm"], job["config"]
    pin = product("D" if arm == "D" else "publish_"+arm)
    root = ar.verify(pin["archive"])
    require(root == OUT/job["relative_path"], root)
    saved, meta = read(root/"resolved_config.json"), read(root/"run_metadata.json")
    for k in ("dataset_id", "physical_definition_version", "experiment_id", "run_id", "time_layout",
              "train_sampling_seed", "model_seed", "evaluation_sampling_seeds", "schedule_sha256",
              "batch_size", "eval_batch_size", "amp", "allow_tf32", "epochs", "early_stop_patience",
              "learning_rate", "weight_decay", "lr_scheduler", "lr_min", "lr_warmup_epochs", "lr_warmup_init",
              "loss", "clip_grad_norm", "input_normalization_mode", "projection_supervision",
              "projection_raw_loss_weight", "projection_consistency_weight"):
        require(saved[k] == cfg[k], (arm, k))
    require(saved.get("projection_weights", "dynamic") == MODES[arm] and saved.get("count_projection", "E") == "E"
            and not saved.get("joint_obs_lower_bound") and saved["calendar_sha256"] == data["calendar_sha256"]
            and saved["task"] == TASK and saved["penetration"] == RATE and meta["status"] == "completed"
            and meta["split_manifest_sha256"] == data["split_manifest_sha256"]
            and meta["state_normalization_sha256"] == data["state_normalization_sha256"]
            and meta["data_file_sha256"] == train_sha and meta["did_not_use_test_for_selection"]
            and meta["effective_selection_metric"] == "val_inflow_mae", root)
    rows = history_rows(root)
    require([r["epoch"] for r in rows] == list(range(100)) and not meta["early_stopped"], arm)
    for r in rows:
        require(r["train_batches"] == 347 and r["selection_value"] == r["val_inflow_mae"]
                and r["val_objective_raw_weight"] == 0.5
                and abs(r["train_total_loss"] - r["train_supervised_mae"] - .5*r["train_raw_mae"]) < 2e-6
                and abs(r["val_objective_loss"] - r["val_objective_final"] - .5*r["val_objective_raw"]) < 2e-6,
                (arm, r["epoch"]))
        if arm == "A":
            require(r["train_supervised_mae"] == r["train_raw_mae"]
                    and r["val_objective_final"] == r["val_objective_raw"], r["epoch"])
    best = min(rows, key=lambda r:r["selection_value"])
    loss = min(rows, key=lambda r:r["val_objective_loss"])
    require(meta["best_epoch"] == best["epoch"] and (arm != "D" or best["epoch"] == 77)
            and pin["sha"] == ar.sha(root/"best_checkpoint.pt")
            and load_checkpoint(root/"best_by_loss_checkpoint.pt")["epoch"] == loss["epoch"], root)
    run.model_config = model_config(cfg, run.task)
    ck = load_checkpoint(root/"best_checkpoint.pt")
    require(ck["epoch"] == best["epoch"] and ck["selection_rule"] == "best_by_inflow"
            and ck["config"]["run_id"] == root.name and ck["graph_sha256"] == run.graph_info["graph_sha256"]
            and ck["data_file_sha256"] == train_sha, arm)
    assert_conservation_checkpoint(ck, cfg, normalization_sha256=data["state_normalization_sha256"])
    assert_model_checkpoint_matches(ck, run.model_config.to_dict())
    model = run.build_model()
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if arm != "A":
        for name, values in (("target_mean", run.mean_y), ("target_std", run.std_y)):
            require(np.array_equal(getattr(model.projection, name).cpu().numpy(), np.asarray(values, dtype="f4")), name)
    else:
        require(model.projection is None, arm)
    require(model.parameter_count() == meta["trainable_parameter_count"] == meta["parameter_count"], arm)
    info = dict(path=job["relative_path"], sha=pin["sha"], archive=pin["archive"], epoch=best["epoch"]+1,
                loss_epoch=loss["epoch"]+1, val=best["selection_value"], params=model.parameter_count(),
                tail=None, mode=MODES[arm])
    if arm == "D":
        return info
    init = read(root/"projection_init.json")
    require(init["mode"] == MODES[arm] and init["train_sha256"] == train_sha
            and init["schedule_sha256"] == saved["schedule_sha256"]
            and all(r["train_samples"] == 5540 for r in rows), arm)
    info.update(initialization=init["shared_sha256"], order=ar.identifier([r["sample_order_sha256"] for r in rows]),
                first_batch=read(root/"projection_first_batch.json"),
                rng=ar.identifier([(r["rng_start_sha256"],r["rng_end_sha256"]) for r in rows]))
    if arm == "C":
        theta = model.projection.logits.detach()
        require(init["logits"] == [0.]*4 and torch.isfinite(theta).all() and theta.count_nonzero(), "C unchanged")
        info.update(logits=theta.tolist(), weights=theta.softmax(-1).tolist())
    return info


@torch.no_grad()
def last_test(job, info):
    root = OUT/job["relative_path"]
    cfg = job["config"]
    ck = load_checkpoint(root/"last_checkpoint.pt")
    require(ck["epoch"] == 99 and ck["config"]["run_id"] == root.name, root)
    if 100 in (info["epoch"], info["loss_epoch"]):
        folder = root if info["epoch"] == 100 else root/"by_loss"
        result = read(folder/"test_sampling_metrics.json")
        method = "saved"
    else:
        run = TaskRun(cfg, task=TASK, rate=RATE, output_root=resolve_output_root(cfg), splits=("test",))
        assert_conservation_checkpoint(ck, cfg, normalization_sha256=run.package["state_normalization_sha256"])
        assert_model_checkpoint_matches(ck, run.model_config.to_dict())
        model = run.build_model()
        model.load_state_dict(ck["model_state_dict"], strict=True)
        _, packed = run.evaluate(model.eval().requires_grad_(False), "test")
        result = packed["sampling_metrics"]
        method = "frozen"
    require(result["sampling_seeds"] == SEEDS and result["mean"]["sample_count"] == 1385, root)
    return dict(sha=ar.sha(root/"last_checkpoint.pt"), val=ck["history"][-1]["val_inflow_mae"],
                test=result["mean"]["inflow_mae"], per_seed={s:m["inflow_mae"] for s,m in result["per_seed"].items()},
                method=method)


def read_seed(root, arm, info, split, seed, d, mean, std):
    path = root/"predictions"/f"seed_{seed}"/(split+".npz")
    side = read(path.with_suffix(".identity.json"))
    require(side["checkpoint_sha256"] == info["sha"] and side["checkpoint_role"] == "inflow"
            and side["run_id"] == root.name and side["split"] == split and side["seed"] == seed
            and side["sample_count"] == len(d), path)
    with np.load(path, allow_pickle=False) as a:
        for k in ("day_index", "window_start_slot", "target_slot"):
            require(np.array_equal(a[k].reshape(-1), getattr(d,k)), (path,k))
        require(np.array_equal(a["sample_index"].reshape(-1), np.arange(len(d)))
                and np.array_equal(a["y_raw"], d.y_raw), path)
        z, native = [torch.from_numpy(a[k][:,0]) for k in ("raw_pred_physical","pred_raw")]
        w = torch.from_numpy(a["correction_weights"][:,0]) if "correction_weights" in a else None
    require(z.shape == native.shape == (len(d),1406,4) and z.isfinite().all() and native.isfinite().all(), path)

    def projected(weights):
        y = project_conservation(z, weights)
        return ((y-mean)/std)*std+mean

    uniform = projected(torch.full_like(z,.25))
    stats = {}
    if arm == "A":
        require(w is None and torch.equal(native,z), path)
        replay = z
    else:
        require(w is not None and w.shape == z.shape and (w >= 0).all()
                and (w.sum(-1)-1).abs().max() < 1e-6, path)
        if arm == "B":
            require((w == .25).all(), path)
            replay = uniform
        else:
            if arm == "C":
                require(torch.equal(w, torch.tensor(info["weights"]).expand_as(w)), path)
            replay = projected(w)
        stats = dict(w_mean=w.double().mean((0,1)).tolist(), w_square=w.double().square().mean((0,1)).tolist())
    max_error = float((native-replay).abs().max())
    residual = conservation_residual(native.double()).abs()
    require(max_error <= ATOL and (arm == "A" or residual.max() <= ATOL), (path,max_error,residual.max()))
    y = torch.from_numpy(d.y_raw[:,0].copy()).double()
    err = (native.double()-y).abs()
    scores = dict(zip(STATE_CHANNELS, err.mean((0,1)).tolist()))
    scores.update(raw=float((z[...,0].double()-y[...,0]).abs().mean()),
                  uniform=float((uniform[...,0].double()-y[...,0]).abs().mean()), mae=float(err.mean()),
                  residual=float(residual.mean()), raw_residual=float(conservation_residual(z.double()).abs().mean()))
    ref = read(root/(split+"_sampling_metrics.json"))["per_seed"][str(seed)]
    for k in (*STATE_CHANNELS, "mae", "raw"):
        field = "mae" if k == "mae" else "raw_inflow_mae" if k == "raw" else k+"_mae"
        require(abs(ref[field]-scores[k]) < 1e-6, (path,k,ref[field],scores[k]))
    if arm == "B":
        require(abs(scores["uniform"]-scores["inflow"]) < 1e-7, path)
    return dict(metrics=scores, daily=err[...,0].reshape(-1,277,1406).mean((1,2)).tolist(),
                max_error=max_error, max_residual=float(residual.max()), points=residual.numel(), **stats)


def aggregate(rows):
    result = {k:float(np.mean([r["metrics"][k] for r in rows])) for k in rows[0]["metrics"]}
    seeds = [r["metrics"]["inflow"] for r in rows]
    result.update(seeds=seeds, sd=float(np.std(seeds,ddof=1)), points=sum(r["points"] for r in rows),
                  days=np.mean([r["daily"] for r in rows],axis=0).tolist(),
                  max_residual=max(r["max_residual"] for r in rows), max_error=max(r["max_error"] for r in rows))
    if "w_mean" in rows[0]:
        w = np.mean([r["w_mean"] for r in rows],axis=0)
        variance = np.mean([r["w_square"] for r in rows],axis=0)-w*w
        result.update(weights=w.tolist(), weight_sd=np.sqrt(variance.clip(min=0)).tolist())
    return result


def comparisons(models, split):
    metrics = {a:m[split] for a,m in models.items()}
    pairs = {}
    for left,right in PAIRS:
        x,y = metrics[left],metrics[right]
        delta = x["inflow"]-y["inflow"]
        detail = {k:(np.array(x[k])-y[k]).tolist() for k in ("days","seeds")}
        require(all(abs(np.mean(v)-delta) < 1e-10 for v in detail.values()), (left,right))
        pairs[left+right] = dict(delta=delta, relative=100*delta/x["inflow"],
                                 mean_relative=float(100*np.mean(np.array(detail["seeds"])/x["seeds"])), **detail)
    effects = {}
    for a,x in metrics.items():
        raw = metrics["A"]["raw"]-x["raw"]
        step = x["raw"]-x["inflow"]
        total = metrics["A"]["raw"]-x["inflow"]
        require(abs(raw+step-total) < 1e-12, a)
        effects[a] = dict(raw=raw, step=step, total=total, uniform_minus_native=x["uniform"]-x["inflow"])
    return dict(pairs=pairs, effects=effects)


def score(batch, attempt):
    data = batch["data"]
    jobs = dict(batch["jobs"], D=batch["reuse"])
    cfg = jobs["A"]["config"]
    run = TaskRun(cfg, task=TASK, rate=RATE, output_root=resolve_output_root(cfg), splits=tuple(POINTS))
    require(list(run.graph_info["node_ids"]) == data["edges"] and run.package["days"] == data["days"], "keys")
    train_sha = train_data_sha256(run.data_root, RATE, run.task, data["days"]["train"])
    models = {a:check_run(run, job, data, train_sha) for a,job in jobs.items()}
    for key in ("initialization","order","rng"):
        require(len({models[a][key] for a in "ABC"}) == 1, key)
    first = {a:models[a]["first_batch"] for a in "ABC"}
    require(first["A"]["raw"] == first["A"]["final"] == first["B"]["raw"]
            and first["B"] == first["C"], "first training batch")
    require(models["A"]["params"] == models["B"]["params"] == models["C"]["params"]-4
            == models["D"]["params"]-3364, "parameter counts")
    require(abs(models["D"]["val"]-2.1164903) < 1e-6, "D validation")
    mean,std = [torch.as_tensor(x,dtype=torch.float32) for x in data["scales"][-2:]]
    details, contrasts = {}, {}
    for split, count in POINTS.items():
        details[split] = {a:[] for a in jobs}
        for seed, loader in iter_sampling_loaders(run.loaders[split]):
            d = loader.dataset
            require(d.manifest["days"] == data["days"][split]
                    and np.array_equal(d.target_slot, np.tile(np.arange(11,288),len(data["days"][split])))
                    and np.array_equal(d.window_start_slot, d.target_slot-11), (split,seed))
            for a,m in models.items():
                details[split][a].append(read_seed(OUT/m["path"], a, m, split, seed, d, mean, std))
            print("paired", split, seed, len(d)*1406, flush=True)
        for a,m in models.items():
            x = m[split] = aggregate(details[split][a])
            require(x["points"] == count and (split != "validation" or abs(x["inflow"]-m["val"]) < 1e-6), a)
        contrasts[split] = comparisons(models,split)
    require(abs(models["D"]["test"]["raw"]-2.4463033) < 1e-6
            and abs(models["D"]["test"]["inflow"]-2.4433833) < 1e-6, "D test")
    for a in "ABC":
        models[a]["tail"] = last_test(jobs[a], models[a])
        print("last", a, models[a]["tail"], flush=True)
    folder = AUDIT / ("paired_"+attempt)
    folder.mkdir(parents=True)
    write(folder/"protocol.json", dict(batch=BATCH, head=idx.head(), plan=read(OPS/"batch.json"),
                                       seeds=SEEDS, train_sha=train_sha, time=idx.timestamp()))
    write(folder/"scores.json", details)
    write(folder/"models.json", models)
    write(folder/"contrasts.json", contrasts)
    write(folder/"QC.json", dict(status="passed", keys=["date","seed","target_slot","edge_id"],
                                 slots=[11,287], points=POINTS, atol=ATOL, matching=["initialization","order","rng"],
                                 max_replay=max(m[s]["max_error"] for m in models.values() for s in POINTS),
                                 max_projected_residual=max(models[a][s]["max_residual"] for a in "BCD" for s in POINTS)))
    (folder/"REPORT.md").write_text(report(models,contrasts), encoding="utf-8")
    write(folder/"manifest.json", ar.snapshot(folder))
    scored(batch, folder.name)
    return dict(generation=folder.name, manifest=ar.sha(folder/"manifest.json"))


def series(values, signed=False):
    return " / ".join(format(x, "+.6f" if signed else ".6f") for x in values)


def report(models, contrasts):
    test = contrasts["test"]
    pairs, effects = test["pairs"], test["effects"]
    labels = dict(A="无投影", B="均分", C="全局", D="动态 MLP")
    lines = ["# TimeE 守恒残差权重 · 30min 小试", "",
             "只改变残差分配。30min 是渗透率变化周期。每 5 分钟一片，12 片重建第 12 片，"
             "AllSpC2All，1,406 条路，零标签保留。四态单位为辆。A/B/C 从头训练 100 轮，每轮 347 步含尾批。"
             "模型与训练采样种子均为 42。D 只读复用 Temporal Mix E（上轮计数实验的 A）。",
             "", "## 1. 主权重结果", "",
             "按五次采样的原生验证流入 MAE 均值最小选轮，同分取早。轮次从 1 起。流入列为均值 ± 采样标准差。"
             "除验证流入外均为测试指标。残差列为绝对守恒残差均值。", "",
             "| 组别 | 主轮 | 参数 | 验证流入 | 测试流入 | 流出 | 期初 | 期末 | 四态均值 | 原始残差 | 最终残差 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,m in models.items():
        v,t = m["validation"],m["test"]
        lines.append(f'| {a} {labels[a]} | {m["epoch"]} | {m["params"]:,} | {v["inflow"]:.7f} ± {v["sd"]:.6f} | '
                     f'{t["inflow"]:.7f} ± {t["sd"]:.6f} | {t["outflow"]:.6f} | {t["accumulation_start"]:.6f} | '
                     f'{t["accumulation_end"]:.6f} | {t["mae"]:.6f} | {t["raw_residual"]:.6g} | {t["residual"]:.6g} |')
    c,d = models["C"],models["D"]["test"]
    worst = max(models[a][s]["max_residual"] for a in "BCD" for s in POINTS)
    lines += ["", "按流入、流出、期初、期末排列。A 无权重，B 各 0.25。"
              f'C 的四个 logits 从零更新为 {series(c["logits"])}，主轮比例为 **{series(c["weights"])}**。'
              f'D 测试权重逐点均值为 {series(d["weights"])}，总体标准差为 {series(d["weight_sd"])}。'
              f'B/C/D 在两个划分的最大绝对残差为 {worst:.6g}，均在 1e−4 容差内。',
              "", "第 100 轮原生流入 MAE（验证 / 测试，仅作同预算参照）为 " +
              "，".join(f'{a} {series([m["tail"]["val"],m["tail"]["test"]])}' for a,m in models.items() if m["tail"])
              + "。D 无可用末轮。", "", "## 2. 更换训练权重与仅更换投影", "",
              "各组固定主权重，均分与原生都从同一原始 Head 取值。下表为测试流入 MAE。"
              "训练差包含选轮影响。即时差只改变该权重下的读出。总差为两者之和，按未舍入值核对。", "",
              "| 组 | 原始 | 均分 | 原生 | A 原始 − 本组原始 | 本组原始 − 原生 | A 原始 − 本组原生 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a,m in models.items():
        t,e = m["test"],effects[a]
        lines.append(f'| {a} | {t["raw"]:.7f} | {t["uniform"]:.7f} | {t["inflow"]:.7f} | '
                     f'{e["raw"]:+.7f} | {e["step"]:+.7f} | {e["total"]:+.7f} |')
    lines += ["", f'D 同一主权重下，均分减动态为 {effects["D"]["uniform_minus_native"]:+.7f}。'
              "A 的原始与原生逐点相同，B 的均分与原生一致。损失为原生四态 MAE 加 0.5 倍原始四态 MAE，"
              "A 等于 1.5 倍原始四态 MAE。选轮流入 MAE 不乘系数。", "",
              "## 3. 配对稳定性", "",
              "差值均为前者减后者，正值表示后者误差更低。相对变化取五个采样分别除以前者 MAE 后的均值。"
              "验证为 2023 年 4 月 22–25 日，测试为 26–30 日。逐日差在五个采样上平均，逐采样差在测试日上平均。", "",
              "| 配对 | 验证差 | 测试差 | 测试相对变化 | 测试逐日差 26–30 日 | 测试逐采样差 42–46 |",
              "|---|---:|---:|---:|---|---|"]
    for k,p in pairs.items():
        v = contrasts["validation"]["pairs"][k]
        lines.append(f'| {k[0]}−{k[1]} | {v["delta"]:+.7f} | {p["delta"]:+.7f} | {p["mean_relative"]:+.4f}% | '
                     f'{series(p["days"],True)} | {series(p["seeds"],True)} |')
    lines += ["", "各采样流入 MAE 按 42–46 排列，每组只训练一次。", ""]
    for a,m in models.items():
        lines.append(f'- {a} 验证 {series(m["validation"]["seeds"])}，测试 {series(m["test"]["seeds"])}。')
    lines += ["", "## 判断与限制", ""]
    for k,label in zip(PAIRS, ("均分相对无投影","全局相对均分","动态相对均分","动态相对全局")):
        p = pairs[k]
        delta = p["delta"]
        val = contrasts["validation"]["pairs"][k]["delta"]
        verb = "降低" if delta > 0 else "增加" if delta < 0 else "持平"
        direction = "验证同向" if val*delta > 0 else "验证未同向"
        lines.append(f'- {label}的测试流入 MAE {verb} {abs(delta):.7f}，{direction}。'
                     f'{k[1]} 在 {sum(d>0 for d in p["days"])}/5 个测试日、'
                     f'{sum(d>0 for d in p["seeds"])}/5 个评估采样上低于 {k[0]}。')
    gap, total = pairs["BD"]["delta"],effects["D"]["total"]
    if total > 1e-6 and 0 < gap < total:
        lines.append(f'- 动态超过均分的部分占 A 到 D 测试总改善的 {100*gap/total:.2f}%。')
    else:
        lines.append(f'- A 到 D 的测试改善为 {total:+.7f}，B 到 D 为 {gap:+.7f}，仅比较绝对差。')
    raw_gap = models["D"]["test"]["raw"] - c["test"]["raw"]
    step_gap = effects["D"]["step"] - effects["C"]["step"]
    lines += ["", "按主轮分解测试流入误差，A 到 B 的原始输出改善为 "
              f'{effects["B"]["raw"]:+.7f}，B 最后一步均分的改善为 {effects["B"]["step"]:+.7f}。'
              f'直接对 A 的输出均分，误差变化为 {effects["A"]["uniform_minus_native"]:+.7f}。'
              f'B 到 C 的原始输出改善为 {effects["C"]["raw"]-effects["B"]["raw"]:+.7f}。'
              f'固定第 100 轮时，测试 B−C 为 {models["B"]["tail"]["test"]-c["tail"]["test"]:+.7f}，'
              "主轮差值包含选轮影响。", "",
              f'D 的原始流入 MAE 比 C {"高" if raw_gap>0 else "低"} {abs(raw_gap):.7f}，'
              f'最后一步投影带来的改善比 C {"多" if step_gap>0 else "少"} {abs(step_gap):.7f}。'
              "这解释了两组原生结果的差异。只换读出规则的比较见第二节固定 D 主权重的结果。"]
    keep = gap > 0 and pairs["CD"]["delta"] > 0 and all(
        contrasts["validation"]["pairs"][k]["delta"] > 0 for k in ("BD","CD"))
    lines += ["", ("两个划分中动态均优于两种简单权重，本次观察支持保留动态 MLP。" if keep else
                   "两个划分未同时显示动态 MLP 优于两种简单权重，本次观察不足以支持优先保留动态 MLP。")
              + "单一周期、单一模型种子，五次采样共享训练。没有阻断梯度组，无法归因到某条反传路径。"
              "这里不作等效性或跨频推断，测试读数只用于描述。", "", "## 来源和核对", "",
              "按日期、采样、槽 11–287、字符串道路顺序及真值逐点配对，每组验证 7,789,240 点，测试 9,736,550 点。"
              "A/B/C 公共初值、每轮样本顺序与随机状态摘要一致。B/C 首批投影和损失相同。D 核对了可追溯的配置、数据、权重与预测，"
              "未假设历史随机流一致。原件中 models.json、scores.json、contrasts.json 和 QC.json 保留分项读数与核对结果。", ""]
    for a,m in models.items():
        lines.append(f'- {a} `{m["path"]}`，主权重 `{m["sha"]}`，回执 `{m["archive"]["receipt"]}`。')
    return "\n".join(lines)+"\n"


def review():
    """Refresh the reviewed narrative only. Keep the sealed scores and draft immutable."""
    from pathlib import Path
    import socket
    import experiment_delivery as delivery
    import task_runtime as runtime
    from MSTT.afr_runtime import guard_writes
    from MSTT.projection_protocol import BRANCH, DOCS, ROOT

    require(socket.gethostname() == "gpu4" and ROOT == Path.cwd() and idx.ref() == BRANCH, ROOT)
    guard_writes()
    with ar.locked(runtime.scheduler_dir(BATCH)/"controller.lock"):
        status = read(OPS/"status.json")
        require(status["batch"] == BATCH and status["finished"] and not status["failed"]
                and not status["active"] and not status["waiting"] and read(OPS/"exit.json")["exit_code"] == 0,
                "incomplete batch")
        delivered = product("deliver")
        source = ar.verify(delivered["archive"])
        require(source == AUDIT/product("score")["generation"] and read(source/"QC.json")["status"] == "passed",
                source)
        item = read(ar.safe(idx.control(), delivered["index"]+".json"))
        name = str((DOCS/source.name/"REPORT.md").relative_to(ROOT))
        require(item["archive"] == delivered["archive"] and item["batch"] == BATCH
                and set(delivered["reports"]) == {name} and delivery.accepted(item), name)
        models = read(source/"models.json")
        body = delivery.public(report(models, read(source/"contrasts.json")))
        # Keep the official handoff and the original generation's code attribution.
        _, sep, footer = (ROOT/name).read_text(encoding="utf-8").partition("\n\n## 归档交接\n")
        require(sep and item["archive"]["receipt"] in footer, name)
        payload = (body + sep + footer).encode()
        require(item["reports"] == delivered["reports"] or (ROOT/name).read_bytes() == payload,
                "unexpected previous review")
        idx.update(item, {name:payload})
        for model in models.values():
            rec = delivery.training_event(model["path"], BATCH)
            require(rec["archive"] == model["archive"] and rec["reports"] in (delivered["reports"],item["reports"]),
                    model["path"])
            rec["reports"] = item["reports"]
            idx.update(rec)
            require(delivery.accepted(rec), model["path"])
        require(delivery.accepted(item), name)
        write(OPS/"review.json", dict(batch=BATCH, archive=item["archive"], index=item["key"],
                                      reports=item["reports"], draft=delivered["reports"], code=idx.head()))
        print("Reviewed", item["reports"], flush=True)


if __name__ == "__main__":
    review()
