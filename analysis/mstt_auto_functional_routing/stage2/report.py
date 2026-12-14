"""CPU-only acceptance, aligned comparisons and review delivery."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from data_root import code_root, output_root
from MSTT.data.afr_stack import WINDOWS, read_day
from reimplementation.common.metrics.traffic_metrics import traffic_metrics
from ..oracle_learnability import evidence, samples
from ..oracle_learnability.delivery import PART, deliver, verify_archive
from ..oracle_learnability.expert_function.design import BRANCH, git
from ..oracle_learnability.frozen.store import checked, ref
from ..oracle_learnability.protocol import (FREQ, N, SEEDS, SIZE, digest, read, require, sha, table, write)
from .design import KEYS, config_for, paths
from .stages import STAGES, accepted

METRICS = ("mae", "rmse", "wape")


def score(pred, truth):
    require(pred.shape == truth.shape and np.isfinite(pred).all(), "prediction shape or finite values")
    m = traffic_metrics(pred, truth, clip_negative=False)
    return dict(rows=truth.size, **{k: m[k] for k in METRICS})


@lru_cache(maxsize=4)
def timee_source(frequency):
    info, catalog = evidence.catalog()
    item = catalog["Base_"+frequency]
    return info, item, evidence.verify(item, info)


def timee(package, split, seed, days):
    job = package["job"]
    info, item, proof = timee_source(job["frequency"])
    require(item["job"]["dataset"] == job["dataset_id"] and info["nodes"] == package["nodes"]
            and info["dates"][split] == [d["date"] for d in days], "TimeE alignment")
    parts = [p for p in proof["artifacts"] if p["split"] == split and p["seed"] == seed]
    x = samples.read_seed(Path(item["audit"]), parts, info["dates"][split], info, item["job"]["group"])
    samples.replay(x, item, split, seed, info["dates"][split])
    for i, d in enumerate(days):
        idx = slice(i*SIZE, (i+1)*SIZE)
        require(samples.array_sha(x["y"][idx]) == d["target"] and samples.array_sha(x["x"][idx]) == d["observed"],
                "TimeE target/observed "+d["block"])
    return x["final"][:, 0, 0].reshape(len(days), 277, N)[:, 11:], dict(
        run_id=item["job"]["run_id"], checkpoint=item["job"]["expected_sha"], audit=proof["audit_sha"])


def check_run(job, done):
    key = job["key"]
    require(set(done) == set(STAGES), key)
    run = output_root()/job["result_rel"]
    require(accepted(run, job, done, audit=True) == done["finish"], key)
    archive = read(checked(done["archive"]))
    require(archive["official"] == str(run) and archive["files"] == {
        str(p.relative_to(run)): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(run.rglob("*")) if p.is_file()}, "CPU2 file inventory "+key)
    manifest = checked(done["prepare"])
    package = read(manifest)
    test = read(checked(done["test_data"]))
    source = read(checked(package["source"]))
    cfg = read(run/"resolved_config.json")
    init = read(run/"initialization.json")
    meta = read(run/"run_metadata.json")
    with (run/"monitoring/health.jsonl").open(encoding="utf-8") as file:
        health = [json.loads(line) for line in file if line.strip()]
    require([r["epoch_index"] for r in health] == list(range(100)) and all(
        r["run_id"] == job["run_id"] and r["train_samples"] == r["val_windows"] == 5320
        and r["val_seed_count"] == 5 and r["optimizer_updates"] == r["grad_norm_finite_count"] == 333
        for r in health), "epoch monitoring "+key)
    expected = config_for(job, package, manifest)
    for k in ("value_embedding_mode", "conservation_mode", "functional_routing", "d_model", "time_layout",
              "num_layers", "num_heads", "ffn_hidden_dim", "input_window", "use_qk_norm", "use_rope",
              "batch_size", "eval_batch_size", "learning_rate", "weight_decay", "lr_scheduler", "epochs",
              "lr_warmup_epochs", "lr_warmup_init", "lr_min", "clip_grad_norm", "amp", "allow_tf32",
              "early_stop_patience", "monitor_enabled", "loss", "input_normalization_sha256"):
        require(cfg[k] == expected[k], k)
    require(package["job"] == test["job"] == job and source["key"] == key
            and source["checkpoint"] == package["checkpoint_sha"] == test["checkpoint_sha"]
            and test["selection"] == done["fit"] and test["package_sha"] == digest(package)
            and cfg["input_channels"] == 3 and cfg["output_channels"] == 1
            and meta["parameter_count"] == init["total"] == meta["trainable_parameter_count"]
            and meta["best_epoch"] == done["fit"]["inflow"]["epoch"]
            and meta["epochs_in_history"] == 100 and not meta["early_stopped"]
            and len(package["days"]) == 40 and len(test["days"]) == 25, key)
    for row, anchor in zip(package["days"]+test["days"], source["days"], strict=True):
        require(all(row[k] == anchor[k] for k in ("block", "target", "observed", "sequence", "physical", "origin")),
                row["block"])
    scale = package["scaler"]
    scaler_file = manifest.parent/"scaler.json"
    require(sha(scaler_file) == package["scaler_sha256"] == test["scaler_sha256"]
            and read(scaler_file) == scale, scaler_file)
    # Recompute from each unique physical slot, independently of the overlapping loader.
    train = [row for row in package["days"] if row["split"] == "train"]
    require([d["date"] for d in train] == package["dates"]["train"] and all(d["seed"] == 42 for d in train), key)
    values = np.concatenate([read_day(manifest.parent, d)[0].reshape(-1, 3) for d in train])
    require(len(values) == scale["count_per_channel"] == 20*SIZE
            and np.allclose(values.mean(0, dtype=np.float64), scale["mean"], rtol=1e-10)
            and np.allclose(values.std(0, dtype=np.float64), scale["std"], rtol=1e-10), "training scaler "+key)
    return run, package, test, source, cfg, init, archive


def predictions(run, split, seed, days, package, lock):
    path = run/"predictions"/f"seed_{seed}"/(split+".npz")
    side = read(path.with_suffix(".identity.json"))
    require(side["seed"] == seed and side["split"] == split and side["sample_count"] == len(days)*WINDOWS
            and side["run_id"] == package["job"]["run_id"] and side["checkpoint_sha256"] == lock["inflow"]["sha256"]
            and side["stack_sha256"] == lock["package"] and side["checkpoint_role"] == "inflow"
            and side["training_seal_sha256"] == lock["seal"], path)
    count = len(days)*WINDOWS
    with np.load(path, allow_pickle=False) as data:
        require(data["nodes"].tolist() == package["nodes"]
                and np.array_equal(data["sample_index"], np.arange(count))
                and np.array_equal(data["target_slot"], np.tile(np.arange(22, 288), len(days)))
                and np.array_equal(data["window_start_slot"], np.tile(np.arange(11, 277), len(days))), path)
        for k, field in (("dates", "date"), ("day_index", "weekday"), ("day_type", "day_type")):
            require(np.array_equal(data[k], np.repeat([row[field] for row in days], WINDOWS)), k)
        p, y = data["pred_raw"], data["y_raw"]
        require(p.shape == y.shape == (count, 1, N, 1), path)
        return p.reshape(len(days), WINDOWS, N), y.reshape(len(days), WINDOWS, N)


def paired(run, done, package, test, source, gaps, controls, tick):
    key = package["job"]["key"]
    constants = source["constants"]
    fixed, w = constants["fixed"], constants["blend"]
    require(fixed in (0, 1) and 0 <= w <= 1, key)
    rows = []
    for split, stage, doc in (("validation", "prepare", package), ("test", "test_data", test)):
        folder = Path(done[stage]["path"]).parent
        official = read(run/(split+"_sampling_metrics.json"))
        for k in METRICS:
            values = [official["per_seed"][str(s)][k] for s in SEEDS]
            require(np.isclose(official["mean"][k], np.mean(values))
                    and np.isclose(official["std"][k], np.std(values, ddof=1)), split+" "+k)
        for seed in SEEDS:
            label = f"{key}/{split}/{seed}"
            tick(label)
            days = [d for d in doc["days"] if d["split"] == split and d["seed"] == seed]
            require([d["date"] for d in days] == package["dates"][split], label)
            pred, truth = predictions(run, split, seed, days, package, done["fit"])
            candidates = defaultdict(list)
            for i, day in enumerate(days):
                z, y = read_day(folder, day)
                require(np.array_equal(truth[i], y[11:, :, 0]), day["block"])
                a, b = z[11:, :, 1:].astype(float).transpose(2, 0, 1)
                route = folder/"comparison"/(day["block"]+".npy")
                require(sha(route) == day["router_sha"], route)
                bits = np.load(route, allow_pickle=False)[11:]
                require(bits.shape == a.shape and np.isin(bits, (0, 1)).all(), route)
                candidates["fixed"].append((a, b)[fixed])
                candidates["router"].append(np.where(bits, b, a))
                candidates["blend"].append((1-w)*a+w*b)
                candidates["oracle_inflow"].append(np.where(abs(a-truth[i]) <= abs(b-truth[i]), a, b))
            try:
                baseline, identity = timee(package, split, seed, days)
                candidates["TimeE"] = baseline
                controls[label] = identity
            except Exception as exc:
                gaps[label] = repr(exc)
            candidates["stack"] = pred
            for method, values in candidates.items():
                values = np.asarray(values)
                for i, date in [(-1, "pooled"), *enumerate(d["date"] for d in days)]:
                    result = score(values, truth) if i == -1 else score(values[i], truth[i])
                    if method == "stack" and i == -1:
                        original = official["per_seed"][str(seed)]
                        require(original["sample_count"] == WINDOWS*len(days) and all(
                            np.isclose(result[k], original[k], atol=1e-8, rtol=1e-8) for k in METRICS), label)
                        if split == "validation":
                            best = read(run/"training_history.json")[done["fit"]["inflow"]["epoch"]]
                            require(np.isclose(result["mae"], best[f"validation_seed_{seed}_mae"],
                                               rtol=1e-5, atol=1e-5), label)
                    rows.append(dict(key=key, split=split, seed=seed, date=date, method=method, **result))
    return rows


def summarize(rows, models):
    groups, stack = defaultdict(list), {}
    for r in rows:
        identity = (r["key"], r["split"], r["seed"], r["date"])
        if r["method"] == "stack":
            stack[identity] = r
        if r["date"] == "pooled":
            groups[(r["key"], r["split"], r["method"])].append(r)
    for r in rows:
        match = stack[r["key"], r["split"], r["seed"], r["date"]]
        for k in METRICS:
            r["stack_minus_method_"+k] = match[k]-r[k]
    result = []
    for (key, split, method), seeds in groups.items():
        if [r["seed"] for r in seeds] != list(SEEDS):
            require(method == "TimeE", "incomplete draws")
            continue
        row = dict(key=key, split=split, method=method, rows=sum(r["rows"] for r in seeds),
                   epoch=models[key]["epoch"], parameters=models[key]["initialization"]["total"])
        for k in METRICS:
            values = [r[k] for r in seeds]
            row[k] = float(np.mean(values))
            row[k+"_std"] = float(np.std(values, ddof=1))
        result.append(row)
    return result


def narrative(summary, qc, sources):
    lines = ["# 双专家离线特征与第二阶段流入回归", "",
             f"完成验收 {qc['verified']}/8。状态 {qc['status']}。缺口见 BLOCKERS.md。", "",
             "五次观测采样等权均值 ± 样本标准差，WAPE 为百分数。轮次从 1 起，支持数合计五个采样。",
             "每个采样先合并所有道路和日期再计算指标。零真值参与 MAE 和 RMSE，WAPE 分母为真值绝对值之和。",
             "", "|频率|组别|侧|最佳轮|参数|道路目标|MAE|RMSE|WAPE %|",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(r, k):
        return f"{r[k]:.6f} ± {r[k+'_std']:.6f}"
    for r in summary:
        if r["method"] == "stack":
            g, f = r["key"].split("_")
            lines.append(f"|{f}|Stack-{g}|{r['split']}|{r['epoch']}|{r['parameters']}|{r['rows']}|"
                         + "|".join(fmt(r, k) for k in METRICS)+"|")
    lines += ["", "## 同支持集对照", "", "各列是流入 MAE。逐采样、逐日期的三项指标与差值见 paired_by_*.csv。",
              "对照使用原验证锁定的固定专家和融合权重。缺少严格配对证据时留空。",
              "同频初始化与支持集一致的两组另列 stack_c_minus_e.csv。差值为 Stack-C 减 Stack-E，负值表示 C 误差较低。", "",
              "|对象|侧|固定编号|专家 1 权重|Stack|固定|原路由|融合|流入 Oracle|TimeE|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in KEYS:
        for split in ("validation", "test"):
            v = {r["method"]: fmt(r, "mae") for r in summary if (r["key"], r["split"]) == (key, split)}
            if v:
                c = sources[key]["constants"]
                lines.append(f"|{key}|{split}|{c['fixed']}|{c['blend']}|"+
                             "|".join(v.get(m, "") for m in ("stack", "fixed", "router", "blend", "oracle_inflow", "TimeE"))+"|")
    lines += ["", "## 解释范围", "",
              "每天按原日期、采样、字符串道路和 slot 22–287 配对。277 个特征时刻生成 266 个同日窗口，首窗为 11–22。",
              "输入顺序为观测流入、专家 0 和专家 1 的投影后物理流入。三个通道只用训练采样 42 的日序列拟合 z-score，"
              "每时刻只计一次，含零。标签沿用共享流入 scaler。自由回归可超出两候选区间，Oracle 仅为硬选择参照。",
              "结果描述这一套衍生特征与回归器的实际效果。第一阶段利用额外观测变量，串联后原观测有效历史为 23 步，"
              "TimeE 和单阶段基线为 12 步。没有等结构仅观测、等感受野或普通非竞争预测特征对照，不能单独归因于竞争学习。",
              "第一阶段训练日为样本内预测，验证与测试为样本外预测，原验证集已用于选权重。未做 OOF，"
              "仍可能有训练预测分布偏移。测试集曾被研究，五次采样共享同一个模型种子，不能据此证明跨训练种子稳定性。"]
    return "\n".join(lines)


def report(identity, done, errors, folder, tick, commit_results):
    models, sources, packages, controls, gaps, rows = {}, {}, {}, {}, {}, []
    summaries, contrasts, archives = [], [], {}
    for key in KEYS:
        if key in errors:
            continue
        try:
            job = identity["plan"]["jobs"][key]
            stages = done[key]
            run, package, test, source, cfg, init, archive = check_run(job, stages)
            measurements = paired(run, stages, package, test, source, gaps, controls, tick)
            models[key] = dict(initialization=init, resolved=cfg, epoch=stages["fit"]["inflow"]["epoch"]+1)
            packages[key] = dict(train_validation=package, test=test)
            sources[key] = source
            archives[key] = archive
            rows.extend(measurements)
            summaries.extend(dict(key=key, **r) for r in read(run/"training_history.json"))
        except Exception as exc:
            errors[key] = repr(exc)
    for freq in FREQ:
        c, e = "C_"+freq, "E_"+freq
        if c in models and e in models:
            def alignment(k):
                return [(d["block"], d["target"], d["observed"], d["sequence"]) for d in sources[k]["days"]]
            if models[c]["initialization"] != models[e]["initialization"] or alignment(c) != alignment(e):
                errors[freq] = "C/E initialization or support mismatch"
                continue
            by_group = {k: {(r["split"], r["seed"], r["date"]): r for r in rows
                            if r["key"] == k and r["method"] == "stack"} for k in (c, e)}
            if by_group[c].keys() != by_group[e].keys():
                errors[freq] = "C/E date or seed mismatch"
                continue
            for identity_key, left in by_group[c].items():
                right = by_group[e][identity_key]
                split, seed, date = identity_key
                contrasts.append(dict(frequency=freq, split=split, seed=seed, date=date, rows=left["rows"],
                                      **{"c_minus_e_"+k: left[k]-right[k] for k in METRICS}))
    summary = summarize(rows, models)
    passed = not errors and len(models) == 8
    qc = dict(generation=folder.name, passed=passed, status="complete" if passed else "partial",
              verified=len(models), errors=errors, optional_timee_gaps=gaps)
    for name, value in (("QC", qc), ("experiment_manifest", identity), ("model_manifest", models),
                        ("source_manifest", dict(v5=sources, TimeE=controls)), ("dataset_manifest", packages),
                        ("selection_lock", {k: v["fit"] for k, v in done.items() if "fit" in v}),
                        ("scaler_manifest", {k: dict(p["train_validation"]["scaler"],
                            scaler_sha256=p["train_validation"]["scaler_sha256"]) for k, p in packages.items()}),
                        ("archive_manifest", archives),
                        ("stage_manifest", done)):
        write(folder/(name+".json"), value)
    write(folder/"REPORT.md", narrative(summary, qc, sources))
    write(folder/"BLOCKERS.md", "# 缺口\n\n"+("\n".join(f"- {k} {v}" for k, v in {**errors, **gaps}.items()) or "无"))
    if rows:
        table(folder/"training_history.csv", summaries)
        table(folder/"summary.csv", summary)
        table(folder/"paired_by_seed.csv", [r for r in rows if r["date"] == "pooled"])
        table(folder/"paired_by_date_seed.csv", [r for r in rows if r["date"] != "pooled"])
    if contrasts:
        table(folder/"stack_c_minus_e.csv", contrasts)
    files = [dict(ref(p), path=p.name) for p in sorted(folder.iterdir()) if p.is_file()]
    write(folder/"artifact_manifest.json", dict(generation=folder.name, files=files, status=qc["status"]))
    dest = paths()[2]/folder.name
    deliver(folder, dest)
    result = dict(passed=passed, review=str(dest), qc=ref(dest/"QC.json"), original=str(folder))
    if passed and commit_results:
        result["commit"] = commit(dest)
    return result


def commit(dest):
    manifest = read(dest/"artifact_manifest.json")
    verify_archive(dest, manifest["files"])
    rel = str(dest.relative_to(code_root()))
    names = {str(p.relative_to(code_root())) for p in dest.rglob("*") if p.is_file()}
    for stage in ("before", "after"):
        require(git("branch", "--show-current") == BRANCH and
                set(git("diff", "--cached", "--name-only", "--no-renames").splitlines()) <= names, stage)
        if stage == "before":
            git("add", "--", rel)
    require(set(git("ls-files", "--", rel).splitlines()) == names, "review file list")
    for p in names:
        require(int(git("cat-file", "-s", ":"+p)) <= PART
                and git("rev-parse", ":"+p) == git("hash-object", "--no-filters", p), p)
    git("commit", "--only", "-m", "docs(audit): archive GPU4 AFR stage2 "+dest.name, "--", rel)
    require(not git("diff", "HEAD", "--", rel), "uncommitted review")
    return git("log", "-1", "--format=%H", "--", rel)
