"""Independent primary package and combined report. Only validation locks nominate deployments."""
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import time

import numpy as np

from ..protocol import SEEDS, SIZE, digest, read, records, require, sha, table, write
from .store import KEYS, LEGACY, METHODS, PROTOCOL, SIDES, checked, layout, validate_manifest


def number(value):
    return "NA" if value in ("", None) else f"{float(value):.5f}"


def average(rows, field):
    values = [float(r[field]) for r in rows if r.get(field) not in ("", None)]
    return float(np.mean(values)) if values else None


def appendix(out, ready, errors):
    if "legacy" not in ready:
        errors.append("缺少原补充审计")
        return
    manifest = checked(ready["legacy"]["product"])
    source = manifest.parent
    for item in read(manifest)["files"]:
        src, dst = source/item["path"], out/LEGACY/item["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        require(dst.stat().st_size == item["bytes"] and sha(dst) == item["sha256"], dst)
    shutil.copyfile(manifest, out/LEGACY/manifest.name)
    qc = read(out/LEGACY/"QC.json")
    if not qc["passed"] or (qc["sources"], qc["descriptions"], qc["probes"]) != (20, 16, 8):
        errors.append("旧 LODO 或原始证据核对未通过")


def validate_lock(lock, dataset, plan):
    require(lock["dataset_sha"] == digest(dataset) and lock["plan_sha"] == digest(plan), "lock identity")
    require(lock["fit_blocks"] == [{k: b[k] for k in ("split", "seed", "date", "rows")}
                                   for b in dataset["blocks"] if b["split"] != "test"], "fit scope")
    require(sum(lock["train_support"]) == sum(lock["validation_support"]) == SIZE*20, "fit support")
    require(set(lock["methods"]) == set(METHODS), "methods")
    for method, slot in lock["methods"].items():
        if slot["status"] == "degenerate_target":
            require(min(lock["train_support"]) == 0 and slot["constant"] == int(np.argmax(lock["train_support"])),
                    "constant target")
        elif slot["status"] == "trained":
            checked(slot["resume"])
            history = read(checked(slot["history"]))
            step = 5 if method == "hgb96" else 1
            cfg = plan["tree" if method == "hgb96" else "neural"]
            require(slot["step"] >= cfg["minimum"] and
                    (slot["stop"] == "budget_limit" and slot["step"] == plan["maximum"] or
                     slot["stop"] == "early_stop" and min(history[-1]["stale"].values()) >= cfg["patience"]),
                    "stopping rule")
            require(min(lock["train_support"]) > 0 and [r["step"] for r in history] ==
                    list(range(step, slot["step"]+1, step)) and slot["step"] <= 50 and
                    all(r[s]["support"] == SIZE*20 for r in history for s in ("train", "validation")), "history")
            expected = ["best_inflow_mae"]
            if min(lock["validation_support"]) > 0:
                expected.append("best_balanced_accuracy")
            require(set(slot["best"]) == set(expected), "snapshot purposes")
            for purpose, best in slot["best"].items():
                checked(best["file"])
                key = purpose.removeprefix("best_")
                choose = min if key == "inflow_mae" else max
                row = choose(history, key=lambda r: r["validation"][key])
                require(row["step"] == best["step"] and row["validation"] == best["validation"], "validation winner")
    if all(slot["status"] == "trained" for slot in lock["methods"].values()):
        require(lock["deployment"] == min(METHODS, key=lambda m: lock["methods"][m]["best"]
                ["best_inflow_mae"]["validation"]["inflow_mae"]), "validation-only method")
    else:
        require(lock["deployment"] is None, "partial deployment")


def inspect_scores(folder, lock, dataset, tables):
    decisions = read(folder/"decision_manifest.json")
    require(decisions["dataset_sha"] == digest(dataset) and read(checked(decisions["lock"])) == lock,
            "evaluation selection")
    pairs = {(name, purpose) for name, slot in lock["methods"].items() for purpose in
             (["degenerate_target"] if slot["status"] == "degenerate_target" else slot["best"])}
    if pairs:
        require(len(decisions["files"]) == len(dataset["blocks"]), "all decisions")
        for block, part in zip(dataset["blocks"], decisions["files"], strict=True):
            require(part["block"] == f"{block['split']}_{block['seed']}_{block['date']}", "decision order")
            schema = part["file"]["arrays"]
            require(len(schema) == len(pairs)*2 and all(
                schema[f"{m}_{p}_route"] == [[SIZE], "uint8"] and
                schema[f"{m}_{p}_probability"] == [[SIZE, 2], "float64"] for m, p in pairs), "decision schema")
    expected = pairs | {("router", "original"), ("fixed", "control"), ("majority", "control"),
                        ("mean", "control"), ("blend", "control"), ("oracle_inflow", "diagnostic"),
                        ("oracle_task", "diagnostic")}
    data = {}
    for name in ("classifier_metrics", "metrics_by_day_seed", "confusion_matrices", "route_regret"):
        data[name] = list(records(folder/(name+".csv")))
        tables[name].extend(data[name])
    for side in SIDES:
        blocks = [b for b in dataset["blocks"] if b["split"] == side]
        scores = [r for r in data["classifier_metrics"] if r["split"] == side]
        daily = [r for r in data["metrics_by_day_seed"] if r["split"] == side and r["scope"] == "daily"]
        require(len(scores) == len(expected) and {(r["method"], r["snapshot"]) for r in scores} == expected
                and all(int(r["rows"]) == len(blocks)*SIZE for r in scores), "pooled coverage")
        require(len(daily) == len(expected)*len(blocks) and
                {(r["date"], int(r["seed"]), r["method"], r["snapshot"]) for r in daily} ==
                {(b["date"], b["seed"], m, p) for b in blocks for m, p in expected}, "day/seed coverage")
        confusions = [r for r in data["confusion_matrices"] if r["split"] == side and r["scope"] == "pooled"]
        hard = {(m, p) for m, p in expected if m not in ("mean", "blend")}
        require(len(confusions) == len(hard)*9 and
                {(r["method"], r["snapshot"], r["target"], r["subset"]) for r in confusions} ==
                {(m, p, t, mask) for m, p in hard for t in ("production", "exact", "inflow")
                 for mask in ("all", "non_exact", "non_near")}, "confusion coverage")
        for r in confusions:
            support = int(r["support0"])+int(r["support1"])
            require(support == int(r["support"]) == sum(int(r[k]) for k in ("n00", "n01", "n10", "n11"))
                    and bool(r["balanced_accuracy"]) == bool(int(r["support0"])*int(r["support1"])),
                    "support or BA")
        for row in scores:
            if side != "train":
                require(row["baseline_Base"] and row["baseline_random"], "external control")
            if row.get("regret"):
                require(np.isclose(float(row["inflow_mae"]), float(row["oracle_mae"])+float(row["regret"]),
                                   atol=1e-10, rtol=1e-10), "pooled regret")
    return decisions


def legacy_findings(out, lines):
    root = out/LEGACY
    lines.extend(["## 四组候选、残差与留日探索", ""])
    if not (root/"REPORT.md").exists():
        lines.append("旧协议未完成，不能解释候选分化。")
        return
    lines += [f"[完整 LODO 报告与表格]({LEGACY}/REPORT.md) 使用原 GPU4 缓存，在四个验证日内交叉拟合。"
              "P1 是精确任务赢家，主分类器是含近似平局回退的生产赢家。P3 按流入代价加权，P4 回归损失差。"
              "此处不改变主实验的预选方案。", ""]
    if not read(root/"QC.json")["passed"]:
        lines.append("附录不完整，详见附录 BLOCKERS.md。")
        return
    def test(name):
        return [r for r in records(root/(name+".csv")) if r["split"] == "test"]
    offsets, stable, transfer, probes = map(test, ("oracle_offset_controls", "oracle_stability",
                                                    "condition_preference_transfer", "probe_metrics"))
    lines += ["|对象|中点|真实 Oracle|中点常数偏移|常数解释比例|赢家一致/置换|道路小时方向保持|P3−固定|P4−固定|",
              "|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for key in KEYS:
        rows = [r for r in offsets if r["key"] == key and r["center"] == "m" and r["rule"] == "median"]
        rate = [r for r in stable if r["key"] == key and r["encoding"] == "native"]
        direction = [r for r in transfer if r["key"] == key and r["rule"] == "delta"]
        scores = {r["method"]: float(r["inflow_mae"]) for r in probes if r["key"] == key}
        spacing = average(rows, "mid_to_oracle")
        ratio = average(rows, "offset_gain")/spacing if spacing > 0 else None
        fields = [number(average(rows, k)) for k in ("center_mae", "real_oracle", "control_oracle")]
        fields += [number(ratio), "/".join(number(average(rate, k)) for k in ("pairwise", "permuted")),
                   number(average(direction, "agreement"))]
        fields.extend(number(scores[k]-scores["fixed"]) for k in ("F2_P3", "F2_P4"))
        lines.append("|"+key+"|"+"|".join(fields)+"|")
    lines += ["", "解释比例把中点常数偏移的改善除以真实间距的改善。接近 1 时，常数残差覆盖已能复现大部分空间。"
              "方向跨日保持及超出置换的一致率只能提供结构线索，五采样共享真实目标。"
              "若代价敏感探针改善而普通分类没有兑现收益，监督目标与可见输入都值得复核。", ""]


def narrative(out, slots, metrics, details, locks, passed, combined):
    counts = Counter(r["status"] for r in slots)
    lines = ["# 冻结专家的赢家能否从 mean96 识别，识别后能否降低流入误差？", "",
             f"24 条预设轨迹中，正常拟合 {counts['trained']}，训练整侧单类 {counts['degenerate_target']}，"
             f"阻塞 {counts['blocked']}。使用训练完成后选定并冻结的专家快照，原权重按五采样验证流入 MAE 选择。", ""]
    if not passed:
        lines += ["**QC 未通过。下列子集仅供排查，不能给出全量科学结论。**", ""]
    gains, base_wins, mlp_wins = [], set(), []
    for key in KEYS:
        lines += ["## "+key, ""]
        rows = {(r["method"], r["snapshot"], r["split"]): r for r in metrics if r["key"] == key}
        if not rows:
            lines.append("缺少完整固定评分，见 BLOCKERS.md。")
            continue
        lock = locks[key]
        chosen = lock["deployment"]
        grouped = [r for r in details if r["key"] == key and r["split"] == "test"]
        constants = lock["constants"]
        lines += [f"仅按验证流入误差预选 {chosen or '无'}。训练多数类为 {constants['majority']}，"
                  f"验证选固定专家 {constants['fixed']}，融合中专家 1 权重为 {constants['blend']}，"
                  f"高 gap 要求严格大于 {constants['gap_q75']:.6g}。随机组为 {'B' if key[0]=='C' else 'D'}。"
                  "三项并列的数值依次为 train / validation / test。"
                  "BA 用全量混淆矩阵，单类留 NA。误差差值为测试方法减对照，负值更好。", "",
                  "|方法与快照|点位|停止|准确率|BA|流入 MAE|测试选 1|减原路由|减固定|减随机|减 Base|兑现率|高 gap 错分率|",
                  "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for method, purpose in sorted({(m, p) for m, p, _ in rows}):
            test = rows[method, purpose, "test"]
            slot = lock["methods"].get(method, {})
            point = slot.get("best", {}).get(purpose, {}).get("step", "—")
            end = f"{slot['stop']} @{slot['step']}" if slot else "—"
            cells = [method+" "+purpose, str(point), end]
            for field in ("accuracy", "balanced_accuracy", "inflow_mae"):
                cells.append(" / ".join(number(rows[method, purpose, s].get(field)) for s in SIDES))
            cells.extend(number(test.get(k)) for k in ("route1", "vs_router", "vs_fixed", "vs_random", "vs_Base",
                                                       "recovery", "high_error_rate"))
            lines.append("|"+"|".join(cells)+"|")
        lines.append("")
        for method in METHODS:
            slot = lock["methods"][method]
            if slot["status"] != "trained":
                lines.append(f"- {method} 为 {slot['status']}。")
                continue
            if not slot["balanced_selectable"]:
                lines.append(f"- {method} 的验证侧单类，不能按 BA 选点。")
                continue
            def selected(s):
                return rows[method, "best_balanced_accuracy", s]
            acc_gain = [float(selected(s)["accuracy"])-float(rows["majority", "control", s]["accuracy"]) for s in SIDES]
            ba = [float(selected(s)["balanced_accuracy"])-.5 if selected(s)["balanced_accuracy"] else None for s in SIDES]
            share = float(selected("test")["route1"])
            collapsed = max(share, 1-share) >= .99
            note = ("验证和测试 BA 均超过 0.5" if all(v is not None and v > 0 for v in ba[1:])
                    else "训练侧超过 0.5，未在两侧同时保持" if ba[0] > 0 else "未见一致的分类优势")
            def by_group(scope):
                values = [float(r["balanced_accuracy"]) for r in grouped if r["scope"] == scope and
                          r["method"] == method and r["snapshot"] == "best_balanced_accuracy"
                          and r["balanced_accuracy"]]
                return f"{sum(v > .5 for v in values)}/{len(values)}" if values else "NA"
            lines.append(f"- {method} 分类快照准确率减多数类为 {' / '.join(map(number, acc_gain))}，"
                         f"BA 减 0.5 为 {' / '.join(map(number, ba))}。{note}。"
                         f"测试 BA 超过 0.5 的有效日期为 {by_group('date')}，有效采样为 {by_group('seed')}。"
                         f"测试{'达到' if collapsed else '未达到'} 99% 单支集中度。")
        if chosen:
            v, t = [rows[chosen, "best_inflow_mae", s] for s in ("validation", "test")]
            if all(float(r["vs_fixed"]) < 0 for r in (v, t)):
                gains.append(key)
                if all(float(r["vs_Base"]) < 0 for r in (v, t)):
                    base_wins.add(key.split("_")[1])
            if all(float(rows["mlp96", "best_inflow_mae", s]["vs_router"]) < 0 for s in ("validation", "test")):
                mlp_wins.append(key)
            paired = [r for r in grouped if r["method"] == chosen and r["snapshot"] == "best_inflow_mae"
                      and r["scope"] == "date"]
            delta = "、".join(f"{r['date']} {float(r['vs_fixed']):+.5f}" for r in paired)
            lines += ["", f"测试逐日配对流入 MAE 差（预选减固定）为 {delta}。",
                      f"测试生产与流入赢家不一致占 {number(t['task_inflow_disagreement'])}。"
                      f"预选部署快照的平均后悔值为 {number(t['regret'])}，其中生产类别选对的行贡献"
                      f" {number(t['task_correct_regret'])}。后者量化目标错位直接留下的流入代价。"
                      f"高 gap 支持 {t['high_n']}，该箱平均后悔值 {number(t['high_regret'])}。", ""]
    if passed:
        next_step = ("多个频率超过 Base，值得用独立模型种子和未查看日期复核。" if len(base_wins) >= 2 else
                     "暂缓扩大联合训练，先区分优化预算、监督目标和跨日泛化的限制。")
        lines[4:4] = [f"同架构离线 MLP 在验证和测试均胜原路由的对象有 {len(mlp_wins)}/8。"
                     f"按验证预选的部署方法两侧均胜固定专家的有 {len(gains)}/8（{'、'.join(gains) or '无'}），"
                     f"其中还同时胜 Base 的频率有 {len(base_wins)} 个。"
                     + ("存在局部可利用差异，仍需对照 Base 和随机组。" if gains else
                        "缺少可跨日兑现的功能分工证据，现有候选差异仍可能主要来自残差覆盖。")
                     + next_step, ""]
    lines += ["", "## 训练证据的限制", "",
              "budget_limit 表示达到预算上限，不能据此认定已充分收敛。树的点位为 boosting 轮，神经模型为 epoch。"
              "每次检查都用当前参数完整重评训练和验证。BA 只在训练侧偏高提示跨日泛化不足，普通准确率应与训练多数类比较。"
              "准确率或 BA 提高而高代价错分仍多，不代表路由能降低 MAE。差值只描述方向与量级，不作显著性宣称。",
              "同输入同容量的离线改善支持复核原联合训练流程，无法分离动态标签和独立优化的作用。"
              "原测试集曾被查看，单模型种子、同一物理日内五采样配对，只能作探索性后验判断。"
              "负结果局限于这些权重、mean96、三类算法、生产标签和当前预算，不能外推到完整时间表征或任意分类器。", ""]
    if combined:
        legacy_findings(out, lines)
    else:
        lines += ["## 主实验交付范围", "", "本包独立核对冻结分类实验。旧 LODO 的状态与结论见附录和综合报告。"]
    return "\n".join(lines)


def report(req, out, usage):
    upstream = req["upstream"]
    combined = req["stage"] == "report"
    tables = defaultdict(list)
    datasets, locks, decisions = {}, {}, {}
    errors = [f"{k} {v}" for k, v in req["blocked"].items()]
    slots = tables["snapshot_selection"]
    resources = tables["resources"]
    observed, targets = defaultdict(set), defaultdict(set)
    for stage, entries in upstream.items():
        for key, r in entries.items():
            resources.append({k: v for k, v in r.items() if k not in ("product", "fit_view", "train_inputs", "first_day")})
    for key in KEYS:
        if key in upstream["extract"]:
            r = upstream["extract"][key]
            first = read(checked(r["first_day"]))
            tables["first_validation_day"].append(dict(key=key, **{k: v for k, v in first.items() if k != "qc"}))
            ds = validate_manifest(checked(r["product"]))
            source = ds["source"]
            require(ds["schema"]["feature"] == ["mean96"] and ds["nodes"] == req["inventory"]["source"]["nodes"]
                    and ds["key"] == key and ds["signature"] == r["signature"], "feature identity")
            checkpoint = Path(source["local_run"])/"best_checkpoint.pt"
            require(sha(checkpoint) == source["identity"]["files"][checkpoint.name], checkpoint)
            require({(v["split"], v["seed"]) for v in ds["seed_replay"] if not v["issues"]} ==
                    {(split, seed) for split in SIDES[1:] for seed in SEEDS}, "seed replay")
            tables["replay_by_seed"].extend(dict(key=key, **v) for v in ds["seed_replay"])
            for spec, block in zip(layout(source["job"]), ds["blocks"], strict=True):
                require(all(block[k] == v for k, v in spec.items()) and
                        block["file"]["arrays"]["mean96"] == [[SIZE, 96], "float32"], "block coverage")
                targets[block["date"]].add(block["target_sha"])
                observed[key.split("_")[1], block["date"], block["seed"]].add(block["observed_sha"])
                if block["split"] != "train":
                    require(not block["qc"]["issues"], "numerical replay")
                    tables["replay_qc"].append(dict(key=key, **spec, **block["qc"]))
            datasets[key] = dict(manifest=r["product"], content=ds)
        else:
            errors.append(f"{key} 未完成冻结提取")
            replay = Path(req["session"])/"extract"/key/"replay_failure.json"
            if replay.is_file():
                write(out/"failures"/key/replay.name, read(replay))
        if key in upstream["fit"]:
            r = upstream["fit"][key]
            lock = read(checked(r["product"]))
            try:
                validate_lock(lock, datasets[key]["content"], req["plan"])
                locks[key] = lock
            except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
                errors.append(f"{key} 选择锁 QC 失败 {exc}")
        for method in METHODS:
            slot = locks.get(key, {}).get("methods", {}).get(method, dict(status="blocked"))
            if slot["status"] == "blocked":
                errors.append(f"{key} {method} {slot.get('error', '无可用轨迹')}")
            steps = {purpose: best["step"] for purpose, best in slot.get("best", {}).items()}
            slots.append(dict(key=key, method=method, status=slot["status"], stop=slot.get("stop"),
                              last=slot.get("step"), unit=slot.get("unit"), **steps,
                              balanced_selectable=slot.get("balanced_selectable"),
                              selected=locks.get(key, {}).get("deployment") == method))
            if slot["status"] == "trained":
                for entry in read(checked(slot["history"])):
                    for side in ("train", "validation"):
                        tables["classifier_history"].append(dict(key=key, method=method, split=side, step=entry["step"],
                                                                 **entry[side], stale=entry["stale"],
                                                                 anchors=entry["anchors"], best=entry["best_steps"]))
        if key in upstream["evaluate"] and key in locks:
            try:
                folder = checked(upstream["evaluate"][key]["product"]).parent
                scores = defaultdict(list)
                decisions[key] = inspect_scores(folder, locks[key], datasets[key]["content"], scores)
                for table_name, rows in scores.items():
                    tables[table_name].extend(rows)
            except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
                errors.append(f"{key} 评分 QC 失败 {exc}")
        else:
            errors.append(f"{key} 缺少固定评分")
    if any(len(v) != 1 for v in [*targets.values(), *observed.values()]):
        errors.append("跨模型目标或同频观测不对齐")
    if len(datasets) == 8:
        require(len(targets) == 29 and len(observed) == 4*65 and len(tables["replay_qc"]) == 8*45, "identity coverage")
    checks = ["strict checkpoint and pre-hook", "train SHA before first validation day",
              "GPU route replay and CPU deployment", "production near-tie and exact labels", "mean96 only",
              "train42 fit scope", "validation-only locks", "daily/pooled regret"]
    if combined:
        main = checked(upstream["main"]["main"]["product"]).parent
        require(read(main/"QC.json")["passed"], "missing independent primary QC")
        primary_inputs = read(main/"input_manifest.json")["upstream"]
        require(all(primary_inputs[k] == upstream[k] for k in ("extract", "fit", "evaluate")),
                "combined inputs differ from primary package")
        appendix(out, upstream["audit"], errors)
        checks += ["primary package", "legacy appendix"]
    counts = Counter(row["status"] for row in slots)
    require(len(slots) == 24, "slot count")
    passed = not errors and len(datasets) == len(locks) == len(decisions) == 8
    write(out/"input_manifest.json", dict(**req["inventory"], upstream=upstream))
    write(out/"checkpoint_manifest.json", dict(expected=req["checkpoint_inventory"],
          selection="retained best_checkpoint.pt by validation inflow MAE seeds 42..46",
          verified={k: {f: v["content"]["source"][f] for f in ("local_run", "selected_epoch", "identity",
                    "frozen_sha", "audit_sha")} for k, v in datasets.items()}))
    write(out/"dataset_manifest.json", datasets)
    write(out/"classifier_plan.json", read(Path(req["session"])/"classifier_plan.json"))
    write(out/"selection_lock.json", locks)
    write(out/"decision_manifest.json", decisions)
    write(out/"BLOCKERS.md", "# 阻塞项\n\n"+("\n".join("- "+e for e in errors) or "无"))
    write(out/"REPORT.md", narrative(out, slots, tables.get("classifier_metrics", []),
                                     tables.get("metrics_by_day_seed", []), locks, passed, combined))
    shutil.copyfile(Path(__file__).resolve().parents[1]/"README.md", out/"README.md")
    resources.extend(dict(stage=k, **v) for k, v in req["times"].items())
    resources.append(dict(stage=req["stage"], session_seconds=time.time()-req["start"], **usage()))
    for name, rows in tables.items():
        file = out/(name+".csv")
        table(file, rows)
        require(sum(1 for _ in records(file)) == len(rows), file)
    write(out/"QC.json", dict(passed=passed, errors=errors, protocol=PROTOCOL, slots=24, fitted=counts["trained"],
          degenerate_target=counts["degenerate_target"], blocked=counts["blocked"], extracted=len(datasets),
          evaluated=len(decisions), budget_limits=sum(s["stop"] == "budget_limit" for s in slots),
          no_balanced_selection=[s["key"]+"/"+s["method"] for s in slots if not s["balanced_selectable"]],
          observations=len(observed), dates=len(targets), tables={name: len(rows) for name, rows in tables.items()},
          scope=req["key"], generation=req["generation"], checks=checks))
    files = [dict(path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(out.rglob("*")) if p.is_file()]
    write(out/"artifact_manifest.json", dict(generation=req["generation"], signature=req["signature"], files=files))
