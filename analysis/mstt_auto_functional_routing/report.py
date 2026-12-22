"""Merge accepted stages. Missing comparisons and scientific nulls are distinct outcomes."""
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from MSTT.functional_routing import FREQUENCIES, MODES
from MSTT.run_contract import history_rows
from data_root import output_root
from .common import (BASE, SEEDS, SPLITS, artifact, csv_text, fingerprint, implementation,
                     read, require, sha, write, write_marker)

PAIRS = (("C", "B"), ("C", "A"), ("C", BASE), ("E", "D"), ("E", BASE), ("A", BASE))
NAMES = dict(zip("ABCDE", MODES)) | {BASE: BASE}
TABLES = ("metrics_by_seed", "metrics_by_date", "routing_regret", "candidate_complementarity",
          "route_interventions", "class_semantics", "routing_stability", "functional_panel")


def paired(tables, errors):
    out = tables["paired_comparisons"]
    for scope in ("metrics_by_seed", "metrics_by_date"):
        indices = {(r["frequency"], r["group"], r["split"], r["seed"], r.get("date")): r
                   for r in tables[scope]}
        for (freq, group, split, seed, date), row in indices.items():
            for left, right in PAIRS:
                if left != group:
                    continue
                ref = indices.get((freq, right, split, seed, date))
                if not ref:
                    continue
                if (row["target_sha"], row["support"]) != (ref["target_sha"], ref["support"]):
                    errors.append(f"{freq} {left}-{right} target mismatch")
                    continue
                record = dict(frequency=freq, split=split, seed=seed, date=date, left=left, right=right,
                              support=row["support"], left_name=NAMES[left], right_name=NAMES[right])
                for name in row:
                    if (name.startswith(("raw_", "final_")) or name == "objective") and row[name] and ref[name]:
                        a, b = float(row[name]), float(ref[name])
                        record[name+"_delta"] = a-b
                        record[name+"_relative"] = (a-b)/b if b else None
                out.append(record)


def align(tables, ready, audit, errors):
    expert = [j for j in ready if j["group"] in ("B", "C", "D", "E")]
    for a, b in combinations(expert, 2):
        if a["samples_sha"] != b["samples_sha"] or a["hashes"]["node_mapping.csv"] != b["hashes"]["node_mapping.csv"]:
            tables["routing_stability"].append(dict(kind="insufficient_support", left=a["key"], right=b["key"]))
            continue
        for split in SPLITS:
            with np.load(audit/a["key"]/f"stability_{split}.npz") as x, np.load(
                    audit/b["key"]/f"stability_{split}.npz") as y:
                routes = x["routes"]
                equal = routes == y["routes"]
            rate = float(equal.mean())
            if split == "validation":
                swap = rate < .5
            if a["group"] in ("B", "D") and b["group"] in ("B", "D") and rate != 1:
                errors.append(f"fixed hash mismatch {a['key']} {b['key']}")
            tables["routing_stability"].append(dict(kind="validation_mapping", left=a["key"], right=b["key"],
                    split=split, support=equal.size, agreement=rate, swap=swap, aligned=1-rate if swap else rate))


def pairing(initial, errors):
    info = {}
    for freq in FREQUENCIES:
        selected = {g: initial[f"{g}_{freq}"] for g in "ABCDE" if f"{g}_{freq}" in initial}
        checks = {k: len({v[k] for v in selected.values()}) == 1 if len(selected) >= 2 else None
                  for k in ("common_sha", "source_sha")}
        for a, b in ("BC", "DE"):
            checks[a+b] = (selected[a]["paired_sha"] == selected[b]["paired_sha"]
                           if a in selected and b in selected else None)
        if False in checks.values():
            errors.append(f"{freq} initialization pairing")
        info[freq] = dict(checks=checks, runs=selected)
    return info


def mean(rows, field):
    return float(np.mean([float(r[field]) for r in rows]))


def conclusions(tables, runs):
    lines = ["# GPU4 自动学习样本分配", "", "## 实际路由的测试集结果", ""]
    for freq in FREQUENCIES:
        lines += [f"### {freq}", "", "|组别|inflow MAE 均值 ± 采样标准差|任务损失|主 epoch（从 1 开始）|",
                  "|---|---:|---:|---:|"]
        values = {}
        for group, name in NAMES.items():
            rows = [r for r in tables["metrics_by_seed"] if r["frequency"] == freq and r["group"] == group
                    and r["split"] == "test"]
            if len(rows) != 5:
                lines.append(f"|{group} {name}|不可用|—|—|")
                continue
            v = [float(r["final_inflow_mae"]) for r in rows]
            values[group] = np.mean(v)
            run = runs[freq, group]
            note = "（专家预热）" if run["warmup"] else ""
            obj = mean(rows, "objective")
            lines.append(f"|{group} {name}|{np.mean(v):.6f} ± {np.std(v, ddof=1):.6f}|{obj:.6f}|{run['selected_epoch']}{note}|")
        lines += ["", "|实际路由配对|inflow MAE 差|相对差|", "|---|---:|---:|"]
        for left, right in PAIRS:
            name = f"{left} {NAMES[left]} − {right} {NAMES[right]}"
            if left not in values or right not in values:
                lines.append(f"|{name}|不可用|—|")
                continue
            d = values[left]-values[right]
            rel = f"{d/values[right]:+.2%}" if values[right] else "分母为零"
            lines.append(f"|{name}|{d:+.6f}|{rel}|")
        lines.append("")
        for a, b in ("CB", "ED"):
            if a not in values or b not in values:
                continue
            if values[a] >= values[b]:
                note = "没有观察到超过固定随机分配的额外收益。"
            elif a == "C" and "A" in values and values["A"] <= values[a]:
                note = "共享宽度 152 已达到或超过该精度，优先考虑宽度缩减的解释。"
            elif BASE in values and values[a] >= values[BASE]:
                note = "超过随机对照，但未超过 Base_TimeE。"
            elif BASE not in values or (a == "C" and "A" not in values):
                note = "超过随机对照，缺少其余对照，归因受限。"
            else:
                note = "超过随机对照、Base_TimeE 和可用的容量对照，有复验信号，尚无多初始化确认。"
            lines += [f"{a} {NAMES[a]} 与 {b} {NAMES[b]} 比较，{note}", ""]
    lines += ["## 路由机制和稳定性", ""]
    for (freq, group), run in runs.items():
        if group not in ("B", "C", "D", "E"):
            continue
        def matches(r):
            return r.get("frequency") == freq and r["group"] == group and r.get("split") == "test"
        rows = [r for r in tables["candidate_complementarity"] if matches(r) and r["subset"] == "all"]
        policies = [r for r in tables["route_interventions"] if matches(r)]
        stable = [r for r in tables["routing_stability"] if matches(r) and r["kind"] == "all_seeds"]
        regret = mean(rows, "regret")
        permutation = mean([r for r in policies if r["policy"] == "permuted"], "objective_delta")
        collapsed = sorted({k for r in tables["routing_by_epoch"] if r["frequency"] == freq and r["group"] == group
                            for k, v in r.items() if k.endswith("_collapse") and v})
        lines += [f"- {freq} {group} {NAMES[group]} 的任务后悔值为 {regret:.6f}，置换后任务损失变化 {permutation:+.6f}，"
                  f"赢家一致率 {mean(rows,'agreement'):.2%}，五种采样全部同路由 {mean(stable,'agreement'):.2%}。"
                  f"连续十轮低于 1% 的标记为 {', '.join(collapsed) or '无'}。"]
        if group in ("C", "E") and regret > 0 and permutation <= 0:
            lines.append("  候选存在可利用的损失差，但实际分配未胜过窗口内置换，当前输入路由的有效性缺乏支持。")
    lines += ["", "## 统计口径与限制", "",
              "各频率独立比较。每个采样种子按全部道路窗口等权，再对五个种子等权。标准差使用 ddof=1。"
              "模型种子只有 42，不能从观测变化推断初始化方差或显著性。绝对和相对差按日期与采样种子另列，分母是右侧对照。",
              "A shared152 与 C ffn_competition 只匹配所选宽度。D head_random 和 E head_competition 都增加一个线性头。"
              "所有专家模型训练及推理均密集计算两个候选，共用一次 T/S，无稀疏加速。",
              "oracle_task 只给任务损失下界，oracle_inflow 只给流入 MAE 下界。两者均事后使用标签，不能证明分配可学。"
              "同时好指两个损失均不超过训练面板候选损失中位数，同时差指两者均超过。负预测率仅作描述。",
              "在线统计混合不同批次权重。专家预热时每个样本同时计入两支。梯度记录裁剪前范数，AdamW 位移还包含动量和衰减。"
              "路由 CE 与主干共同裁剪。功能面板每个 split 最多 8 个训练采样种子 42 的窗口，空类支持不足，梯度比较不作因果推断。",
              "跨模型编号用验证集确定一次整体对调。详细分箱边界和支持数在各任务 audit.json，分日类型道路时隙计数在 stability 分片。",
              "运行开销见 resources.csv，队列等待和时限估算见 manifest.json。写盘耗时为应用侧等待，不能折算物理网络流量。"
              "损失最优权重的独立评估见各正式目录 checkpoint_comparison.json。缺口见 BLOCKERS.md。"]
    return "\n".join(lines)


def report_key(ops, audit):
    coverage = read(ops / "coverage.json")
    gpu_source, cpu_source = implementation("audit"), implementation("cpu")
    stages = {}
    for key in coverage["ready"]:
        gpu_path, cpu_path = audit/key/"audit.json", audit/key/"cpu.json"
        gpu, cpu = read(gpu_path), read(cpu_path)
        require(gpu.get("generation") and cpu.get("generation") and gpu.get("implementation") == gpu_source
                and cpu.get("implementation") == cpu_source and cpu.get("audit_sha") == fingerprint(gpu)
                and cpu["identity"] == gpu["identity"], f"{key} stale report inputs")
        stages[key] = [sha(gpu_path), sha(cpu_path)]
    return fingerprint(dict(tasks=sha(ops / "task_manifest.json"), coverage=coverage, stages=stages))


def report_current(ops, audit):
    path = audit / "artifact_manifest.json"
    try:
        marker = read(path)
        return (bool(marker.get("generation")) and marker.get("implementation") == implementation("report")
                and marker.get("report_key") == report_key(ops, audit)
                and all(sha(audit/item["path"]) == item["sha256"] for item in marker["files"]
                        if "/" not in item["path"]))
    except (FileNotFoundError, ValueError, KeyError):
        return False


def report(manifest, ops, audit):
    source = implementation("report")
    inputs_key = report_key(ops, audit)
    start = time.monotonic()
    coverage = read(ops/"coverage.json")
    state = read(ops/"state.json")
    ready = [j for j in manifest["jobs"]+manifest["references"] if j["key"] in coverage["ready"]]
    tables, initial, runs, artifacts = defaultdict(list), {}, {}, []
    errors = []
    for job in ready:
        key = job["key"]
        result = read(audit/key/"audit.json")
        base = {k: job[k] for k in ("group", "name", "frequency", "run_id")}
        runs[job["frequency"], job["group"]] = result
        for marker in ("audit", "cpu"):
            path = audit/key/f"{marker}.json"
            artifacts.append(artifact(path, audit, run_id=job["run_id"]))
            for item in read(path)["artifacts"]:
                artifacts.append(dict(item, path=f"{key}/{item['path']}", run_id=job["run_id"],
                                      identity=fingerprint(result["identity"])))
        for name in TABLES:
            file = audit/key/f"{name}.csv"
            if file.exists():
                with file.open(encoding="utf-8") as f:
                    tables[name].extend({**base, **row} for row in csv.DictReader(f))
        root = Path(job["run"])
        if len(result["panels"]) < sum(len(v["panel"]) for v in job["samples"].values()):
            errors.append(f"{key} panel coverage")
        rows = history_rows(root)
        for item in result["inventory"]:
            tables["parameter_inventory"].append(dict(**base, parameter=item["name"], shape=item["shape"],
                                                      count=item["count"], total=result["parameters"]))
        if sum(v["count"] for v in result["inventory"]) != result["parameters"]:
            errors.append(f"{key} parameter inventory")
        if job["group"] != BASE:
            if len(rows) != 100:
                errors.append(f"{key} epoch coverage")
            init = read(root/"routing_init.json")
            initial[key] = init
            tables["routing_by_epoch"].extend({**base, **r} for r in rows)
            if job["group"] in ("B", "D"):
                for split in SPLITS:
                    with np.load(audit/key/f"stability_{split}.npz") as z:
                        routes = z["routes"]
                        if not np.all(routes == routes[0]):
                            errors.append(f"{key} unstable hash")
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    extra = {}
                    if path.suffix == ".npz" and path.stem in SPLITS:
                        extra["rows"] = job["samples"][path.stem]["count"]
                    artifacts.append(artifact(path, output_root(), location="output", run_id=job["run_id"],
                                              identity=fingerprint(result["identity"]), **extra))
        meta = read(root/"run_metadata.json")
        tables["resources"].append(dict(**base, kind="run", total_parameters=result["parameters"],
            epoch_mean_seconds=mean(rows, "epoch_total_seconds"), epoch_sum_seconds=sum(r["epoch_total_seconds"] for r in rows),
            train_seconds=sum(r["epoch_train_seconds"] for r in rows), evaluation_seconds=meta.get("test_inference_sec"),
            audit_seconds=result["costs"]["seconds"], costs=json.dumps(result["costs"]),
            **{k: rows[-1].get(k) for k in ("hits", "misses", "load_seconds", "cache_bytes", "peak_rss_kib")}))
    for p in sorted((ops/"receipts").glob("*.json")):
        r = read(p)
        tables["resources"].append(dict(kind="worker", seconds=r["ended"]-r["started"], **r))
    peak_jobs = 0
    with (ops/"resources.jsonl").open() as f:
        for line in f:
            sample = json.loads(line)
            uuids = [w["uuid"] for w in sample["workers"] if w["uuid"]]
            peak_jobs = max(peak_jobs, len(uuids))
            if len(uuids) > 4 or len(set(uuids)) != len(uuids):
                errors.append("GPU admission")
    paired(tables, errors)
    align(tables, ready, audit, errors)
    init = pairing(initial, errors)
    if len(tables["metrics_by_seed"]) != 10*len(ready) or len(tables["metrics_by_date"]) != 45*len(ready):
        errors.append("metric coverage")
    for name in (*TABLES, "parameter_inventory", "routing_by_epoch", "paired_comparisons", "resources"):
        write(audit/f"{name}.csv", csv_text(tables[name]))
    write(audit/"task_manifest.json", manifest)
    write(audit/"init_pairing.json", init)
    write(audit/"manifest.json", dict(coverage=coverage, waits=state["wait_seconds"], max_gpu_jobs_observed=peak_jobs,
          runtime=read(ops/"runtimeconfig.json"), epoch_budget_gpu_hours=48, seconds_since_start=time.time()-state["started"],
          identities={f"{f}_{g}": {k: v[k] for k in ("identity", "selected_epoch", "warmup", "frozen_sha")}
                      for (f,g), v in runs.items()}))
    if len(ready) == 24 and len(tables["paired_comparisons"]) != 4*len(PAIRS)*55:
        errors.append("incomplete seed/date pair coverage")
    passed = not errors and not coverage["blocked"] and len(ready) == 24
    write(audit/"QC.json", dict(passed=passed, errors=errors, blocked=coverage["blocked"], completed=len(ready),
          tables={name: len(rows) for name, rows in tables.items()}, panel_atol=1e-5, panel_rtol=1e-5))
    issues = [f"{k} {v}" for k,v in coverage["blocked"].items()] + errors
    write(audit/"BLOCKERS.md", "# 缺口与阻塞\n\n" + ("\n".join("- "+s for s in issues) or "无"))
    lines = conclusions(tables, runs)
    if errors:
        lines = "# QC 未通过，以下仅为排查数据\n\n" + lines
    write(audit/"REPORT.md", lines)
    for file in sorted(audit.iterdir()):
        if file.is_file() and file.name != "artifact_manifest.json":
            artifacts.append(artifact(file, audit, rows=len(tables[file.stem]) if file.suffix == ".csv" else None))
    require(inputs_key == report_key(ops, audit), "inputs changed during reporting")
    write_marker(audit/"artifact_manifest.json", "report", source, root="audit unless location=output",
                 files=artifacts, task_manifest_sha=sha(audit/"task_manifest.json"), report_key=inputs_key,
                 report_seconds=time.monotonic()-start)
    from experiment_delivery import deliver_package
    deliver_package(audit, "mstt_auto_functional_routing", "report/"+audit.name, batch=audit.name)
