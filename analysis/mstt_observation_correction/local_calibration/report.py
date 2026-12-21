"""Validation-locked comparisons, lossless review delivery and isolated optional commit."""
from collections import defaultdict
from itertools import product
import os
from pathlib import Path
import shutil
import statistics
import subprocess

from MSTT.local_protocol import (
    BATCH, BRANCH, FREQ, OPS, OUT, POINTS, REVIEW, ROOT, SEEDS, SIDES, SPEC,
    checked, inventory, product_of, read, receipt, ref, require, sha, unseal, write)
from analysis.mstt_auto_functional_routing.oracle_learnability.delivery import PART, deliver, verify_archive
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import records, table

FIXED = ["A", "T", "C", "H", "nominal", "expected", "constant"]
POLICIES = [("all", "-"), *product(("only", "mixed"), "CE")]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("frequency", "split", "model", "policy", "expert"))].append(row)
    summary = {}
    for key, values in groups.items():
        f, split, m, policy, expert = key
        require(sorted(int(v["seed"]) for v in values) == ([42] if split == "train" else list(SEEDS))
                and sum(int(r["n"]) for r in values) == POINTS[split], key)
        result = dict(frequency=f, split=split, model=m, policy=policy, expert=expert)
        for name in ("mae", "gain", "relative", "coverage", "good", "harm", "net"):
            xs = [float(r[name]) for r in values]
            result[name] = statistics.mean(xs)
            result[name+"_sd"] = statistics.stdev(xs) if len(xs) > 1 else None
        summary[key] = result
    return summary


def comparisons(summary, arms):
    paired, macro = [], []
    def add(left, right, policy="all", group="-", other=None):
        base, mask = other or (policy, group)
        gap = []
        for split in ("validation", "test"):
            gap.clear()
            common = dict(split=split, left=left, right=right, left_policy=policy, mask=group,
                          right_policy=base, right_mask=mask)
            for f in FREQ:
                a = summary.get((f, split, left, policy, group))
                b = summary.get((f, split, right, base, mask))
                diff = a["mae"]-b["mae"] if a and b else None
                paired.append(dict(**common, frequency=f, delta_mae=diff, missing=diff is None))
                if diff is not None:
                    gap.append((f, diff))
            macro.append(dict(**common, covered=len(gap), wins=sum(d < 0 for _, d in gap),
                         delta_mae=statistics.mean(d for _, d in gap) if len(gap) == 4 else None,
                         counterexamples=" ".join(f for f, d in gap if d >= 0)))
    for arm in arms:
        i, x, r = arm.split("__")
        if i == "I0":
            for base in FIXED:
                add(arm, base)
        if r == "R1":
            add(arm, "constant")
        for policy, group in POLICIES:
            for a, b in (("I1","I0"), ("I2","I0"), ("I4","I2"), ("I3","I1"), ("I4","I3"), ("I5","I4")):
                if i == a:
                    add(arm, "__".join([b, x, r]), policy, group)
            if x == "F2":
                add(arm, "__".join([i, "F1", r]), policy, group)
            for a, b in (("R2","R1"), ("R3","R2"), ("R3","R1")):
                if r == a:
                    add(arm, "__".join([i, x, b]), policy, group)
            if group != "-":
                add(arm, arm, policy, group, ("all", "-"))
                add(arm, "constant_Q4", policy, group)
                add(arm, "H", policy, group, ("only", group) if policy == "only" else ("all", "-"))
                if policy == "only":
                    add(arm, arm, policy, group, ("mixed", group))
    return paired, macro


def dates(rows, chosen):
    keyed, macros = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["split"] != "test":
            continue
        key = (r["frequency"], r["date"], r["model"], r["policy"], r["expert"])
        keyed[key].append(r)
    days, overall = [], []
    for (f, date, name, policy, expert), values in keyed.items():
        require(sorted(int(r["seed"]) for r in values) == list(SEEDS), date)
        gain = statistics.mean(float(r["gain"]) for r in values)
        mae = statistics.mean(float(r["mae"]) for r in values)
        days.append(dict(frequency=f, date=date, model=name, policy=policy, expert=expert, mae=mae, gain=gain))
        macros[name, policy, expert].append((f, date, gain))
        if chosen.get(f) == name:
            macros["validation_choice", policy, expert].append((f, date, gain))
    for (name, policy, expert), cells in macros.items():
        pre = [g for _, d, g in cells if d <= "2023_04_27"]
        post = [g for _, d, g in cells if d > "2023_04_27"]
        worst = min(cells, key=lambda r: r[2])
        overall.append(dict(model=name, policy=policy, expert=expert, cells=len(cells), wins=sum(g > 0 for _, _, g in cells),
                            sd=statistics.stdev(g for _, _, g in cells), worst=worst[0]+" "+worst[1],
                            worst_gain=worst[2], mean=statistics.mean(g for _, _, g in cells),
                            apr26_27=statistics.mean(pre), apr28_30=statistics.mean(post),
                            difference=statistics.mean(post)-statistics.mean(pre)))
    return days, overall


def reference_report(summary, chosen, overall, risk, counts, blockers, macro):
    lines = ["# 局部观测修正与应用范围", "",
             "本批次按验证集锁定每个频率的 36 个模型和常数。预先关注 I4/F1/R2。下表流入 MAE 的单位为辆/5 分钟。"
             "改善为 T 的 MAE 减方法 MAE，正数更好。五次采样等权，± 为样本标准差。",
             "", "工程检查存在阻断，保留可用结果，见 [缺项](BLOCKERS.md)。" if blockers else
             "计算检查通过。最终交付验收见 [QC](QC.json)。",
             "", " | ".join(f"{k} {v}" for k, v in counts.items()),
             "", "## 固定对照、预登记组合与验证入选", "",
             "|频率|方法|验证 MAE|测试 MAE|测试改善|", "|---|---|---:|---:|---:|"]
    for f in FREQ:
        for m in dict.fromkeys([*FIXED, SPEC["focus"], chosen.get(f)]):
            if not m:
                continue
            val, test = [summary.get((f, s, m, "all", "-")) for s in SIDES[1:]]
            label = m+("（验证入选）" if chosen.get(f) == m else "")
            if val and test:
                lines.append(f"|{f}|{label}|{val['mae']:.6f} ± {val['mae_sd']:.6f}|"
                             f"{test['mae']:.6f} ± {test['mae_sd']:.6f}|{test['gain']:+.6f}|")
            else:
                lines.append(f"|{f}|{label}|缺项|缺项|缺项|")
    lines += ["", "历史测试均值用于定位。相同键重算差异可能来自支持集或 FP32 回放，逐日误差与支持见各频 source.json。"]
    for name, old in zip(FIXED, [2.61504, 2.41189, 2.46265, 2.38885, 2.38235]):
        values = [summary.get((f, "test", name, "all", "-")) for f in FREQ]
        if all(values):
            value = statistics.mean(v["mae"] for v in values)
            lines.append(f"- {name} 四频均值 {value:.6f}，与历史约值 {old:.5f} 相差 {value-old:+.6f}。")
    lines += ["", "## 每日配对与失败案例", "",
              "先在同频同日平均五次采样。按四频与五天统计 20 格，共享日期和重叠窗口不独立。"]
    for r in overall:
        if r["model"] in (SPEC["focus"], "validation_choice", "H"):
            lines.append(f"- {r['model']} {r['policy']} {r['expert']} 改善 {r['wins']}/{r['cells']} 格，"
                         f"最差 {r['worst']} 为 {r['worst_gain']:+.6f}，4 月 26–27 日与 28–30 日分别为 "
                         f"{r['apr26_27']:+.6f} 和 {r['apr28_30']:+.6f}。")
    lines += ["", "## 训练内预测与迁移", "",
              "上游训练日为样本内预测，未交叉拟合。两阶段都使用过这批验证日，测试日也曾做探索。"
              "测试仅作最终描述。训练日与留出日的日期、假期和交通状态同时变化，不能把差异直接归因于记忆。"]
    for f in FREQ:
        paired = {r["split"]: r for r in risk if r["frequency"] == f and r["seed"] == "42" and r["axis"] == "all"}
        if len(paired) != 3:
            continue
        gains = [float(paired[s]["learned_gain"]) for s in SIDES]
        better = [m for m in "ATC" if any(float(paired["train"][m+"_mae"]) < float(paired[s][m+"_mae"])
                                         for s in SIDES[1:])]
        flag = "泛化风险" if better or (gains[0] > 0 and min(gains[1:]) <= 0) else "未触发预登记风险标记"
        lines.append(f"- {f} 采样 42 的训练、验证、测试改善依次为 "
                     + "、".join(f"{v:+.6f}" for v in gains)+f"。训练误差更小的基模型为 {','.join(better) or '无'}。{flag}。")
    lines += ["", "## 因素对照与解释", "",
              "[逐频配对](pairs.csv) 和 [等权宏平均](macro.csv) 采用左减右，负数表示左侧更优。"
              "反例频率列保留未改善条件。同一模型的仅 Q4 与混合策略分别对两套掩码计分。"
              "具体修坏、修好与翻转见 examples.csv，分层结果在各模型的 groups.csv。",
              "I5 与 I4 的身份宽度为 16 与 20，参数量见 training.csv。F1 的 C 已间接使用六通道。"
              "R2 两项允许抵消，系数相关，不能解释为独立因果贡献。R3 允许越界。"
              "全样本训练配合 Q4 只能说明应用范围。Q4 专训效果仍待独立验证。",
              "H 和名义中点规则源于历史事后复算。测试真值分层仅作事后描述。"
              "单模型种子的结论不能代表跨初始化稳定性。",
              "", "下表按预登记问题固定其余因素。测试差值为事后描述，负值代表左侧误差较小。",
              "", "|左侧|右侧|四频 MAE 差|获益频率数|未改善频率|", "|---|---|---:|---:|---|"]
    for row in macro:
        if (row["split"] == "test" and row["left_policy"] == "all" and row["covered"] == 4 and
                (row["left"] == SPEC["focus"] or row["right"] == SPEC["focus"] or
                 row["left"] in ("I0__F1__R2", "I1__F1__R2", "I2__F1__R2", "I3__F1__R2"))):
            lines.append(f"|{row['left']}|{row['right']}|{row['delta_mae']:+.6f}|{row['wins']}|"
                         f"{row['counterexamples'] or '无'}|")
    lines += ["", "## 复查", "",
              "[字段与重建](FIELDS.md) · [矩阵](matrix.json) · [阶段清单](stages.json) · [验收](QC.json) · [阻断](BLOCKERS.md)"]
    return "\n".join(lines)


FIELDS = """# 逐点明细和表

完整键为 dataset_id、physical_definition_version、split、sampling_seed、date、target_slot、edge_id。
各频 baseline/<频率>/source.json 中日期与道路顺序、日块回放误差、原始来源 SHA、锁定排名和常数均可核查。
同目录 points/<split>_<seed>_<date>.npz 的前两轴为 11…287 与 1406 条字符串道路。
其中 A/T/C 为投影后物理流入，X、q 六通道依次为进、出、起止积存、均速 km/h、快照数。空箱速度和计数为零。
Y 为全量流入。AFR_C、AFR_E 是独立分档，0 为零宽，正间距按固定切点分为 1–4，等于切点留在低档。
replay/<任务键>/points 同名日片只存 FP32 预测 P 和原始 action（λ、α 与 β 或 δ）。
H=T+(C−T)/3，nominal=T+((X0−0.1A)−(T−A))/3，expected 用 q0 代替 0.1A。
constant 使用同频验证常数，constant_Q4 用相应 Q4 的验证常数。only 与 mixed 在 Q4 采用 P，其余分别采用 T、H。
不截断或投影。由 d=P−T，r=Y−T，g=|r|−|r−d| 可无损重算动作与收益。

scores 按采样累计，summary 为等权均值与样本标准差。原始误差和 original，方法误差和 error。
net 为总改善，gain 为平均改善，relative 为相对降幅。good、harm 分别累计正改善和负改善的绝对值。
近零容差 1e-6 用于零动作、残差、平局。direction_hits 分母为 eligible（动作与残差均非零），
conditional_mae 以 moved 为分母。overshoot 表示同向越过目标，worse_overshoot 表示同向超过两倍残差。
negative 和 below_observed 为严格计数。q4 中 impact 为组内改善分摊至全网，original_share 是 T 误差份额。
days 与 daily_cells 为逐日采样与均值，daily_summary 的 difference 为 28–30 日减 26–27 日。
risk 中 bias 为预测减真值，residual 为真值减预测。训练口径只比较 seed 42。groups 合并该侧所有点，
T 与 X 按 1、2、3、5、10、20 左闭分档，gap 和 innovation 按 0.1、0.5、1、2、5 左闭分档。
hour 为日内小时，rest 为官方日型，post_Y_ge20 仅供事后分析。output0/1 与 action 同序。
训练记录按 1–100 轮编号，初始化另计。每任务 34700 次更新。run 路径相对 OUTPUT_ROOT。
artifact_manifest.json 按 parts 列表顺序拼接二进制，逐片检查 bytes 和 sha256 后核对整文件。
"""


def report(batch, folder, req, tick):
    jobs = batch["jobs"]
    counts = defaultdict(int)
    results, training, chosen = {}, [], {}
    blockers = dict(req["blockers"])
    pooled = defaultdict(list)
    write(folder/"matrix.json", batch)
    write(folder/"FIELDS.md", FIELDS)
    for name, checksum in req["parents"].items():
        stage, key = name.split("/")
        row = unseal(receipt(stage, key), dict(batch=BATCH, key=key, stage=stage))
        path = checked(row["product"])
        require(sha(path) == checksum, name)
        results[name] = row
        counts[stage] += 1
        attempt = unseal(checked(row["request"]), dict(stage=stage, key=key, signature=row["signature"]))
        pooled["runtime"].append(dict(stage=stage, key=key, pid=row["pid"], uuid=row["uuid"], index=row["index"],
                                       seconds=row["completed"]-attempt["started"], slots=attempt["slots"],
                                       attempt=attempt["number"], cpus=len(attempt["cpus"]), log=row["request"]["path"]))
        if stage == "selection_lock":
            chosen[key] = read(path)["chosen"].split("__", 1)[1]
        if stage not in ("baseline", "audit", "replay"):
            continue
        tick(name)
        data = read(path)
        dest = folder/stage/key
        dest.mkdir(parents=True)
        if stage == "replay":
            files = data["files"]
            require(len(files) == 65 and all(sum(v["n"] for v in data["checks"][s]["seeds"].values())
                    == POINTS[s] for s in SIDES), key)
            for tag, file in files.items():
                src = checked(file)
                require(src == path.parent/"points"/(tag+".npz"), tag)
        else:
            require(inventory_without_index(path.parent) == data["files"] and data["support"] == POINTS, key)
            if not all(data["available"][s] == ["C", "E"] for s in SIDES):
                blockers[name] = "缺少专家掩码"
            elif data["scores"] != (55 if stage == "audit" else 143):
                blockers[name] = "缺少策略评分"
            for kind in ("scores", "days", "q4", "examples", "risk"):
                file = path.parent/(kind+".csv")
                if file.exists():
                    pooled[kind].extend(records(file))
        # Hard links on CPU2 keep the canonical evidence and the review input byte-identical.
        for src in path.parent.rglob("*"):
            if not src.is_file():
                continue
            dst = dest/src.relative_to(path.parent)
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
    write(folder/"stages.json", results)
    for key, job in jobs.items():
        f = job["frequency"]
        info = dict(key=key, frequency=f, experiment=job["experiment_id"], run=job["run_id"],
                    path=job["result_rel"], width=sum(job["tables"].values()), chosen=job["arm"] == chosen.get(f))
        if "fit/"+key in results:
            file = checked(results["fit/"+key]["product"])
            fit = read(file)
            hist = file.parent/"training_history.json"
            require(sha(hist) == fit["files"][hist.name][1], hist)
            rows = read(hist)
            require(len(rows) == 100 and min(rows, key=lambda r: r["selection_value"])["epoch"] == fit["epoch"], key)
            counts["epochs"] += len(rows)
            info.update(epoch=fit["epoch"], val_mae=fit["mae"], checkpoint=fit["files"]["best_checkpoint.pt"][1],
                        parameters=read(file.parent/"initialization.json")["parameters"],
                        peak_mib=max(r["peak_mib"] for r in rows), seconds=sum(r["epoch_seconds"] for r in rows),
                        points_per_second=POINTS["train"]*len(rows)/sum(r["train_seconds"] for r in rows))
            for r in rows:
                pooled["history"].append(dict(key=key, **{k:v for k,v in r.items() if k != "validation"},
                            **{"mae_"+s:v["mae"] for s,v in r["validation"]["seeds"].items()}))
        if "archive/"+key in results:
            record = read(checked(results["archive/"+key]["product"]))
            require(record["cpu2_verified"] and record["path"] == job["result_rel"]
                    and inventory(OUT/job["result_rel"]) == record["files"], key)
            write(folder/"archive"/(key+".json"), record)
        training.append(info)
    table(folder/"training.csv", training)
    summary = summarize(pooled["scores"])
    paired, macro = comparisons(summary, sorted({j["arm"] for j in jobs.values()}))
    cells, daily = dates(pooled["days"], chosen)
    pooled.update(summary=list(summary.values()), pairs=paired, macro=macro, daily_cells=cells, daily_summary=daily)
    for k, rows in pooled.items():
        if rows:
            table(folder/(k+".csv"), rows)
    expected = dict(prepare=4, cache_q=8, fit=144, selection_lock=4, test_data=4, test_q=8, finish=144,
                    publish=144, archive=144, epochs=14400, replay=144, baseline=4, audit=144)
    for stage, n in expected.items():
        if counts[stage] != n:
            blockers[stage] = f"{counts[stage]}/{n}"
    if any(row["missing"] for row in paired):
        blockers["pairs"] = "预登记配对未覆盖"
    if sum(row["axis"] == "all" for row in pooled["risk"]) != 44:
        blockers["risk"] = "缺少训练内外对照"
    write(folder/"REPORT.md", reference_report(summary, chosen, daily, pooled["risk"], counts, blockers, macro))
    write(folder/"BLOCKERS.md", "# 阻断与恢复\n\n"+("\n".join(f"- 🔴 {k} {v}" for k, v in blockers.items())
          if blockers else "无阻断。")+"\n\n修复来源后使用 --resume --stage all，已验收阶段沿用原收据。")
    qc = dict(batch=BATCH, generation=folder.name, passed=False, eligible=not blockers, counts=dict(counts),
              required=expected, blockers=blockers, delivery_verified=False, commit_requested=req["commit_results"],
              commit_receipt=str(OPS/"commit.json"))
    write(folder/"QC.json", qc)
    files = [dict(path=k, bytes=size, sha256=h) for k, (size, h) in inventory(folder).items()]
    write(folder/"artifact_manifest.json", dict(batch=BATCH, generation=folder.name, files=files))
    return folder/"QC.json"


def inventory_without_index(path):
    files = inventory(path)
    del files["index.json"]
    return files


def delivery(folder, tick):
    source = product_of("report", "combined").parent
    qc = read(source/"QC.json")
    dest = REVIEW/qc["generation"]
    manifest = read(source/"artifact_manifest.json")
    require(shutil.disk_usage(ROOT).free > 3*sum(r["bytes"] for r in manifest["files"])+2**30
            and os.statvfs(ROOT).f_favail > 3*len(manifest["files"]), "checkout space or inodes")
    if not dest.exists():
        stage = dest.with_name("."+dest.name+"."+folder.name)
        tick("lossless checkout")
        deliver(source, stage)
        final = read(stage/"artifact_manifest.json")
        qc.update(delivery_verified=True, passed=qc["eligible"])
        write(stage/"QC.json", qc)
        item = next(e for e in final["files"] if e["path"] == "QC.json")
        item.update(bytes=(stage/"QC.json").stat().st_size, sha256=sha(stage/"QC.json"))
        write(stage/"artifact_manifest.json", final)
        verify_archive(stage, final["files"])
        stage.rename(dest)
    final = read(dest/"artifact_manifest.json")
    verify_archive(dest, final["files"])
    require({e["path"]:e["sha256"] for e in final["files"] if e["path"] != "QC.json"} ==
            {e["path"]:e["sha256"] for e in manifest["files"] if e["path"] != "QC.json"}, dest)
    require(read(dest/"QC.json") == dict(qc, passed=qc["eligible"], delivery_verified=True), dest)
    path = folder/"delivery.json"
    write(path, dict(path=str(dest), manifest=ref(dest/"artifact_manifest.json"), passed=qc["eligible"]))
    return path


def git(*args, stdin=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, input=stdin).strip()


def commit(folder, tick):
    result = read(product_of("deliver", "combined"))
    require(result["passed"], "partial review, no artifact commit")
    dest = Path(result["path"])
    manifest = read(checked(result["manifest"]))
    require(dest == REVIEW/manifest["generation"] and read(dest/"QC.json")["passed"], dest)
    verify_archive(dest, manifest["files"])
    tick("staging verified review")
    rel = str(dest.relative_to(ROOT))
    names = sorted(str(p.relative_to(ROOT)) for p in dest.rglob("*") if p.is_file())
    require(git("branch", "--show-current") == BRANCH and
            set(git("diff", "--cached", "--name-only", "--no-renames").splitlines()) <= set(names), "unrelated index")
    git("add", "--", rel)
    staged = set(git("diff", "--cached", "--name-only", "--no-renames").splitlines())
    require(staged <= set(names) and git("ls-files", "--", rel).splitlines() == names, "staging scope")
    hashes = git("hash-object", "--no-filters", "--stdin-paths", stdin="\n".join(names)+"\n").splitlines()
    blobs = [line.split()[1] for line in git("ls-files", "--stage", "--", rel).splitlines()]
    require(blobs == hashes and all(int(v) <= PART for v in git("cat-file", "--batch-check=%(objectsize)",
            stdin="\n".join(blobs)+"\n").splitlines()), "blob mismatch or too large")
    if staged:
        git("commit", "--only", "-m", "Archive GPU4 local observation calibration "+dest.name, "--", rel)
    require(not git("diff", "HEAD", "--", rel), "review changed")
    info = dict(path=rel, commit=git("log", "-1", "--format=%H", "--", rel),
                files=len(names), manifest=result["manifest"])
    require(info["commit"], "missing review commit")
    write(OPS/"commit.json", info)
    write(folder/"commit.json", info)
    return folder/"commit.json"


def finalize(stage, batch, folder, req, tick):
    if stage == "report":
        return report(batch, folder, req, tick)
    if stage == "deliver":
        return delivery(folder, tick)
    require(req["commit_results"], "explicit commit flag required")
    return commit(folder, tick)
