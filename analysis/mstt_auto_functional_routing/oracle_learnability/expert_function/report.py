"""Publish checked tables and derive all narrative numbers and figures from those tables."""
from collections import defaultdict
import os
from pathlib import Path
import shutil

from ..cost_sensitive.report import merge
from ..frozen.store import KEYS, SIDES, checked, ref
from ..protocol import N, SIZE, W, read, require, sha, write
from .design import HERE, PLAN


def collect(raw, batch):
    paths = defaultdict(list)
    sources, selections, checks, receipts = {}, {}, {}, {}
    for task, r in sorted(batch.done.items()):
        stage, key = task.split("/")
        receipts[task] = {k: v for k, v in r.items() if k != "files"}
        receipts[task]["receipt"] = ref(Path(r["folder"]).parent/"receipt.json")
        files = r["files"]
        if stage == "prepare":
            sources[key] = read(checked(files["source.json"]))
        elif stage == "lock":
            selections[key] = read(checked(files["selection.json"]))
            dest = raw/"parameters"/(key+".npz")
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(checked(files["parameters.npz"]), dest)
            require(sha(dest) == selections[key]["parameters_sha"], key)
        else:
            checks[key] = read(checked(files["checks.json"]))
            for name, item in files.items():
                if name == "checks.json":
                    continue
                path = checked(item)
                if path.suffix == ".csv":
                    stem = path.stem
                    for prefix in ("road_errors", "time_errors", "score_cost_relationship",
                                   "condition_switching", "increment", "selected_regions"):
                        if stem.startswith(prefix+"_"):
                            stem = prefix
                            break
                    paths[stem].append(path)
                else:
                    dest = raw/"detail"/key/name
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(path, dest)
                    require(sha(dest) == item["sha256"], name)
    for name, parts in paths.items():
        merge(parts, raw/(name+".csv"))
    write(raw/"rules_and_features.json", PLAN)
    write(raw/"source_manifest.json", dict(review=batch.source, objects=sources, inputs=batch.inputs,
                                          commit=batch.commit, stages=receipts))
    write(raw/"selection_lock.json", selections)
    shutil.copyfile(HERE/"README.md", raw/"README.md")
    return selections, checks


def figures(raw, key, spec, load):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    folder = raw/"figures"
    folder.mkdir(exist_ok=True)
    records = []
    def finish(fig, name, inputs):
        file = folder/(key+"_"+name+".png")
        fig.tight_layout()
        fig.savefig(file, dpi=145)
        plt.close(fig)
        records.append(dict(path=str(file.relative_to(raw)), sha256=sha(file),
                            inputs={str(p.relative_to(raw)): sha(p) for p in inputs}))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    response = load("response", key)
    rows = response[(response.field == "true_inflow") & (response.part == "final") & (response.state == "inflow")]
    for j in (0, 1):
        axes[0].plot(rows.y, rows["pred"+str(j)], "o-", label="Expert "+str(j))
    axes[0].plot(rows.y, rows.y, "k:", label="Identity")
    axes[0].set(xlabel="Mean actual inflow", ylabel="Mean predicted inflow", title=key+" / test")
    axes[0].legend()
    curves = load("selective_switching", key)
    for stage in ("pre", "post"):
        chosen = spec["selection"]["inflow"][stage+"_ROAD-COST"]
        r = curves[(curves.scope == "pooled") & (curves.target == "inflow") & (curves.curve == chosen["curve"])]
        axes[1].plot(r.coverage, r.net, "o-", label=stage)
        pt = r[r["index"] == chosen["index"]]
        axes[1].scatter(pt.coverage, pt.net, s=90, facecolors="none", edgecolors="k")
    axes[1].set_xscale("symlog", linthresh=.001)
    axes[1].axhline(0, color="grey", lw=.8)
    axes[1].set(xlabel="Actual coverage", ylabel="Net gain vs ROAD-COST", title="Validation-locked cutoffs")
    axes[1].legend()
    finish(fig, "response", [raw/"response.csv", raw/"selective_switching.csv", raw/"selection_lock.json"])
    for m in dict.fromkeys([spec["v5"]]+({"C_day": ["T-CE", "T-MAE"], "E_day": ["F16"]}.get(key, []))):
        source = raw/"detail"/key/"test"/f"road_time_errors_{m}_road_tod.npz"
        with np.load(source, allow_pickle=False) as z:
            roads = z["road_id"].reshape(N, W)[:, 0]
            ids = spec["ranks"][m]["road"][:24]
            require(np.all(z["tod"].reshape(N, W) == np.arange(11, 288)), "heatmap slots")
            risk = z["high_regret"].reshape(N, W)[ids]
        fig, ax = plt.subplots(figsize=(12, 6))
        img = ax.imshow(risk, aspect="auto", interpolation="nearest", cmap="inferno",
                        extent=(10.5, 287.5, len(ids)-.5, -.5))
        ax.set_yticks(range(len(ids)), roads[ids], fontsize=7)
        ax.set(xlabel="Target slot (5 min)", title=f"{key} / {m} / test, roads ranked by validation regret")
        fig.colorbar(img, ax=ax, label="High-gap regret per row")
        finish(fig, m, [source, raw/"selection_lock.json"])
    return records


def fmt(x):
    import pandas as pd
    return "缺" if pd.isna(x) else f"{x:.6f}"


def narrative(raw, specs, qc):
    import pandas as pd
    from functools import lru_cache

    @lru_cache(None)
    def data(name):
        return pd.read_csv(raw/(name+".csv"), dtype={"road_id": str, "date": str}, low_memory=False)

    def load(name, key, split="test"):
        df = data(name)
        return df[(df.key == key) & (df.split == split)]

    def one(df, **filters):
        for k, v in filters.items():
            df = df[df[k] == v]
        require(len(df) == 1, (filters, len(df)))
        return df.iloc[0]

    lines = ["# AFR 冻结双专家的功能分工与路由错误", "",
             f"状态 {qc['status']}。完成 {len(qc['objects'])}/8 个对象。缺口见 BLOCKERS.md。",
             "以验证集选定的方法和阈值读取测试结果。既有测试结果已公开，本次属于探索性复核。"
             "所有增益均按基准减当前计算，正值表示改善。专家编号只在同一对象内比较。", "",
             "## 测试流入 MAE", "",
             "|对象|TimeE|固定|融合|Oracle|道路投票|道路代价|输入最优|输入选择性|后置最优|后置选择性|v5 最优|静态收益|输入选择性相对道路增益|相对固定兑现率|",
             "|---|"+"---:|"*14]
    details, tasks, plots, summary = [], [], [], []
    for key in KEYS:
        if key not in qc["objects"]:
            lines.append("|"+key+"|"+"缺|"*14)
            continue
        spec = specs[key]
        choice = spec["selection"]["inflow"]
        method = spec["v5"]
        pool = load("rule_metrics", key)
        def row(m, t="inflow"):
            return one(pool, method=m, fit_target=t)
        v5 = row(method, "archive")
        pre, post = row(choice["pre"]), row(choice["post"])
        best, later = row("select-pre_any"), row("select-post_any")
        road, vote = row("ROAD-COST"), row("ROAD-VOTE")
        values = dict(timee=road.timee, fixed=road.fixed, blend=road.blend, oracle=road.oracle,
                      vote=vote.inflow, road=road.inflow, pre=pre.inflow, selective=best.inflow,
                      post=post.inflow, selective_post=later.inflow, v5=v5.inflow, static=road.static_gain,
                      dynamic=best.dynamic_gain, recovery=best.recovery)
        lines.append("|"+key+"|"+"|".join(map(fmt, values.values()))+"|")
        summary.append(dict(key=key, **values))
        tasks.append("|"+key+"|"+"|".join(map(fmt, (road.task_fixed, road.task_oracle, road.task,
            best.task, row("select-pre_any", "task").task, v5.task, best.final_inflow, best.final_outflow,
            best.final_accumulation_start, best.final_accumulation_end, best.objective)))+"|")
        selected = choice["pre_ROAD-COST"]
        curve = one(load("selective_switching", key), target="inflow", scope="pooled",
                    curve=selected["curve"], index=selected["index"])
        by_day = load("metrics_by_day_seed", key)
        days = by_day[(by_day.scope == "date") & (by_day.method == "select-pre_ROAD-COST")
                      & (by_day.fit_target == "inflow")]
        require(len(days) == 5, "test days")
        groups = load("expert_conditional", key)
        primary = groups[groups.field.isin(["observed", "density", "period", "indegree", "outdegree",
                                          "speed", "trend", "rest"])]
        primary = primary.assign(signal=primary.fraction*primary.inflow_within.abs())
        signal = primary.nlargest(1, "signal").iloc[0]
        geometry = load("candidate_geometry", key)
        g = one(geometry, state="inflow", part="final", expert=0)
        h = one(geometry, state="inflow", part="final", expert=1)
        raw_g = one(geometry, state="inflow", part="raw", expert=0)
        scene = load("sampling_stability", key)
        scene = scene[scene.target == "inflow"]
        total = scene.support.sum()
        stable = scene[scene.agreement == 5]
        pairs = load("sampling_pairs", key)
        pairs = pairs[(pairs.target == "inflow") & (pairs.high_draws > 0)]
        def weighted_change(sign):
            part = pairs[pairs.sign_product == sign]
            return (part["count"]*part.support).sum()/part.support.sum() if len(part) else float("nan")
        road_table = load("road_errors", key)
        roads = road_table[road_table.method == method]
        hardest = one(roads, oracle_rank=1)
        worst = one(roads, regret_rank=1)
        times = load("time_errors", key)
        slot = one(times, field="tod", method=method, regret_rank=1)
        dec = load("router_error_decomposition", key)
        def category(label):
            return one(dec, target="inflow", method=method, default="ROAD-COST", category=label)
        harm, miss, fix = map(category, ("harmful", "missed", "corrected"))
        concentration = load("error_concentration", key)
        def shares(axis, basis):
            return " / ".join(fmt(one(concentration, axis=axis, basis=basis, top=t, method=method, scope="pooled").share)
                              for t in (.01, .05, .1))
        pref = load("road_preferences", key)
        r = one(pref, method=method)
        high = one(load("gap_errors", key), method=method, target="inflow", field="high_inflow", group=1)
        joint = load("hotspots_by_date", key)
        joint = joint[(joint.method == method) & (joint.axis == "road*tod")]
        top = joint.groupby(["road_id", "tod"]).risk.mean().idxmax()
        risk = joint[(joint.road_id == top[0]) & (joint.tod == top[1])]
        locked = spec["curves"]["inflow"][selected["curve"]]
        observed = one(groups, field="observed", group=0)
        signals = load("score_cost_relationship", key)
        signals = signals[signals.method == method].sort_values("group")
        val_road = one(load("rule_metrics", key, "validation"), method="ROAD-COST", fit_target="inflow")
        costs = load("selective_switching", key)
        costs = costs[(costs.curve == selected["curve"]) & (costs.target == "inflow") &
                      (costs.scope == "pooled") & costs.requested.isin([.001, .01, .1])]
        details.extend(["", "### "+key, "",
            f"- 两候选流入平均绝对距离从 raw {fmt(raw_g.abs_diff)} 到 final {fmt(g.abs_diff)}，"
            f"投影后偏差分别为 {fmt(g.bias)}、{fmt(h.bias)}，夹住真值的比例 {fmt(g.between)}。"
            f"训练仿射关系的测试残差 MAE 为 {fmt(g.affine_mae)}。按样本占比乘路内偏移绝对值排序，"
            f"首个输入条件为 {signal.field} 组 {int(signal.group)}（n={int(signal.support)}），"
            f"平均 D 为 {fmt(signal.inflow_D)}，扣除训练道路均值后为 {fmt(signal.inflow_within)}。"
            f"五采样严格同号占 {fmt(stable.support.sum()/total)}，有精确平局占 "
            f"{fmt(scene.loc[scene.agreement == 0, 'support'].sum()/total)}。",
            f"- 末步观测流入为零时，专家 1 胜率 {fmt(observed.inflow_winner)}，平均 D "
            f"{fmt(observed.inflow_D)}。同场景至少一侧高代价的配对，异号 / 同号时快照计数平均绝对变化 "
            f"{fmt(weighted_change(-1))} / {fmt(weighted_change(1))}。道路先验验证 / 测试收益 "
            f"{fmt(val_road.static_gain)} / {fmt(road.static_gain)}。静态拓扑规则与单独时间规则的测试 MAE "
            f"{fmt(row('STATIC').inflow)} / {fmt(row('TIME').inflow)}。",
            f"- 验证选出输入 {choice['pre']}、后置 {choice['post']}、v5 {method}。"
            f"输入选择性总方案为 {choice['pre_any']['curve']} 第 {choice['pre_any']['index']} 档。"
            f"单独以道路代价为默认，{selected['curve']} 第 {selected['index']} 档验证净收益 "
            f"{fmt(locked['validation_gain'][selected['index']])}，测试覆盖 {fmt(curve.coverage)}，"
            f"收益 {fmt(curve.benefit)}，损害 {fmt(curve.harm)}，净收益 {fmt(curve.net)}，"
            f"正收益日期 {int((days.dynamic_gain > 1e-10).sum())}/5，剩余空间 {fmt(curve.cost-curve.oracle)}。"
            + ("验证选择保留默认，未取得新的切换证据。" if selected["index"] == 0 else
               "测试有益切换抵过损害。" if curve.net > 0 else "测试有益切换未能抵过损害。"),
            "- 同一曲线在验证目标 0.1%、1%、10% 档的测试实际覆盖与净收益依次为 "
            + "、".join(f"{fmt(v.coverage)} 与 {fmt(v.net)}" for v in costs.itertuples())+"。"
            f"v5 最低和最高非空分数箱的平均 D 为 {fmt(signals.iloc[0].D)} 和 {fmt(signals.iloc[-1].D)}。"
            + ("相对道路默认，主要代价来自错失机会。" if miss.regret >= harm.regret else
               "相对道路默认，主要代价来自有损切换。"),
            f"- 训练道路代价偏向 1 的比例 {fmt(r.default1)}，v5 选 1 的比例 {fmt(v5.inflow_route1)}。"
            f"路内分数与 D 的相关为 {fmt(r.within_corr)}，分数变动却不跨界的道路 {int(r.varying_no_cross)} 条。"
            f"事后按路改默认可降 {fmt(r.default_error)}，其余路内空间 {fmt(r.within_space)}。"
            f"相对道路默认纠正 {fmt(fix.gain)}，有损切换 {fmt(harm.regret)}，错失 {fmt(miss.regret)}。"
            f"高代价 n={int(high.support)}，错选率 {fmt(high.wrong)}，额外代价贡献 {fmt(high.regret_contribution)}，"
            f"净收益贡献 {fmt(high.gain_contribution)}。",
            f"- Oracle MAE 最高道路 {hardest.road_id}（{fmt(hardest.oracle)}）。路由代价最高道路 "
            f"{worst.road_id}（n={int(worst.support)}，组内 {fmt(worst.regret)}，全量 {fmt(worst.regret_contribution)}），"
            f"最高 slot {int(slot.tod)}（n={int(slot.support)}，组内 {fmt(slot.regret)}，全量 {fmt(slot.regret_contribution)}）。"
            f"事后最高组合 {top[0]} × {int(top[1])}（n={int(risk.support.sum())}）逐日组内代价 "
            + " / ".join(map(fmt, risk.risk))+"。",
            f"- 排名前 1% / 5% / 10% 的代价占比。道路事后 {shares('road','posthoc')}，验证冻结 "
            f"{shares('road','validation')}。时隙事后 {shares('tod','posthoc')}，验证冻结 {shares('tod','validation')}。",
            f"![响应与切换](figures/{key}_response.png)", f"![高代价热图](figures/{key}_{method}.png)"])
        if key == "C_day":
            obs = load("condition_switching", key)
            zeros = load("zero_concentration", key)
            for m in ("M16", "F16", "T-MAE", "T-CE", "router"):
                item = one(pref, method=m)
                zero, nonzero = [one(obs, method=m, field="zero", group=i) for i in (1, 0)]
                details.append(f"- {m} 至少九成固定偏好道路 {int(item.fixed90)} 条，平均熵 {fmt(item.entropy)}，"
                               f"与 Oracle 多数一致率 {fmt(item.majority_match)}。末步流入零 / 非零相对固定贡献 "
                               f"{fmt(zero.fixed_gain_contribution)} / {fmt(nonzero.fixed_gain_contribution)}。"
                               f"零观测组正向道路收益中前 5% 的份额 "
                               f"{fmt(one(zeros, method=m, zero=1, baseline='GLOBAL').top5_positive_share)}。")
        if key == "E_day":
            for name in ("F16", "F16-best_inflow_mae", "F16-best_inflow_ba"):
                item = row(name, "archive")
                details.append(f"- {name} 的流入 BA {fmt(item.inflow_balanced_accuracy)}，"
                               f"流入 MAE {fmt(item.inflow)}，选 1 比例 {fmt(item.inflow_route1)}。")
        if key.endswith("_day"):
            pairs = load("pair_switching", key)
            increments = load("increment", key)
            for item in pairs.itertuples():
                if item.method not in ("T-CE", "F16", "F16-best_inflow_mae", "F16-best_inflow_ba"):
                    continue
                daily = increments[(increments.method == item.method) & (increments.baseline == item.baseline)
                                   & (increments.field == "date")]
                change = (f"平均 |p1−0.5| 变化 {fmt(item.confidence_change)}，"
                          if hasattr(item, "confidence_change") and pd.notna(item.confidence_change) else "")
                details.append(f"- {item.method} 相对 {item.baseline} 改选 {fmt(item.switch)}，{change}"
                               f"收益 {fmt(item.benefit)}，损害 {fmt(item.harm)}，净收益 {fmt(item.net)}，"
                               f"高代价贡献 {fmt(item.high_net)}，正收益日期 {int((daily.net > 0).sum())}/5。")
        plots.extend(figures(raw, key, spec, load))
    write(raw/"figures.json", plots)
    if summary:
        pd.DataFrame(summary).to_csv(raw/"summary.csv", index=False)
        metrics = data("rule_metrics")
        fields = ["inflow", "task", "rmse", "wape", "inflow_regret", "dynamic_gain", "recovery"]
        macro = metrics.groupby(["split", "family", "method", "fit_target"])[fields].mean()
        macro["objects"] = metrics.groupby(["split", "family", "method", "fit_target"]).size()
        macro.to_csv(raw/"macro_metrics.csv")
    lines.extend(["", "## 四状态对照", "",
        "|对象|固定任务|任务 Oracle|流入道路规则任务|流入选择性任务|任务选择性任务|v5 任务|流入|流出|期初存量|期末存量|物理目标|",
        "|---|"+"---:|"*11, *tasks,
        "后五列使用流入输入侧选择性方案。融合为软组合，硬路由兑现率以固定误差减 Oracle 为分母，空间 ≤1e−10 留空。",
        "", "## 分工、兑现与错误位置", "图中圈出验证选定的覆盖档。热图按验证总 regret 取前 24 条道路，颜色为高 gap 额外代价除以单元全部支持。", *details,
        "", "## 结论与边界", ""])
    if summary:
        frame = pd.DataFrame(summary)
        lines.extend([f"- 功能差异由同一物理样本上的输出、投影差异及条件成本支持。各对象的方向和偏移见上节，"
                      "不能从候选距离或赢家频数推断网络内部机制。",
                      f"- 固定到道路默认有正收益的对象 {int((frame.static > 1e-10).sum())}/{len(frame)}，"
                      f"输入选择性进一步超过道路默认的对象 {int((frame.dynamic > 1e-10).sum())}/{len(frame)}。"
                      "后置选择依赖两个候选，不能由此推出节省前向计算。",
                      "- 上述逐对象定位分开了难预测道路和错选成本。重点复核验证冻结后仍集中的位置，"
                      "并比较错失和有损切换贡献。日期是重复单位，五次抽样共享日期和模型。"])
    lines.extend(["- 硬选择稳定无法证明未用时间。有限规则的负结果不能排除其他可见信息的作用。"
                  "建议先用独立日期复核收益为正的条件和高损区域，再考虑研究分数与条件代价的偏差。"
                  "缺少逐车身份的局部观测比例无法解释个体采样机制。"])
    return "\n".join(lines)


def publish(raw, signature, batch, barrier):
    os.environ["MPLCONFIGDIR"] = str(batch.scratch/"matplotlib")
    specs, checks = collect(raw, batch)
    complete = set(checks) == set(KEYS) and len(batch.done) == 24 and not batch.errors and barrier is not None
    for key, sides in checks.items():
        require(set(sides) == set(SIDES) and key in specs, key)
        for side, item in sides.items():
            require(item["rows"] == SIZE*(25 if side == "test" else 20)
                    and item["routers"] == (8 if key in ("C_30min", "C_day") else 7)
                    and item["tables"]["router_error_decomposition"] == 16*item["routers"], key)
    count = sum(s["test"]["routers"] for s in checks.values())
    qc = dict(generation=raw.name, status="complete" if complete else "partial", passed=complete,
              objects=checks, routers=count, v5=count-len(checks), stages=sorted(batch.done),
              barrier=barrier, blockers=batch.errors, signature=signature)
    if complete:
        require(count == 58, "router inventory")
    if barrier:
        shutil.copyfile(checked(barrier), raw/"barrier.json")
    write(raw/"REPORT.md", narrative(raw, specs, qc))
    write(raw/"QC.json", qc)
    write(raw/"BLOCKERS.md", "# "+qc["status"]+"\n\n"+("\n".join(
        f"- {k} {v}" for k, v in batch.errors.items()) or "无"))
    entries = [dict(ref(p), path=str(p.relative_to(raw))) for p in sorted(raw.rglob("*")) if p.is_file()]
    write(raw/"artifact_manifest.json", dict(generation=raw.name, signature=signature, status=qc["status"],
          reassemble="Concatenate parts in listed order outside Git, verify bytes and SHA-256.", files=entries))
