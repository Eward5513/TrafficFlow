"""Report-only uses sealed evidence, never launches a model or fits on evaluation data."""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .pack import pack, verify
from .protocol import (FREQS, PERIODS, RANDOM, REPORT, SLOTS, InterventionSpec, arrays, digest, read,
                       read_published, require, write)
from .scores import table
from .statistics import SAMPLING_SHAPE, check_sampling, unit


def slot_mean(value, layout, name, tail=()):
    """Reduce only the explicit leading time/head axes. Preserve slots and optional columns."""
    expected = layout + tail
    require(layout[-1] == len(SLOTS) and value.shape == expected,
            f"{name}: expected {expected}, got {value.shape}")
    axes = {(8,): (), (12, 8): (0,), (12, 4, 8): (0, 1)}[layout]
    return value.mean(axis=axes) if axes else value


PROFILE_LAYOUT = {"cancellation": (8,), "Z_norm": (12, 8),
                  **{k: (12, 4, 8) for k in ("C_effective", "C_mass32", "B_mean", "B_top_share",
                                              "U_norm", "V2_norm", "output_mean")}}
SENSITIVITY = "组内方差占比描述同一真实状态的观测扰动敏感性。是否有害需结合 LOO 和环换干预判断。"


def alignment(root, dst):
    profiles = {}
    for freq in FREQS:
        folder = root / freq / "arrays"
        with np.load(folder / "parameters.npz") as a:
            w = abs(a["W"].astype(float))
        views = []
        for period in PERIODS:
            with np.load(folder / f"roads/train_{period}.npz") as a:
                views.append(np.concatenate([unit(w), unit(a["C"].mean((0,1))), unit(a["B"].mean((0,1)))], -1))
        profiles[freq] = np.stack(views)
    records = {}
    def assignment(left, right):
        cost = 1 - unit(left) @ unit(right).T
        require(np.isfinite(cost).all(), "undefined similarity in matching")
        return cost, linear_sum_assignment(cost)[1]

    ref = profiles[FREQS[0]]
    for freq in FREQS[1:]:
        other = profiles[freq]
        cost, order = assignment(ref.mean(0), other.mean(0))
        alternatives = np.stack([assignment(x,y)[1] for x,y in zip(ref, other)])
        stable = (alternatives == order[None]).mean(0)
        records[freq] = dict(cost=cost.tolist(), permutation=order.tolist(), stable=stable.tolist(),
                             period_matches=alternatives.tolist(), unaligned=float(cost.trace()/8),
                             matched=float(cost[SLOTS, order].mean()),
                             random=[float(cost[SLOTS, np.random.default_rng(s).permutation(8)].mean()) for s in RANDOM])
    write(dst / "manifests/alignment.json", records)
    return records


def figure(dst, title, values, *, centered=False, labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dst.parent.mkdir(exist_ok=True, parents=True)
    fig, ax = plt.subplots(figsize=(11,4), layout="constrained")
    opts = {}
    if centered:
        limit = np.nanmax(abs(values))
        opts.update(vmin=-limit, vmax=limit, cmap="RdBu_r")
    image = ax.imshow(values, aspect="auto", interpolation="nearest", **opts)
    if labels:
        ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title, fontsize=9)
    fig.colorbar(image, ax=ax)
    fig.savefig(dst, dpi=145)
    plt.close(fig)


def effect(scores, op, stage, slots=SLOTS, **kwargs):
    key = InterventionSpec(op, stage, slots, **kwargs).key
    return scores["keys"].tolist().index(key)


def summarize_scores(base, dst, freq, split):
    with np.load(base / f"arrays/scores_{split}.npz") as a:
        scores = dict(a)
    out = dst / "figures" / freq
    rows = []
    for i, key in enumerate(scores["keys"]):
        days = scores["worst_index"][i,0,1,0,0]
        rows.append(dict(frequency=freq, split=split, key=key, windows=scores["windows"][i],
                         native=scores["native"][i,0,1,0,0], final=scores["candidate"][i,0,1,0,0],
                         raw_delta=scores["day_equal"][i,0,0,0,0], final_delta=scores["day_equal"][i,0,1,0,0],
                         percent=scores["relative_mae_pct"][i,0,1,0], worst_date=scores["date"][days] if days>=0 else "",
                         worst_effect=scores["worst_delta"][i,0,1,0,0],
                         seed_std=scores["delta_std"][i,0,1,0,0],
                         physical_nonworse=scores["physical_below_sum_nonworse"][i,1,0]))
    table(dst / f"tables/{freq}_{split}_interventions.csv", rows)
    d = scores["day_equal"][..., 0, 0]
    for op, stage in (("remove","B"), ("zero","J"), ("only","B")):
        ix = [effect(scores, op, stage, (j,)) for j in SLOTS]
        values = [d[ix, 0, 0], d[ix, 0, 1]]
        labels = ["raw", "final"]
        if op != "only":
            for h in range(4):
                values.append(d[[effect(scores, op, stage, (j,), heads=(h,)) for j in SLOTS],0,1])
                labels.append(f"head {h}, seed42")
        for i, period in enumerate(scores["period"]):
            values.append(scores["delta_period"][i,ix,0,1,0,0])
            labels.append(period)
        for i, name in enumerate(scores["strata"]):
            if name.startswith(("flow_", "nid_", "snapshot_")) and "random" not in name:
                values.append(d[ix, i, 1])
                labels.append(name)
        figure(out / f"{split}_{op}.png", f"{freq} {split} {op} | inflow MAE change vs SPA | slot",
               np.stack(values), centered=True, labels=labels)
    pair = np.full((8,8), np.nan)
    for (j,k), value in zip(scores["pair_slots"], scores["pair_effect"]):
        pair[j,k] = pair[k,j] = value[0,1,0]
    figure(out / f"{split}_pair.png", f"{freq} {split} paired interaction | seed 42", pair, centered=True)
    if "E" in scores["keys"]:
        figure(out / f"{split}_baseline.png", f"{freq} {split} SPA - E | final inflow MAE by stratum",
               -d[-1,:,1][None], centered=True)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(layout="constrained")
    for order in ("rank", *RANDOM):
        ks = (1,2,4,6,8)
        ax.plot(ks, [d[effect(scores, "keep", "B", reference=f"{order}_{k}"),0,1] for k in ks],
                marker="o", label=str(order))
    ax.set(xlabel="kept proxies", ylabel="inflow MAE change", title=f"{freq} {split}, sampling seed 42")
    ax.legend()
    fig.savefig(out / f"{split}_keep.png")
    plt.close(fig)
    return scores


def descriptive(base, dst, freq, identity):
    folder = dst / "figures" / freq
    with np.load(base / "arrays/labels.npz") as labels:
        order = np.lexsort((labels["flow_mean"], labels.get("nid", labels["flow"])))
    arrays(dst / f"manifests/{freq}_order.npz", road_index=order)
    with np.load(base / "arrays/readout.npz") as a:
        figure(folder / "W.png", f"{freq} signed readout | class then flow order", a["W"][:,order], centered=True)
        weights = a["effective"]
        require(weights.shape == (8,), f"{freq} W effective shape {weights.shape}")
    names = ("P_cosine", "C_cosine", "Z_cosine", "B_cosine", "output_pair", "C_effective",
             "B_mean", "U_norm", "Z_norm", "V2_norm", "output_mean", "generation", "cancellation",
             "C_mass32", "B_top_share", "C_lift", "B_lift", "output_lift", "W_abs_lift")
    averages = {}
    for split in ("train", "validation", "test"):
        rows = [r for r in identity["rows"] if r["split"] == split]
        totals = {}
        for r in rows:
            uid = r["uid"]
            with np.load(base / f"arrays/descriptive/{uid}.npz") as a:
                for k in names:
                    value = a[k]
                    if k in PROFILE_LAYOUT or k == "generation":
                        expected = (8, 1406) if k == "generation" else PROFILE_LAYOUT[k]
                        require(value.shape == expected, f"{uid} {k}: expected {expected}, got {value.shape}")
                    if k in totals:
                        require(value.shape == totals[k].shape, f"{uid} {k} profile shape changed")
                    totals[k] = totals.get(k, 0) + value
            if r["anchor"]:
                with np.load(base / f"arrays/anchors/{uid}.npz") as a:
                    for key in "CB":
                        view = a[key][-1, 0]
                        if key == "B":
                            view = view.T
                        figure(folder / f"{uid}_{key}.png", f"{uid} {key} | t11 h0 | class then flow",
                               view[:,order])
        for k, v in totals.items():
            totals[k] = v / len(rows)
            if k.endswith(("cosine", "pair")):
                layout = SAMPLING_SHAPE[k.split("_")[0]]
                figure(folder / f"{split}_{k}.png", f"{freq} {split} {k} mean over windows and available heads/time",
                       slot_mean(totals[k], layout, k, (8,)), centered=True)
        averages[split] = totals
    return weights, averages


def evidence(base, dst, freq, identity, report):
    weights, desc = descriptive(base, dst, freq, identity)
    splits = ("validation", "test")
    scores = {split: summarize_scores(base, dst, freq, split) for split in splits}
    variance = {}
    for split in splits:
        with np.load(base / f"arrays/sampling_{split}.npz") as a:
            check_sampling(a, split)
            variance[split] = {k: slot_mean(a[k + "_fraction"], SAMPLING_SHAPE[k], k)
                               for k in ("P", "C", "B", "Z", "output")}
        figure(dst / f"figures/{freq}/{split}_sampling.png", f"{freq} {split} seed within / total",
               np.stack(list(variance[split].values())), labels=list(variance[split]))
    report.extend([f"## {freq}", "", f"E 对照 {identity['baseline']}。道路类别 {read(base / 'manifests/classes.json')['nid']}。",
                   "", "### RQ1–RQ4　生成、收集、分发及关闭槽位的作用", "",
                   "|槽位|有效 W 道路|C 有效道路|平均 B|输出贡献范数|删除 Δ 验证 / 测试|清零 Δ 测试|仅保留 Δ 测试|删除证据|",
                   "|---|---|---|---|---|---|---|---|---|"])
    def delta(split, op, stage, slots=SLOTS, **kwargs):
        a = scores[split]
        return float(a["day_equal"][effect(a, op, stage, slots, **kwargs),0,1,0,0])

    cards = []
    comparisons = []
    for j in SLOTS:
        card = dict(frequency=freq, proxy=j, W_effective=weights[j], within_interpretation=SENSITIVITY)
        for split in splits:
            current = desc[split]
            for k, layout in PROFILE_LAYOUT.items():
                card[split+"_"+k] = slot_mean(current[k], layout, k)[j]
            card[split+"_top_generator"] = identity["nodes"][current["generation"][j].argmax()]
            for key, v in variance[split].items():
                card[split+"_within_"+key] = v[j]
            a = scores[split]
            remove = effect(a, "remove", "B", (j,))
            names = a["strata"].tolist()
            for kind in ("flow","degree","nid"):
                for label in range({"flow":3,"degree":5,"nid":4}[kind]):
                    name = f"{kind}_{label}"
                    if name not in names:
                        continue
                    cols = [names.index(name), *(names.index(f"{kind}_random{s}_{label}") for s in RANDOM)]
                    row = dict(frequency=freq, split=split, proxy=j, group=name,
                               road_windows=a["support"][remove,cols[0],0,0])
                    for field in ("W_abs_lift","C_lift","B_lift","output_lift"):
                        layout = (8,) if field == "W_abs_lift" else (12, 4, 8)
                        v = slot_mean(current[field], layout, field, (len(names),))[j, cols]
                        row.update({field: v[0], field+"_minus_shuffle": v[0]-v[1:].mean()})
                    impact = a["day_equal"][remove,cols,1,0,0]
                    row.update(remove=impact[0], remove_minus_shuffle=impact[0]-impact[1:].mean())
                    comparisons.append(row)
            card[split+"_worst_day"] = a["worst_delta"][remove,0,1,0,0]
            card[split+"_negative"] = a["physical_negative_rate"][remove,1,0]
            card[split+"_below_nonworse"] = a["physical_below_sum_nonworse"][remove,1,0]
            for op, stage in (("remove","B"), ("zero","J"), ("only","B")):
                card[split+"_"+op] = delta(split, op, stage, (j,))
            for stage in "PCBZ":
                for op, ref in (("mean","train"), ("swap","period_swap"), ("swap","date_swap"), ("loo","others")):
                    if op == "loo" and stage == "Z":
                        continue
                    card[f"{split}_{stage}_{ref}"] = delta(split, op, stage, (j,), reference=ref)
            card[split+"_head_remove"] = [delta(split, "remove", "B", (j,), heads=(h,)) for h in range(4)]
            card[split+"_time_remove"] = [delta(split, "remove", "B", (j,), history=(t,)) for t in (0,5,11)]
            card[split+"_max_pair_abs"] = abs(a["pair_effect"][(a["pair_slots"]==j).any(1),0,1,0]).max()
        v, t = card["validation_remove"], card["test_remove"]
        eps = max(1e-5, *(abs(delta(split, "identity", "B")) for split in splits))
        card["evidence"] = ("SUPPORTED_IN_AUDIT" if min(t,v) > eps else "COUNTEREVIDENCE" if max(t,v) < -eps
                            else "INCONCLUSIVE" if v*t < 0 else "DESCRIPTIVE_ONLY")
        card["mass_vs_value"] = bool(card["test_B_mean"] > .125 and card["test_output_mean"] < desc["test"]["output_mean"].mean())
        report.append(f"|{j}|{weights[j]:.2f}|{card['test_C_effective']:.2f}|{card['test_B_mean']:.4f}|"
                      f"{card['test_output_mean']:.4f}|{v:+.6g} / {t:+.6g}|{card['test_zero']:+.6g}|"
                      f"{card['test_only']:+.6g}|{card['evidence']}|")
        cards.append(card)
    table(dst / f"tables/{freq}_class_controls.csv", comparisons)
    report.extend(["", "质量高于均匀值但贡献小于槽位平均的测试槽位为 " +
                   str([c["proxy"] for c in cards if c["mass_vs_value"]]) + "。",
                   "", "### RQ5–RQ7　采样、状态和结构假设", "", SENSITIVITY, ""])
    recommendations = []
    for op, stage, ref, question in (
            ("mean","P","train","共享查询"), ("mean","C","train","共享收集"), ("mean","B","train","共享分发"),
            ("current_step","P","","逐时刻查询"), ("loo","P","others","生成可靠性"),
            ("loo","C","others","收集可靠性"), ("loo","B","others","分发可靠性"),
            ("swap","P","period_swap","时段条件生成"), ("swap","P","date_swap","跨日生成稳定性")):
        v,t = [delta(split, op, stage, reference=ref) for split in splits]
        status = ("两侧误差均升高" if min(v,t)>1e-5 else "两侧误差均降低" if max(v,t)<-1e-5 else "方向不稳或效应小")
        recommendations.append(dict(frequency=freq, question=question, validation=v, test=t, observation=status))
        report.append(f"- {question}（{op} {stage} {ref}）验证 {v:+.6g}，测试 {t:+.6g}。{status}。")
    for split in splits:
        a = scores[split]
        s = variance[split]
        report.append(f"- {split} 的 P、C、B 组内方差占比按槽位平均为 " +
                      "、".join(f"{np.nanmean(s[k]):.3g}" for k in "PCB") + "。")
        if "E" in a["keys"]:
            values = -a["day_equal"][-1,:,1,0,0]
            report.append(f"- {split} 同窗 SPA 减 E 的 final inflow MAE 为 " +
                          "，".join(f"{name} {values[a['strata'].tolist().index(name)]:+.5g}"
                                   for name in ("all","snapshot_zero","flow_2")) + "。")
            report.append("- 分时段差值为 " + "，".join(
                f"{period} {-a['delta_period'][i,-1,0,1,0,0]:+.5g}"
                for i,period in enumerate(a["period"])) + "。")
            with np.load(base / f"arrays/node_metrics_{split}.npz") as nodes:
                delta_node = nodes["scores"][0,1,:,0,0] - nodes["scores"][-1,1,:,0,0]
                report.append("- 道路差值最大的三个节点为 " + "，".join(
                    f"{identity['nodes'][i]} ({delta_node[i]:+.5g})"
                    for i in np.argsort(-delta_node,kind="stable")[:3]) + "。仅作定位。")
    costs = read(base / "tables/benchmark.json")["measurements"]
    times = [r for r in costs if "windows_s" in r]
    report.extend(["", "### 成本与全量评价", ""])
    published = read(base / "manifests/official.json")
    require(digest(published) == identity["official"], f"{base} changed official evidence")
    for role, record in identity["models"].items():
        meta = read_published(published[role], "run_metadata.json")
        metrics = read_published(published[role], "test_sampling_metrics.json")
        report.append(f"- {role} 全量测试流入 MAE {metrics['mean']['inflow_mae']:.6g} ± "
                      f"{metrics['std']['inflow_mae']:.6g}，共 {record['parameters']} 参数，"
                      f"训练流程 {meta['total_experiment_wall_time_sec']:.1f} 秒。")
    for cost in costs:
        if cost["module"] == "forward":
            report.append(f"- {cost['role']} batch {cost['batch']} 同卡前向 {cost['windows_s']:.2f} 窗/秒。")
        elif cost["module"] == "unavailable":
            report.append(f"- {cost['role']} batch {cost['batch']} 显存不足，成本比较不可判定。")
    figure(dst / f"figures/{freq}/cost.png", f"{freq} throughput (windows/s)", np.array([[r["windows_s"]] for r in times]),
           labels=[f"{r['role']} {r['module']} {r['batch']}" for r in times])
    return cards, recommendations


def deliver(root, control, design, state):
    dst = root / f"delivery-{time.time_ns()}"
    dst.mkdir()
    report = ["# SPA8 逐代理功能审计", "",
              "下表为审计子样本的日等权结果。Δ 为干预减原生的投影后流入 MAE，单位为车辆数。描述列使用测试窗口。"
              "删除证据只检验删除并重分配是否使 MAE 增加。验证与测试同向且超出 identity 数值带才记支持或反证。"
              "每频仅训练一个模型，验证 4 天、测试 5 天。道路和采样重复不能增加独立日期数。",
              "", "全量结果见各频 tables/official_training_metrics.csv。raw 和 final 分别是投影前后。"
              "守恒投影不能保证非负或高于观测。物理幅度与严格计数见 arrays/windows。"
              "生成权重有符号，收集和分发的同号头没有一一对应关系。输出分解只在冻结 B、V 时可加。", ""]
    cards, advice, ids, coverage, qc, limitations = [], [], {}, {}, {}, []
    for freq in FREQS:
        base = root / freq
        coverage[freq] = verify(base)
        identity = read(base / "manifests/identity.json")
        require(identity["job"] == design["jobs"][freq], "control mismatch")
        ids[freq] = {k: identity[k] for k in ("models","baseline","graph","input_scaler","calendar","train_hash")}
        if identity["baseline"] != "MATCHED":
            limitations.append(f"{freq} BASELINE_MISSING")
        label = read(base / "manifests/classes.json")["nid"]
        if label != "verified":
            limitations.append(f"{freq} {label}")
        receipts = [read(base / f"receipts/{r['uid']}.json") for r in identity["rows"]]
        edits = [read(base / f"receipts/edit_{r['uid']}.json") for r in identity["rows"] if r["split"] != "train"]
        require(len(receipts)==195 and len(edits)==135 and sum(r["suffix"] for r in edits)==17361,
                "incomplete receipts")
        qc[freq] = dict(max_row_error=max(max(r["qc"]["row_error"].values()) for r in receipts),
                        identity_max=max(r["qc"]["identity"]["max"] for r in receipts),
                        full=sum(r["full"] for r in receipts), qc_suffix=sum(r["suffix"] for r in receipts),
                        intervention_suffix=coverage[freq]["edits"], suffix_batches=sum(r["batches"] for r in edits))
        rows, recommendations = evidence(base, dst, freq, identity, report)
        cards.extend(rows)
        advice.extend(recommendations)
    require(sum(c["edits"] for c in coverage.values()) == design["design"]["suffix_candidates"] == 69444,
            "cross-frequency intervention coverage mismatch")
    matches = alignment(root, dst)
    report.extend(["", "## 跨频及解释边界", "",
                   "以 30min 的训练画像作 Hungarian 匹配，各时段重复匹配一致的槽位数为 " +
                   "，".join(f"{f} {sum(v == 1 for v in m['stable'])}/8" for f,m in matches.items()) +
                   "。匹配不稳的槽位不推定同一身份。各频的编号只在自身模型内解释。",
                   "", "共享替换若两侧均升高则保留该阶段的动态性。逐步查询若两侧均降低才值得重新训练核验。"
                   "LOO 和 Z 交换引入额外信息，只能提示可靠性假设。时段、车流和观测可能共变。"
                   "类别差异需要与同规模打乱标签同时比较，不能由热图推断专家。"
                   "参数数目与两段通道投影均有变化，配对误差不能唯一归因。", "",
                   "## 条件限制", "", *limitations])
    require(len(cards) == 32, "proxy coverage")
    table(dst / "tables/proxy_evidence_matrix.csv", cards)
    table(dst / "tables/recommendations.csv", advice)
    (dst / "REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    (dst / "BLOCKERS.md").write_text("\n".join(limitations) or "无条件限制。", encoding="utf-8")
    attempts = [read(p) for p in sorted((control / "attempts").glob("*.result.json"))]
    coverage["attempts"] = {stage: dict(planned=4, completed=len({r["job"]["frequency"] for r in attempts
                                        if r["stage"]==stage and r["status"]!="failed"}),
                                        failed=sum(r["stage"]==stage and r["status"]=="failed" for r in attempts),
                                        reused=sum(r["stage"]==stage and bool(r.get("reused")) for r in attempts))
                             for stage in ("train","archive","capture","intervene","aggregate")}
    for name, value in dict(PLAN=design, RULES=design["rules"], IDENTITY=dict(env=design["env"], models=ids),
                            COVERAGE=coverage, QC=qc, RUNTIME=dict(attempts=attempts, counts=qc, last=state),
                            SUMMARY=dict(status="verified before packaging", recommendations=advice,
                                         proxy_count=len(cards), limitations=limitations)).items():
        write(dst / f"{name}.json", value)
    from experiment_delivery import deliver as deliver_reports
    original = pack(root, dst, design["name"])
    item = deliver_reports(original, REPORT / design["name"], batch=design["name"],
                           generation=original.name,
                           runs=[job["result_rel"] for job in design["jobs"].values() if job.get("result_rel")],
                           reports=["REPORT.md", "BLOCKERS.md"])
    write(control / "local_delivery.json", item)
    state["delivery"] = item["key"]
    return "REBUILT" if state["action"] == "report-only" else "COMPLETE"
