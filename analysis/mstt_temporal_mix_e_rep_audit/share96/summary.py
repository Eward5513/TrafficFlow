"""Paired comparisons. No validation or test values enter grouping or alias decisions."""
from collections import defaultdict
from itertools import combinations
import csv
import gzip

import numpy as np
from sklearn.metrics import adjusted_rand_score

from MSTT.data.road_flow_classes import flow_deciles
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import mapping_roads
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    MAIN, SPLITS, STATES, check, csv_table, read,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import METRICS, metrics, numbers
from . import ARMS, BATCH, C, FREQ, ROLES, SHARED, SNAPS, SPEC
from .matching import evaluate_matches, migration, review_rows, road_records, synthesis

D = "stage2_96"
COMPARE = {"C0": ["e"], "C1": ["C0", "e"], "C2": ["C1", "C0", "e"], "C3": ["C2", "e"],
           "A48": ["e"], "A56": ["A48", "e"], "ST": [D, "e"], "Full": [D, "ST", "e"], D: ["e"]}


def divided(x, n):
    return np.divide(x, n, out=np.full_like(x, np.nan, dtype=float), where=n > 0)


def field(roads, name, values):
    check(len(roads) == len(values), name)
    for row, value in zip(roads, values):
        row[name] = None if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value


def conflicts(f, arm, evidence, roads, tables):
    # Each vector is already reduced within a window and a common lookup entry.
    totals = defaultdict(lambda: np.zeros((4, 1406)))
    grouping, damage = defaultdict(list), defaultdict(list)
    epochs = defaultdict(set)
    for n in ([MAIN] if arm == D else SNAPS):
        for side in ("A", "B"):
            folder = evidence.get(f"{f}/{arm}/gradient/{n}/{side}")
            days = read(folder/"done.json")["result"]["dates"] if folder else []
            tables["gradient_support"].append(dict(frequency=f, arm=arm, epoch=n, side=side,
                                                    available=bool(folder), dates=days))
            for day in days:
                path = folder/day
                for r, selected in road_records(path, concatenated=arm in C):
                    cos = selected[:, :, 1]
                    totals[r["loss"], day] += np.stack(((cos < 0).sum(0), np.isfinite(cos).sum(0),
                                                        np.nansum(cos, 0), selected[:, :, 0].sum(0)))
                with gzip.open(path/"groups.csv.gz", "rt") as stream:
                    for row in csv.DictReader(stream):
                        if row["count_zero"] != "all" or not row["pairs"] or not int(row["pairs"]):
                            continue
                        if (arm in C and row["entry"] != "all384") or row["entry"].startswith("r"):
                            continue
                        key = row["loss"], row["class"], row["reference"], day
                        epochs[key[:3]].add(n)
                        grouping[key].append([float(row[k]) for k in
                            ("pairs", "negative", "negative_dot", "median", "p10", "cancellation", "movable")])
        path = evidence.get(f"{f}/{arm}/update/{n}")
        if path:
            for record in read(path/"effects.json"):
                damage[record["loss"], record["group"], record["kind"]].append(record)
    for (loss, group, selection), records in damage.items():
        tables["real_updates"].append(dict(frequency=f, arm=arm, loss=loss, group=group, selection=selection,
               count=len(records), **{k: np.mean([r[k] for r in records]) for k in
                 ("harmed", "predicted_harm", "road_delta", "road_delta_over_nodes", "group_delta",
                  "network_delta", "vjp_dot_delta")}))
    grouped = defaultdict(list)
    for (loss, group, ref, day), v in grouping.items():
        a = np.asarray(v)
        stats = np.average(a[:, 1:], axis=0, weights=a[:, 0])
        grouped[loss, group, ref].append([a[:, 0].sum(), *stats])
    for (loss, group, ref), v in grouped.items():
        a = np.asarray(v)
        tables["class_conflicts"].append(dict(frequency=f, arm=arm, loss=loss, group=group, reference=ref,
             epochs=sorted(epochs[loss, group, ref]),
             dates=len(a), pairs=a[:, 0].sum(), dates_majority_negative=float((a[:, 1] > .5).mean()),
             **dict(zip(("negative", "negative_dot", "mean_window_median", "mean_window_p10",
                        "cancellation", "movable"), a[:, 1:].mean(0)))))
    result = {}
    for loss in ("objective", "inflow"):
        days = [v for (name, day), v in totals.items() if name == loss]
        if not days:
            continue
        neg, support, cos, norms = np.stack(days).sum(0)
        valid = np.stack([v[1] > 0 for v in days]).sum(0)
        repeated = np.stack([v[2] < 0 for v in days]).sum(0)
        for name, values in dict(negative=divided(neg, support), support=support, cos=divided(cos, support),
                                 dates=valid, date_recurrence=divided(repeated, valid), norm_sum=norms).items():
            field(roads, f"{arm}_{loss}_{name}", values)
        result[loss] = divided(neg, support)
    return result.get("objective")


def cka(left, right):
    a, b = [v.astype(float).reshape(-1, v.shape[-1]) for v in (left, right)]
    a -= a.mean(0)
    b -= b.mean(0)
    den = np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b)
    return np.linalg.norm(a.T@b)**2/den if den > SPEC["zero_norm"] else None


def static(f, evidence, tables, clusters):
    initial = {}
    for role in ROLES:
        ref = evidence.get(f"{f}/{D}/static/{role}")
        e = evidence.get(f"{f}/e/static/{role}")
        for arm in (*ARMS, "e", D):
            folder = evidence.get(f"{f}/{arm}/static/{role}")
            if not folder:
                continue
            rec = read(folder/"done.json")["result"]
            tables["models"].append(dict(frequency=f, arm=arm, **rec["counts"], seconds=rec["epoch_seconds"],
                                         throughput=rec["windows_per_second"], source=rec["source"]))
            if role == MAIN and arm == "A56":
                for n in range(1, 101):
                    sample = read(folder/f"observed_{n}.json")
                    check(sample["epoch"] == n, "A56 sample epoch")
                    tables["A56_observed"].extend(dict(frequency=f, epoch=n, **step) for step in sample["steps"])
            if role == MAIN and arm in C:
                hashes = read(folder/"identity.json")["initial_hashes"]
                check(not initial or initial == hashes, "unpaired fresh C initial parameters")
                initial = hashes
            if ref and arm in ("ST", "Full"):
                with np.load(ref/"features.npz") as left, np.load(folder/"features.npz") as right:
                    for k in right.files:
                        tables["cka"].append(dict(frequency=f, role=role, arm=arm, table=k,
                                                 baseline=D, similarity=cka(left[k.removesuffix("_raw")], right[k])))
            if e and arm in ("A48", "A56", *C):
                with np.load(e/"features.npz") as left, np.load(folder/"features.npz") as right:
                    adapted = right["adaptive"].reshape(1406, 12, -1)
                    if arm not in C:
                        tables["cka"].append(dict(frequency=f, role=role, arm=arm, baseline="e", table="nid",
                                                 similarity=cka(left["nid"], adapted[:, :, :16].mean(1))))
                        adapted = adapted[:, :, 16:48]
                    tables["cka"].append(dict(frequency=f, role=role, arm=arm, baseline="e", table="adaptive",
                                             similarity=cka(left["adaptive"], adapted.reshape(1406, -1))))
            if role == MAIN and arm in ("A48", "A56"):
                labels = read(folder/"clusters.json")
                key = "A56_hour_mean" if arm == "A56" else arm
                clusters[key, f] = dict(zip(labels["ids"], labels["labels"]))
    residual = evidence.get(f+"/A56/residual")
    if residual:
        labels = read(residual/"clusters.json")
        if labels["labels"] is not None:
            clusters["A56_hour_residual", f] = dict(zip(labels["ids"], labels["labels"]))


def compare(f, role, split, current, parent, errors, scores, bins, labels, conflicts_by_arm, tables):
    key = dict(frequency=f, role=role, split=split, arm=current, baseline=parent)
    change = errors[current]-errors[parent]
    a, b = scores[current], scores[parent]
    gain = None
    if current in ("ST", "Full") and D in scores and "e" in scores:
        denominator = scores[D]["mae"]-scores["e"]["mae"]
        if abs(denominator) > SPEC["gap_min"]:
            gain = (scores[D]["mae"]-a["mae"])/denominator
    changes = {k: a[k]-b[k] for k in ("mae", "absolute_bias", "pair_mae", "variance")}
    tables["comparisons"].append(dict(**key, **changes, G=gain, lower_sensitivity=changes["pair_mae"] < 0,
                                     higher_bias=changes["absolute_bias"] > 0))
    axes = dict(flow=bins)
    if "original_ST" in labels:
        axes["original_ST"] = labels["original_ST"]
    if current in C:
        axes["slot"] = np.maximum(labels[current], 421)
        if parent in C:
            x, y = labels[parent], labels[current]
            axes["migration"] = migration(x, y)
            conflict = conflicts_by_arm.get(parent)
            if conflict is not None and np.isfinite(conflict).any():
                valid = np.isfinite(conflict)
                axes["conflict_quartile"] = np.where(valid, np.searchsorted(
                    np.quantile(conflict[valid], [.25, .5, .75]), conflict), -1)
                ids = np.flatnonzero(valid)
                order = ids[np.argsort(conflict[ids], kind="stable")]
                controls = set(order[:len(order)//2])
                for i in order[::-1][:len(order)//4]:
                    j = min(controls, key=lambda x: (abs(labels["flow"][i]-labels["flow"][x]), x))
                    controls.remove(j)
                    tables["matched"].append(dict(**key, high=i, low=j, high_conflict=conflict[i],
                       low_conflict=conflict[j], flow_gap=abs(labels["flow"][i]-labels["flow"][j]),
                       high_change=change[i], low_change=change[j], moved=axes["migration"][i],
                       low_migration=axes["migration"][j], scope="descriptive_available_A_B"))
    for axis, groups in axes.items():
        for group in np.unique(groups):
            mask = groups == group
            tables["contributions"].append(dict(**key, axis=axis, group=group, roads=int(mask.sum()),
                average_change=change[mask].mean(), contribution=change[mask].sum()/len(change)))


def summarize(out, studies, evidence, bindings):
    tables, clusters, paired = defaultdict(list), {}, {}
    for f, study in studies.items():
        if f+"/data/prepare" not in evidence:
            continue
        flow = np.asarray(study.training()["mean"])
        ids = mapping_roads(study.window(f, 42)/"node_mapping.csv")
        bins = flow_deciles(flow)
        roads = [dict(road_id=r, node_index=i, mean=flow[i], flow_decile=bins[i]) for i, r in enumerate(ids)]
        labels = {"flow": flow}
        if f+"/data/package" in evidence:
            orig = np.load(evidence[f+"/data/package"]/"classification/road_class_ids.npy")
            labels["original_ST"] = orig
            field(roads, "original_ST", orig)
        for arm in C:
            binding = bindings.get(f+"/"+arm)
            if not binding:
                continue
            x = labels[arm] = np.array(binding["slots"])
            field(roads, arm+"_slot", x)
            field(roads, arm+"_independent", x < 422)
            field(roads, arm+"_source", [binding["owner"]]*len(x))
            if arm == "C1":
                clusters[arm, f] = {i: v for i, v in enumerate(x) if v >= 422}
            if arm != "C0":
                prev = labels[C[C.index(arm)-1]]
                field(roads, arm+"_migration", migration(prev, x))
        if f+"/C3/cost" in evidence:
            path = evidence[f+"/C3/cost"]
            screen = read(path/"screen.json")
            field(roads, "E_cost", screen["d"])
            field(roads, "E_min", screen["minimum"])
            for part in path.glob("full/*/done.json"):
                for row in read(part)["result"]:
                    roads[row["road"]]["E_full_"+str(row["k"])] = row["d"]
        static(f, evidence, tables, clusters)
        review_rows(f, evidence, tables)
        conflict = {arm: conflicts(f, arm, evidence, roads, tables) for arm in SHARED}
        for split in SPLITS:
            identity = None
            for role in ROLES:
                scores, errors = {}, {}
                for arm in (*ARMS, "e", D):
                    folder = evidence.get(f"{f}/{arm}/prediction/{role}/{split}")
                    if not folder:
                        continue
                    rec = read(folder/"done.json")["result"]
                    stamp = rec["windows"], rec["target"], rec["support"]
                    check(not identity or identity == stamp, "different targets or sample order")
                    identity = stamp
                    paired[f+"/"+split] = stamp
                    with np.load(folder/"moments.npz") as file:
                        for i, variant in enumerate(("final", "raw")):
                            full = file[variant+"_all"]
                            check(full.shape == (5, 1, 4, 5) and np.all(full[..., 4] == rec["support"]), folder)
                            values = metrics(full)[:, 0].mean(0)
                            for state, value in zip((*STATES, "mean"), [*values, values.mean(0)]):
                                tables["states"].append(dict(frequency=f, arm=arm, role=role, split=split,
                                                            output=variant, state=state, **numbers(value)))
                            by_road = metrics(file[variant+"_road"])[..., 0, 0].mean(0)
                            field(roads, "_".join((arm, role, split, variant, "mae")), by_road)
                            check(abs(by_road.mean()-values[0, 0]) < 1e-8, "road closure")
                            if i == 0:
                                errors[arm] = by_road
                                sense = rec["sensitivity"][0][0]
                                scores[arm] = dict(mae=values[0, 0], absolute_bias=sense[0],
                                                   pair_mae=sense[2], variance=sense[3])
                    tables["scores"].append(dict(frequency=f, arm=arm, role=role, split=split, **scores[arm]))
                if role == MAIN and split == "validation":
                    evaluate_matches(f, evidence, bindings, errors, roads, tables)
                for arm, controls in COMPARE.items():
                    for parent in controls:
                        if arm in scores and parent in scores:
                            compare(f, role, split, arm, parent, errors, scores, bins, labels, conflict, tables)
        csv_table(out/f"tables/roads/{f}.csv", roads)
    for arm in ("C1", "A48", "A56_hour_mean", "A56_hour_residual"):
        for a, b in combinations(FREQ, 2):
            if (arm, a) in clusters and (arm, b) in clusters:
                x, y = clusters[arm, a], clusters[arm, b]
                ids = sorted(x.keys() & y.keys())
                tables["stability"].append(dict(arm=arm, first=a, second=b, common=len(ids),
                    ari=adjusted_rand_score([x[i] for i in ids], [y[i] for i in ids])))
    for name in ("scores", "comparisons", "states"):
        group = defaultdict(list)
        for r in tables[name]:
            key = tuple((k, r[k]) for k in ("arm", "baseline", "role", "split", "output", "state") if k in r)
            group[key].append(r)
        for key, records in group.items():
            if len(records) != 4:
                continue
            worst = max(records, key=lambda r: r["mae"])
            result = dict(key, worst=worst["frequency"], maximum=worst["mae"])
            for metric in (*METRICS, "absolute_bias", "pair_mae", "variance", "G"):
                if all(r.get(metric) is not None for r in records):
                    result[metric] = np.mean([r[metric] for r in records])
            if (name == "comparisons" and result["arm"] in C and result["baseline"] == "e"
                    and result["role"] == MAIN and result["split"] == "validation"):
                result["engineering_review"] = bool(result["mae"] <= SPEC["review_mean"] and
                                                    result["maximum"] <= SPEC["review_max"])
            tables[name+"_four"].append(result)
    for name, records in tables.items():
        csv_table(out/f"tables/{name}.csv", records)
    return dict(paired=paired, scores=tables["scores"], four=tables["scores_four"],
                differences=tables["comparisons_four"], conflicts=tables["class_conflicts"],
                stability=tables["stability"], models=tables["models"], migration=tables["migration_support"],
                association=synthesis(tables["migration_support"]))


def markdown(coverage, summary, sources, aliases):
    lines = [f"# {BATCH}", "",
        f"状态 {coverage['phase']}。32 个逻辑槽，实际启动 {coverage['actual_started']}，"
        f"完成训练 {coverage['actual_completed']}，已验收等价训练 {coverage['accepted_reuse']}。"
        f"物理 GPU 并发峰值 {coverage['peak_gpu']}。",
        f"训练 {dict(coverage['training'])}。评价 {dict(coverage['evaluation'])}。"
        f"发布 {dict(coverage['publication'])}。归档 {dict(coverage['archive'])}。审计 {dict(coverage['audit'])}。",
        "", "## 投影后流入 MAE", "",
        "每个频率先对五次采样等权，再对四频等权。仅展示四频齐全的结果。单次初始化的采样差异不能推断训练显著性。",
        "", "|变体|角色|切分|MAE|最差频率|最大 MAE|平均预测绝对偏差|两两差|",
        "|---|---|---|---:|---|---:|---:|---:|"]
    for r in summary["four"]:
        lines.append(f"|{r['arm']}|{r['role']}|{r['split']}|{r['mae']:.6f}|{r['worst']}|"
                     f"{r['maximum']:.6f}|{r['absolute_bias']:.6f}|{r['pair_mae']:.6f}|")
    lines.extend(["", "## 同窗口差值", "",
        "负 MAE 差表示改善。G 为逐频缩小 D96 与 E 差距的比例后取均值，分母绝对值不大于 1e-8 记 NA。"
        "复核标志仅用于工程筛查。偏差和两两差分别汇总，避免掩盖敏感性下降伴随的偏差上升。",
        "", "|变体|对照|切分|角色|MAE 差|最差频率差|偏差变化|两两差变化|G|复核|",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|"])
    for r in summary["differences"]:
        g = f"{r['G']:.4f}" if "G" in r else "NA"
        lines.append(f"|{r['arm']}|{r['baseline']}|{r['split']}|{r['role']}|{r['mae']:.6f}|"
                     f"{r['maximum']:.6f}|{r['absolute_bias']:.6f}|{r['pair_mae']:.6f}|{g}|"
                     f"{r.get('engineering_review', 'NA')}|")
    lines.extend(["", "## C1 到 C2 的换组关联", "",
        "只用 C1 训练 A 的主目标负余弦比例锁定分层。表内三项差值均以正值为改善。"
        "B 为同一 C1 模型和共同模板的边统计，验证收益为主角色投影后流入 MAE 的 C1 减 C2。"
        "相对收益为配对内高冲突减低冲突。每频至少两对，五次采样共享一份模型权重。", "",
        "|频率|迁移|对数|未配对|平均均流差|B 支持对数|全组 B 负率下降|验证收益|相对收益|证据充足|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for row in summary["migration"]:
        cells = [row[k] for k in ("frequency", "migration", "matched", "unmatched", "flow_gap", "B_supported",
                                   "B_negative_rate_drop", "validation_gain", "relative_gain", "sufficient")]
        lines.append("|"+"|".join("NA" if v is None else f"{v:.6g}" if isinstance(v, float) else str(v)
                                  for v in cells)+"|")
    for kind, rec in summary["association"].items():
        lines.extend(["", f"{kind} 的有效频率为 {len(rec['supported'])}/4，联合方向为 {rec['conclusion']}。"
                      f"相对收益为正的频率数 {rec.get('positive', 'NA')}，最差频率 {rec.get('worst', 'NA')}，"
                      f"最小相对收益 {rec.get('minimum_gain', 'NA')}。"])
    lines.extend(["", "只有实际换组的四频联合方向均为 consistent 才支持梯度作为分组依据。"
        "这项关联仍受全网联合重训影响。留组道路单列为对照。"
        "tables/direction_cohorts.csv 中 C3 按两份完整共享名单在并集上比较，保留者之间的边只核对一致性。"
        "无支持的进出边不能用于判断换名额有效。E 联合换表与重训误差独立列证。",
        "", "## 来源和数据边界", "",
        "模板提名仅使用训练 seed42 的 A 日期。B 只复核已锁定选择，训练本身见过两部分。"
        "历史 E 使用验证选优权重时，分组特征间接依赖历史验证。正式比较始终按角色配对。", ""])
    for key, job in sources.items():
        if key.endswith("/e"):
            lines.append(f"- {key} 使用 {job['run_id']} 的 {job['feature']}，{job['feature_dependency']}。")
    for key, row in aliases.items():
        lines.append(f"- {key} 复用同频 {row['owner']} 的 {row['run_id']}，结构及规范槽映射相同。")
    lines.extend(["", "## 复核路径", "",
        "tables/roads 逐路列出原标签、名额、迁移、代价、冲突与误差。tables/contributions.csv 为分层贡献，"
        "tables/matched.csv 仅描述可用 A、B 的总体匹配。预先锁定的配对见 migration_pairs.csv 和 migration_support.csv。"
        "gradient_support.csv 列出实际可用轮次与日期。class_conflicts.csv 在重训模型同次查表内比较方向，"
        "按有效对加权到日期再按日期平均。C 使用 384 维，ST 使用同 q。单例与无支持分母记 NA。"
        "逐路日期重复率为有支持日期中平均 cos_other 为负的比例。regroup_fixed_gradients 仅将固定梯度重分组，"
        "跨模板方向优先看共同参照图。",
        "", "tables/real_updates.csv 记录真实 AdamW 步的损害比例。只替换原表对应组，"
        "road_delta 为单路变化，road_delta_over_nodes 与一阶项 vjp_dot_delta 都使用 1406 路分母。"
        "ST 双中心化可影响其他类。旧 D96 没有真实更新记录。冲突变化与精度变化分开评价。",
        "", "tables/details 按频率、来源、阶段组织。训练 probe、逐窗口和逐路矩、支持度、"
        "回放与干预回执在各自分片。interventions.json 逐条件列出可用及缺失种子，五份共 128 窗齐全才汇总。"
        "分解按均匀网格，命中加权统计另列。缺少移除实验时不能用能量大小判断预测依赖。"
        "A56 的小时均值和四频共同有支持格的去均值残差分别计算跨频 ARI。"
        "五次采样的总体方差与平均预测偏差平方相加复核 MSE。"
        "缺失或失败见 jobs.json、acceptance.json 与 failed 目录，完成分片可复用。"
        "按 delivery.json 列出的顺序拼接大文件并核对每片及整体字节数和 SHA-256。",
        "", "## 失败及未解锁任务", ""])
    lines.extend(f"- {key} {rec['status']} {rec.get('reason')}" for key, rec in coverage["errors"].items())
    return "\n".join(lines)+"\n"
