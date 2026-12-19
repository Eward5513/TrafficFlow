"""Reproducible Chinese tables and a validation-only decision, fixed before test."""
import numpy as np

from MSTT.softmix_evidence import EDGES
from .common import PROTOCOL, arrays, locate, read, require, rows, table, write


def fmt(x):
    if x is None or x == "":
        return "NA"
    return f"{float(x):.6g}"


def grid(header, values):
    return "\n".join(["|"+header+"|", "|"+"---|"*(header.count("|")+1),
                      *["|"+"|".join(map(str, row))+"|" for row in values]])


def mean(records, key):
    vals = [float(r[key]) for r in records if r.get(key) not in (None, "")]
    return float(np.mean(vals)) if vals else None


def curve(out):
    usage = list(rows(out/"usage.csv"))
    learning = {(int(r["epoch"]), r["group"]):r for r in rows(out/"learning.csv")}
    timeline = []
    for epoch in range(1,101):
        for r in usage:
            if int(r["epoch"]) != epoch or not r["R"]:
                continue
            g = learning[epoch, "F"+r["expert"]]
            timeline.append(dict(epoch=epoch, cls=r["cls"], expert=r["expert"], R=r["R"], N=r["N"],
                                 streak=r["low_streak"], grad=g["grad_mean"], update=g["update_mean"],
                                 steps=g["steps"], sampled=g["sampled"]))
    table(out/"timeline.csv", timeline)
    details = []
    for c in range(-1,4):
        for e in range(4):
            if c == e:
                continue
            subset = [r for r in timeline if int(r["cls"]) == c and int(r["expert"]) == e]
            low = [r["epoch"] for r in subset if float(r["R"]) < .15]
            details.append([c,e,low[0] if low else "无",max(int(r["streak"]) for r in subset),
                            *[fmt(mean(group, "R")) for group in (subset[:5], subset[-20:])],
                            fmt(mean(subset[-20:], "grad")),fmt(mean(subset[-20:], "update"))])
    lines = ["## 实测训练动态", "timeline.csv 与 learning.csv。−1 表示全局。R 低于 0.15 对应条件均值小于 0.05，仅描述持续性。"
             "后两列为同一 FFN 后 20 轮的组统计，不能归因于某类。更新含动量与权重衰减。",
             grid("类|专家|首次低使用轮|最长轮数|前5轮 R|后20轮 R|梯度 L2|采样变化 L2", details)]
    for c in range(-1,4):
        series = []
        for e in range(4):
            seq = [float(r["R"]) for r in timeline if int(r["cls"]) == c and int(r["expert"]) == e]
            if seq:
                series.append([e,"".join("▁▂▃▄▅▆▇█"[min(7,int(v*8/3))] for v in seq)])
        lines.append(grid(f"专家|类 {c} 每轮 R，统一 0 至 3 标尺", series))
    panel = []
    for path in sorted((out/"panel").glob("*.csv")):
        values = list(rows(path))
        for split in ("train","validation"):
            for cls in range(4):
                for e in range(4):
                    if cls == e:
                        continue
                    subset = [r for r in values if r["split"] == split and int(r["cls"]) == cls and int(r["expert"]) == e]
                    panel.append(dict(snapshot=path.stem, split=split, cls=cls, expert=e, windows=len(subset),
                                      **{k:mean(subset,k) for k in ("spread","raw_spread","relative","learned","equal",
                                                                   "single","low_boost10_I","low_boost10_J")}))
    table(out/"panel_curve.csv", panel)
    return lines, timeline, panel


def grid_metrics(base):
    data = list(rows(base/"paired.csv"))
    days = list(rows(base/"daily.csv"))
    return ["paired.csv，I 为最终 inflow MAE。收益为该行对照减学习，正值表示学习占优。标准差按种子计算。",
            grid("方案|点数|I|投影前 I|J|学习收益 I|标准差|改善种子|改善日|删日反转", (
              [r["scheme"],r["n"],*[fmt(r[k]) for k in ("I","raw_I","J","mean","sd")],
               r["improved_seeds"],r["improved_days"],r.get("reversal","NA")] for r in data if r["group"] == "all")),
            grid("日期|点数|等权减学习 I|等权减学习 J", ([r["date"],r["n"],fmt(r["learned_I_gain"]),
                 fmt(r["learned_J_gain"])] for r in days if r["scheme"] == "equal")),
            grid("分组|编号|点数|等权减学习 I|等权减学习 J", ([r["group"],r["level"],r["n"],
                 fmt(r["learned_I_gain"]),fmt(r["learned_J_gain"])] for r in data
                 if r["scheme"] == "equal" and r["group"] in ("cls","decile","zero_bin","all_rest")))]


def diagnosis(out, timeline, panel):
    base = out/"main/validation"
    data = {r["scheme"]:r for r in rows(base/"paired.csv") if r["group"]=="all"}
    equal, learned = data["equal"], data["learned"]
    by_expert = list(rows(base/"intervention.csv"))
    least = min((r for r in by_expert if r["group"] == "all"), key=lambda r:float(r["R"]))
    e = int(least["expert"])
    high = [r for r in by_expert if r["group"] == "cls_period" and int(r["level"])//10 == 3]
    strongest = max(high, key=lambda r:float(r["remove_I"]))
    bins = [r for r in by_expert if r["group"] == "weight" and int(r["level"])%100 < 3 and int(r["expert"]) == e]
    low = max(bins,key=lambda r:int(r["n"]),default=None)
    group = f"expert:ffn.{e}"
    grads = [r for r in rows(out/"gradient.csv") if r["allowed"]=="True" and r["group"]==group]
    a,b = [mean([r for r in grads if r["scheme"]==k],"l2") for k in ("learned","equal")]
    conflicts = [r for r in rows(out/"conflict.csv") if r["left"]=="high_I" and r["right"]=="0"
                 and r["cosine"] and r["group"].startswith("shared:")]
    lines = ["## 验证证据与下一轮对照", f"main/validation/intervention.csv 中，整体 R 最低的是 F{e}，"
             f"合格点 {least['n']}，R={fmt(least['R'])}。固定增强 10% 的 I、J 收益分别为 "
             f"{fmt(least['boost10_I'])}、{fmt(least['boost10_J'])}。高类删除损失最大的时段格为 "
             f"{strongest['level']} 的 F{strongest['expert']}，I 差 {fmt(strongest['remove_I'])}，共 {strongest['n']} 点。"
             "该格为描述性极值。",
             f"gradient.csv 中该专家允许类的窗口梯度 L2 均值为学习 {fmt(a)}、等权 {fmt(b)}，"
             f"共 {len(grads)} 条。conflict.csv 中高类 I 与极低类 J 的共享参数负余弦比例 "
             f"{fmt(mean(conflicts,'negative'))}，可判 {len(conflicts)} 项。方向冲突仅提示潜在干扰。"]
    if low:
        lines.append(f"F{e} 样本最多的低权重格 {low['level']} 有 {low['n']} 点，"
                     f"DI 均值 {fmt(low['DI'])}，|SI| 均值 {fmt(low['SI_abs'])}，"
                     f"增强 10% 改善 I 的日期 {low['boost10_I_improved_days']}/{low['boost10_I_dates']}，"
                     f"改善 J 的日期 {low['boost10_J_improved_days']}/{low['boost10_J_dates']}。")
    sequence = [r for r in timeline if int(r["expert"])==e and r["cls"]=="-1"]
    early, late = sequence[:5], sequence[-20:]
    falling = all(mean(late,k) is not None and mean(early,k) is not None and mean(late,k)<mean(early,k)
                  for k in ("grad","update","R"))
    small = [r for r in panel if r["split"]=="train" and r["expert"]==e and r["snapshot"].startswith("step")]
    concentrated = [r for r in small if r["relative"]<.15 and r["spread"] < PROTOCOL["tiny"]]
    bias = [r for r in rows(base/"bias.csv") if r["stage"]=="final" and r["kind"]=="under"]
    under = sum(int(r["n"]) for r in bias)/sum(int(r["total"]) for r in bias)
    i,j = float(equal["mean"]),float(equal["learned_J_gain"])
    dynamic = float(data["schedule"]["mean"])
    lines.append(f"bias.csv 的三支共同低估占 {fmt(under)}，分母 {equal['n']}。panel_curve.csv 的首轮更新面板中，"
                 f"F{e} 同时 R<0.15 且候选平均极差<1e-5 的类时点 {len(concentrated)}/{len(small)}。"
                 f"paired.csv 的等权减学习为 I {fmt(i)}、J {fmt(j)}，日程静态减学习 I {fmt(dynamic)}。")
    if "E" in data:
        lines.append(f"真实 E 减等权 I 为 {fmt(data['E']['equal_I_gain'])}，E 减学习为 {fmt(data['E']['mean'])}，"
                     f"配对点数 {data['E']['n']}。第一项混合了容量、掩码及共同训练效应。")
    else:
        lines.append("缺少唯一且通过全种子核对的 E，无法判断相对母体的收益。来源见 baseline.json 与 replay.json。")
    if (j>0 and i<0) or (float(equal["raw_I"])>float(learned["raw_I"]) and i<=0):
        advice = "优先分离联合目标与 inflow 监督，配对检查投影前后传导。"
    elif low and falling and a is not None and b is not None and b>a and mean(late,"R")<.15 and all(
            float(low[k])>0 and int(low[k+"_improved_days"])>=2 for k in ("boost10_I","boost10_J")):
        advice = "存在受抑线索。优先配对训练无约束和按合格机会校正的批次弱下限，再考察早期均衡。"
    elif concentrated and float(least["boost10_I"])<=0:
        advice = "早期压制仍是假说。优先比较等权预热和当前初始化，后期增强无收益不能排除早期影响。"
    elif i<0 or float(data["road"]["mean"])<=0:
        advice = "优先比较道路常数与加入实时观测的路由输入，分离空间记忆与动态信号。"
    elif dynamic>0 and float(strongest["remove_I"])>0:
        advice = "场景分工值得保留。暂缓全局均衡，优先以随机等规模分组对照流量分类。"
    elif under>.5:
        advice = "优先核查共同低估和观测覆盖，再用等规模随机分组检验分类依据。"
    else:
        advice = "证据不足。优先增加独立模型种子，并比较等规模随机分组。"
    if equal.get("reversal") == "True" or int(equal["improved_days"]) not in (0,int(equal["dates"])):
        lines.append(f"反例或不确定性存在。等权对照下改善日 {equal['improved_days']}/{equal['dates']}，"
                     f"删日范围 {fmt(equal.get('drop_min'))} 至 {fmt(equal.get('drop_max'))}，无法判断跨日稳定性。")
    lines.append("下一轮建议　"+advice+"这些诊断不能证明重训后改善。")
    return lines, advice


def frequency_report(out, freq, validation=False):
    title = f"# {freq} 四专家审计"
    if validation:
        lines, timeline, panel = curve(out)
        lines = [title,*lines]
        gradients = list(rows(out/"gradient.csv"))
        for metric in ("relative","l2"):
            values = panel if metric=="relative" else gradients
            grid_rows = []
            for c in range(4):
                row = [c]
                for e in range(4):
                    subset = [r for r in values if (r["split"]=="validation" and r["snapshot"]=="epoch_100"
                              and r["cls"]==c and r["expert"]==e)] if metric=="relative" else [
                              r for r in values if r["scheme"]=="learned" and r["epoch"]=="100"
                              and r["group"]==f"expert:ffn.{e}" and r["loss_class"]==str(c)]
                    row.append("禁用" if c==e else fmt(mean(subset,metric)))
                grid_rows.append(row)
            lines.extend([f"第100轮 {metric}。验证固定面板 R 与训练窗口全网分母梯度，见 panel_curve.csv、gradient.csv。",
                          grid("类|F0|F1|F2|F3",grid_rows)])
        splits = ["train","validation"]
    else:
        lines = [(out/"VALIDATION.md").read_text(encoding="utf-8")]
        splits = ["test"]
    winners = read(out/"winners.json")
    same = winners["main"]["epoch"]==winners["loss"]["epoch"]
    for split in splits:
        for role in (["main"] if same or split=="train" else ["main","loss"]):
            base = out/role/split
            lines.extend([f"## {role}/{split} 第 {winners[role]['epoch']} 轮",*grid_metrics(base)])
            lines.extend(["intervention.csv 按原权重箱报告，删除为删除后减学习，增强为学习减增强后。",
                          grid("类箱|专家|点数|删 I|增10 I|增25 I|删 J|增10 J|增25 J",(
                              [r["level"],r["expert"],r["n"],*[fmt(r[k]) for k in
                               ("remove_I","boost10_I","boost25_I","remove_J","boost10_J","boost25_J")]]
                              for r in rows(base/"intervention.csv") if r["group"]=="weight"))])
    if validation:
        lines.append("双最佳同轮，已去重。" if same else "两个最佳分别从各自训练输入计算静态参考。")
        evidence, advice = diagnosis(out,timeline,panel)
        lines.extend(evidence)
        (out/"VALIDATION.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
        return advice
    advice = read(out.parent/"frozen.json")["validation"][freq]
    lines.append("## 验证阶段冻结的建议\n\n"+advice)
    (out/"REPORT.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
    return [dict(frequency=freq,split=split,**r) for split in ("validation","test")
            for r in rows(out/f"main/{split}/paired.csv") if r["group"]=="all"]


def finish(root, state, results):
    receipts = [j["cpu2_backup"] for j in state["jobs"]]
    require(len(receipts)==4 and all(r["status"]=="verified" for r in receipts), "archive receipts")
    all_rows = sum(results.values(), [])
    table(root/"main.csv",all_rows)
    main = grid("频率|集合|方案|点数|I|J|对照减学习 I|采样标准差", (
        [r["frequency"],r["split"],r["scheme"],r["n"],fmt(r["I"]),fmt(r.get("J")),fmt(r["mean"]),fmt(r["sd"])]
        for r in all_rows))
    evidence, identities = {}, {}
    for f in results:
        directory, out, _ = locate(state,f)
        qc = read(out/"training_qc.json")
        require(qc["structural_cells"]==80 and qc["snapshots"]==110 and not qc["forbidden_nonzero"], out)
        qc["replay"] = {str(p.relative_to(out)):read(p) for p in sorted(out.rglob("replay.json"))}
        qc["means"] = {str(p.relative_to(out)):read(p) for p in sorted(out.rglob("mean_qc.json"))}
        evidence[f] = qc
        identities[f] = dict(winners=read(out/"winners.json"), baseline=read(out/"baseline.json"),
                             training=read(directory/"monitoring/softmix_v2/manifest.json")["identity"])
    write(root/"qc.json",evidence)
    write(root/"manifest.json",dict(code=state["revision"], experiment=state["signature"], identities=identities,
          runs=[j["spec"] for j in state["jobs"]], cpu=state["cpu"], concurrent_gpu=state["gpu_peak"],
          coverage=state["coverage"], archive=receipts, protocol=PROTOCOL, edges=EDGES, training_replicates=1))
    counts = np.bincount(arrays(root/"1h/network.npz")["zero_bin"],minlength=4)
    lines = ["# GPU1 四专家学习融合",main,"main.csv 按五种采样等权，日期按点数加权。每频率只训练一次。"
             "替换融合固定已训练参数，逐点最优使用真值，均不能当作新模型测试成绩。"
             "被排除专家的外推只用于检验掩码假设。训练期全量 288 时隙零比例分箱道路数为 "+
             "、".join(f"{label} {n}" for label,n in zip(PROTOCOL["zero_bins"],counts))+"，见 network.npz。",
             "## CPU2 核验",grid("来源|目的地|时间|文件|字节|方式|结果",(
              [r[k] for k in ("source","destination","verified","files","bytes","mode","status")] for r in receipts)),
             "## 下一轮决策"]
    for f,advice in read(root/"frozen.json")["validation"].items():
        lines.append(f"- [{f} 实测、反例和分母]({f}/REPORT.md)　{advice}")
    signs = {np.sign(float(r["mean"])) for r in all_rows if r["scheme"]=="equal"}
    if len(signs)>1:
        lines.append("等权对照的方向随频率或划分变化，无法确认统一优势，须补独立训练种子。")
    (root/"REPORT.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    (root/"FIELDS.md").write_text((root.parents[1]/"README.md").read_text(encoding="utf-8"),encoding="utf-8")
    return main
