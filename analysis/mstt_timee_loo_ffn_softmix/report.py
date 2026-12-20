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
            peers = [learning[epoch, f"F{e}"] for e in range(4) if str(e) != r["expert"]]
            ratios = {}
            for key in ("grad_mean", "update_mean"):
                denom = mean(peers, key)
                ratios[key+"_ratio"] = (float(g[key])/denom if denom and g[key]
                                         and all(p[key] for p in peers) else None)
            timeline.append(dict(epoch=epoch, cls=r["cls"], expert=r["expert"], R=r["R"], N=r["N"],
                                 streak=r["low_streak"], grad=g["grad_mean"], update=g["update_mean"],
                                 steps=g["steps"], sampled=g["sampled"], lr=g["lr"], **ratios))
    table(out/"timeline.csv", timeline)
    details = []
    for c in range(-1,4):
        for e in range(4):
            if c == e:
                continue
            subset = [r for r in timeline if int(r["cls"]) == c and int(r["expert"]) == e]
            low = [r["epoch"] for r in subset if float(r["R"]) < .15]
            details.append([c,f"F{e}",low[0] if low else "无",max(int(r["streak"]) for r in subset),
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
                series.append([f"F{e}","".join("▁▂▃▄▅▆▇█"[min(7,int(v*8/3))] for v in seq)])
        lines.append(grid(f"专家|类 {c} 每轮 R，统一 0 至 3 标尺", series))
    panel = []
    for path in sorted((out/"panel").glob("*.csv"), key=lambda p: (
            {"init":0, "step":1, "epoch":2}[p.stem.split("_")[0]], p.stem)):
        values = list(rows(path))
        for split in ("train","validation"):
            for cls in range(4):
                for e in range(4):
                    if cls == e:
                        continue
                    subset = [r for r in values if r["split"] == split and int(r["cls"]) == cls and int(r["expert"]) == e]
                    low = sum(int(r["low"]) for r in subset)
                    gains = {}
                    for pct in (10,25):
                        for target in ("I","J"):
                            k = f"low_boost{pct}_{target}"
                            gains[k] = (sum(float(r[k])*int(r["low"]) for r in subset if r[k])/low if low else None)
                    panel.append(dict(snapshot=path.stem, split=split, cls=cls, expert=e, windows=len(subset),
                                      low=low, **gains, **{k:mean(subset,k) for k in
                                      ("spread","raw_spread","relative","learned","equal","single")}))
    table(out/"panel_curve.csv", panel)
    return lines, timeline, panel


def grid_metrics(base):
    data = list(rows(base/"paired.csv"))
    days = list(rows(base/"daily.csv"))
    return ["paired.csv，I 为最终 inflow MAE。收益为该行对照减学习，正值表示学习占优。标准差按种子计算。",
            grid("方案|点数|I|投影前 I|J|学习收益 I|标准差|改善种子|改善日|删日反转", (
              [r["scheme"],r["n"],*[fmt(r[k]) for k in ("I","raw_I","J","mean","sd")],
               r["improved_seeds"],r["improved_days"],r.get("reversal") or "NA"] for r in data if r["group"] == "all")),
            grid("日期|点数|等权减学习 I|等权减学习 J", ([r["date"],r["n"],fmt(r["learned_I_gain"]),
                 fmt(r["learned_J_gain"])] for r in days if r["scheme"] == "equal")),
            grid("分组|编号|点数|等权减学习 I|等权减学习 J", ([r["group"],r["level"],r["n"],
                 fmt(r["learned_I_gain"]),fmt(r["learned_J_gain"])] for r in data
                 if r["scheme"] == "equal" and r["group"] in ("cls","decile","zero_bin","all_rest")))]


def bias_grid(base):
    records = list(rows(base/"bias.csv"))
    values = []
    labels = {"under":"共同低估","over":"共同高估","inside":"含边界区间内"}
    for group, levels in (("all",[0]),("cls",range(4)),("zero_bin",range(4))):
        for level in levels:
            for stage in ("raw","final"):
                cell = {r["kind"]:r for r in records if r["group"]==group and int(r["level"])==level
                        and r["stage"]==stage}
                tag = f"{group}/{level}"
                if not cell:
                    values.append([tag,stage,"无支持",0]+["NA"]*6)
                    continue
                extra = "/".join(cell[k]["n"] for k in ("tiny","equal","exact","outside"))
                for kind,name in labels.items():
                    r = cell[kind]
                    values.append([tag,stage,name,r["n"]+"/"+r["total"],
                                   *[fmt(r[k]) for k in ("fraction","mae","abs_sum","error_share","bias")],
                                   extra if kind=="inside" else ""])
    return ["bias.csv 按投影前 raw 与投影后 final 分开。误差来自学习融合，额外标签可重叠。"
            "zero_bin 依次为 <90%、[90%,99%)、[99%,100%)、严格全零。",
            grid("范围|阶段|真值位置|点数/总数|点占比|组内 MAE|绝对误差和|误差占比|偏差|极小/相等/命中/越界",values)]


def gains(r):
    return [fmt(r.get(k)) for k in ("remove_I","remove_J","boost10_I","boost10_J","boost25_I","boost25_J")]


def coverage(r):
    text = r["seeds"]+"/"+r["expected_seeds"]
    return text+" 缺 "+r["missing_seeds"] if r["missing_seeds"] else text


def contrasts(cell):
    """Keep both low-weight contrasts and exactly the context hypotheses frozen on validation."""
    from .decision import BOOSTS
    for action in BOOSTS:
        yield cell["low"], action
    for row in cell["scenarios"]:
        for action in BOOSTS:
            if f"{row['group']}/{row['level']}/{action}" in cell["conditional"]:
                yield row, action


def diagnosis(out, timeline, panel):
    from .decision import freeze_evidence
    data, models, cells, advice = freeze_evidence(out,timeline,panel)
    base = out/"main/validation"
    lines = [f"## {out.name} 主最佳验证证据", "intervention.csv 先按种子内点数合并，再对有支持的种子等权。"
             "删除为删后减原值，增强为原值减增强后。F0–F3 各排除同号类。全体、类内低权重和场景分别判断。",
             grid("范围|专家|点数|种子|R|删 I|删 J|增10 I|增10 J|增25 I|增25 J",
                  ([f"{r['group']}/{r['level']}", "F"+r["expert"], r["n"], coverage(r),fmt(r["R"]),*gains(r)]
                   for r in data if r["group"] in ("all","cls","low")))]
    stages, chronology, gradients, targets, interventions, decisions = [], [], [], [], [], []
    selected = set()
    def span(h,k):
        return fmt(h["early_"+k])+" → "+fmt(h["late_"+k])
    for cell in cells:
        name = f"F{cell['expert']}/类{cell['cls']}"
        h, p, g, low = (cell[k] for k in ("history","panel","paired_gradient","low"))
        stages.append([name,h["best"],h["streak"],*[span(h,k) for k in
                       ("R","lr","grad","grad_mean_ratio","update","update_mean_ratio")]])
        chronology.append([name,p["first_low"] or "无",p["first_spread"] or "无",p["longest_low"],
                           p["longest_before_spread"],p["early_before_spread"],p["snapshots"],p["order"]])
        gradients.append([name,g["epoch"],g["paired"],g["missing"],*[fmt(g[k]) for k in
                          ("learned","equal","equal_minus_learned","equal_stronger")],g["equal_zero"]])
        for target in ("I","J"):
            fields = [fmt(low.get(prefix+target+suffix)) for prefix in ("D","S")
                      for suffix in ("_negative","_abs","_near","_defined")]
            targets.append([name,target,low["n"],*fields,fmt(low.get(target+"_weak_favorable_n")),
                            fmt(low.get("both_weak_favorable_n")),fmt(low.get("conflict")),fmt(low.get("sign_n"))])
        for r,action in contrasts(cell):
            selected.add((r["expert"],r["group"],r["level"]))
            drops = ["/".join(fmt(r[action+"_"+k+"_drop_"+s]) for s in ("min","max")) for k in ("I","J")]
            interventions.append([name,r["group"]+"/"+r["level"],action,r["n"],coverage(r),
                                  r[action+"_joint_days"]+"/"+r["dates"],
                                  r[action+"_joint_dates"] or "无",r[action+"_counter_dates"] or "无",
                                  r["partial_dates"] or "无",r["comparable"],*drops,r.get(action+"_weak_dates") or "无"])
        decisions.append([name,cell["category"],cell["reason"],"/".join(cell["aligned"]) or "无",
                          "、".join(cell["conditional"]) or "无"])
    lines.extend(["timeline.csv 与 decision.json。早期为前五轮，后期为主最佳截止的末二十轮，排除前五轮。"
                  "变化比为同轮该专家与另三支均值之比。真实梯度、采样更新均为整个 FFN 的统计，不能归因给单类。",
                  grid("专家/类|最佳轮|连续低 R 轮|R|学习率|裁剪前 L2|梯度比|更新 L2|更新比",stages),
                  "panel_curve.csv 从 init、九个 step 到逐轮末。按训练面板的类均值，R<0.15 表示低使用，"
                  "投影后候选极差达到 1e-5 记分化。相邻时点间隔不等，单次重合只作描述。",
                  grid("专家/类|首次低使用|首次分化|最长连续低使用点|分化前最长连续低使用点|其中仅看初始和九步|总时点|观察顺序",chronology),
                  "gradient_pairs.csv 仅使用同窗、同类、同一组参数的全网分母 J 贡献。L2 为各窗范数均值。",
                  grid("专家/类|轮|配对|缺失|学习|等权|等权减学习|等权更强率|等权零值",gradients),
                  "target_conflicts.csv 按共享参数或共同允许的 FFN 比较高类 I 与类 0 或近零子集 J。",
                  grid("轮|组|J 目标|可判|零向量|缺失|余弦|负率",
                       ([r["epoch"], r["group"].replace("expert:ffn.","F"), r["right"],r["cosine_n"], r["zero_count"],r["missing_count"],
                         fmt(r["cosine"]),fmt(r["negative"])] for r in rows(out/"target_conflicts.csv"))),
                  "低权重格的 D 与 S 证据来自 intervention.csv。弱指绝对值不超过 1e-7，有利指 D 小于 −1e-7。",
                  grid("专家/类|目标|点数|D负率|D绝对均值|D近零率|D可判|S负率|S绝对均值|S近零率|S可判|有利且弱点|双目标有利且弱点|D冲突率|双可判",targets),
                  grid("专家/类|范围|增强|点数|种子|同日双正/有效日|双正日期|反例日期|部分支持日|可比删日数|删日 I 范围|删日 J 范围|同点双弱且增强双正出现日",interventions),
                  "intervention_daily.csv 逐日核查。单日或丢失种子的删日不作稳定性证据。",
                  grid("专家|范围|日期|点数|种子|10 I|10 J|25 I|25 J|可比删日",(
                      ["F"+r["expert"],r["group"]+"/"+r["level"],r["date"],r["n"],coverage(r),*gains(r)[2:],r["drop_comparable"]]
                      for r in rows(base/"intervention_daily.csv") if (r["expert"],r["group"],r["level"]) in selected)),
                  "场景结果仅适用于表内专家和允许类。cls_period 末位为时段，cls_rest 末位为日型，只有一个日期时无法判断跨日稳定性。",
                  grid("专家|场景|点数|种子|日期数|删 I|删 J|增10 I|增10 J|增25 I|增25 J",(
                      ["F"+r["expert"],r["group"]+"/"+r["level"],r["n"],coverage(r),r["dates"],*gains(r)]
                      for r in data if r["group"] in ("cls_rest","cls_period"))),
                  "## 单支条件与全模型判断",
                  grid("专家/类|推断|原因|对齐强度|条件性场景",decisions)])
    if "E" in models:
        e = models["E"]
        lines.append(f"paired.csv 中 E 减等权 I 为 {fmt(e['equal_I_gain'])}，E 减学习 I 为 {fmt(e['mean'])}，"
                     f"共 {e['n']} 点。前者混合了容量、掩码及共同训练效应。")
    else:
        lines.append("缺少唯一且通过全种子核对的 E，无法判断相对母体收益。见 baseline.json 和 replay.json。")
    eq = models["equal"]
    lines.append(f"全模型等权减学习 I 为 {fmt(eq['mean'])}，J 为 {fmt(eq['learned_J_gain'])}，"
                 f"改善日 {eq['improved_days']}/{eq['dates']}，删日可比 {eq['comparable']}，"
                 f"范围 {fmt(eq['drop_min'])} 至 {fmt(eq['drop_max'])}。见 paired.csv。")
    lines.append(advice+" 每频率一次训练，五种子只反映采样变化。回放不能证明加惩罚后重训会改善。")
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
                              and r["group"]==f"expert:ffn.{e}" and r["loss_class"]==str(c)
                              and r.get("equal_l2")]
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
            if role == "main":
                lines.extend(bias_grid(base))
            lines.extend(["intervention.csv 按原权重箱报告，删除为删除后减学习，增强为学习减增强后。",
                          grid("类箱|专家|点数|种子|删 I|增10 I|增25 I|删 J|增10 J|增25 J",(
                              [r["level"],"F"+r["expert"],r["n"],coverage(r),*[fmt(r[k]) for k in
                               ("remove_I","boost10_I","boost25_I","remove_J","boost10_J","boost25_J")]]
                              for r in rows(base/"intervention.csv") if r["group"]=="weight"))])
    if validation:
        lines.append("双最佳同轮，已去重。" if same else "两个最佳分别从各自训练输入计算静态参考。")
        evidence, advice = diagnosis(out,timeline,panel)
        lines.extend(evidence)
        (out/"VALIDATION.md").write_text("\n\n".join(lines)+"\n", encoding="utf-8")
        return advice
    advice = read(out.parent/"frozen.json")["validation"][freq]
    frozen = read(out/"decision.json")
    require(advice == frozen["advice"], "validation decision changed")
    test = {(r["expert"],r["group"],r["level"]):r for r in rows(out/"main/test/intervention.csv")}
    comparison = []
    for cell in frozen["cells"]:
        for v,action in contrasts(cell):
            label = f"F{v['expert']}/{v['group']}/{v['level']}"
            t = test.get((v["expert"],v["group"],v["level"]))
            if not t:
                comparison.append([label,action,v["n"],0,"无支持"]+["NA"]*6)
                continue
            comparison.append([label,action,v["n"],t["n"],coverage(t),
                               *[fmt(r[action+"_"+k]) for r in (v,t) for k in ("I","J")],
                               t[action+"_joint_days"]+"/"+t["dates"],t[action+"_counter_dates"] or "无"])
    lines.extend(["## 按冻结口径核查测试反例",
                  "main/test/intervention.csv 复核低权重与验证提出的条件性场景。支持不同的格子只作描述，不调整建议。",
                  grid("专家/范围|增强|验证点|测试点|测试种子|验证 I|验证 J|测试 I|测试 J|测试双正日|测试反例",comparison)])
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
        qc["panel_reassembly"] = read(out/"panel_qc.json")
        require(qc["structural_cells"]==80 and qc["snapshots"]==110 and not qc["forbidden_nonzero"], out)
        qc["replay"] = {str(p.relative_to(out)):read(p) for p in sorted(out.rglob("replay.json"))}
        qc["means"] = {str(p.relative_to(out)):read(p) for p in sorted(out.rglob("mean_qc.json"))}
        evidence[f] = qc
        identities[f] = dict(winners=read(out/"winners.json"), baseline=read(out/"baseline.json"),
                             training=read(directory/"monitoring/softmix_v2/manifest.json")["identity"])
    write(root/"qc.json",evidence)
    write(root/"manifest.json",dict(code=state["revision"], experiment=state["signature"], identities=identities,
          audit_restarts=state.get("audit_restarts", []),
          runs=[j["spec"] for j in state["jobs"]], cpu=state["cpu"], concurrent_gpu=state["gpu_peak"],
          coverage=state["coverage"], archive=receipts, protocol=PROTOCOL, edges=EDGES, training_replicates=1,
          capacity_start=state["capacity_start"], capacity_audit=state["capacity_audit"]))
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
        lines.append("等权对照的方向随频率或划分变化，无法确认统一优势。")
    (root/"REPORT.md").write_text("\n\n".join(lines)+"\n",encoding="utf-8")
    (root/"FIELDS.md").write_text((root.parents[1]/"README.md").read_text(encoding="utf-8"),encoding="utf-8")
    return main
