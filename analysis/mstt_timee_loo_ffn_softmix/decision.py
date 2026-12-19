"""Only train and validation evidence enters the frozen decision."""
from itertools import groupby

from .common import PROTOCOL, read, require, rows, write
from .estimands import average

BOOSTS = ("boost10", "boost25")


def progression(sequence):
    def longest(flags):
        return max((sum(1 for _ in part) for flag,part in groupby(flags) if flag), default=0)

    spread = [r["spread"] >= PROTOCOL["tiny"] for r in sequence]
    low = [r["relative"] < .15 for r in sequence]
    first = lambda flags: flags.index(True) if any(flags) else None
    d, l = first(spread), first(low)
    early = [flag for r,flag in zip(sequence[:d],low[:d])
             if r["snapshot"] == "init" or r["snapshot"].startswith("step_")]
    if d is None:
        order = "面板未见分化"
    elif l is None:
        order = "已分化，未见低使用"
    elif d < l:
        order = "先分化后低使用"
    elif d == l:
        order = "同一时点首次出现，顺序未知"
    else:
        order = "低使用先于分化"
    return dict(order=order, first_spread=sequence[d]["snapshot"] if d is not None else None,
                first_low=sequence[l]["snapshot"] if l is not None else None,
                low_before_spread=sum(low[:d]), snapshots=len(sequence),
                early_before_spread=longest(early), longest_before_spread=longest(low[:d]), longest_low=longest(low))


def stages(timeline, best):
    # Avoid sharing epochs between warmup and the period ending at the inflow winner.
    early = [r for r in timeline if r["epoch"] <= min(5,best)]
    late = [r for r in timeline if max(6,best-19) <= r["epoch"] <= best]
    output = {"best":best, "streak":timeline[best-1]["streak"]}
    for name, period in (("early",early), ("late",late)):
        output[name+"_epochs"] = len(period)
        for key in ("lr","R","grad","update","grad_mean_ratio","update_mean_ratio"):
            values = [float(r[key]) for r in period if r[key] not in ("",None)]
            output[name+"_"+key] = average(values)
            output[name+"_"+key+"_epochs"] = len(values)
    return output


def joint_dates(row, action):
    return set(filter(None,row.get(action+"_joint_dates","").split(",")))


def repeated(row, action):
    # A missing seed or incomparable deletion cannot establish robustness.
    return (row["partial"]=="False" and not row["partial_dates"]
            and int(row["dates"]) == int(row["comparable"])
            and len(joint_dates(row,action)) >= 2 and
            all(float(row[action+"_"+k]) > 0 and float(row[action+"_"+k+"_drop_min"]) > 0
                for k in ("I","J")))


def evaluate_cell(history, grad, low, full, scenarios, growth):
    deltas = ("R","grad","update","grad_mean_ratio","update_mean_ratio")
    complete = all(history[p+"_epochs"] and history[p+"_"+k+"_epochs"] == history[p+"_epochs"]
                   for p in ("early","late") for k in (*deltas, "lr"))
    falling = complete and all(history["early_"+k] is not None and history["late_"+k] is not None
                  and history["late_"+k] < history["early_"+k] for k in deltas)
    stronger = (int(grad["missing"]) == 0 and int(grad["paired"]) > 0
                and float(grad["equal_minus_learned"]) > 0)
    repeated_low = [k for k in BOOSTS if repeated(low,k)]
    aligned = []
    for action in repeated_low:
        weak = set(filter(None,low.get(action+"_weak_dates","").split(",")))
        if (len(weak & joint_dates(low,action)) >= 2
                and all(float(low["D"+k]) < 0 for k in ("I","J"))):
            aligned.append(action)
    sustained = int(history["streak"]) >= 2
    conditional = [f"{r['group']}/{r['level']}/{k}" for r in scenarios for k in BOOSTS
                   if repeated(r,k) and not repeated(full,k)]
    if sustained and falling and stronger and aligned:
        reason = "持续低 R、绝对及相对信号回落、配对等权更强、同点与跨日增强线索齐备"
        category = "仅支持条件性弱约束对照假设"
    elif conditional or repeated_low:
        reason = "部分场景或低权重子集有跨日收益，受抑机制证据不足"
        category = "优先验证条件差异"
    elif growth["order"] == "低使用先于分化" and growth["early_before_spread"] >= 2:
        reason = "连续观测到低使用先于分化，当前低权重增强缺少跨日支持"
        category = "仅保留早期压制假说"
    else:
        reason = "未形成同类同专家的完整证据链"
        category = "证据不足"
    return dict(complete_stages=complete, falling=falling, stronger=stronger, sustained=sustained,
                repeated_low=repeated_low, aligned=aligned, conditional=conditional,
                reason=reason, category=category)


def freeze_evidence(out, timeline, panel):
    best = read(out/"winners.json")["main"]["epoch"]
    base = out/"main/validation"
    data = list(rows(base/"intervention.csv"))
    pairs = {(int(r["cls"]),int(r["expert"])):r for r in rows(out/"gradient_pairs.csv")
             if int(r["epoch"]) == best}
    require(len(pairs) == 12, "missing best-epoch gradient comparisons")
    evidence = []
    for e in range(4):
        for c in range(4):
            if c == e:
                continue
            group = [r for r in data if int(r["expert"]) == e]
            full, low = [next(r for r in group if r["group"]==k and int(r["level"])==c)
                         for k in ("cls","low")]
            scenarios = [r for r in group if r["group"] in ("cls_period","cls_rest") and int(r["level"])//10==c]
            history = stages([r for r in timeline if int(r["expert"])==e and int(r["cls"])==c], best)
            sequence = [r for r in panel if r["split"]=="train" and r["cls"]==c and r["expert"]==e]
            require(len(sequence)==110 and sequence[0]["snapshot"]=="init", "panel sequence incomplete")
            growth = progression(sequence)
            grad = pairs[c,e]
            decision = evaluate_cell(history,grad,low,full,scenarios,growth)
            evidence.append(dict(cls=c, expert=e, full=full, low=low, history=history, panel=growth,
                                 paired_gradient=grad, scenarios=scenarios, **decision))
    models = {r["scheme"]:r for r in rows(base/"paired.csv") if r["group"]=="all"}
    equal, learned = models["equal"], models["learned"]
    i,j = float(equal["mean"]),float(equal["learned_J_gain"])
    recommendations = []
    if (j>0 and i<0) or (float(equal["raw_I"])>float(learned["raw_I"]) and i<=0):
        recommendations.append("等权对照显示目标或投影前后方向不同，优先检查多目标冲突与投影传导。")
    if any(r["aligned"] and r["sustained"] and r["falling"] and r["stronger"] for r in evidence):
        recommendations.append("仅对证据表标出的类和专家，优先比较有无条件性弱约束。")
    elif any(r["conditional"] or r["repeated_low"] for r in evidence):
        recommendations.append("优先复核条件性收益和反例，暂不推广为全局下限。")
    elif any(r["category"]=="仅保留早期压制假说" for r in evidence):
        recommendations.append("早期顺序提示可对照等权预热，机制仍待验证。")
    if i < 0 or float(models["road"]["mean"]) <= 0:
        recommendations.append("等权或道路静态对照不利，优先核查路由输入与空间记忆。")
    if not recommendations:
        recommendations.append("全局约束证据不足，优先核查候选共同偏差和等规模随机分组对照。")
    advice = "".join(recommendations[:2])
    write(out/"decision.json", dict(frequency=out.name, split="validation", best=best, cells=evidence,
                                   schemes=models, advice=advice))
    return data, models, evidence, advice
