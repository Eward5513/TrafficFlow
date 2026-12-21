"""Natural-day pairing and seed-first estimation. Freeze validation before any test replay."""
from collections import defaultdict
from pathlib import Path
import math

import numpy as np

from MSTT.loo_protocol import DAYS
from analysis.mstt_timee_loo_ffn_softmix.common import rows, SEEDS
from .files import ROUTERS, arrays, read, require, table, write
from .statistics import changes

KEYS = dict(metrics="scheme",paired="candidate reference",interventions="role action expert",
            experts="family expert",pairs="family left right",oracle="role scope",events="role stage event")
LABELS = dict(S1="S1 等权参考",S1_selection="S1 候选选模",R="LOO-Refit",Joint="LOO-Joint",
              S2="LOO-Decoupled",E="TimeE")
EXCLUDE = {"allowed","residual_corr","correlation_n","p05","p50","p95","road_bits","window_bits"}


def ratio(a,b):
    return a/b if b>1e-10 else None


def fmt(x):
    return "无支持" if x is None else f"{x:.6f}"


def merge_items(items):
    result = defaultdict(float)
    for item in items:
        for k,v in item.items():
            result[k] += v
    return dict(result)


def normalized(sums,measures):
    n = sums.get("opportunities",sums["n"])
    out = {k:ratio(sums[k],n) for k in sorted(measures) if k in sums}
    if n and "xx" in sums:
        x,z = sums["x"],sums["z"]
        den = math.sqrt(max(sums["xx"]-x*x/n,0)*max(sums["zz"]-z*z/n,0))
        out["correlation"] = ratio(sums["xz"]-x*z/n,den)
    if n and "squared" in sums:
        out["rmse"] = math.sqrt(sums["squared"]/n)
    for j in ("I","J"):
        if j+"_extra" in sums:
            for k in ("mix","extra","missed"):
                if j+"_"+k in sums:
                    out[j+"_"+k+"_share"] = ratio(sums[j+"_"+k],sums[j+"_sum"])
    return out


def paired_stats(items,field,seeds,dates):
    def estimate(excluded):
        result = []
        for seed in seeds:
            points = [(r.get("opportunities",r["n"]),r[field]) for (s,d),r in items.items()
                      if s==seed and d!=excluded and field in r]
            n = sum(p[0] for p in points)
            if n:
                result.append(sum(p[1] for p in points)/n)
        return result
    base = estimate(None)
    drops = [np.mean(v) for d in dates if len(v:=estimate(d))==len(base) and v]
    daily = {}
    for d in dates:
        valid = [r[field]/r.get("opportunities",r["n"]) for (s,date),r in items.items()
                 if date==d and field in r and r.get("opportunities",r["n"])]
        if valid:
            daily[d] = float(np.mean(valid))
    return {field+"_positive_seeds":sum(v>0 for v in base),field+"_positive_days":sum(v>0 for v in daily.values()),
            field+"_drop_min":min(drops,default=None),field+"_drop_max":max(drops,default=None),
            field+"_comparable_drops":len(drops),field+"_daily":",".join(f"{d}={v:.9g}" for d,v in daily.items())}


def rollup(root,split,name,seeds,dates,supports):
    keys = ["group","level",*KEYS[name].split()]
    groups = defaultdict(dict)
    specific = {}
    for seed in seeds:
        for date in dates:
            for row in rows(root/"daily"/split/date/str(seed)/f"{name}.csv"):
                key = tuple(row[k] for k in keys)
                require((seed,date) not in groups[key],(key,date))
                groups[key][seed,date] = {k:float(v) for k,v in row.items() if k not in keys and k not in EXCLUDE and v}
                if row.get("road_bits"):
                    specific[key,seed,date] = int(row["road_bits"],16),int(row["window_bits"],16)
    dest = root/"summary"/split
    per_seed,summary = [],[]
    for key,items in sorted(groups.items()):
        label = dict(zip(keys,key))
        data = merge_items(items.values())
        measures = set(data)-{"n","opportunities","x","z","xx","zz","xz"}
        per = {}
        for s in seeds:
            sums = merge_items(r for (seed,d),r in items.items() if s==seed)
            if not sums:
                per_seed.append(dict(**label,seed=s,n=0,missing=1))
                continue
            means = normalized(sums,measures)
            if name=="paired":
                for k in ("I","J"):
                    means[k+"_contribution"] = -sums[k+"_gain"]/(len(dates)*277*1406)
            if name=="metrics":
                all_points = groups["all","0",label["scheme"]]
                for k in ("I","J"):
                    denom = sum(v[k+"_sum"] for (seed,d),v in all_points.items() if seed==s)
                    means[k+"_share"] = ratio(sums[k+"_sum"],denom)
            if name=="experts" and sums.get("opportunities"):
                means["I_contribution"] = sums["I_sum"]/(len(dates)*277*1406)
                for k in ("I","J"):
                    means[k+"_gt1_contribution"] = sums[k+"_gt1_gain"]/(len(dates)*277*1406)
            if name=="interventions":
                for k in ("I","J"):
                    means[k+"_network_gain"] = sums[k+"_gain"]/(len(dates)*277*1406)
            if name=="oracle":
                for ref in ("equal","class","road","schedule"):
                    for k in ("I","J"):
                        gain = sums[k+"_"+ref+"_gain_high"]+sums[k+"_"+ref+"_gain_other"]
                        if label["role"]=="S2":
                            means[k+"_"+ref+"_realized"] = ratio(gain,sums[k+"_missed"]+gain)
            n = sums.get("opportunities",sums["n"])
            if n:
                per[s] = means
            per_seed.append({**label,"seed":s,"missing":int(not n),**sums,
                             **{"mean_"+k:v for k,v in means.items()}})
        roads,windows = 0,defaultdict(int)
        for seed,date in items:
            a,b = specific.get((key,seed,date),supports[(seed,date,*key[:2])])
            if b:
                roads |= a
                windows[date] |= b
        summary_row = dict(**label,dates=len(windows),roads=roads.bit_count(),
                           windows=sum(i.bit_count() for i in windows.values()),seeds=len(per),
                           missing_seeds=",".join(str(s) for s in seeds if s not in per),**data)
        if name=="experts" and label["group"]=="cls":
            summary_row["allowed"] = label["level"]!=label["expert"]
        for k in sorted({k for r in per.values() for k in r}):
            values = [r[k] for r in per.values() if r.get(k) is not None]
            summary_row["mean_"+k] = float(np.mean(values)) if values else None
            summary_row["sd_"+k] = float(np.std(values,ddof=1)) if len(values)>1 else None
        for k in ("I_gain","J_gain"):
            if k in data:
                summary_row.update(paired_stats(items,k,seeds,dates))
        summary.append(summary_row)
    table(dest/(name+"_seeds.csv"),per_seed)
    table(dest/(name+".csv"),summary)
    return summary


def hourly(data):
    result = {}
    for role in ROUTERS:
        w = data[role+"_w"]
        losses = data[role+"_candidate"]
        result[role] = dict(w=w,loss=data[role+"_loss"],obs=data[role+"_obs"],top=w.argmax(-1),
            tie=(w==w.max(-1,keepdims=True)).sum(-1)>1,best=losses.argmin(2),
            gap=np.diff(np.sort(losses,axis=2)[:,:,:2],axis=2).squeeze(2))
    return result


def merge(root,split):
    dates = DAYS[split]
    seeds = [42] if split=="train" else SEEDS
    supports,prior = {},{}
    net = arrays(root/"network.npz")
    dynamic = []
    for date in dates:
        folder = root/"daily"/split/date
        dynamic.extend(dict(date=date,**r) for r in rows(folder/"changes.csv"))
        rest = read(folder/"day.json")["rest"]
        for seed in seeds:
            here = folder/str(seed)
            for row in rows(here/"support.csv"):
                supports[seed,date,row["group"],row["level"]] = (int(row["road_bits"],16),int(row["window_bits"],16))
            current = hourly(arrays(here/"hours.npz"))
            if (seed,rest) in prior:
                before,left = prior[seed,rest]
                dynamic.extend(dict(seed=seed,date=date,**r) for r in
                               changes(left,current,net,"same_road_hour_rest",before,date))
            prior[seed,rest] = (date,current)
    table(root/"summary"/split/"changes.csv",dynamic)
    result = {}
    for name in KEYS:
        result[name] = rollup(root,split,name,seeds,dates,supports)
    return result


def describe(root,split,results):
    def select(name,group="all",level=0,**kw):
        return [r for r in results[name] if r["group"]==group and int(r["level"])==level
                and all(r[k]==str(v) for k,v in kw.items())]

    def one(*args,**kw):
        row, = select(*args,**kw)
        return row

    def comparison(candidate,reference,group="all",level=0):
        records = select("paired",group,level,candidate=candidate,reference=reference)
        if not records:
            return None
        record, = records
        if record["missing_seeds"]:
            return None
        return record

    issues = [read(p)["E_issue"] for p in sorted((root/"main"/split).glob("*/replay.json"))]
    complete = not any(issues)
    lines = [f"## {root.name} · {split}", ""]
    if not complete:
        lines += ["**TimeE 未完整配对，相关比较不可用。** "+str(issues),""]
    decisions = {}
    comparisons = [("R","Joint"),("S2","S1"),("S2","S2_equal"),("S2","S2_class"),("S2","S2_road"),
                   ("S2","S2_schedule"),("S2","R"),("S2","Joint"),("S2","E")]
    for a,b in comparisons:
        rec = comparison(a,b)
        if not rec or (b=="E" and not complete):
            continue
        decisions[a+"_vs_"+b] = rec
        i,j = rec["mean_I_gain"],rec["mean_J_gain"]
        direction = "两项均改善" if min(i,j)>0 else "两项均未改善" if max(i,j)<=0 else "两项目标方向不同"
        lines.append(f"- {a} 相对 {b} {direction}。I 收益 {i:.6f}，J 收益 {j:.6f}。"
                     f"I 改善 {rec['I_gain_positive_seeds']}/{rec['seeds']} 个采样种子，"
                     f"{rec['I_gain_positive_days']}/{rec['dates']} 天。删日范围 "
                     f"{fmt(rec['I_gain_drop_min'])} 至 {fmt(rec['I_gain_drop_max'])}。")
    lines += ["","### 候选与集中度",""]
    for expert in range(4):
        before,after = [one("experts",family=f,expert=expert) for f in ("Joint","S1")]
        lines.append(f"- F{expert} 在共同允许集合上，Joint → S1 的 I 为 {before['mean_I_sum']:.5f} → "
                     f"{after['mean_I_sum']:.5f}，I 领先超过一辆占比 {before['mean_I_gt1']:.3%} → "
                     f"{after['mean_I_gt1']:.3%}，S2 平均权重 {after['mean_weight']:.3%}。"
                     f"领先超过一辆却未获最大权重的点占允许集合 {after['mean_I_missed_gt1']:.3%}，"
                     f"所有显著胜出的领先量折合全网 MAE {after['mean_I_gt1_contribution']:.6f}。")
        if expert in (0,1):
            decisions[f"F{expert}"] = dict(before=before,after=after)
            regions = [r for r in results["experts"] if r["group"]=="cls_obs" and
                       r["family"]=="S1" and r["expert"]==str(expert) and r.get("I_gt1",0)>0]
            lines.append("  - 有显著胜出的类与观测箱及点数为 "+(
                "、".join(f"{r['level']}（{int(r['I_gt1'])}）" for r in regions) or "无")+"。")
    for family,role in (("Joint","Joint"),("S1","S2")):
        pairs = select("pairs",family=family)
        corr = [r["mean_correlation"] for r in pairs if r.get("mean_correlation") is not None]
        under = one("events",role=role,stage="final",event="under")
        bound = one("oracle",role=role)
        span = f"{min(corr):.4f} 至 {max(corr):.4f}" if corr else "无有效配对"
        lines.append(f"- {family} 候选的平均极差 {bound['mean_range_sum']:.5f}，小于 1e-5 的比例 "
                     f"{bound['mean_tiny']:.3%}，共同低估 {under['opportunities']/under['n']:.3%}，"
                     f"按共同允许道路计算的两两残差相关范围 {span}。")
    concentration = {}
    for role in ROUTERS:
        rule = one("interventions",role=role,action="rule")
        best = one("interventions",role=role,action="best_evaluated")
        lines.append(f"- {role} 与 F3/F2 规则一致率 {rule['mean_top1']:.3%}，规则 I "
                     f"{rule['mean_I_sum']:.5f}，已评估有限方案逐点最小 I {best['mean_I_sum']:.5f}。")
        for c in range(4):
            cells = select("interventions","cls",c,role=role,action="single")
            top = max(cells,key=lambda r:r["mean_top1"])
            concentration[role+str(c)] = dict(expert=top["expert"],top=top["mean_top1"],weight=top["mean_weight"])
            lines.append(f"  - C{c} 的 F{top['expert']} 占 Top-1 {top['mean_top1']:.3%}，"
                         f"平均权重 {top['mean_weight']:.3%}，强制单选的 I 收益 {top['mean_I_gain']:.5f}。")
        evidence = one("oracle",role=role)
        lines.append(f"  - 最大权重至少 0.95 的点占 {evidence['mean_concentrated']:.3%}，"
                     f"逐点有效专家数均值 {evidence['mean_effective']:.3f}。"
                     f"高集中点相对静态小时方案的全网 I 收益贡献 {evidence['mean_I_schedule_gain_high']:.6f}。")
        if role!="S2":
            lines.append(f"  - 保持权重改为投影后融合，I 收益 {evidence['mean_I_order_gain']:.6f}，"
                         f"四状态平均绝对变化 {evidence['mean_order_final_abs']:.6f}。此项仅为反事实。")
    for field,label in (("top","Top-1 份额"),("weight","平均权重")):
        counts = [sum(concentration[k+str(c)][field]>=.95 for c in range(4)) for k in ROUTERS]
        lines.append(f"按主导专家{label}至少 95% 判断，Joint、R、S2 分别有 {counts} 个集中类别。")
    oracle = one("oracle",role="S2")
    lines += ["","### 路由收益与高流量道路","",
              f"S2 的逐点 I 下界均值 {oracle['mean_I_mix']:.6f}，剩余权重差距 {oracle['mean_I_missed']:.6f}。"
              f"在权重至少 0.95 的点中，事后 I 最优要求这份集中度的有 {int(oracle['necessary'])} 个，"
              f"可选 {int(oracle['optional'])} 个，达不到最优 {int(oracle['impossible'])} 个。"]
    for name in ("equal","road","schedule"):
        lines.append(f"相对 {name} 的 I 改善兑现率 {fmt(oracle.get('mean_I_'+name+'_realized'))}，"
                     f"J 兑现率 {fmt(oracle.get('mean_J_'+name+'_realized'))}。")
    for group,level in [("cls",3),("true_zero",1),("C3_obs_ge5",1),*(("cls_obs",30+i) for i in range(5))]:
        data = select("oracle",group,level,role="S2")
        if not data:
            lines.append(f"- {group}={level} 缺支持。")
            continue
        r, = data
        change = comparison("S2","Joint",group,level)
        leader = "候选范围" if r["mean_I_mix"]>r["mean_I_missed"] else "权重差距"
        contribution = change["mean_I_contribution"] if change else None
        lines.append(f"- {group}={level} 共 {int(r['n'])} 点，范围内不可消除 {r['mean_I_mix']:.5f}，"
                     f"可由事后融合消除 {r['mean_I_missed']:.5f}，较大项为{leader}。"
                     f"对全网 S2−Joint MAE 差贡献 {fmt(contribution)}。")
    dynamic = list(rows(root/"summary"/split/"changes.csv"))
    for axis in ("adjacent_slot","same_road_hour_rest","seed"):
        items = [r for r in dynamic if r["axis"]==axis and r["role"]=="S2" and r["metric"]=="I" and r["subset"]=="all"]
        if items:
            n = sum(int(r["n"]) for r in items)
            lines.append(f"- {axis} 的 S2 平均权重 L1 为 {sum(float(r['L1']) for r in items)/n:.5f}，"
                         f"无并列切换 {sum(int(r['switches']) for r in items)} 次。")
            if items[0].get("previous_weight_gain"):
                gain = sum(float(r["previous_weight_gain"]) for r in items)/n
                lines.append(f"  - 在后一个样本的候选上，相对沿用前一个样本的权重，I 收益 {gain:.6f}。")
    cases = [r for p in sorted((root/"daily"/split).glob("*/*/cases.csv")) for r in rows(p)
             if r["candidate"]=="S2" and r["reference"]=="Joint" and r["metric"]=="I"]
    for r in (min(cases,key=lambda r:float(r["gain"])),max(cases,key=lambda r:float(r["gain"]))):
        lines.append(f"- S2 对 Joint 的极端案例，{r['date']} 种子 {r['seed']}，道路 {r['road_id']}，"
                     f"样本 {r['sample']}，I 收益 {r['gain']}。")
    harm = {r:comparison(r,r+"_schedule")["mean_I_gain"] for r in ROUTERS}
    lines += ["", "集中度按类单独判断。相对于同路小时日型静态方案，负值表示学习权重造成净损害。"
              +"，".join(f"{k} 为 {v:.6f}" for k,v in harm.items())+"。"
              "集中和损害的关联不能代替重训干预。"]
    if split=="validation":
        advice = "优先复核"+("候选上端与观测过程。" if oracle["mean_I_mix"]>oracle["mean_I_missed"]
                           else "冻结分支下的路由遗漏。")
        decisions["recommendation"] = advice
        lines.append("验证建议"+advice+"本批不启动追加实验。")
    if split=="test":
        validation = read(root/"summary/validation/decision.json")
        lines.append("沿用验证建议，"+validation["recommendation"])
    decisions.update(concentration=concentration,oracle=oracle,TimeE_issues=issues,
                     schedule_gain=harm)
    return "\n".join(lines),decisions


def main_rows(freq,split,results):
    for r in results["metrics"]:
        if r["group"]=="all" and r["scheme"] in LABELS and not r["missing_seeds"]:
            yield dict(frequency=freq,split=split,model=LABELS[r["scheme"]],seeds=r["seeds"],points=int(r["n"]),
                       I=r["mean_I_sum"],J=r["mean_J_sum"],sd_I=r["sd_I_sum"],sd_J=r["sd_J_sum"])
