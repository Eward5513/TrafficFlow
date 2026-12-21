"""Natural-day pairing and seed-first estimation. Freeze validation before any test replay."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import math

import numpy as np

from MSTT.loo_protocol import DAYS
from analysis.mstt_timee_loo_ffn_softmix.common import rows, SEEDS
from .files import ROUTERS, arrays, read, require, table, write
from .statistics import (FAMILY_ROUTES, HIT_GROUPS, INTERVENTIONS, NETWORK_TERMS, PARTITIONS,
                         changes, hourly_transfer, rates, timee_support)

KEYS = dict(metrics="scheme",paired="candidate reference",interventions="role action expert",
            experts="family expert",utilization="family role expert",joint_hits="metric expert outcome",
            pairs="family left right",oracle="role scope",events="family role stage event",
            event_experts="family stage event expert")
LABELS = dict(S1="S1 等权参考",S1_selection="S1 候选选模",R="LOO-Refit",Joint="LOO-Joint",
              S2="LOO-Decoupled",E="TimeE")
EXCLUDE = {"allowed","residual_corr","correlation_n","p05","p50","p95","road_bits","window_bits",
           "I_miss_share","J_miss_share","I_miss_rate","J_miss_rate","incidence",
           "upper_gap_share","weight_gap_share"}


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
    out = {k:ratio(sums[k],sums["n"] if k.endswith(("_added","_lost","_common")) else n)
           for k in sorted(measures) if k in sums}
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


def rollup(root,split,name,seeds,dates,supports,expected):
    keys = ["group","level",*KEYS[name].split()]
    network_fields = NETWORK_TERMS.get(name,{})
    exclude = EXCLUDE.union(keys,network_fields)
    groups = defaultdict(dict)
    specific = {}
    for seed in seeds:
        for date in dates:
            path = root/"daily"/split/date/str(seed)/f"{name}.csv"
            count = 0
            for row in rows(path):
                count += 1
                key = tuple(row[k] for k in keys)
                require((seed,date) not in groups[key],(key,date))
                groups[key][seed,date] = {k:float(v) for k,v in row.items() if k not in exclude and v}
                if row.get("road_bits"):
                    specific[key,seed,date] = int(row["road_bits"],16),int(row["window_bits"],16)
            require(count==expected[seed,date][name],(path,count))
    dest = root/"summary"/split
    per_seed,summary = [],[]
    network_points = len(dates)*277*1406
    # Only assign zero contributions for empty groups of a fully observed series.
    full = {}
    if network_fields or name=="metrics":
        for key,items in groups.items():
            if key[:2]!=("all","0"):
                continue
            require(len(items)==len(seeds)*len(dates) and all(r["n"]==277*1406 for r in items.values()),
                    (root,split,name,key,"incomplete network coverage"))
            full[key[2:]] = items
    for key,items in sorted(groups.items()):
        label = dict(zip(keys,key))
        data = merge_items(items.values())
        measures = set(data)-{"n","opportunities","x","z","xx","zz","xz"}
        per,ratios = {},{}
        derived = rates(name,data,network_points*len(seeds))
        if network_fields or name=="metrics":
            require(key[2:] in full,(root,split,name,key,"missing network denominator"))
        if name=="metrics":
            all_points = full[key[2:]]
            for k in ("I","J"):
                derived[k+"_share"] = ratio(data[k+"_sum"],sum(v[k+"_sum"] for v in all_points.values()))
        for s in seeds:
            sums = merge_items(r for (seed,d),r in items.items() if s==seed)
            if sums:
                ratios[s] = rates(name,sums,network_points)
            else:
                # No conditional estimate. The seed still contributes its entire network denominator.
                ratios[s] = {k:0.0 for k in network_fields if k in derived}
                sums = {"n":0}
            if name=="metrics":
                for k in ("I","J"):
                    denom = sum(v[k+"_sum"] for (seed,d),v in all_points.items() if seed==s)
                    ratios[s][k+"_share"] = ratio(sums.get(k+"_sum",0.0),denom)
            means = normalized(sums,measures)
            means.update(ratios[s])
            if name=="oracle" and sums["n"]:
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
                           missing_seeds=",".join(str(s) for s in seeds if s not in per),**data,**derived)
        if name in ("experts","utilization","event_experts") and label["group"]=="cls":
            summary_row["allowed"] = label["level"]!=label["expert"]
        for k in sorted({k for r in per.values() for k in r}|derived.keys()):
            source = ratios if k in derived else per
            values = [r[k] for r in source.values() if r.get(k) is not None]
            summary_row["mean_"+k] = float(np.mean(values)) if values else None
            summary_row["sd_"+k] = float(np.std(values,ddof=1)) if len(values)>1 else None
            if k in derived:
                summary_row[k+"_seeds"] = len(values)
                summary_row[k+"_missing_seeds"] = ",".join(
                    str(s) for s in seeds if source.get(s,{}).get(k) is None)
        for k in ("I_gain","J_gain","gain"):
            if k in data:
                summary_row.update(paired_stats(items,k,seeds,dates))
        summary.append(summary_row)
    table(dest/(name+"_seeds.csv"),per_seed)
    table(dest/(name+".csv"),summary)
    return summary


def check_contributions(result,seeds,points):
    """Equal-size seeds and each exhaustive partition must recover the pooled contribution."""
    for name,terms in NETWORK_TERMS.items():
        totals = defaultdict(lambda:defaultdict(float))
        for row in result[name]:
            key = tuple(row[k] for k in KEYS[name].split())
            for field,source in terms.items():
                if source not in row:
                    continue  # Only S2 final under has the two deficit terms.
                value,pooled = row["mean_"+field],row[field]
                expected = (-row[source] if name=="paired" else row[source])/points
                require(row[field+"_seeds"]==len(seeds) and math.isclose(value,pooled,abs_tol=1e-10)
                        and math.isclose(pooled,expected,abs_tol=1e-10),
                        (name,key,row["group"],row["level"],field,value,pooled,expected))
                totals[key,field][row["group"]] += pooled
        for key,by_group in totals.items():
            for group in PARTITIONS:
                require(group in by_group and math.isclose(by_group[group],by_group["all"],abs_tol=1e-10),
                        (name,key,group,"network contribution",dict(by_group)))


def hourly(data):
    result = {}
    for role in ROUTERS:
        w = data[role+"_w"]
        losses = data[role+"_candidate"]
        result[role] = dict(w=w,loss=data[role+"_loss"],obs=data[role+"_obs"],top=w.argmax(-1),
            tie=(w==w.max(-1,keepdims=True)).sum(-1)>1,best=losses.argmin(2),
            gap=np.diff(np.sort(losses,axis=2)[:,:,:2],axis=2).squeeze(2))
    return result


def summarize_changes(dynamic,seeds):
    grouped = defaultdict(lambda:defaultdict(list))
    for row in dynamic:
        key = tuple(row[k] for k in ("axis","role","metric","subset"))
        unit = ((int(row["seed"]),)*2 if row["axis"]=="same_road_hour_rest"
                else (int(row["left"]),int(row["right"])))
        counts = {k:int(row[k]) for k in ("n","ties","best_ties","any_ties","comparable","switches",
                  "best_switches","simultaneous_switch","to_new_best","both_correct","both_correct_comparable")}
        require(counts["comparable"]+counts["any_ties"]==counts["n"] and
                counts["both_correct"]<=counts["both_correct_comparable"]<=counts["comparable"] and
                0<=counts["both_correct"]<=counts["to_new_best"]<=counts["simultaneous_switch"]
                <=min(counts["comparable"],counts["switches"],counts["best_switches"]), (key,row))
        counts["L1"] = float(row["L1"])
        if row["role"]=="S2":
            for k in ("previous_weight_gain","switch_gain","simultaneous_gain","to_new_best_gain","both_correct_gain"):
                counts[k] = float(row[k])
        grouped[key][unit].append(counts)
    result,by_seed = [],[]
    for (axis,role,metric,subset),units in sorted(grouped.items()):
        expected = set(combinations(seeds,2)) if axis=="seed" else {(s,s) for s in seeds}
        require(units.keys()==expected,(axis,role,metric,subset,"seed pairs"))
        label = dict(axis=axis,role=role,metric=metric,subset=subset)
        estimates = [dict(**label,left_seed=a,right_seed=b,**merge_items(items))
                     for (a,b),items in sorted(units.items())]
        record = dict(**label,**merge_items(item for items in units.values() for item in items))
        for field,den in (("L1","n"),("simultaneous_switch","comparable"),("to_new_best","simultaneous_switch"),
                          ("both_correct","simultaneous_switch"),("both_correct_comparable","comparable"),
                          ("previous_weight_gain","n"),
                          ("switch_gain","switches"),("simultaneous_gain","simultaneous_switch"),
                          ("to_new_best_gain","to_new_best"),("both_correct_gain","both_correct")):
            if field not in record:
                continue
            for r in estimates:
                r["mean_"+field] = ratio(r[field],r[den])
            values = [r["mean_"+field] for r in estimates if r[den]]
            record[field+"_units"] = len(values)
            record["mean_"+field] = float(np.mean(values)) if values else None
            record["sd_"+field] = float(np.std(values,ddof=1)) if len(values)>1 else None
        by_seed.extend(estimates)
        result.append(record)
    return result,by_seed


def merge_cases(root,split,seeds,dates,expected):
    # Visit days and seeds in protocol order, retaining the first point in an exact tie.
    extrema = {}
    for date in dates:
        for seed in seeds:
            path = root/"daily"/split/date/str(seed)/"cases.csv"
            seen = set()
            for r in rows(path):
                key = tuple(r[k] for k in ("candidate","reference","metric","extreme"))
                require(key not in seen and r["date"]==date and int(r["seed"])==seed,(path,key))
                seen.add(key)
                if not int(r["present"]):
                    extrema.setdefault(key,{**r,"date":"","seed":""})
                    continue
                sign = -1 if r["extreme"]=="harm" else 1
                for k in ("seed","sample","slot","cls","expert","expert_slot"):
                    if r.get(k):
                        r[k] = int(r[k])
                for k in ("gain","weight","candidate_error","reference_error","truth","obs"):
                    if r.get(k):
                        r[k] = float(r[k])
                require(sign*r["gain"]>0,(path,key))
                prior = extrema.get(key)
                if not prior or not int(prior["present"]) or sign*r["gain"]>sign*prior["gain"]:
                    extrema[key] = r
            require(len(seen)==expected[seed,date]["cases"],path)
    table(root/"summary"/split/"cases.csv",extrema.values())
    return extrema


def merge(root,split,scratch):
    dates = DAYS[split]
    seeds = [42] if split=="train" else SEEDS
    timee = timee_support(root,split,seeds)
    supports,prior,expected = {},{},{}
    net = arrays(root/"network.npz")
    dynamic = []
    for date in dates:
        folder = root/"daily"/split/date
        day = read(folder/"day.json")
        require(day["TimeE"]==timee,(folder,"TimeE support"))
        daily = [dict(date=date,**r) for r in rows(folder/"changes.csv")]
        require(len(daily)==day["change_rows"] and day["points"]==277*1406*len(seeds),folder)
        dynamic.extend(daily)
        rest = day["rest"]
        for seed in seeds:
            expected[seed,date] = day["checked_rows"][str(seed)]
            here = folder/str(seed)
            for row in rows(here/"support.csv"):
                supports[seed,date,row["group"],row["level"]] = (int(row["road_bits"],16),int(row["window_bits"],16))
            current = hourly(arrays(here/"hours.npz"))
            if (seed,rest) in prior:
                before,left = prior[seed,rest]
                base = scratch if split=="train" else root/"main"
                gain = hourly_transfer(base/split/str(seed)/date,left["S2"]["w"])
                dynamic.extend(dict(seed=seed,date=date,**r) for r in
                               changes(left,current,net,"same_road_hour_rest",before,date,gain))
            prior[seed,rest] = (date,current)
    table(root/"summary"/split/"changes.csv",dynamic)
    summary,change_seeds = summarize_changes(dynamic,seeds)
    axes = {"adjacent_slot","same_road_hour_rest"} | ({"seed"} if len(seeds)>1 else set())
    require({r["axis"] for r in summary}==axes and len(summary)==len(axes)*len(ROUTERS)*2*3,split)
    table(root/"summary"/split/"changes_seeds.csv",change_seeds)
    table(root/"summary"/split/"changes_summary.csv",summary)
    result = {}
    for name in KEYS:
        result[name] = rollup(root,split,name,seeds,dates,supports,expected)
    result["cases"] = merge_cases(root,split,seeds,dates,expected)
    result["TimeE"] = timee
    complete = timee["complete"]
    require(any(r["scheme"]=="E" for r in result["metrics"])==complete
            and any(r["reference"]=="E" for r in result["paired"])==complete
            and any(key[1]=="E" for key in result["cases"])==complete
            and all(("I_gain" in r)==complete and ("J_gain" in r)==complete for r in result["experts"])
            and all(("E_I" in r)==complete for r in result["events"]),(root,split,"TimeE comparisons"))
    points = len(seeds)*len(dates)*277*1406
    check_contributions(result,seeds,points)
    def global_count(name):
        return sum(r.get("opportunities",r["n"]) for r in result[name] if r["group"]=="all")
    for name,multiple in dict(experts=6,pairs=6,utilization=9,events=6,event_experts=12).items():
        require(global_count(name)==points*multiple,(root,split,name,global_count(name)))
    checks = dict(points=points,TimeE=timee,change_rows=len(dynamic),change_seed_rows=len(change_seeds),
                  change_summary_rows=len(summary),axes=sorted(axes),contribution_partitions=PARTITIONS,
                  daily_rows={k:sum(r[k] for r in expected.values()) for k in (*KEYS,"cases")},
                  summary_rows={k:len(result[k]) for k in (*KEYS,"cases")},
                  checked=["eligible","top1","strong","joint_hits","actual_gain","TimeE","cases","event_partition",
                           "event_experts","S2_under_additivity","comparable_switches","network_contributions"])
    write(root/"summary"/split/"qc.json",checks)
    result["changes"] = summary
    return result


def describe_experts(results,one,lines,decisions):
    lines += ["","### 候选能力与分类器利用","",
              "候选按族计一次。显著胜出要求次优误差减最优误差大于 1。"
              "漏选指该支权重严格低于最大值。最大权重并列时 Top-1 平分。"
              "点数跨种子求和，比例先在各采样种子内合并各日，再对分母为正的种子等权。"
              "没有显胜点的种子不参与漏选率。"]
    for expert in (1,0,2,3):
        before,after = [one("experts",family=f,expert=expert) for f in ("Joint","S1")]
        routes = {role:one("utilization",family=f,role=role,expert=expert)
                  for f,roles in FAMILY_ROUTES.items() for role in roles}
        hits = {}
        decisions[f"F{expert}"] = dict(before=before,after=after,routes=routes,joint_hits=hits)
        lines += ["",f"#### F{expert} · 允许 {int(before['opportunities'])} 点","",
                  f"Joint → S1 单支 I {before['mean_I_sum']:.5f} → {after['mean_I_sum']:.5f}，"
                  f"J {before['mean_J_sum']:.5f} → {after['mean_J_sum']:.5f}。"
                  f"I 显著领先量折合全网 {before['mean_I_gt1_contribution']:.6f} → "
                  f"{after['mean_I_gt1_contribution']:.6f}。","",
                  "|候选 / 权重|目标|平均权重|Top-1 份额|显胜点|唯一命中|该支并列第一|漏选|漏选 / 允许|漏选 / 显胜|显胜有效种子数|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for role,r in routes.items():
            for k in ("I","J"):
                lines.append(f"|{r['family']} / {role}_w|{k}|{r['mean_weight']:.3%}|{r['mean_top1']:.3%}|"
                             f"{int(r[k+'_gt1'])}|{int(r[k+'_hit_gt1'])}|{int(r[k+'_tied_gt1'])}|"
                             f"{int(r[k+'_missed_gt1'])}|{fmt(r['mean_'+k+'_miss_share'])}|"
                             f"{fmt(r['mean_'+k+'_miss_rate'])}|{r[k+'_miss_rate_seeds']}|")
        lines += ["","旧候选显胜点按两侧唯一最大权重分组。任一侧最大权重并列单列。"
                  "实际收益取 Joint 融合误差减 R 融合误差。","",
                  "|目标|命中组|点数|单支领先总量|正收益|损害|净收益|全网净贡献|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for k in ("I","J"):
            hits[k] = {label:one("joint_hits",expert=expert,metric=k,outcome=label) for label in HIT_GROUPS}
            require(sum(r["opportunities"] for r in hits[k].values())==before[k+"_gt1"],(expert,k))
            for label,r in hits[k].items():
                lines.append(f"|{k}|{label}|{int(r['opportunities'])}|{r['advantage']:.3f}|{r['benefit']:.3f}|"
                             f"{r['harm']:.3f}|{r['gain']:.3f}|{r['network_gain']:.8f}|")
        regions = [r for r in results["experts"] if r["group"]=="cls_obs" and
                   r["family"]=="S1" and r["expert"]==str(expert) and r.get("I_gt1",0)>0]
        lines += ["","S1 有 I 显著胜出的类与观测箱及点数为 "+(
            "、".join(f"{r['level']}（{int(r['I_gt1'])}）" for r in regions) or "无")+"。"]
    lines += ["","### 分类集中与同点损害",""]


def describe_changes(records,lines):
    lines += ["","### 路由切换","",
              "可比要求前后路由及候选最佳均唯一。切到新最佳和两端都对均限同时切换。"
              "S2 收益固定后一点候选，比较沿用前一组权重与实际预测。跨日期先逐点应用前日同路同小时的平均权重，"
              "再按小时平均误差。跨种子涉及整个输入窗口。计数直接相加，均值在各采样种子内"
              "先按配对数归约，再对有支持的种子等权。跨种子轴以种子对为单位。","",
              "|配对|角色|目标|集合|总数|任一并列|可比|可比中两端都对|路由切换|同时切换|切到新最佳|切换前后都对|均值 L1|S2 全组收益|S2 同时切换收益|",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        if r["subset"]=="obs_changed":
            continue
        gains = (f"{fmt(r['mean_previous_weight_gain'])}|{fmt(r['mean_simultaneous_gain'])}"
                 if r["role"]=="S2" else "—|—")
        lines.append(f"|{r['axis']}|{r['role']}|{r['metric']}|{r['subset']}|{int(r['n'])}|{int(r['any_ties'])}|"
                     f"{int(r['comparable'])}|{int(r['both_correct_comparable'])}|{int(r['switches'])}|"
                     f"{int(r['simultaneous_switch'])}|"
                     f"{int(r['to_new_best'])}|{int(r['both_correct'])}|{fmt(r['mean_L1'])}|{gains}|")


DIRECTION_RULE = dict(group="C3_obs_ge5",level=1,incidence_min=.01,network_min=.001,
                      majority=.5,required_seeds=list(SEEDS),event="S2 final under",
                      upper_controls=["S2 raw under","Joint final under"],
                      weight_controls=["S2_equal I","S2_fixed I"])


def direction_checks(root,split,rule):
    checks = {}
    for r in rows(root/"summary"/split/"events_seeds.csv"):
        if (r["group"],r["level"],r["role"],r["stage"],r["event"]) != (
                rule["group"],str(rule["level"]),"S2","final","under"):
            continue
        if int(r["missing"]):
            continue
        size = float(r["opportunities"])
        common = float(r["mean_incidence"])>=rule["incidence_min"] and float(r["event_deficit"])>1e-10
        upper = (common and float(r["mean_upper_gap_contribution"])>=rule["network_min"]
                 and float(r["mean_upper_gap_share"])>rule["majority"]
                 and min(float(r["S2_other_stage_under"]),float(r["Joint_under"]))>size*rule["majority"])
        weight = (common and float(r["mean_weight_gap_contribution"])>=rule["network_min"]
                  and float(r["mean_weight_gap_share"])>rule["majority"]
                  and max(float(r["S2_equal_I"]),float(r["S2_fixed_I"]))<float(r["S2_I"]))
        checks[r["seed"]] = dict(upper=upper,weight=weight,points=int(size),scale=common)
    return checks


def describe_direction(root,split,select,lines,decisions):
    lines += ["","#### C3 共同低估的方向与规模","",
              "固定 S2 final 三支均低于真值的点。发生率分母为组内全部点，两个份额分母均为该事件的 "
              "Σ(y−ŷ)，全网贡献分母为该划分全部种子道路点。总量按点合并，发生率按种子等权。"
              "份额分别列出有效种子等权均值和全划分总量比。"
              "共同高估另列，旧结构重投影不受新结构的凸组合界约束。","",
              "|C3 观测 inflow|共同低估 / 组内|发生率|共同高估|总缺口|上端缺口|权重缺口|上端份额均值|权重份额均值|份额有效种子数|上端总量比|权重总量比|上端全网贡献|权重全网贡献|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    evidence = {}
    for group,level,label in [("cls",3,"全部"),("C3_obs_ge5",1,"≥5"),
                              *(("cls_obs",30+i,k) for i,k in enumerate(("0","1–2","3–4","5–9","≥10")))]:
        current = select("events",group,level,role="S2",stage="final",event="under")
        if not current:
            evidence[label] = None
            lines.append(f"|{label}|缺支持|"+"—|"*12)
            continue
        r, = current
        over, = select("events",group,level,role="S2",stage="final",event="over")
        singles = select("event_experts",group,level,family="S1",stage="final",event="under")
        require(len(singles)==4 and all(a["opportunities"]==(0 if a["expert"]=="3" else r["opportunities"])
                                       for a in singles),(label,"C3 eligibility"))
        evidence[label] = dict(under=r,over_count=over["opportunities"],singles=singles)
        lines.append(f"|{label}|{int(r['opportunities'])} / {int(r['n'])}|{r['mean_incidence']:.3%}|"
                     f"{int(over['opportunities'])}|{r['event_deficit']:.3f}|{r['upper_gap']:.3f}|"
                     f"{r['weight_gap']:.3f}|{fmt(r['mean_upper_gap_share'])}|{fmt(r['mean_weight_gap_share'])}|"
                     f"{r['upper_gap_share_seeds']}|{fmt(r['upper_gap_share'])}|{fmt(r['weight_gap_share'])}|"
                     f"{r['upper_gap_contribution']:.7f}|{r['weight_gap_contribution']:.7f}|")
    lines += ["","同一事件内比较各方案的 I，按有支持的种子等权。最后两列是在组内重新划分共同低估时的新增和退出点数。","",
              "|C3 观测 inflow|S2 final|S2 raw|Joint final|R final|S2 等权|S2 固定|TimeE final|raw → final 增 / 减|Joint → S2 增 / 减|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,item in evidence.items():
        if item is None:
            continue
        r = item["under"]
        values = [fmt(r.get("mean_"+k+"_I")) for k in
                  ("S2","S2_other_stage","Joint","R","S2_equal","S2_fixed","E")]
        if decisions["TimeE_issues"]:
            values[-1] = "未配对"
        lines.append(f"|{label}|"+"|".join(values)+
                     f"|{int(r['other_stage_added'])} / {int(r['other_stage_lost'])}|"
                     f"{int(r['other_family_added'])} / {int(r['other_family_lost'])}|")
    lines += ["","仍固定上述 S2 final 事件。列出同点低估次数与正缺口和，并比较三套候选上端低于真值的缺口和。","",
              "|C3 观测 inflow|S2 raw 低估点 / 缺口|Joint final 低估点 / 缺口|S1 raw 上端|旧 final 上端|S1 final 上端|",
              "|---|---:|---:|---:|---:|---:|"]
    for label,item in evidence.items():
        if item is None:
            continue
        r = item["under"]
        lines.append(f"|{label}|{int(r['S2_other_stage_under'])} / {r['S2_other_stage_gap']:.3f}|"
                     f"{int(r['Joint_under'])} / {r['Joint_gap']:.3f}|{r['other_stage_upper_deficit']:.3f}|"
                     f"{r['other_family_upper_deficit']:.3f}|{r['upper_gap']:.3f}|")
    decisions["C3"] = evidence
    lines += ["","全点区间外误差包含共同低估和共同高估。这些同点比较不能证明观测噪声的因果作用。"]
    if split=="train":
        return
    locked = read(root.parent/"frozen.json") if split=="test" else None
    rule = locked["policy"]["direction"] if locked else DIRECTION_RULE
    checks = direction_checks(root,split,rule)
    decisions.update(direction_checks=checks,direction_rule=rule)
    if locked:
        prior = locked["validation"][root.name]
        key,advice = prior["direction"],prior["recommendation"]
        lines.append("沿用验证建议，"+advice)
        if key:
            confirmed = all(checks.get(str(s),{}).get(key) for s in rule["required_seeds"])
            decisions["test_confirmed"] = confirmed
            lines.append("测试五个种子均支持锁定方向。" if confirmed else "测试未满足锁定方向的全部判据。")
    else:
        key = next((k for k in ("upper","weight")
                    if all(checks.get(str(s),{}).get(k) for s in rule["required_seeds"])),None)
        advice = {"upper":"优先复核高流量道路候选上端不足。","weight":"优先复核高流量道路的权重分配。",
                  None:"证据不足，无法区分候选上端不足与权重分配的优先级。"}[key]
        lines.append("验证建议为"+advice)
    decisions.update(direction=key,recommendation=advice)
    lines.append("判据限定 C3 观测 ≥5。每种子发生率至少 1%，较大项须过半且全网贡献至少 0.001。"
                 "上端还要求同点 S2 raw 和 Joint final 各过半低估，权重还要求等权和固定单支同点 I 都更低。"
                 f"五个种子中有支持 {len(checks)} 个，上端符合 {sum(v['upper'] for v in checks.values())} 个，"
                 f"权重符合 {sum(v['weight'] for v in checks.values())} 个。验证须五个一致，测试只复核。")


def describe_cases(results,one,lines,decisions):
    def example(candidate,reference,k,kind,totals):
        row = results["cases"][candidate,reference,k,kind]
        present = bool(int(row["present"]))
        require(present==(totals[k+"_"+kind]>0),(candidate,reference,k,kind,"case vs sum"))
        return row if present else None

    def location(row):
        if row is None:
            return "无此方向的点"
        return (f"{row['date']} / {row['seed']} / {row['slot']} / {row['road_id']} "
                f"（{row['gain']:+.6g}）")

    lines += ["","### 同点反例与专家干预","",
              "案例按日期、采样种子、目标时隙、道路 ID 和带符号收益列示。"
              "逐点极值只说明该点的结果。","",
              "|比较|目标|最大损害点|最大受益点|","|---|---|---|---|"]
    for a,b in (("R","Joint"),("S2","Joint"),("S2","R"),("S2","E"),("S2","S2_equal")):
        record = decisions.get(a+"_vs_"+b)
        if record is None:
            continue
        for k in ("I","J"):
            harm = example(a,b,k,"harm",record)
            benefit = example(a,b,k,"benefit",record)
            lines.append(f"|{a} 相对 {b}|{k}|{location(harm)}|{location(benefit)}|")

    lines += ["","干预以原学习融合为参照，限该专家允许点。正收益和损害均为绝对量之和。"
              "平均净收益先按种子内允许点归约，全网贡献按全网点归约，两者再按种子等权。"
              "改善日以当日种子平均净收益严格大于零计。","",
              "|角色|专家|干预|目标|正收益|损害|平均净收益|全网贡献|改善日|最大损害点|",
              "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    evidence = []
    for expert in (1,0,2,3):
        for role in ROUTERS:
            for action in INTERVENTIONS:
                candidate = f"{role}_{action}_F{expert}"
                r = one("interventions",role=role,action=action,expert=expert)
                for k in ("I","J"):
                    harm = example(candidate,role,k,"harm",r)
                    benefit = example(candidate,role,k,"benefit",r)
                    gain = r["mean_"+k+"_gain"]
                    contribution = r["mean_"+k+"_network_gain"]
                    days = r[k+"_gain_positive_days"]
                    evidence.append(dict(role=role,expert=expert,action=action,metric=k,
                        opportunities=int(r["opportunities"]),benefit=r[k+"_benefit"],harm=r[k+"_harm"],
                        gain=r[k+"_gain"],mean_gain=gain,network_gain=contribution,
                        positive_days=days,dates=r["dates"],harm_case=harm,benefit_case=benefit))
                    lines.append(f"|{role}|F{expert}|{action}|{k}|{r[k+'_benefit']:.3f}|{r[k+'_harm']:.3f}|"
                                 f"{gain:.6f}|{contribution:.6f}|{days}/{r['dates']}|{location(harm)}|")
    decisions["interventions"] = evidence


def describe(root,split,results):
    def select(name,group="all",level=0,**kw):
        return [r for r in results[name] if r["group"]==group and int(r["level"])==level
                and all(r[k]==str(v) for k,v in kw.items())]

    def one(*args,**kw):
        row, = select(*args,**kw)
        return row

    def comparison(candidate,reference):
        records = select("paired",candidate=candidate,reference=reference)
        if not records:
            return None
        record, = records
        if record["missing_seeds"]:
            return None
        return record

    timee = results["TimeE"]
    complete = timee["complete"]
    lines = [f"## {root.name} · {split}", ""]
    if not complete:
        lines += ["**TimeE 未完整配对，本划分全部 TimeE 比较不可用。** 缺失种子及原因为 "
                  +str(timee["issues"]),""]
    winners = read(root/"main"/split/"42/replay.json")["winners"]
    parameters = {role:winners[role]["parameter_counts"] for role in ("S1","S2","R")}
    decisions = dict(TimeE_issues=list(timee["issues"].values()),TimeE_support=timee,parameters=parameters)
    for role,p in parameters.items():
        lines.append(f"- {role} 全模型 {p['total']:,}，冻结 {p['frozen']:,}，可训练 {p['trainable']:,}。")
    lines += ["","### 同点融合收益",""]
    comparisons = [("R","Joint"),("S2","S1"),("S2","S2_equal"),("S2","S2_class"),("S2","S2_road"),
                   ("S2","S2_schedule"),("S2","R"),("S2","Joint"),("S2","E")]
    for a,b in comparisons:
        rec = comparison(a,b)
        if not rec or (b=="E" and not complete):
            continue
        decisions[a+"_vs_"+b] = rec
        i,j = rec["mean_I_gain"],rec["mean_J_gain"]
        direction = ("两项均改善" if min(i,j)>0 else "两项均未改善" if max(i,j)<=0
                     else "仅 I 改善" if i>0 else "仅 J 改善")
        lines.append(f"- {a} 相对 {b} {direction}。")
        for k in ("I","J"):
            field = k+"_gain"
            lines.append(f"  - {k} 收益 {rec['mean_'+field]:.6f}，改善 "
                         f"{rec[field+'_positive_seeds']}/{rec['seeds']} 个采样种子，"
                         f"{rec[field+'_positive_days']}/{rec['dates']} 天。删日范围 "
                         f"{fmt(rec[field+'_drop_min'])} 至 {fmt(rec[field+'_drop_max'])}。")
    describe_experts(results,one,lines,decisions)
    for family,role in (("Joint","Joint"),("S1","S2")):
        pairs = select("pairs",family=family)
        corr = [r["mean_correlation"] for r in pairs if r.get("mean_correlation") is not None]
        under = one("events",role=role,stage="final",event="under")
        bound = one("oracle",role=role)
        span = f"{min(corr):.4f} 至 {max(corr):.4f}" if corr else "无有效配对"
        lines.append(f"- {family} 候选的平均极差 {bound['mean_range_sum']:.5f}，小于 1e-5 的比例 "
                     f"{bound['mean_tiny']:.3%}，共同低估 {under['mean_incidence']:.3%}，"
                     f"按共同允许道路计算的两两残差相关范围 {span}。")
    concentration,damage = {},{}
    for role in ROUTERS:
        rule = one("interventions",role=role,action="rule")
        best = one("interventions",role=role,action="best_evaluated")
        lines.append(f"- {role} 与 F3/F2 规则一致率 {rule['mean_top1']:.3%}，规则 I "
                     f"{rule['mean_I_sum']:.5f}，已评估有限方案逐点最小 I {best['mean_I_sum']:.5f}。")
        for c in range(4):
            cells = select("interventions","cls",c,role=role,action="single")
            top = max(cells,key=lambda r:r["mean_top1"])
            weight = max(r["mean_weight"] for r in cells)
            top_leaders = [r for r in cells if r["mean_top1"]==top["mean_top1"]]
            weight_leaders = [r["expert"] for r in cells if r["mean_weight"]==weight]
            concentration[role+str(c)] = dict(expert=top["expert"],top=top["mean_top1"],weight=top["mean_weight"],
                top1_leaders=[r["expert"] for r in top_leaders],weight_leaders=weight_leaders,leading_weight=weight)
            top_text = "、".join(f"F{r['expert']}（平均权重 {r['mean_weight']:.3%}，"
                                f"单选 I 收益 {r['mean_I_gain']:.5f}）" for r in top_leaders)
            weight_text = "、".join("F"+e for e in weight_leaders)
            lines.append(f"  - C{c} 的最高 Top-1 份额为 {top['mean_top1']:.3%}，对应 {top_text}。"
                         f"最高平均权重为 {weight:.3%}，对应 {weight_text}。")
        evidence = one("oracle",role=role)
        lines.append(f"  - 最大权重至少 0.95 的点占 {evidence['mean_concentrated']:.3%}，"
                     f"逐点有效专家数均值 {evidence['mean_effective']:.3f}。")
        damage[role] = dict(points=int(evidence["concentrated"]),fraction=evidence["mean_concentrated"])
        for k in ("I","J"):
            gain = evidence["mean_"+k+"_schedule_gain_high"]
            judgment = ("无支持" if not evidence["concentrated"] else
                        "净损害" if gain<0 else "净改善" if gain>0 else "持平")
            damage[role][k] = dict(network_gain=gain,judgment=judgment)
            lines.append(f"  - 在这些高集中点上，{k} 相对同路小时日型静态权重为{judgment}，全网收益贡献 {gain:.7f}。")
        if role!="S2":
            lines.append(f"  - 保持权重改为投影后融合，I 收益 {evidence['mean_I_order_gain']:.6f}，"
                         f"四状态平均绝对变化 {evidence['mean_order_final_abs']:.6f}。此项仅为反事实。")
    for field,label in (("top","Top-1 份额"),("leading_weight","平均权重")):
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
    contributions = {}
    lines.append("以下贡献为组内 S2 误差减参照误差的和除以全部种子的全网点数，负值表示改善。"
                 "种子内空组的全网贡献为零，组内均值仅用有支持的种子。重叠组不能相加。")
    for group,level in [("cls",3),("true_zero",1),("C3_obs_ge5",1),*(("cls_obs",30+i) for i in range(5))]:
        data = select("oracle",group,level,role="S2")
        if not data:
            lines.append(f"- {group}={level} 缺支持。")
            continue
        r, = data
        lines.append(f"- {group}={level} 共 {int(r['n'])} 点，{r['seeds']} 个种子有支持，"
                     f"双向区间外 I_mix 为 {r['mean_I_mix']:.5f}，"
                     f"I_learned−I_mix 为 {r['mean_I_missed']:.5f}。")
        effects = contributions[f"{group}={level}"] = {}
        for ref in ("Joint","R","E"):
            if ref=="E" and not complete:
                continue
            change = one("paired",group,level,candidate="S2",reference=ref)
            effects[ref] = {k:change[k+"_contribution"] for k in ("I","J")}
            lines.append(f"  - S2 相对 {LABELS[ref]} 的全网差贡献为 I {effects[ref]['I']:.7g}，"
                         f"J {effects[ref]['J']:.7g}。")
    decisions["S2_contributions"] = contributions
    describe_direction(root,split,select,lines,decisions)
    decisions["changes"] = results["changes"]
    describe_changes(results["changes"],lines)
    describe_cases(results,one,lines,decisions)
    lines += ["","### 归因边界",""]
    harm = {r:comparison(r,r+"_schedule")["mean_I_gain"] for r in ROUTERS}
    lines += ["集中度按类单独判断。以下是全部点相对同路小时日型静态方案的 I 收益，负值表示净损害。"
              +"，".join(f"{k} 为 {v:.6f}" for k,v in harm.items())+"。"
              "集中和损害的关联不能代替重训干预。"]
    lines.append("R 与 Joint 使用相同旧候选，重置分类器也增加了优化预算。S2 同时改变监督、独立预测头与投影顺序，"
                 "不能将差异归给单一因素。")
    decisions.update(concentration=concentration,high_weight_effects=damage,oracle=oracle,schedule_gain=harm)
    return "\n".join(lines),decisions


def main_rows(freq,split,results):
    for r in results["metrics"]:
        if r["group"]=="all" and r["scheme"] in LABELS and not r["missing_seeds"]:
            yield dict(frequency=freq,split=split,model=LABELS[r["scheme"]],seeds=r["seeds"],points=int(r["n"]),
                       I=r["mean_I_sum"],J=r["mean_J_sum"],sd_I=r["sd_I_sum"],sd_J=r["sd_J_sum"])
