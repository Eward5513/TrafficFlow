"""Chicago and R8 comparison. Consume only validated primary checkpoint artifacts."""
import math
import shutil
import statistics as stat

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import read, record, require
from . import chicago, inputs, span
from .protocol import (BATCH, DATES, FREQ, GEN, KEY, MODELS, MODULE, N, POINTS, SEEDS,
                       audit_rel, final, package, report, scratch, windows)
from .report import NAMES, average, table, wdl

LABEL = dict(zip(MODELS,("TimeE-6","STAEformer","STID")))
SPLIT = dict(train="训练",validation="验证",test="最终测试")
METRICS = ("inflow_mae","inflow_rmse","inflow_wape","bias","volume_bias")
ALL = [*FREQ,"等权"]


def coverage(city, jobs):
    root = package(city)
    tartu = city=="tartu"
    if tartu:
        data = ar.verify(read(span.receipt()))
        spec = read(data/"schedule.json")
        official = inputs.rows(inputs.verified(city,package(city,True)/"summary/by_seed_split.csv",True))
        fixed = {(r["date"],int(r["seed"]),int(r["start_slot"])):r
                 for r in inputs.rows(data/"coverage.csv") if r["arm"]=="new"}
        counts = {day:read(inputs.verified(city,package(city,True)/f"sampling/{day}.json",True))["groups"]
                  for days in DATES[city].values() for day in days}
    else:
        official = inputs.rows(chicago.audit_file("distribution.csv"))
    rows = []
    for j in jobs:
        if j["model_name"] != "MSTT":
            continue
        freq,ds = j["frequency"],j["dataset_id"]
        for split,days in DATES[city].items():
            special = split=="test" and j["test_schedule_seed"] != 42
            for seed in ([42] if split=="train" else SEEDS):
                source = read(final(j)/"inputs"/f"{split}_{seed}.json")
                units,segments = [],[]
                for day,evidence in zip(days,source,strict=True):
                    grid,meta = inputs.read_arrays(j,split,seed,day)
                    require(evidence==meta,day)
                    if tartu:
                        truth = inputs.verified(city,root/f"shared/sequence_targets_12step/{split}/{day}.npz")
                        if special:
                            (unit,) = [u for u in spec["days"][day]["records"] if u["seed"]==seed]
                            pieces = [unit]
                        else:
                            (unit,) = [u for u in counts[day] if u["dataset_id"]==ds and u["observation_key"]==KEY
                                       and u["sampling_seed"]==seed]
                            pieces = unit["segments"]
                        require(meta["vehicle_sha256"]==unit["sha256"],day)
                    else:
                        truth = chicago.sequence(root,day)
                        require(chicago.entry(truth)==chicago.manifest_files()[str(truth.relative_to(root))],day)
                        pieces = chicago.sampling(ds,seed,day)[0]["segments"]
                    group = [(r["p"],r["population" if tartu else "eligible"],r["selected"]) for r in pieces]
                    expected = FREQ[freq] if tartu else dict(zip(FREQ,(34,17,9,1)))[freq]
                    require(len(group)==expected and all(.05<=p<=.35 and k==int(n*p) for p,n,k in group),day)
                    segments.extend(group)
                    with np.load(truth) as a:
                        y = a["full_raw"][...,0]
                    x = grid["x_raw"][...,0]
                    require(np.array_equal(grid["y_raw"][...,0],y[11:]) and np.all((0<=x)&(x<=y)),day)
                    vals = {}
                    for pos,prefix in [(0,""),(11,"target_")]:
                        observed,true = x[pos:],y[pos:]
                        totals = dict(observed=int(observed.sum(dtype=np.float64)),full=int(true.sum(dtype=np.float64)),
                                      positive=int((true>0).sum()),missed=int(((true>0)&(observed==0)).sum()))
                        if special:
                            require(all(n==int(fixed[day,seed,pos][k]) for k,n in totals.items()),day)
                        vals.update({prefix+k:n for k,n in totals.items()})
                    units.append(vals)
                    rows.append(coverage_row(freq,split,seed,day,group,vals))
                combined = coverage_row(freq,split,seed,"all",segments,{k:sum(r[k] for r in units) for k in units[0]})
                if not special:
                    (ref,) = [r for r in official if r["dataset_id" if tartu else "dataset"]==ds
                              and r["key"]==KEY and r["split"]==split and int(r["seed"])==seed]
                    for k,other in [("selected","selected"),("population","population" if tartu else "eligible"),
                                    ("inflow_ratio","flow_ratio" if tartu else "inflow_ratio"),
                                    ("missed_ratio","zero_given_positive" if tartu else "missed_ratio")]:
                        require(math.isclose(combined[k],float(ref[other]),rel_tol=0,abs_tol=1e-12),(ds,split,seed,k))
                rows.append(combined)
    return rows


def coverage_row(f,split,seed,date,segments,totals):
    probabilities,populations,selected = zip(*segments)
    pop = sum(populations)
    row = dict(frequency=f,split=split,seed=seed,date=date,p_min=min(probabilities),p_max=max(probabilities),
               segments=len(segments),segment_mean=stat.mean(probabilities),
               weighted=sum(p*n for p,n,k in segments)/pop,population=pop,selected=sum(selected),
               vehicle_rate=sum(selected)/pop,**totals)
    for prefix in ("","target_"):
        for key,x,y in (("inflow_ratio","observed","full"),("missed_ratio","missed","positive")):
            denominator = row[prefix+y]
            row[prefix+key] = row[prefix+x]/denominator if denominator else None
    return row


def day_name(day):
    return {"2023_06_11":"06-11 周日","2023_06_14":"06-14 周三"}.get(day,day)


def rate_section(city,rates,jobs):
    lines = ["","## 从目标概率到实际覆盖","",
        "按本城正式分段合并，段均值对段等权，加权目标以合格车辆或趟数为权。计数率按各段向下取整后汇总。"
        "流入比为观测量除以全量，漏观率为全量流入大于零且观测为零的格数占全部正值格的比例。"
        "两列覆盖率分别给出全时段与评分时段（去掉最初 11 片）。训练仅取 42，验证和测试在五个采样内分别汇总再等权。","",
        "| 频率 | 划分或测试日 | 段数 | 目标范围 | 段均值 | 加权目标 | 入选 / 合格 | 计数率 | 流入比 全 / 评分 | 漏观率 全 / 评分 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f in FREQ:
        for split,day in [(s,"all") for s in SPLIT]+[("test",d) for d in DATES[city]["test"]]:
            subset = [r for r in rates if (r["split"],r["frequency"],r["date"])==(split,f,day)]
            require([r["seed"] for r in subset]==([42] if split=="train" else list(SEEDS)), f)
            r = subset[0]
            require(all(v[k]==r[k] for v in subset for k in ("selected","population","p_min","p_max","weighted","segment_mean")),f)
            def pct(k):
                x = [v[k] for v in subset]
                return f"{stat.mean(x):.4%}" if None not in x else "分母为零"
            label = SPLIT[split] if day=="all" else day_name(day)
            lines.append(f"| {f} | {label} | {r['segments']} | {r['p_min']:.4%}–{r['p_max']:.4%} | "
                         f"{r['segment_mean']:.4%} | {r['weighted']:.4%} | {r['selected']:,} / {r['population']:,} | "
                         f"{r['vehicle_rate']:.4%} | {pct('inflow_ratio')} / {pct('target_inflow_ratio')} | "
                         f"{pct('missed_ratio')} / {pct('target_missed_ratio')} |")
    if city=="tartu":
        key = next(j["test_schedule_sha256"] for j in jobs if j["frequency"]=="day")
        lines += ["","### day 唯一测试日程","",
            "独立日程种子 1290063813，u = 0.4275585416966779，v = 0.6707865755334744，方向 −1。"
            "周日目标 0.17826756250900339，周三目标 0.0782675625090034，目标相隔 10 个百分点。"
            "每采样先按日期取整，再合计 19,857 / 160,992 趟。每个新名单均为对应原名单的严格子集。"
            "重放 6,133 条外边的 FCD，核实原抽样与全量四态、速度及计数后，按原序取 4,198 条道路。"
            "三个模型各五组测试的实际读入均逐日与同一套 10 份封存观测核对。原日程测试输入只供数据对账。",
            "",f"日程 SHA-256 为 `{key}`，原件在 `{span.relative()}`，"
            f"观测回执 SHA-256 为 `{read(span.receipt())['sha256']}`。"
            "两日共享一条日程。均值、跨度和真实覆盖均可能随日程变化。训练集中没有周日，只有两个测试日期，"
            "星期、车流与覆盖的作用无法分离。"]
    return lines


def fmt(vector):
    return average(vector) if None not in vector else "分母为零"


def ranking(vector,f,day=None):
    values = {m:vector(f,m,day=day) for m in MODELS}
    means = {m:stat.mean(v) for m,v in values.items()}
    order = sorted(MODELS,key=means.get)
    return values,means,order


def delta(values,means,m):
    gap = means[m]-means["MSTT"]
    wins = wdl([b-a for a,b in zip(values["MSTT"],values[m])])
    improvement = f"{100*gap/means[m]:+.3f}%" if means[m] else "分母为零"
    return f"{gap:+.6f} / {improvement} / {wins}"


def results(city,vector,records,out):
    rows,pairs,aggregate = [],[],[]
    lines = ["","## 测试流入 MAE","",
        "单位为每条有向道路每五分钟的车辆数，越小越好。各采样先汇总所有评分点，表中为车辆采样 42–46 的"
        "等权均值 ± 样本标准差（ddof=1）。等权行在同号采样内先平均四频。差为基线减 TimeE-6，"
        "改善率为差除以基线均值，正数表示 TimeE-6 误差较小。胜、平、负按未舍入的五组配对计数。","",
        "| 频率 | TimeE-6 | STAEformer | STID | 最优 / 次优 / 均值差 | 对 STAEformer 差 / 改善 / 胜平负 | 对 STID 差 / 改善 / 胜平负 |",
        "|---|---:|---:|---:|---|---:|---:|"]
    for f in ALL:
        values,means,order = ranking(vector,f)
        best,next_best = order[:2]
        gap = means[next_best]-means[best]
        lines.append("| "+" | ".join([f,*map(average,values.values()),
            f"{LABEL[best]} / {LABEL[next_best]} / {gap:.6f}",*(delta(values,means,m) for m in MODELS[1:])])+" |")
        for m in MODELS:
            aggregate.append(dict(frequency=f,model=m,rank=order.index(m)+1,
                **{k:fn(vector(f,m,metric=metric)) if None not in vector(f,m,metric=metric) else None
                   for stat_name,fn in [("mean",stat.mean),("sd",stat.stdev)]
                   for metric in METRICS for k in [metric+"_"+stat_name]}))
        for day in [None,*DATES[city]["test"]]:
            vectors,_,_ = ranking(vector,f,day)
            for i,seed in enumerate(SEEDS):
                v = {m:vectors[m][i] for m in MODELS}
                pairs.append(dict(frequency=f,date=day or "all",seed=seed,**v,
                    **{m+"_delta":v[m]-v["MSTT"] for m in MODELS[1:]},
                    **{m+"_improvement":100*(v[m]-v["MSTT"])/v[m] if v[m] else None for m in MODELS[1:]}))
    lines += ["","四频等权由低到高为 "+"、".join(LABEL[m] for m in order)+"。"]
    for m in MODELS[1:]:
        tests = [p for p in pairs if p["date"]=="all" and p["frequency"]!="等权"]
        losses = [f"{p['frequency']}×{p['seed']}" for p in tests if p[m+"_delta"]<0]
        lines.append(f"- 对 {LABEL[m]} 的 20 个配对胜平负为 {wdl([p[m+'_delta'] for p in tests])}，"
                     f"TimeE-6 失利组合为 {'、'.join(losses) or '无'}。")
    lines += ["","## 逐日与分场景","",
        "两天各占评分点的一半。带符号均误为预测减真值，正数表示高估。绝对误差贡献按各日误差和占合计误差和计算，"
        "先求各采样占比再平均。五个采样只反映车辆排列波动，日期、模型种子和概率表固定。","",
        "| 测试日 | 频率 | TimeE-6 | STAEformer | STID | 最优 / 次优 | 对两基线胜平负 |",
        "|---|---|---:|---:|---:|---|---|"]
    for day in DATES[city]["test"]:
        for f in ALL:
            v,_,order = ranking(vector,f,day)
            outcomes = [wdl([b-a for a,b in zip(v["MSTT"],v[m])]) for m in MODELS[1:]]
            lines.append("| "+" | ".join([day_name(day),f,*map(average,v.values()),
                         " / ".join(LABEL[m] for m in order[:2]),"，".join(outcomes)])+" |")
    lines += ["","| 频率 | 模型 | 首日均误 | 次日均误 | 首日 / 次日绝对误差贡献 | 合计均误 | 总量相对偏差 (%) | RMSE | WAPE (%) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    day_notes = []
    a,b = DATES[city]["test"]
    for f in ALL:
        for m in MODELS:
            daily = [vector(f,m,metric="bias",day=d) for d in (a,b)]
            shares = [x/y/2 if y else None for x,y in zip(vector(f,m,day=a),vector(f,m))]
            part = stat.mean(shares) if None not in shares else None
            text = f"{part:.3%} / {1-part:.3%}" if part is not None else "分母为零"
            lines.append("| "+" | ".join([f,LABEL[m],*map(average,daily),text,
                *(fmt(vector(f,m,metric=k)) for k in ("bias","volume_bias","inflow_rmse","inflow_wape"))])+" |")
            if f=="day":
                directions = ["高估" if stat.mean(x)>0 else "低估" if stat.mean(x)<0 else "无偏" for x in daily]
                day_notes.append(f"- {LABEL[m]} 在 {day_name(a)} {directions[0]}，在 {day_name(b)} {directions[1]}。"
                                 f"两日分别贡献合并 MAE 的 {stat.mean(vector(f,m,day=a))/2:.6f} 和 "
                                 f"{stat.mean(vector(f,m,day=b))/2:.6f}。")
    lines += ["","day 合并排名为 "+"、".join(LABEL[m] for m in ranking(vector,"day")[2])+"。",*day_notes,
              "","## 逐采样配对差","","| 频率 | 车辆种子 | STAEformer − TimeE-6 | STID − TimeE-6 |","|---|---:|---:|---:|"]
    for p in pairs:
        if p["date"]=="all":
            lines.append(f"| {p['frequency']} | {p['seed']} | {p['staeformer_delta']:+.8f} | {p['stid_delta']:+.8f} |")
    for (f,m,split,seed),result in records.items():
        for d,values in [("all",result),*result["by_day"].items()]:
            rows.append(dict(frequency=f,model=m,split=split,seed=seed,date=d,
                **{k:values[k] for k in (*METRICS,"points","truth","absolute","signed","zeros","negative","channel_mae","mae")}))
    table(out/"scores.csv",rows)
    table(out/"pairs.csv",pairs)
    table(out/"main.csv",aggregate)
    return lines


def verification(city,jobs,run_rows,records,residuals,ledger,out):
    lines = ["","## 主权重与训练证据","",
          "轮次从 1 开始，主轮只看每轮五个验证采样的原尺度流入 MAE 算术平均，同分取最早轮。"
          "训练保留尾批，严格回载并重算验证后才能读测试。每项五个测试采样共用同一主权重。"
          "验证列按 42、43、44、45、46 排列。完整精度与执行提交见 runs.csv。","",
          "| 频率 | 模型 | 主轮 / 实训 | 停止 | 总更新 / 每轮 | 训练 / 评估尾批 | 验证 MAE | 回载最大差 | 评分最大差 | 峰值 MiB |",
          "|---|---|---:|---|---:|---:|---|---:|---:|---:|"]
    for j,r in zip(jobs,run_rows,strict=True):
        data = read(final(j)/"qc.json")
        require(j["run_id"]==r["run"]==data["run_id"],r)
        m,f = r["model"],r["frequency"]
        r.update({k:data[k] for k in ("steps","total_updates","train_tail","eval_tail","stop","validation")})
        r.update(sha256=data["main"]["sha256"],schedule=j["schedule_sha256"],test_schedule=j["test_schedule_sha256"],
                 canonical=j["result_rel"],audit=str(audit_rel(city,j)),experiment=j["experiment_id"])
        reason = "耐心 20" if r["stop"]=="patience" else "到达上限"
        values = "、".join(f"{x:.8f}" for x in r["validation"])
        lines.append(f"| {f} | {LABEL[m]} | {r['epoch']} / {r['epochs']} | {reason} | {r['total_updates']} / {r['steps']} | "
                     f"{r['train_tail']} / {r['eval_tail']} | {values} | {r['reload_gap']:.4g} | "
                     f"{r['max_gap']:.4g} | {r['gpu_mib']:.0f} |")
    table(out/"runs.csv",run_rows)
    lines += ["","| 运行号 | 主权重 SHA-256 |", "|---|---|"]
    lines.extend(f"| {r['run']} | `{r['sha256']}` |" for r in run_rows)
    inverse = max((r["inverse"],k,r["inverse_at"]) for k,r in records.items())
    peak,f,split,seed,position = max(residuals,key=lambda r:r[0])
    metric = max(run_rows,key=lambda r:r["max_gap"])
    reload = max(run_rows,key=lambda r:r["reload_gap"])
    limit = "1e-9" if city=="shrp2" else "1e-8"
    failures = [e for e in ledger["events"] if e["event"]=="failure"]
    lines += ["","## 逐点核验与归档","",
        f"本城 12 项主权重通过，验证和测试各 60 组，每组 {windows(city)*2:,} 窗 × {N[city]:,} 路，"
        f"每划分共 {POINTS[city]:,} 个流入评分点。三模型按日、采样、频率对齐输入流入、标签、时序与道路。"
        "非有限值、身份不符、跨批次缓存、遗漏、重复与权重错用均为零。CPU float64 对逐点输出复算。","",
        f"- 评分最大差 {metric['max_gap']:.5g}（限值 {limit}），在 {metric['run']} 的 {metric['metric_at']}。",
        f"- 严格回载验证最大差 {reload['reload_gap']:.5g}（限值 1e-6），在 {reload['run']} 的 {reload['reload_at']}。",
        f"- 预测反归一化最大差 {inverse[0]:.5g}，在 {inverse[1]} 的 {inverse[2]}，逐点上限为 2e-5 加绝对预测乘 2e-6。",
        f"- 整数标签守恒残差为零。投影后绝对残差最大 {peak:.6g}（限值 1e-3），在 {f}、{split}、采样 {seed} 的 {position}。"
        "位置从零起计，依次为窗口、步、道路，反归一化另列通道。",
        "",f"两城同批永久上限 4 张物理卡，峰值 {ledger['peak']} 张，预约 {ledger['attempts']} 次。"
        f"实际共卡 {ledger['shared']} 次，锁冲突 {ledger['contention_samples']} 次，主动退让 {ledger['retreats']} 次。"
        f"共 {len(failures)} 条调度故障记录，24 项均已核验并释放。"
        "每项 execution 保留准入、进程与启动时刻、完整 UUID、锁、用量和退出证据。"]
    for e in failures:
        lines.append(f"- {e['time']}，任务 {e['task']}，已恢复。原因为 `{delivery.public(e['reason'])}`。")
    lines += ["",f"CPU2 联合审计在 `{audit_rel(city)}`。sources.json 回链 12 项训练及各自的独立审计和清单回执，"
              "均核验文件集合、字节数和 SHA-256。训练目录保留逐点预测、监控、历史和检查点。"
              "scores.csv 为逐日逐采样原值，pairs.csv 为同号配对，rates.csv 为实际覆盖，main.csv 为汇总。"
              "每项 resolved_config.json 的 reference 逐字段记录与同城同频上轮配置的差异，"
              "只核对初始参数摘要，未加载历史权重。", "",
              f"训练执行提交为 {', '.join(sorted(set(r['code'] for r in run_rows)))}。"
              "数据包、图、路序、日程与归一化摘要详见 plan.json 和各项 input_identity.json。"]
    return lines


def comparison(city,jobs,ledger,out,evidence,run_rows,records,vector,totals,counts,inputs_by_freq,residuals):
    other = next(c for c in NAMES if c!=city)
    ref = jobs[0]
    dates = DATES[city]
    require(len(inputs_by_freq)==4 and len(records)==120 and all(len(v)==11 for v in inputs_by_freq.values()),city)
    if city=="tartu":
        require(sum(r["split"]=="test" and r["schedule"]==ar.sha(dr.output_root()/span.relative()/"schedule.json")
                    for r in records.values())==15,"new observations")
        record(out/"observations.json",read(span.receipt()))
    for k,r in records.items():
        f,m,split,seed = k
        require(r["source"]==inputs_by_freq[f][f"{split}_{seed}"] and
                r["points"]==sum(d["points"] for d in r["by_day"].values()) and
                abs(r["absolute"]-sum(d["absolute"] for d in r["by_day"].values()))<1e-5,k)
    rates = coverage(city,jobs)
    table(out/"rates.csv",rates)
    conditions = ("场景 A+C 训练、B 验证、E 测试。按首次进入抽车，保留第 1,000 分钟截时及不足整段的尾段。"
                  "星期未知，day_index 为 −1，day_type 为 0，基线星期固定为 0。"
                  if city=="shrp2" else "按实际发车时间分组、整趟保留，使用真实星期与 R8 正式道路顺序。")
    lines = [f"# {NAMES[city]} · 5%–35% 四频当前片流入重建","",
        f"GPU4 · {BATCH} · {GEN} · [另一城 {NAMES[other]}](../../{other}/{BATCH}/report.md) · "
        f"[实验索引](../../EXPERIMENT_INDEX.md)","",
        f"来源为 `{ref['source_version']}`，发布批次 `{ref['release']}/g01`，"
        f"采用 `{ref['physical_definition_version']}` 与 `{ref['feature_version']}`。{conditions}"
        f"每个日期或场景独立滑窗，在 {N[city]:,} 条道路上从连续 12 个五分钟片重建第 12 片全量流入，"
        f"目标片 11–{windows(city)+10}，保留零真值和负预测。","",
        "。".join(f"{SPLIT[s]}（{len(d)*windows(city):,} 窗）为 "+"、".join(d) for s,d in dates.items())+"。",
        "各频率分别从头训练，模型、训练车辆、拟合和标准日程种子均为 42。使用同城同频原训练期归一化参数，"
        "全程 FP32，关闭 AMP、TF32。模型看不到真实渗透率、种子、真值和未来信息。","",
        "- TimeE-6 输入观测四态、均速与有效计数，保留速度计数门控、TOD 与 JointHour、全局注意力和守恒投影。"
        "投影后四态 MAE 加 0.5 倍投影前四态 MAE，比较 final_pred 流入。AdamW 初始设定 0.001，预热 5 轮后余弦调度，"
        "批量 16，评估 32 按 8 分块，100 轮，监控级别 4。",
        "- STAEformer 只用抽样流入和原生时间身份。全局注意力保留 38 维缩放。未掩码 Huber，Adam 0.001，"
        "第 15、30、50 轮调整，微批 3 按实际窗口数累积至 6，至多 300 轮，耐心 20。",
        "- STID 使用抽样流入与原生时空身份，未掩码 MAE。Adam 0.002，第 1、50、80 轮调整，批量 64，100 轮。","",
        "输入和监督内容不同，结果比较的是完整方案，无法单独归因于网络结构。不同城市分别汇总。"
        "WAPE 与总量相对偏差均以真值总量为分母，分别用绝对误差之和与带符号误差之和作分子，分母为零时标记。"]
    lines += results(city,vector,records,out)
    lines += rate_section(city,rates,jobs)
    lines += verification(city,jobs,run_rows,records,residuals,ledger,out)
    record(out/"sources.json",evidence)
    record(out/"dispatch.json",ledger)
    record(out/"coverage.json",dict(counts=counts,totals=totals,inputs=inputs_by_freq))
    for name in ("plan.json","matrix.json","preflight.json","waiting.jsonl","admission.jsonl","lock_checks.jsonl"):
        if (scratch()/name).exists():
            shutil.copyfile(scratch()/name,out/name)
    shutil.copytree(scratch()/"versions",out/"versions",dirs_exist_ok=True)
    if city=="shrp2" and not (out/"controller_logs").exists():
        # Take the shared log snapshot once, before stdout includes delivery receipts.
        staged = scratch()/"closed_logs"
        shutil.copytree(scratch()/"log",staged,dirs_exist_ok=True)
        staged.rename(out/"controller_logs")
    if city=="tartu":
        record(out/"controller_logs.json",dict(batch=BATCH,path=str(audit_rel("shrp2")/"controller_logs")))
    body = ("\n".join(lines)+"\n").encode()
    idx.report_bytes(body)
    ar.atomic(out/"report.md",body)
    module = "last_slot_reconstruction" if city=="shrp2" else MODULE
    identity = dict(city=city,revision=ref["revision"],physical_definition_version=dr.city_physical(city),
                    generation=GEN,batch=BATCH,module=module,runs=evidence)
    receipt = ar.archive(out,audit_rel(city),identity)
    require(ar.verify(receipt)==dr.output_root()/audit_rel(city),city)
    item = idx.event("audit",[MODULE,city,GEN],BATCH)
    item.update(identity=f"{NAMES[city]} {ref['revision']} · {module}/{GEN}",archive=receipt,
                runs="12 个训练与 12 份单项核对回执见 sources.json",
                conditions=f"{dr.city_physical(city)} · {KEY} · 四频 · 模型、训练、拟合与标准日程 42 · 车辆 42–46"
                +(" · day 测试 1290063813" if city=="tartu" else ""),
                scope=f"验证及测试各 60 组、各 {POINTS[city]:,} 点，已核验")
    idx.update(item,{report(city):body})
    require(delivery.accepted(item),city)
    for job in jobs:
        entry = delivery.training_event(job["result_rel"])
        entry.update(report_link=report(city).removeprefix("analysis/"))
        idx.update(entry)
        require(delivery.accepted(entry),job["run_id"])
    return receipt
