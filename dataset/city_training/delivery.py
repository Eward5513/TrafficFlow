"""Render the two Chinese reports and replace only this batch's index rows."""
import csv
import fcntl
import json
import os
import socket
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import data_root as dr
from .contract import (SOURCES, DATES, SPLITS, SEEDS, SETTINGS, STAGES, BRANCH, TASKS, work, batch, step,
                       dates, official, require, load, sha)
from .run import git, keys
from .release import verify
from .reader import resolve, read_day

TITLES = {"dongguan":"东莞横沥 R9","tartu":"Tartu R8"}
SPLIT_NAMES = {"train":"训练","validation":"验证","test":"测试"}
STAGE_NAMES = ("路网","名单与逐秒扫描","训练路集和图","日矩阵","标准化","三份窗口","独立审计",
               "训练数据发布","正式路径配对回读","审计归档")


def pct(x):
    return "未定义" if x is None else f"{100*x:.3f}%"


def stage_records(city,events):
    rows = []
    for stage,name in zip(STAGES,STAGE_NAMES,strict=True):
        jobs = {(city,stage,k) for k in keys(city,stage)}
        finished = [e for e in events if e["action"]=="finish" and tuple(e["job"]) in jobs]
        require({tuple(e["job"]) for e in finished}==jobs, (city,stage))
        prior = {e["previous"] for e in events if e["action"]=="superseded" and tuple(e["job"]) in jobs}
        require(len(finished)==len(jobs)+len(prior),stage)
        for e in finished:
            folder=step(*e["job"])
            if e["seal_sha256"] in prior:
                folder=work()/city/"superseded"/e["seal_sha256"]
            require(sha(folder/"seal.json")==e["seal_sha256"],e["job"])
        failed = [e for e in events if e["action"]=="failed" and tuple(e["job"]) in jobs]
        reused = [e for e in events if e["action"]=="reused" and tuple(e["job"]) in jobs]
        running,peak = set(),0
        for e in events:
            if tuple(e.get("job",())) not in jobs:
                continue
            if e["action"]=="start":
                running.add(tuple(e["job"]))
            if e["action"] in ("failed","finish"):
                running.discard(tuple(e["job"]))
            peak = max(peak,len(running))
        require(not running,(stage,running))
        starts=[e["time"] for e in events if e["action"]=="start" and tuple(e["job"]) in jobs]
        require(len(starts)==len(finished)+len(failed),stage)
        rows.append(dict(name=name,n=len(jobs),peak=peak,fail=len(failed),redo=len(prior),reuse=len(reused),
                         start=starts[0][11:19],total_bytes=sum(e["bytes"] for e in finished),
                         rss=max(e["peak_kib"] for e in finished)/1024**2,
                         code=sorted({e["code"] for e in finished}),end=finished[-1]["time"][11:19]))
    return rows


def render(city,events):
    name=TITLES[city]
    t,a=official(city),official(city,True)
    receipt = load(step(city,"archive")/"seal.json")["result"]
    for audit,kind in ((False,"training"),(True,"audit")):
        root=a if audit else t
        require(receipt[kind]==verify(city,audit) and receipt[kind]["receipt_sha256"]==sha(root/"receipt.json"),
                (city,kind))
        print(city,kind,receipt[kind],flush=True)
    rows=stage_records(city,events)
    src=SOURCES[city]
    ref=src["version"].split("_")[0]
    days=dates(city)
    n=len(days)*70
    q=load(a/"summary/summary.json")
    total,diag=q["scans"],q["diagnostics"]
    graph=q["graph"]
    size=graph["nodes"]
    td,ad=receipt["training"],receipt["audit"]
    controls=load(a/"execution/readback.json")
    require(set(controls)==set(keys(city,"readback")) and len(controls)==n,city)
    for key,entry in controls.items():
        result=entry["result"]
        require(result["paired"] and result["files"]==3 and result["windows"]==277
                and result["day"] in DATES[city][result["split"]]
                and [(r["task"],r["start"],r["target"]) for r in result["examples"]]
                    ==[(task,j,j+11) for task in TASKS for j in (0,138,276)],key)
    isolated_read(city,size,controls)
    inv = {k:max(r["result"]["inverse_max"]["all_sp_c"][k] for r in controls.values()) for k in ("x","y")}
    with (a/"summary/coverage.csv").open() as f:
        daily=list(csv.DictReader(f))
    with (a/"summary/by_seed_split.csv").open() as f:
        detail=list(csv.DictReader(f))
    require(Counter((r["dataset_id"],r["key"],int(r["seed"]),r["split"]) for r in detail)
            ==Counter((ds,k,s,split) for ds,k,*_ in SETTINGS for s in SEEDS for split in (*SPLITS,"all")),city)
    with (a/"summary/scalers.csv").open() as f:
        scalers=list(csv.DictReader(f))
    require(len(scalers)==4+6*len(SETTINGS) and len(q["groups"])==len(SETTINGS)==14,city)
    p10="、".join(f"{float(r['mean']):.5f} / {float(r['std']):.5f}" for r in scalers if r["key"]=="p10")
    calendar=load(t/"shared/calendar.json")
    all_flow=sum(r["total"] for r in q["split"])
    model_flow=sum(r["modeled"] for r in q["split"])
    require(diag["visible"]==all_flow,city)
    out=[f"# {name} · 道路级当前片重建数据", "",
         f"**数据已具备后续训练所需的读取条件。** CPU2 批次 `{batch()}`，审计代次 `g01`。"
         f"本城 {len(days)} 天、{size:,} 条建模道路、14 个设置、5 个采样种子，共 {n:,} 个日单元。"
         f"AllSpC2All 和 I2I 分别通过 {277*n:,} 个带采样版本的窗口。"
         f"两者共用 {277*len(days):,} 个物理窗口。模型训练、推理、评测、融合和 SUMO 重跑均为 0。",
         "", "## 来源、道路与日期", "",
         f"来源为[仿真交付报告](../{ref}/report.md)的唯一正式版本 `{src['version']}`。"
         f"路网 SHA-256 为 `{src['network']}`。本城 {len(days)} 份验收、原生文件及报告逐日吻合。"
         f"总计入网 {total['inserted']:,} 趟、到达 {total['arrived']:,} 趟、日末在途 {total['running']:,} 趟，"
         f"其中内部车道 {total['last_internal']:,} 趟。未发、传送、碰撞和急停均为 0。",
         "",
         f"全网 {q['all_roads']:,} 条外部有向边，逐秒出现 {q['seen']:,} 条，全期未见 {q['all_roads']-q['seen']:,} 条。"
         f"按原网顺序保留所有训练日合计流入大于零的道路。训练未见、留出期出现 {q['train_unseen']} 条。"
         f"建模路集覆盖全期 {model_flow/all_flow:.7%} 的可见流入。"
         f"诱导图 {graph['links']:,} 条直接连接，弱连通分量 {graph['components']['weak']['count']} 个，"
         f"强连通分量 {graph['components']['strong']['count']} 个，最大强分量 {graph['components']['strong']['sizes'][0]:,} 条路。"
         f"孤立 {graph['isolated']}，入度零 {graph['zero_in']}，出度零 {graph['zero_out']}，"
         f"最大入度与出度 {graph['max_in']}、{graph['max_out']}，自环 {graph['loops']}。"
         "完整列与模型列见 `shared/road_selection.csv`，度数和分量见 `graph/r_nodes.csv`。",
         "",
         f"验证含周六，测试含周日。留出日期交错，星期一为 0。下表为 2023 年 {int(days[0][5:7])} 月日号，零流入按建模道路全部 288 片计算。"
         "日均变化以训练日的建模流入均值为基准。",
         "",
         "| 划分 | 日期 | 依日期排列的星期索引 | 平日＋周末 | 入网 | 全网流入 | 建模流入 | 零流入格 | 日均变化 | 未入模道路及流入占比 |",
         "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for split,r in zip(SPLITS,q["split"],strict=True):
        daylist="、".join(d[-2:] for d in DATES[city][split])
        indices=[calendar[d]["day_index"] for d in DATES[city][split]]
        require(sorted(set(indices))==r["weekday_indices"],split)
        labels="、".join(map(str,indices))
        out.append(f"| {SPLIT_NAMES[split]} | {daylist} | {labels} | {r['weekdays']}＋{r['weekend']} | "
                   f"{r['inserted']:,} | {r['total']:,} | {r['modeled']:,} | {pct(r['zero'])} | "
                   f"{r['daily_flow']/q['split'][0]['daily_flow']-1:+.2%} | {len(r['excluded_ids'])} 条，"
                   f"{r['total']-r['modeled']} 次，{r['excluded_ratio']:.7%} |")
    out.extend(["", f"训练每路使用 {len(DATES[city]['train'])*288:,} 格，各小时使用 {len(DATES[city]['train'])*12} 格，含零。"
                f"按训练均值稳定排序，以整数切点分为十组，C0–C3 分别有 {'、'.join(map(str,q['classes']))} 条。"
                "下表各栏依次为每格流入均值、流入份额和零格比例。低半合并 C0、C1，高半合并 C2、C3。",
                "", "| 划分 | 低半 | 高半 |", "|---|---|---|"])
    for r in q["split"]:
        halves=[f"{v['mean']:.4f}，{pct(v['share'])}，{pct(v['zero'])}" for v in (r["low"],r["high"])]
        out.append(f"| {SPLIT_NAMES[r['split']]} | {halves[0]} | {halves[1]} |")
    out.extend(["","### 逐日流入覆盖","","| 日期 | 划分 | 全网 | 建模 | 覆盖 |","|---|---|---:|---:|---:|"])
    for r in daily:
        out.append(f"| {r['date']} | {SPLIT_NAMES[r['split']]} | {int(r['total']):,} | {int(r['modeled']):,} | "
                   f"{float(r['coverage']):.7%} |")
    out.extend(["","## 14 个设置的配对覆盖","",
        f"每行覆盖采样种子 42、43、44、45、46，各种子训练、验证、测试窗口依次为 "
        f"{'、'.join(f'{len(DATES[city][s])*277:,}' for s in SPLITS)}。固定两键共享 fixed_uniform。"
        "同一天同频率的三个范围共用均匀随机数。日程种子固定 42，按实际发车分段取整，整趟保留。"
        "分段均值与按入网人数加权的目标概率分列，实际入选率按趟计算。"
        "流入比和漏观率按五种子均值列示，± 后是样本标准差，单位为百分点。漏观率只以全量流入为正的格为分母。",
        "", "| 设置 | 种子齐备 | 每种子入选 | 实际日程范围 | 分段均值 | 加权目标 | 实际入选率 | 流入比 | 漏观率 | 有记录均速 km/h | 每格车秒 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in q["groups"]:
        ds=r["dataset_id"].replace("variable_","") if r["dataset_id"]!="fixed_uniform" else r["key"]
        out.append(f"| `{ds}` | 5/5 | {r['selected']:,} | {pct(r['p_min'])}–{pct(r['p_max'])} | "
                   f"{pct(r['segment_mean'])} | {pct(r['weighted'])} | "
                   f"{pct(r['vehicle_rate'])} | {pct(r['flow_ratio'])} ± {100*r['flow_ratio_sd']:.3f} | "
                   f"{pct(r['zero_given_positive'])} ± {100*r['zero_given_positive_sd']:.3f} | "
                   f"{r['observed_speed_mean']:.2f} | {r['count_mean']:.3f} |")

    overlaps=[r["jaccard"] for r in q["groups"]]
    r=q["residual"]
    stopped=sum(v["stopped_only"] for d in days for v in load(a/f"days/{d}/metrics.json"))
    example=q["examples"]["multiple"]
    speed=q["max_speed_difference"]
    params=load(t/"shared/target_normalization.json")["target"]
    target="、".join(f"{params[k]['mean']:.5f} / {params[k]['std']:.5f}"
                    for k in ("inflow","outflow","accumulation_start","accumulation_end"))
    input_n=len(DATES[city]["train"])*size
    bounds=Counter()
    for day in days:
        replay=load(a/f"days/{day}/replay.json")
        require(replay["membership_columns"]==70 and not replay["unexpected_daily_duplicates"],day)
        bounds.update(next({k:v for k,v in x.items() if k!="mode"} for x in replay["boundaries"] if x["mode"]=="30min"))
    grouped=[row for day in days for row in load(a/f"physical/{day}/cells.json")]
    def counts(field,full):
        return sum(r[field] for r in grouped if (r["group"]==70)==full)
    require(len(grouped)==len(days)*71 and counts("external",True)==total["external"],city)
    equal=[sum(item[k] for item in q["groups"]) for k in ("equal_empty_segments","equal_zero_prefix","equal_nonempty_segments")]
    out.extend(["", "波动设置的 dataset_id 在表中名称前加 `variable_`。每种子完整分段和入选证据见 "
        "`sampling/<日期>.json`。按设置统计的日内种子两两 Jaccard 均值为 "
        f"{pct(min(overlaps))} 至 {pct(max(overlaps))}，无相同的跨种子整日名单。"
        "固定 p10 名单是 p20 的子集，波动三档的包含关系逐段按前缀长度检查。"
        f"种子两两比较，相同的空段、零前缀、非空名单分别为 {equal[0]}、{equal[1]}、{equal[2]} 段。"
        f"以半小时为例，零点发车 {bounds['start_zero']:,} 趟，其余恰在切点 {bounds['at_boundary']:,} 趟，"
        f"比计划延迟 {bounds['delayed']:,} 趟，延迟跨段 {bounds['shifted']:,} 趟，行程跨段 {bounds['crossed']:,} 趟。"
        "详见 `days/<日期>/replay.json`。",
        "",
        "审计 `summary/by_seed_split.csv` 按设置、种子及划分列出目标概率范围、流量、速度及快照均值、标准差、零值与最大值，"
        "`summary/five_seed.csv` 对照五次抽样。种子不改变目标曲线及入选总数。空分母用空值表示。",
        "", "## 计量和独立审计", "",
        f"- 逐秒共 {total['frames']:,} 帧，空帧 {total['empty_frames']}，{total['records']:,} 条快照。"
        f"外部 {total['external']:,}、内部 {total['internal']:,}，外部零速 {total['zero_external']:,}。"
        f"{total['boundaries']:,} 个片尾逐秒对齐。日初为空网，只在有效到达且尚未离开外边时补流出。"
        "按 `independent_fcd_v1` 计量，未命中 ID、未知车道、重复记录和非法速度均为 0。",
        f"- 按 `all_sp_c_raw_mean_v1` 计算速度。全量建模道路共 {counts('modeled',True):,} 车秒。按 70 组分别核对逐趟外部驻留段，"
        f"跨组加总全网 {counts('external',False):,}、建模道路 {counts('modeled',False):,} 车秒。"
        f"速度按米每秒双精度累加后乘 3.6 除以车秒数。计数为零的格均速为零。计数为正且均速为零的建模格共 {stopped:,} 个。",
        f"- 全量和 70 组逐格检查。全网全量 {r['truth_full_cells']:,} 格、抽样 {r['observed_full_cells']:,} 格。"
        f"模型轴全量 {r['truth_model_cells']:,} 格、抽样 {r['observed_model_cells']:,} 格。"
        "存量连续，四态与车秒不超过全量，固定两档嵌套。片末减片初再减流入加流出的残差在全部日期、路段和时段均为零，"
        "非零格数、比例、绝对值和及最大绝对值均为 0。日级明细见 `physical/<日期>/cells.json`。",
        f"- 独立回读 {len(days)} 天原生 FCD 的 {diag['spot_slots']} 个五分钟片，覆盖全网、全部种子及设置，"
        f"共 {diag['spot_cells']:,} 个带版本的格。含首末片、半小时至两小时切点、{diag['spot_zero_speed']:,} 条零速记录、"
        f"{diag['spot_lane_change']:,} 次同路换道、{diag['spot_internal']:,} 条内部记录、{diag['spot_unfinished']:,} 趟日末在途、"
        f"{diag.get('spot_empty',0)} 个空帧和 {diag['spot_multiple']:,} 次额外退出。整串 ID 重建的 70 列成员逐位核对。"
        f"相邻帧差集复算四态及车秒最大差 0，按行程分组再累加的速度最大差 {speed:.3g} km/h，预设上限 1e-5。"
        "选点与索引见 `days/<日期>/spot.json`。",
        f"- 全网可见流入 {diag['visible']:,} 次。用路线首边及退出时刻推算的候选进入共 {diag['route']:,} 次，"
        f"差 {diag['missing']:,} 次，涉及 {len(q['affected_roads'])} 条边、{diag['changed_cells']:,} 个五分钟格。"
        f"其中同秒多边额外退出 {diag['multiple']:,} 次，涉及 {len(q['multiple_roads'])} 条边、"
        f"{diag['multiple_cells']:,} 格，单格最多 {q['max_multiple']} 次。按车道 0 长度小于 20 米单列短边，"
        f"占 {diag['multiple_short']:,} 次。另有 {diag.get('arrival_second',0):,} 次发生在到达秒，"
        f"{diag.get('internal_only',0):,} 次仅见内部连接，{diag.get('pending',0):,} 次为日末内部通行仍未完成。"
        "逐格对照均可解释。实际进入次数以逐秒可见车道为准，未给标签追加任何路线事件。",
        f"- 例如 {example['date']} 日内第 {example['second']} 秒，路线穿过 `{example['edge_id']}`，"
        "同秒已无该外边快照。前后道路、当秒车道和单趟证据在 `sources/<日期>/multiple.tsv`，"
        "分路及分格影响在 `days/<日期>/route_by_road.csv` 和 `route_by_cell.npz`。",
        "", "## 归一化与读回", "",
        f"只用上述训练日，路集、类别、小时统计和参数均从全网底表或日 CSV、速度文件独立复核。"
        f"每设置按采样 42 拟合，四态输入每通道 {input_n*277*12:,} 个值，保留滑窗重叠。速度与计数每通道 "
        f"{input_n*288:,} 个值，空格参与。共享目标每通道 {input_n*277:,} 个值，"
        f"依次为流入、流出、片初、片末的均值 / 总体标准差 {target}。"
        f"例如固定 p10 输入按前四态、均速、车秒的顺序为 {p10}。"
        "14 个设置的全部参数及复算偏差见 `summary/scalers.csv`，拟合来源见 `summary/leakage.json`。"
        "验证和测试贡献为零，拟合绝对容差 1e-9。",
        "",
        f"正式包有 {n:,} 份 all_sp_c、{n:,} 份 inflow 及 {n:,} 份 all。逐一比对日期、列序、原值、标准化值和索引。"
        "每窗取连续 12 片，目标为起点加 11，末窗目标 287。六通道前四路及标签与底稿完全一致，"
        "I2I 与底稿首通道完全一致。原始及标准化数组按 float32 精确比较。"
        f"反算输入最大绝对差 {inv['x']:.6g}，目标 {inv['y']:.6g}，通过绝对 2e-5 加相对 3e-7 的预设容差。"
        f"两种任务共 {n*2:,} 项全部从正式路径读取，逐日各查第 0、138、276 窗，共 {n*6:,} 次定位，"
        "回读记录见 `execution/readback.json`。清单双向差均为空，全部相对链接指向本城包内。",
        "", "## 适用范围", ""])
    if city=="dongguan":
        out.append("3 月 1 至 20 日的 UrbanLPR 观测用于恢复行程。单点行程、监测位置和信号配时含推断，"
                   "7 号观测方向偏差和 3 月 3 日晚峰局部长队仍需留意。车辆日分组仅供追溯，抽样不合并多趟。"
                   "上游利用全期队列作过路网和配时调校，留出集隔离仅适用于本轮数据拟合。")
    else:
        out.append("6 月仅有表列十个离散日期。训练日无周日，测试中的周日无同星期训练样本。"
                   "保留原始 43 个空帧，未恢复 6 月 3 日已剔除的单趟日界残片。R8 沿用估计发车计划，"
                   "上游经全期物理路网和通行质量调校。留出集隔离仅适用于本轮数据拟合。")
    out.extend(["", "真值是本版 SUMO 仿真全量，外推到实测交通需另行论证。现有训练程序接入前须显式选择城市、"
                "路集、图、训练天数和共享统计，解除宣城 1,406 节点、20 日及固定七档假设，"
                "JointHour 按本城周末标志读取。实际训练效果未知，本批未选训练条件。",
                "", "## 执行、归档及复用", "",
                "| 阶段 | 计划及通过 | 已封存复用 | 失败／修复重跑 | 本城峰值进程 | 单进程峰值 GiB | 起止 UTC | 执行提交 |",
                "|---|---:|---:|---:|---:|---:|---|---|"])
    for row in rows:
        out.append(f"| {row['name']} | {row['n']} | {row['reuse']} | {row['fail']}／{row['redo']} | {row['peak']} | "
                   f"{row['rss']:.2f} | {row['start']}–{row['end']} | {', '.join(k[:12] for k in row['code'])} |")
    out.append("")
    return out,rows,td,ad,size

def isolated_read(city,size,controls):
    """Enforce package-local data opens without renaming or changing live directories."""
    t=official(city).resolve()
    data,scratch=dr.data_root().resolve(),dr.tmp_root().resolve()
    active=True

    def guard(action,args):
        if active and action=="open" and not isinstance(args[0],int):
            path=Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(data) or path.is_relative_to(scratch):
                require(path.is_relative_to(t),path)

    sys.addaudithook(guard)
    try:
        units=load(t/"shared/units.json")
        by_split=Counter()
        for task,leaf in TASKS.items():
            taskdoc=load(t/f"shared/{task}.json")
            require(taskdoc["leaf"]==leaf and taskdoc["units_sha256"]==sha(t/"shared/units.json"),leaf)
        with np.load(t/"graph/r_graph.npz",allow_pickle=False) as g:
            require(g["num_nodes"]==size and g["adjacency"].shape==(size,size),city)
        cases={(s,DATES[city][s][0],g) for s,g in zip(SPLITS,(0,9,69),strict=True)}
        seen=set()
        for row in units:
            ds,k,seed,split,day=(row[x] for x in ("dataset_id","observation_key","sampling_seed","split","date"))
            ctx=resolve(city,ds,k,seed,split,day)
            require(ctx["n"]==size and ctx["folder"]==t/row["folder"] and ctx["g"]==row["group"],row)
            by_split[split]+=1
            if (split,day,ctx["g"]) in cases:
                seen.add((split,day,ctx["g"]))
                for task in TASKS:
                    sample=read_day(city,ds,k,seed,split,day,task)
                    saved=controls[f"{day}-{ctx['g']:02}"]["result"]["examples"]
                    for r in saved:
                        if r["task"]==task:
                            j=r["start"]
                            require(sample["target_slot"][j]==r["target"] and
                                    sample["x_raw"][j,-1,:,0].sum(dtype=np.float64)==r["observed"] and
                                    sample["y_raw"][j,0,:,0].sum(dtype=np.float64)==r["truth"],r)
                    del sample
        require([by_split[s] for s in SPLITS]==SOURCES[city]["units"] and seen==cases,by_split)
        print(city,"package-only reads",by_split,flush=True)
    finally:
        active=False


def reconcile(events):
    parents={(e["pid"],e["start"]) for e in events if e["action"]=="controller"}
    exits={(e["pid"],e["start"]) for e in events if e["action"]=="controller_exit" and e["status"]==0}
    require(parents==exits and events[-1]["action"]=="controller_exit",parents)
    for pid,created in {(e["pid"],e["start"]) for e in events}:
        try:
            require(psutil.Process(pid).create_time()!=created,pid)
        except psutil.NoSuchProcess:
            pass
    running=set()
    peaks=Counter()
    for e in events:
        if e["action"] in ("start","finish","failed"):
            key=tuple(e["job"])
            if e["action"]=="start":
                require(key not in running,key)
                running.add(key)
            else:
                running.remove(key)
            peaks[key[1]]=max(peaks[key[1]],len(running))
    require(not running and set(peaks)==set(STAGES),running)
    ends=[e for e in events if e["action"]=="progress" and e["running"]==e["remaining"]==0]
    require(len(ends)==sum(e["action"]=="dispatch" for e in events),len(ends))
    for e in ends:
        print(e["stage"],round(e["elapsed"],2),peaks[e["stage"]],e["counts"],flush=True)
    return peaks


def finish_report(city,events,peaks,implementation):
    out,rows,td,ad,size=render(city,events)
    t,a=official(city),official(city,True)
    stamp=events[-1]["time"]
    started=events[0]["time"]
    elapsed=(datetime.fromisoformat(stamp)-datetime.fromisoformat(started)).total_seconds()
    initial=events[0]["resources"]
    repair=rows[-1]["redo"]
    history=("归档初次控制记录误把训练回执摘要重复用于审计，"
             "两份正式回执均未改写。保留旧记录，仅重新核验两类原件并各重签一次归档控制记录。"
             f"旧记录在控制目录的 `{city}/superseded/`。" if repair else "")
    failures=sum(row["fail"] for row in rows)
    counts=SOURCES[city]["units"]
    n=sum(counts)
    amount=n*277*size*2*4*(12*(6+4+1)+4+4+1)
    identity=load(t/"shared/identity.json")
    hashes={"节点顺序":identity["node_order_sha256"],"日期划分":identity["split_sha256"],
            "目标参数":sha(t/"shared/target_normalization.json"),"全部拟合明细":sha(a/"summary/scalers.csv")}
    out.extend([f"两城共用 CPU2 的 {initial['affinity']} 个可用逻辑核，起始负载 {initial['load']:.1f}，"
                f"可用内存 {initial['available']/2**40:.2f} TiB，数据盘可用 {initial['free']/2**40:.2f} TiB。"
                "每个计算进程限制数值库单线程。按负载与可用内存调整进程数，按日期共享解析。"
                f"扫描、日矩阵、窗口、抽核和回读的两城合计峰值分别为 "
                f"{'、'.join(str(peaks[s]) for s in ('scan','observations','windows','audit','readback'))}。"
                f"本城三份窗口主数组未压缩 {amount:,} 字节，实际窗口文件 {rows[5]['total_bytes']:,} 字节。",
                "",
                f"批次从 {started[:10]} {started[11:19]} 至 {stamp[11:19]} UTC，含复核共 {elapsed:,.0f} 秒。"
                f"源仿真复用，全部训练数据在本批生成。{history}控制器记录作业失败 {failures} 次。无待办或失效单元。"
                f"阶段记录见 `{work()}/events.jsonl`。",
                "",
                f"- 训练数据位于 `{t}/`。",
                f"- 审计原件位于 `{a}/`。下表文件数和逻辑字节含相对链接文本，另有清单及回执自身。",
                "",
                "| 原件 | 文件数 | 字节 | manifest.json 的 SHA-256 | receipt.json 的 SHA-256 |",
                "|---|---:|---:|---|---|"])
    for kind,r in (("训练数据",td),("独立审计",ad)):
        out.append(f"| {kind} | {r['files']:,} | {r['bytes']:,} | `{r['sha256']}` | `{r['receipt_sha256']}` |")
    out.extend(["","关键文件的 SHA-256 如下。",""])
    out.extend(f"- {k}为 `{v}`。" for k,v in hashes.items())
    dates0=DATES[city]
    out.extend(["", "## 如何按条件读取", "",
                f"本城训练、验证、测试日单元依次为 {'、'.join(f'{v:,}' for v in counts)}，"
                f"每种任务带版本窗口依次为 {'、'.join(f'{v*277:,}' for v in counts)}。"
                "以训练数据下 `shared/units.csv` 按 dataset_id、观测键、采样种子和日期找相对路径。"
                "两份任务清单 `shared/AllSpC2All.json` 和 `shared/I2I.json` 对应 "
                "`in_all_sp_c__out_all` 与 `in_inflow__out_inflow`。"
                "固定键的参数和就绪信息分别索引。两城同名键分开解析。"
                f"在读取进程禁止打开临时目录或本城包外的数据后，再次解析全部 {n:,} 个日单元，"
                "并在三个划分各取一个日期实读两种任务，首中末窗与存档一致。",
                "", "从本工作树根使用 CPU2 环境执行下列只读命令。更多用法见[数据入口](../../../dataset/city_training/README.md)。", "",
                "```bash",
                'export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"',
                f"python -B -m dataset.city_training.reader {city} fixed_uniform p20 46 validation {dates0['validation'][0]} I2I",
                f"python -B -m dataset.city_training.reader {city} variable_day_p10_p30 p10_p30 46 test {dates0['test'][0]} AllSpC2All",
                "```", ""])
    versions=list(dict.fromkeys(e["code"] for e in events if e["action"]=="controller"))
    out.extend(["批次控制器按启动顺序使用下列提交。","",*[f"- `{v}`" for v in versions],
                f"- 报告与最终核验使用 `{implementation}`。",""])
    label="东莞 R9" if city=="dongguan" else "Tartu R8"
    source=SOURCES[city]["version"]
    codes="、".join(v[:12] for v in versions+[implementation])
    days="/".join(str(len(dates0[s])) for s in SPLITS)
    marker=f"<!-- city-training-{batch()}-{city} -->"
    index=(f"| {label} · 道路重建数据 {batch()} | N={size}，{days} 日，固定 p10/p20 加 12 波动，"
           f"采样 42–46，日程及拟合 42，AllSpC2All 与 I2I 各 {n*277:,} 窗 | CPU2 · `{source}` · "
           f"{started[:10]} {started[11:19]}–{stamp[11:19]} UTC · {codes} | 未执行模型阶段 | "
           f"生成及发布 {n}/{n}，独立审计及回读通过，g01，归档回执摘要修复 {repair} 次 | "
           f"[报告]({city}/{batch()}/report.md) · `{td['path']}/` 下的 `shared/units.csv` · "
           f"`{ad['path']}/` · 训练数据根和审计根各含 `manifest.json`、`receipt.json` {marker} |")
    return "\n".join(out),marker,index


def main():
    root=dr.code_root()
    require(socket.gethostname().split(".")[0]=="cpu2" and git("branch","--show-current")==BRANCH
            and root==Path.cwd() and not git("status","--porcelain","--","dataset/city_training"),root)
    implementation=git("log","-1","--format=%H","--","dataset/city_training/delivery.py")
    require(implementation,root)
    with (dr.tmp_root()/"trafficflow/control/city-training.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        history=[json.loads(line) for line in (work()/"events.jsonl").read_text().splitlines()]
        peaks=reconcile(history)
        # Later verification-only reentries do not change the original delivery time or counts.
        last=max(i for i,e in enumerate(history) if e["action"]=="finish")
        stop=next(i for i,e in enumerate(history) if i>last and e["action"]=="controller_exit")
        events=history[:stop+1]
        require(official("dongguan").resolve()!=official("tartu").resolve(),root)
        target=root/"analysis/EXPERIMENT_INDEX.md"
        old=target.read_text()
        lines=old.splitlines(keepends=True)
        reports={}
        for city in SOURCES:
            report,marker,index=finish_report(city,events,peaks,implementation)
            path=root/"analysis"/city/batch()/"report.md"
            reports[path]=report
            require(not path.exists() or path.read_text()==report,path)
            (row,)=[i for i,line in enumerate(lines) if marker in line]
            lines[row]=index+"\n"
        for path,report in reports.items():
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                tmp=path.with_name(f".report-{os.getpid()}")
                tmp.write_text(report,encoding="utf-8")
                os.link(tmp,path)
                tmp.unlink()
            require(path.read_text()==report,path)
            print(path,sha(path))
        changed="".join(lines)
        if changed!=old:
            tmp=target.with_name(f".index-{batch()}-{os.getpid()}")
            tmp.write_text(changed,encoding="utf-8")
            require(target.read_text()==old,target)
            os.replace(tmp,target)
        require(target.read_text()==changed,target)
        print(target,sha(target))


if __name__=="__main__":
    main()
