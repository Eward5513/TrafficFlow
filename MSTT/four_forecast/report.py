"""Equal-weight panels and the paired report. All differences use unrounded scores."""
import csv
import io

import numpy as np

import experiment_archive as ar
from MSTT.data.base_h1 import DAYS, FREQUENCIES, SEEDS
from MSTT.reconstruction.protocol import immutable


def table(root, name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    ar.atomic(root/(name+".csv"),stream.getvalue().encode())


def summarize(root,plan,panels,reviews,gpu):
    output = ["# 用完整四态重建序列预测下一片流入","",
              "A 为直接 TimeE，P 为直接预测的高低半区融合，B 为冻结 four 后的 TimeE。"
              "每天按目标槽 23–287 取共同的 265 窗。全网含零，保留负预测。误差单位为辆/道路/5 分钟。",
              "", "## 同窗比较", "",
              "| 波动间隔 | 路径 | 验证 MAE | 测试 MAE ± SD | 测试 RMSE | 测试 WAPE | 测试减验证 MAE |",
              "|---|---|---:|---:|---:|---:|---:|"]
    detail, daily, gaps = [], [], []
    for f in FREQUENCIES:
        for split in ("validation","test"):
            for row in panels[f][split]:
                base = dict(frequency=f,split=split,seed=row["seed"])
                for key,gap in row["qc"]["native_gaps"].items():
                    gaps.append(dict(**base,metric=key,gap=gap))
                for k,v in row["metrics"].items():
                    detail.append(dict(**base,method=k,**v))
                for date,values in row["daily"].items():
                    for k,v in values.items():
                        daily.append(dict(**base,date=date,method=k,**v))
    table(root,"seed_metrics",detail)
    table(root,"daily_metrics",daily)
    table(root,"native_gaps",gaps)
    summaries, pair_rows = {}, []
    for f in (*FREQUENCIES,"四频等权"):
        group = FREQUENCIES if f=="四频等权" else [f]
        def draws(method,split="test",metric="inflow_mae",date=None):
            return np.mean([[(r["daily"][date] if date else r["metrics"])[method][metric]
                             for r in panels[period][split]] for period in group],axis=0)
        summary = summaries[f] = {}
        for m in "APB":
            v,t = draws(m,"validation"),draws(m)
            sd = t.std(ddof=1)
            rmse,wape = draws(m,metric="inflow_rmse").mean(),draws(m,metric="inflow_wape").mean()
            summary[m] = dict(validation=v.mean(),test=t.mean(),sd=sd,rmse=rmse,wape=wape,change=t.mean()-v.mean())
            output.append(f"| {f} | {m} | {v.mean():.6f} | {t.mean():.6f} ± {sd:.6f} | "
                          f"{rmse:.6f} | {wape:.4f}% | {t.mean()-v.mean():+.6f} |")
        for m in "AP":
            diff = draws(m)-draws("B")
            days = [float((draws(m,date=d)-draws("B",date=d)).mean()) for d in DAYS["test"]]
            vd = draws(m,"validation")-draws("B","validation")
            summary["delta"+m] = dict(delta=diff.mean(),percent=100*diff.mean()/draws(m).mean(),
                                     validation=vd.mean(),validation_pct=100*vd.mean()/draws(m,"validation").mean(),
                                     seeds=diff.tolist(),validation_seeds=vd.tolist(),days=days,
                                     wins=int((diff>0).sum()),better_days=int(sum(v>0 for v in days)))
            for split in ("validation","test"):
                for date in [None,*DAYS[split]]:
                    for seed,delta in zip(SEEDS,draws(m,split,date=date)-draws("B",split,date=date)):
                        pair_rows.append(dict(frequency=f,split=split,reference=m,day=date or "all",seed=seed,delta=delta))
    immutable(root/"summary.json",summaries)
    table(root,"paired_deltas",pair_rows)
    output += ["","各频先按车辆采样分别打分再等权。四频等权先按同一采样号求四频平均，"
               "再计算五个均值及样本标准差（ddof=1）。WAPE 为绝对误差和除以真值绝对值和的百分比。",
               "", "## 先重建的收益与退化", "",
               "ΔA、ΔP 均以参照 MAE 减去 B 的 MAE，正数表示改善。相对改善以参照均值为分母。","",
               "| 间隔 | 参照 | 验证 Δ | 验证相对改善 | 测试 Δ | 测试相对改善 | 改善采样 | 改善日期 |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
    for f,values in summaries.items():
        for m in "AP":
            d = values["delta"+m]
            output.append(f"| {f} | {m} | {d['validation']:+.6f} | {d['validation_pct']:+.3f}% | "
                          f"{d['delta']:+.6f} | {d['percent']:+.3f}% | {d['wins']}/5 | {d['better_days']}/5 |")
    for m in "AP":
        d = summaries["四频等权"]["delta"+m]
        bad = [f"{f}（增加 {-summaries[f]['delta'+m]['delta']:.6f}）" for f in FREQUENCIES
               if summaries[f]["delta"+m]["delta"]<0]
        impact = "降低" if d["delta"]>0 else "增加" if d["delta"]<0 else "持平，差值为"
        output += ["",f"与 {m} 相比，先重建后预测的四频平均测试 MAE {impact} {abs(d['delta']):.6f}。"
                   f"退化频率为{'、'.join(bad) or '无'}。"]
        for title,field,labels in (("车辆采样","seeds",SEEDS),("日期","days",range(26,31))):
            a = np.array(d[field])
            leave = (a.sum()-a)/4
            i = int(np.argmax(np.abs(a)))
            dependent = "方向对单项敏感" if leave.min()<=0<=leave.max() else "方向不依赖单项"
            output.append(f"按{title}看，最大绝对差在 {labels[i]}（{a[i]:+.6f}）。逐一剔除后的平均差范围为 "
                          f"{leave.min():+.6f} 至 {leave.max():+.6f}，{dependent}。")
    for title,field,labels in (("验证逐采样","validation_seeds",SEEDS),("测试逐采样","seeds",SEEDS),
                               ("测试逐日，五采样等权","days",range(26,31))):
        output += ["","## "+title+"配对差","", "| 间隔 | 参照 | "+" | ".join(map(str,labels))+" | 改善数 |",
                   "|---|---|---:|---:|---:|---:|---:|---:|"]
        for f,values in summaries.items():
            for m in "AP":
                a = values["delta"+m][field]
                output.append(f"| {f} | {m} | "+" | ".join(f"{v:+.6f}" for v in a)+f" | {sum(v>0 for v in a)}/5 |")
    output += ["","## 来源和验收","",f"批次 {plan['batch']}，起始实现 {plan['code']}。"
               f"对照批次为 {'、'.join(plan['controls'])}，仅复用 5%–15%。"
               "四频各从头训练一个 All2All TimeE，四个独立状态 MLP、TOD8、JointHour8、NID16、"
               "相对位置 Adaptive32、单层共享 TSF 和原生动态守恒投影，共 698,312 个参数。"
               "模型、身份、日程、拟合、训练采样种子均为 42。训练 100 轮，每轮 5,300 窗、332 批，最后一批 4 窗。"
               "主轮按验证流入 MAE，副轮按投影后四态 MAE 加 0.5 倍投影前 MAE，均取最早最低轮。"
               "两者验证回放通过后才开放相应频率的测试数据，表中使用主轮。","",
               "| 间隔 | 主轮 | 副轮 | 运行号 | 主权重 SHA-256 |","|---|---:|---:|---|---|"]
    for f,r in reviews.items():
        w = r["history"]["selection"]
        b,l = w["best_checkpoint.pt"],w["best_by_loss_checkpoint.pt"]
        output.append(f"| {f} | {b['epoch']+1} | {l['epoch']+1} | {plan['jobs'][f]['run_id']} | {b['sha256']} |")
    output += ["",f"冻结包 {plan['upstream']['generation']}_seal，缓存 {plan['version']}。"
               "16 个历史角色严格加载，按训练日流入划分两半，按每个验证日 277 窗标定。"
               "流入、流出修正增量等权后同步更新两路，保留两路存量。只使用有符号的 four。"
               f"260 个日块复算最大公式差 {max(r['formula_gap'] for r in reviews.values()):.3g}，"
               f"最大守恒残差 {max(r['residual'] for r in reviews.values()):.3g}。"
               "每日首窗使用槽 11–22 预测 23，末窗使用 275–286 预测 287。"
               "主轮验证、测试各复算 20 份，每份流入点数分别为 1,490,360、1,862,950。"
               "A、P 按原 276 窗身份验收后逐日裁切，同窗真值逐点相同。",""]
    for metric in ("inflow_mae","inflow_rmse","inflow_wape","outflow_mae","accumulation_start_mae",
                   "accumulation_end_mae","objective_loss"):
        pool = [g for g in gaps if g["metric"]==metric]
        ar.require(len(pool)==40, metric)
        worst = max(pool,key=lambda g:g["gap"])
        output.append(f"- {metric} 与原生记录的最大绝对差为 {worst['gap']:.4g}，位于 {worst['frequency']} "
                      f"{worst['split']} 采样 {worst['seed']}。")
    output += ["","## 调度和恢复","",f"并发峰值 {gpu['max_cards']} 张物理卡，共卡派发 {gpu['shared']} 次，"
               f"本批单进程驱动峰值 {gpu['driver']} MiB，框架保留峰值 {gpu['reserved']} MiB。"
               f"安全退让 {gpu['retreats']} 次，已恢复工作进程异常 {len(gpu['failures'])} 次。"
               "调度、退出与恢复证据见 dispatch.json、admission.jsonl、attempts 和日志。"]
    for change in gpu["changes"]:
        reason = {"insufficient remaining budget":"外部显存变化触发安全余量保护",
                  "candidate changed during startup":"启动复查时设备负载变化"}.get(change["reason"],change["reason"])
        target = f"下一次预留 GPU {change['new']}" if change["new"] is not None else "按完成标记恢复"
        output.append(f"- {change['frequency']} 的 {change['stage']} 在 GPU {change['old']} 退让，"
                      f"原因为{reason}，{target}。")
    for path in sorted((root/"failures").glob("*.json")):
        failure = ar.read(path)
        if "sampling_run_results_dir" in failure["error"] and "object is not callable" in failure["error"]:
            output.append(f"- 清单冻结前，{failure['code'][:12]} 构建输出路径时遇到同名参数遮蔽。"
                          f"{plan['code'][:12]} 显式绑定相对路径后恢复，未产生重复训练。")
        else:
            output.append(f"- 已恢复的控制器异常见 failures/{path.name}，发生时版本 {failure['code'][:12]}。")
    output += ["","逐轮复核四项的采样顺序和全部 100 轮训练记录，退让前已经提交的轮次均保留。"
               "完整回执见 inputs.json，同窗逐点值按数据集、划分与采样保存，逐日和逐采样明细见 daily_metrics.csv、"
               "seed_metrics.csv、paired_deltas.csv。","","## 解释范围","",
               "训练日重建值来自已拟合这些日期的模型，未做折外重建。上游标定和下游选轮共用验证日期。"
               "B 的 12 个重建值最多覆盖 23 片原始观测，A、P 直接使用 12 片。"
               "A、P 保留原 276 窗的选轮和系数，B 使用 265 窗。输入通道和速度门控也有差别。"
               "配对控制了目标样本，只能比较两条完整路径，不能将全部差异归因于重建精度。"
               "五个采样只反映车辆抽样波动，无法估计重新训练的不确定性。"]
    return "\n".join(output)+"\n"
