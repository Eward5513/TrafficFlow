"""Chinese evidence tables. Signs always follow candidate minus reference."""
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from MSTT.bounds_monitor import PROBES
from MSTT.timee_bounds import OPS, OUT, REL, DAYS, SEEDS, SPLITS, read, write, require, sha
from .statistics import CHANNELS, BASIS, MAIN, PAIRS, LIMITS
from .review import review_training, training_exceptions, roundoff, stability


def fmt(v,precision=6):
    if v is None:
        return "NA"
    if isinstance(v,float):
        return f"{v:.3g}" if 0 < abs(v) < 10**-precision else f"{v:.{precision}f}"
    return str(v)


def seq(a, precision=5):
    return " / ".join(fmt(v,precision) for v in a)


def pct(x):
    return "NA" if x is None else f"{x:.2%}"


def table(head,rows):
    def line(values):
        return "| "+" | ".join(fmt(x) for x in values)+" |"
    return "\n".join([line(head),line(["---"]*len(head)),*(line(row) for row in rows)])


def live(root):
    base = OUT/REL/"monitoring/bounds"
    probes = [read(base/f"probe_{i:03}.json") for i in PROBES]
    epochs = [read(base/f"epoch_{i:03}.json") for i in range(1,101)]
    whole = Counter()
    for e in epochs:
        whole.update(e["train_calls"])
        whole.update(e["validation_calls"])
    final = read(base/"final.json")
    events = [json.loads(r) for r in (OPS/"sharing.jsonl").read_text().splitlines()]
    admission = [json.loads(r) for r in (OPS/"admission.jsonl").read_text().splitlines()]
    gpu = dict(own_peak=max(e["own"] for e in events),free_min=min(e["snapshot"]["free"] for e in events),
               shared=sum(bool(e["own"] and len(e["snapshot"]["apps"])>1) for e in events),
               own_count=sum(bool(e["own"]) for e in events),
               lock_waits=sum(e.get("reason")=="lock contention" for e in admission),
               window=[e["window"] for e in admission if "under_lock" in e][-1],
               wait=admission[-1]["time"]-admission[0]["time"], phase=read(OPS/"phase.json"))
    write(root/"resource_summary.json",gpu)
    solver = dict(epochs=whole,final=final)
    write(root/"calls.json",solver)
    text = ["## 现场训练与梯度",
            f"全 100 轮每轮 5,540 窗、347 步，尾批 4 窗。共 {sum(e['updates'] for e in epochs):,} 次更新，"
            f"裁剪比例 {pct(sum(e['clips'] for e in epochs)/34700)}，跳步 {sum(e['skipped'] for e in epochs)} 次，"
            f"非有限步 {sum(e['nonfinite'] for e in epochs)} 次。下表按样本数加权，验证目标为 J 的 MSE 加 0.5 倍 R 的 MSE。"
            "使用 train_total_loss，日志简写 train_loss 对各批等权，尾批权重不同。"
            "完整学习率、采样顺序、各通道误差、梯度范数和每轮峰值见训练目录 `monitoring/bounds/epoch_*.json`。",
            table(["轮","学习率","训练 J","训练 R","训练目标","验证 I MAE","验证目标","裁剪","范数 P95","秒","峰值 MiB"],
                  [[e["epoch"],e["history"]["learning_rate"],e["history"]["train_supervised_mse"],
                    e["history"]["train_raw_mse"],e["history"]["train_total_loss"],e["history"]["selection_value"],
                    e["history"]["val_objective_loss"],e["clips"],e["norms"][3],round(e["seconds"],1),
                    e["peak_gpu_memory_allocated_mb"]] for e in epochs if e["epoch"] in PROBES]),
            f"训练及选轮验证调用 {whole['calls']:,} 次，合计 {whole['points']:,} 个道路点。"
            f"二次筛选 {whole['recomputed_roads']:,} 点，权重保护 {whole['weight_floor_candidate_hits']:,} 个候选分量。"
            "逐点掩码、二次筛选、四个状态、logits 与分量梯度取七轮各自首个正式训练批，每批 22,496 点。"
            "求解器固定集合与距下界不超过 1e−6 的命中分列。通道顺序为 I、O、N0、N1。",
            table(["轮","固定通道率","数值命中率","固定 0 / 1 / 2 / 3 / 4 项点数","正界固定数","零界固定数","最小 / 最大 w","低于 1e−6"],
                  [[p["epoch"],seq(p["active"]["rate"],4),seq(p["hit"]["rate"],4),seq(p["active"]["by_number"]),
                    sum(p["active"]["positive"]),sum(p["active"]["zero"]),f"{p['min_w']:.3g} / {p['max_w']:.6g}",pct(p["w_below_1e_6"])]
                   for p in probes]),
            "16 种活跃集按位编码，低位到高位为 I、O、N0、N1。每行合计 22,496 点。",
            table(["轮","掩码 0–7 点数","掩码 8–15 点数","二次筛选点数","权重保护点数"],
                  [[p["epoch"],seq(p["mask16"][:8]),seq(p["mask16"][8:]),p["solver"]["recomputed_roads"],
                    p["solver"]["weight_floor_roads"]] for p in probes]),
            "以下范数顺序为投影后项、已乘 0.5 的原始项、总目标，均在裁剪前。z 的梯度含通过 w 的间接路径。"
            "原始项对 logits 和 MLP 无依赖，记结构零。没有样本或零范数的余弦记 NA。"]
    rows, strata, local = [],[],[]
    for p in probes:
        for k in ("z","logits","mlp","head"):
            g=p["gradients"][k]
            rows.append([p["epoch"],k,seq([g[t]["norm"] for t in ("final","raw_half","total")]),
                         seq([g[t]["nonzero"] for t in ("final","raw_half","total")],4),g["cosine"],
                         f"{g['sum_max_error']:.2g}"])
        for k,g in p["split"].items():
            strata.append([p["epoch"],k,g["z"]["total"]["n"],g["direct"]["final"]["norm"],
                           g["via_w"]["final"]["norm"],g["z"]["raw_half"]["norm"],
                           pct(g["z"]["raw_half"]["nonzero"]),pct(g["z"]["final"]["nonzero"])])
        for k,g in p["equality_to_joint"].items():
            v=g["z"]
            local.append([p["epoch"],k,v["left"]["n"]//4,v["left"]["norm"],v["right"]["norm"],
                          v["cosine"],g["logits"]["left"]["norm"],g["logits"]["right"]["norm"],g["logits"]["cosine"]])
    fixed=[p["split"]["active"] for p in probes]
    text += [table(["轮","对象","L2","非零率","两项余弦","加和最大偏差"],rows),
             table(["轮","集合","分量","J 直接","J 经 w","0.5 R","原始非零率","J 合计非零率"],strata),
             f"七批共有 {sum(g['z']['total']['n'] for g in fixed):,} 个分量被固定，J 的直接梯度全部为零。"
             f"计入经 w 的间接路径后，各批固定分量的非零率最低为 {pct(min(g['z']['final']['nonzero'] for g in fixed))}，"
             f"最高为 {pct(max(g['z']['final']['nonzero'] for g in fixed))}。原始项非零率最低为 "
             f"{pct(min(g['z']['raw_half']['nonzero'] for g in fixed))}，为这些分量补充了监督。"
             "间接路径按 z 总梯度减直接梯度估算，自由分量有 FP32 相减噪声。"
             f"七批与正式 backward 对照的头部和 MLP 梯度最大绝对差为 {max(p['preclip_max_difference'] for p in probes):.3g}。"
             "采集未写入梯度缓冲，前后参数、随机数与数据加载器状态一致，AdamW 均仅前进一次。",
             "同一批 z 和 w 的等式与联合投影局部对照，按实际 J 固定项数分组。没有重新采样或更新参数。",
             "固定三项时，守恒也确定了剩余一项，J 的局部梯度接近零。极小非零范数的余弦对舍入敏感。",
             table(["轮","固定项","点数","E 的 z 范数","J 的 z 范数","z 余弦","E logits 范数","J logits 范数","logits 余弦"],local)]
    return text,gpu


def report(root,batch,parents,paths):
    a,r = paths["analysis"],paths["replay"]
    qc,verify = read(a/"QC.json"),read(r/"QC.json")
    fit=read(r/"frozen.json")
    scores={s:read(a/s/"scores.json") for s in SPLITS}
    titles={"validation":"验证","test":"测试"}
    summary = parents["publish"]["body"]
    winners = summary["winners"]
    def values(s,k):
        return [scores[s][k][m]["mean"] for m in ("I_mae","O_mae","N0_mae","N1_mae","mae","mse")]
    head=["划分","读出","流入 MAE","流出 MAE","期初 MAE","期末 MAE","四态 MAE","四态 MSE"]
    print("reconcile official training history, steps, probes and selected weights",flush=True)
    review_training(paths["publish"],batch,winners)
    for stage in ("analysis","replay"):
        require(sha(paths[stage]/"QC.json") == parents[stage]["body"]["qc_sha"] and
                sha(paths[stage]/"manifest.json") == parents[stage]["body"]["manifest_sha"], stage)
    require(sha(r/"frozen.json")==verify["freeze_sha"], "calibration seal")
    print("trace training labels to independent upstream events and snapshots",flush=True)
    sources=training_exceptions(root,batch)
    print("attribute screened QJ coordinates to precision changes",flush=True)
    rounding=roundoff(root,a,batch,qc)
    print("tabulate movement and high-flow underestimates in the 45 retained blocks",flush=True)
    counts=stability(root,r,a,batch,verify,qc)
    native=[verify[f"{s}_{seed}"]["solver"][arm] for s in SPLITS for seed in SEEDS for arm in ("E0","M")]
    max_gap=max(abs(value) for s in SPLITS for seed in SEEDS
                for gaps in verify[f"{s}_{seed}"]["deltas"].values() for value in gaps.values())
    primary=scores["test"]["M_J-E0_J"]["I_mae"]
    omit=[(sum(primary["days"])-v)/(len(primary["days"])-1) for v in primary["days"]]
    sensitive=DAYS["test"][int(np.argmax(omit))]
    adverse=[d for d,v in zip(DAYS["test"],primary["days"]) if v>0]
    verdict = all(values(s,"M_J-E0_J")[0]<0 and values(s,"M_J-E0_E")[0]<0 for s in SPLITS)
    lines=["# TimeE 原尺度 MSE 与四态观测下界联合投影 · 30min",
           table(head,[[titles[s],k.replace("_","/"),*values(s,k)] for s in SPLITS for k in MAIN]),
           ("**原生流入小幅胜过冻结加下界。值得做小范围复核，暂不建议全面扩频。**" if verdict else
            "以流入 MAE 为首要指标，当前证据不足以支持扩频。"),
           f"测试相对 E0/J 的流入 MAE 降幅为 {pct(-primary['mean']/values('test','E0_J')[0])}。"
           f"五个采样中 {primary['seed_wins']} 个改善，五天中 {primary['day_wins']} 天改善，"
           f"{'、'.join(adverse)} 变差。剔除 {sensitive} 后差值为 {max(omit):+.6f} 辆。"
           "两个存量通道的 MAE 在验证与测试都上升，四态 MSE 在验证上升、测试下降。"
           "若主要目标是流入，可继续验证跨频稳定性。若同时重视四态绝对误差，当前仍宜保留 E0/J。",
           f"**固定 M 的头部后，流入改善主要发生在加零下界这一步。** M 的原始头部测试流入 MAE 比 E0 高 {values('test','M_R-E0_R')[0]:.6f} 辆。"
           f"在 M 上，从 R 到 E、E 到 N、N 到 J 的变化依次为 "
           +seq([values("test",k)[0] for k in ("M_E-M_R","M_N-M_E","M_J-M_N")],7)
           +" 辆。动态分配相对均分在验证略有帮助，在测试略有损害。"
           "冻结校准后 M 仍有流入优势，代价是破坏原生守恒与下界。",
           "M/J 相对冻结加下界 E0/J 的验证、测试流入 MAE 差为 "
           +seq([values(s,"M_J-E0_J")[0] for s in SPLITS],7)+" 辆。以下均为候选减对照，误差下降记负。"
           f"主轮为第 {winners['main']['epoch']} 轮，副轮为第 {winners['loss']['epoch']} 轮，按五采样验证流入 MAE 和验证总目标分别选择，同分取早。"
           "E0 为第 78 轮。L 表示同一训练副轮。"
           f"主轮验证流入 MAE 为 {winners['main']['value']:.7f}，副轮验证总目标为 {winners['loss']['value']:.7f}。",
           table(head,[[titles[s],k,*values(s,k)] for s in SPLITS for k in
                        ("M_J-E0_E","M_J-E0_J","M_E-E0_E","M_R-E0_R","L_R","L_E","L_J","L_J-M_J")]),
           "## 口径与覆盖",
           "宣城 independent_fcd_v1，5%–15% 的渗透率每 30 分钟变化。以 12 个五分钟槽重建末槽，"
           "保留 1,406 条道路的原始字符串 ID 和所有零标签。20 日训练，模型和训练采样种子分别为 42 和 42。"
           "验证为 4 月 22–25 日，共 7,789,240 点，测试为 26–30 日，共 9,736,550 点。每采样日覆盖目标槽 11–287。"
           "按采样、日期、目标槽和道路逐点核对。五采样共享训练和日期，标准差采用 ddof=1。"
           "MAE、偏差单位为辆，MSE 为辆²。RMSE 先按采样开方后等权平均，另存全点合并值。",
           "TimeE 使用 Value32、NID16、TOD8、JointHour8、Adaptive32，一层 TSF、4 头、FFN 176，"
           "保留速度与计数门控、工作日历、32 维隐藏层的 Softmax 权重 MLP 和原时间表。"
           "独立配置与母配置展开后只改变实验身份、mse_raw 和 joint_obs_lower_bound。"
           "旧 E0 与 M 的逐项差异包含历史路径和默认字段显式化，详见回放代次 resolved_diff.json。"
           "模型、训练采样和日程种子各为 42。主副轮的模型张量逐项相同，复用同一份预测，未用测试选轮。"
           "两份检查点的选轮标记不同。第 100 轮的优化器、调度器、随机状态、采样和最佳轮记录均已核对。",
           "训练从头初始化，AdamW 的学习率为 0.001，权重衰减为 0.0001，预热 5 轮后使用余弦调度。"
           "训练和评估批大小为 16 和 32，三类 dropout 均为 0.1，梯度裁剪阈值为 5，关闭 AMP、TF32 和早停。"
           "四通道等权，损失为 J 的车辆数 MSE 加 0.5 倍 R 的车辆数 MSE，守恒残差只作诊断。",
           f"训练窗的 7,789,240 个标签与 CPU2 同版 full_flow/r-level 的四通道原始 CSV 逐点相同。"
           f"有 {sources['count']} 个片内不守恒点（"
           +"，".join(f"{day} 有 {n} 个" for day,n in sources["days"].items())
           +f"）。按 N1−N0−I+O 计，正 {sources['positive']} 点、负 {sources['negative']} 点，"
           f"最大绝对值 {sources['max_abs']} 辆，邻接边界不符 {sources['adjacent_failures']} 点。"
           "这些差异在上游事件流量和独立 FCD 边界快照中已经存在。两天均记录了个别车辆观测间断，"
           "现有摘要无法逐车归因。全部保留，未改写观测或真值。逐点键、四态、观测及源文件摘要见报告代次 training_source.json。",
           "R 为投影前输出。E 用动态权重做等式守恒，N 再加零下界，J 把零界换成各自末片观测。Q 和 QJ 使用均分权重，分别对应 E 和 J。"
           "E0/E 和 M/J 来自各自正式归档。对照固定原始头部和权重，投影读出沿用 FP32 标准化往返。"
           f"原生逐值重算有 {sum(v['native_not_equal'] for v in native)} 个分量不同，最大差 {max(v['native_max_abs'] for v in native):.3g} 辆。"
           f"与训练器逐采样归档对账时，MAE 和目标项的最大绝对数值差为 {max_gap:.3g}。"]
    for s in SPLITS:
        q=qc[s]
        score=scores[s]
        folder=a/s
        ph, groups, movement = (read(folder/(k+".json")) for k in ("physics","groups","movement"))
        flow_head=values(s,"M_R-E0_R")[0]
        final=values(s,"M_J-E0_E")[0]
        mlp=groups["M_J-M_QJ"]["flow"]
        low,high=(op(mlp,key=lambda v:v["net_I_mae"]) for op in (min,max))
        obs=values(s,"M_J-M_N")[0]
        zero=values(s,"M_N-M_E")[0]
        under={v["series"]:v for v in q["underestimate"]}
        cross=score["M_J-E0_J"]
        conflict=[i for i,(di,dm) in enumerate(zip(cross["I_mae"]["days"],cross["mse"]["days"])) if di>0 and dm<0]
        net=movement["M_J-E0_J"]
        joint=groups["M_J-E0_J"]["flow"]
        overall=next(row for row in counts[s] if row["seed"] == row["date"] == "all")
        by_seed=[row for row in counts[s] if row["seed"] != "all"]
        by_date=[row for row in counts[s] if row["date"] != "all"]
        lines += ["## "+titles[s]+"集",
                  f"相对 E0/J，{q['n']:,} 点中流入改善 {net['improved']:,} 点，恶化 {net['worse']:,} 点，持平 {net['ties']:,} 点。"
                  f"改善贡献 {net['gain']:+.6f} 与损害贡献 {net['harm']:+.6f} 辆相抵后只剩 {net['net']:+.6f} 辆。"
                  f"0–4 辆贡献 {sum(i['net_I_mae'] for i in joint[:2]):+.6f}，5–19 辆贡献 {joint[2]['net_I_mae']:+.6f}，"
                  f"至少 20 辆贡献 {joint[3]['net_I_mae']:+.6f}。高流量组的进出共同低估比例从 "
                  f"{pct(under['E0_J']['fraction'])} 降至 {pct(under['M_J']['fraction'])}。"
                  f"四态 MSE 差中，进出共同方向贡献 {cross['flow_common']['mean']:+.6f} 辆²。",
                  f"流入 MAE 在原始头部已经相差 {flow_head:+.6f} 辆。两模型各自最后一步的贡献相差 "
                  f"{final-flow_head:+.6f} 辆，合计 {final:+.6f} 辆。M 从等式换成零下界改变 {zero:+.6f} 辆，"
                  f"再加入非零观测改变 {obs:+.6f} 辆。"
                  f"相对均分 QJ，M 的动态权重改变 {movement['M_J-M_QJ']['net']:+.6f} 辆，"
                  f"流量分层的最小与最大净贡献分别来自 {low['level']} 辆（{low['net_I_mae']:+.6f}）"
                  f"和 {high['level']} 辆（{high['net_I_mae']:+.6f}）。",
                  table(head[1:],[[k,*values(s,k)] for k in score if "-" not in k and not k.endswith(("_F","_V"))]),
                  table(head[1:],[[l+"-"+b,*values(s,l+"-"+b)] for l,b in PAIRS if l.endswith(("_J","_E","_N"))
                                   and b.split("_")[0]==l.split("_")[0]]),
                  "### 差异来源与稳定性",
                  "路径一为先换投影再换模型，路径二为先换模型再换投影。R 头部差加 M 最后一步再减 E0 最后一步也应闭合。"
                  f"未舍入全表最大闭合误差 {q['max_closure']!r}，各项见 closure.csv。",
                  table(["指标","总差","E0 换 J","J 换模型","E 换模型","M 换 J","R 头差","M 最后一步","E0 最后一步"],
                        [[metric,*[score[k][metric]["mean"] for k in
                         ("M_J-E0_E","E0_J-E0_E","M_J-E0_J","M_E-E0_E","M_J-M_E","M_R-E0_R","M_J-M_R","E0_E-E0_R")]]
                         for metric in ("I_mae","O_mae","N0_mae","N1_mae","mae","mse")]),
                  "采样顺序 42–46，日期顺序 "+"、".join(d[-2:] for d in DAYS[s])+"。胜表示候选流入 MAE 更低。",
                  table(["流入 MAE","分采样","均值","样本 SD","四态 MSE 均值","样本 SD"],
                        [[k,seq(score[k]["I_mae"]["seeds"]),score[k]["I_mae"]["mean"],score[k]["I_mae"]["sd"],
                          score[k]["mse"]["mean"],score[k]["mse"]["sd"]] for k in MAIN]),
                  table(["流入差","分采样","样本 SD","分日期","胜采样 / 胜日","删一日范围"],
                        [[k,seq(v["I_mae"]["seeds"]),v["I_mae"]["sd"],seq(v["I_mae"]["days"]),
                          f"{v['I_mae']['seed_wins']} / {v['I_mae']['day_wins']}",seq(v["I_mae"]["omit"])]
                          for k,v in score.items() if "-" in k]),
                  table(["方向均方贡献","违反守恒","进出共同","存量共同","第四方向","四态 MSE"],
                        [[k,*[score[k][m]["mean"] for m in (*BASIS,"mse")]] for k in
                         ("E0_R","E0_E","E0_J","M_R","M_E","M_J","M_QJ","M_J-E0_E","M_J-E0_J")]),
                  "四个方向为 (−1,1,−1,1)/2、(1,1,0,0)/√2、(0,0,1,1)/√2、(1,−1,−1,1)/2。"
                  "各投影系数平方的均值除以 4 相加还原四态 MSE。"]
        lines += [table(["M/J−E0/J","MAE 差","MSE 差","四态 MSE 贡献","偏差变化"],
                        [[c,*[cross[c+"_"+m]["mean"] for m in ("mae","mse")],cross[c+"_mse"]["mean"]/4,
                          cross[c+"_bias"]["mean"]] for c in CHANNELS])]
        if conflict:
            lines += ["本划分整体流入 MAE 下降。下列日期同时出现四态 MSE 下降和流入 MAE 上升。"
                      "每格按当天全点数作分母，四通道平方误差贡献另除以 4，可跨层相加。",
                      table(["日期","层","流入 MAE 贡献","四态 MSE 贡献","I / O / N0 / N1 平方误差贡献"],
                            [[DAYS[s][i],row["level"],row[f"I_mae_d{i}"],row[f"mse_d{i}"],
                              seq([row[f"{c}_mse_d{i}"]/4 for c in CHANNELS])] for i in conflict for row in joint])]
        else:
            lines += ["相对 E0/J，本划分整体和逐日均未出现四态 MSE 下降而流入 MAE 上升的情形。"]
        for pair in ("M_J-E0_E","M_J-E0_J"):
            g=groups[pair]["flow"]
            changes=score[pair]["I_mae"]["days"]
            ms=score[pair]["mse"]["days"]
            worst=max(g,key=lambda row:row["net_I_mae"])
            channel=max(CHANNELS,key=lambda ch:score[pair][ch+"_mae"]["mean"])
            squared=min(CHANNELS,key=lambda ch:score[pair][ch+"_mse"]["mean"])
            best=min(g,key=lambda row:row["net_mse"])
            lines += [f"**{pair}**。流入 MAE 差贡献最大的一层为 {worst['level']} 辆（{worst['net_I_mae']:+.6f}），"
                      f"日期差最大为 {DAYS[s][int(np.argmax(changes))]}（{max(changes):+.6f}），"
                      f"四通道中 MAE 差最大为 {channel}。四态 MSE 的最小通道贡献来自 {squared} "
                      f"（{score[pair][squared+'_mse']['mean']/4:+.6f}），最小分层贡献来自 {best['level']} 辆"
                      f"（{best['net_mse']:+.6f}），日期差最小为 {DAYS[s][int(np.argmin(ms))]}（{min(ms):+.6f}）。"
                      f"四态 MSE 改善的采样数为 {score[pair]['mse']['seed_wins']}/5，"
                      f"改善日期数为 {score[pair]['mse']['day_wins']}/{len(ms)}。",
                      table(["日期","流入 MAE 差","四态 MSE 差"],[[d,v,w] for d,v,w in zip(DAYS[s],changes,ms)]),
                      table(["流量层","点数","占比","流入差贡献","I / O / N0 / N1 各自 MSE 差","四态 MSE 差贡献"],
                            [[v["level"],v["n"],pct(v["share"]),v["net_I_mae"],
                              seq([v["delta_"+k+"_mse"] for k in CHANNELS]),v["net_mse"]] for v in g])]
        lines+=["### 修正需求与动态权重",
                "以 J 相对 R 的四量最大位移衡量实际修正，超过 0.1 辆的点数和占比为 "
                + "，".join(f"{arm} {overall[arm+'_J_R']:,} 点（{pct(overall[arm+'_J_R_fraction'])}）" for arm in ("E0","M"))
                + f"。M 在 {sum(v['M_J_R_fraction']>.5 for v in by_seed)}/5 个采样、"
                f"{sum(v['M_J_R_fraction']>.5 for v in by_date)}/{len(by_date)} 天中超过一半。"
                "若只统计守恒等式之外新增的修正，M 的 J 相对 E 超过 0.1 辆的点占 "
                f"{pct(overall['M_J_E_fraction'])}。原始守恒残差不超过 0.01 辆的点中，仍移动超过 0.1 辆的点数与该层分母为 "
                + "，".join(f"{arm} {v['small_moved']:,} / {v['small_r']:,}" for arm in ("E0","M")
                           for v in [movement[arm+"_J-"+arm+"_R"]])+"。",
                "下表每格按 E0 / M 排列。位移比例以该行全点为分母，共同低估比例以该行真实流入至少 20 辆的点为分母。"
                "采样行汇总全部日期，日期行汇总五个采样。每个日期块另见报告代次 stability.csv。",
                table(["采样或日期","总点数","J−R 超 0.1","J−E 超 0.1","J−QJ 超 0.1","高流量点数","J 进出共同低估"],
                      [[v["date"] if v["seed"]=="all" else v["seed"],v["n"],
                        *[seq([pct(v[arm+"_J_"+key+"_fraction"]) for arm in ("E0","M")]) for key in ("R","E","QJ")],
                        v["high"],seq([pct(v[arm+"_both_low_fraction"]) for arm in ("E0","M")])]
                       for v in by_seed+by_date]),
                "各模型自身 R 的守恒残差绝对值分层，另用 E0 固定分层配对。末档 1+ 指严格大于 1。"
                "所有分层以及按观测流入和进出误差符号的结果见 strata.csv。",
                table(["残差区间","E0 点数","M 点数","M/J−E0/E 流入差贡献，固定 E0 层"],
                      [[i["level"],i["n"],j["n"],i["net_I_mae"]] for i,j in
                       zip(groups["M_J-E0_E"]["residual_E0"],groups["M_J-E0_E"]["residual_M"])]),
                "下表位移为四量绝对变化的最大值，阈值顺序为 0.01、0.1、1 辆。流入改善和恶化按绝对误差变化计。",
                table(["差","位移 P50 / P95 / P99","位移超阈比例","改善超阈比例","恶化超阈比例","改善 / 恶化点数","改善贡献","损害贡献","净值"],
                      [[k,seq([v["max4"][f] for f in ("p50","p95","p99")]),
                        seq([pct(v["max4"][f"gt{c}"]) for c in LIMITS]),seq([pct(v[f"improve{c}"]) for c in LIMITS]),
                        seq([pct(v[f"worsen{c}"]) for c in LIMITS]),f"{v['improved']} / {v['worse']}",v["gain"],v["harm"],v["net"]]
                       for k,v in movement.items() if "max4" in v]),
                "bounds_E0 固定使用 E0/E 分组，bounds_M 使用 M/E 自身分组。negative 表示至少一量为负，"
                "below_X 表示均非负且至少一量低于观测，feasible 表示均满足下界。sign_E0 按 E0/E 的流入与流出误差符号划分。",
                table(["比较","分层口径","层","点数","占比","候选流入 MAE","组内差","总体贡献"],
                      [[pair,label,row["level"],row["n"],pct(row["share"]),row["I_mae"],row["delta_I_mae"],row["net_I_mae"]]
                       for pair in ("M_J-E0_E","E0_J-E0_QJ","M_J-M_QJ") for label in
                       (("observed","bounds_E0","sign_E0") if pair=="M_J-E0_E" else ("flow","observed","bounds_"+pair.split("_")[0]))
                       for row in groups[pair][label]]),
                table(["流入 ≥20","总点","共同低估点","组内比例","I 偏差","O 偏差"],
                      [[v["series"],v["n_high"],v["both_low"],pct(v["fraction"]),v["I_bias"],v["O_bias"]]
                       for v in q["underestimate"] if v["series"] in MAIN]),
                "### 可行性及反例",
                "FP64 筛选容差 1e−6，必要时放宽到 1e−4。下表对实际 FP32 往返结果给出严格违规和超过 1e−4 的点数。"
                "N 约束非负和守恒，E 和 Q 只约束片内守恒。正式读出按 1e−3 辆检查各自约束。相邻差用同日同路相邻片的期末减下片期初。",
                table(["读出","最大守恒残差","残差严格 / 超限","负值严格 / 超限","低于观测严格 / 超限","最大观测缺口","相邻绝对差均值 / P99"],
                      [[k,v["residual"]["max"],*[f"{z['positive']} / {z['gt1e4']}" for z in
                        (v["residual"],v["negative"]["any"],v["below"]["any"])],v["below"]["any"]["max"],
                        seq([v["continuity"]["mean"],v["continuity"]["p99"]])] for k,v in sorted(ph.items())]),
                f"X 和 y 均为有限值，负值点数分别为 {q['checks']['negative_x']} 和 {q['checks']['negative_y']}。"
                f"y 违反守恒 {q['checks']['imbalance']} 点，不可行 {q['checks']['infeasible']} 点，X 高于 y {q['checks']['above']} 点。"
                "QJ 使用欧氏距离，可行真值下四态平方误差和有逐点保证。J 使用动态加权距离，不能推出无权 MSE 或流入 MAE 下降。"
                "超筛查指 QJ 相对 R 的四态平方误差和增加超过 FP64 的 1e−6 辆²或经 FP32 往返后的 1e−4 辆²，逐点定位见原件。",
                table(["QJ","可行点","FP32 正差点","超筛查","FP64 最大差","FP32 最大差"],
                      [[arm,*[q["checks"][arm+"_QJ"][key] for key in ("eligible","positive","above","max64","max32")]]
                       for arm in ("E0","M")]),
                "全部可行点的 FP64 QJ 均通过平方误差核验。下表仅对超筛查记录逐项复算，"
                "先转回 FP32，再经历标准化与反标准化。两次舍入在大流量点可放大平方误差差值。"
                "完整原始键、掩码和每次变化见报告代次 qj_roundoff.csv。",
                table(["模型","筛查数","FP64 超限","仅转 FP32 超限","往返后超限","最大差键（采样 / 日期 / 槽 / 道路）"],
                      [[arm,z["n"],z["above64"],z["above_cast"],z["above_end"],
                        seq([z["worst"][k] for k in ("seed","date","slot","road")])] for arm in ("E0","M")
                       if (z:=rounding.get(s+"_"+arm+"_QJ"))]),
                table(["比较","类型","采样","日期","槽","道路","流入绝对误差变化"],
                      [[e["series"],e["kind"],e["seed"],e["date"],e["slot"],e["road"],e["delta"]]
                       for e in read(folder/"examples.json") if e["series"] in ("M_J-E0_E","M_J-E0_J","M_J-M_QJ")])]
    training,gpu=live(root)
    lines+=training
    lines += ["## 冻结后卡尔曼附表",
              "仅替换原生流入。历史先验 H 屏蔽末槽，采用原归档预测。训练采样 42 的 ΣY=86,581,901、ΣX=8,776,573，"
              f"c={fit['c']!r}。校准为 T+a(h−T)+b[x−(1−c)h]，约束 0≤a≤1、0≤b≤8a。"
              "F 迁移历史 E0 系数。V 在验证全集按 MAE 用凸切平面求解，下界由支撑平面的凸组合给出。校准后四态违规见上述物理表。",
              table(["校准","a","b","K","验证目标","最优差上界","封存 UTC"],
                    [[k,repr(v["alpha"]),repr(v["beta"]),repr(v["K"]) if v["alpha"]>0 else "NA",v["objective"],f"{v['gap']:.3g}",
                      datetime.fromtimestamp(v.get("frozen",fit["source_time"]),timezone.utc).isoformat()]
                     for k,v in (("F",fit["F"]),("E0/V",fit["V"]["E0"]),("M/V",fit["V"]["M"]))]),
              table(["划分","模型","原生","F","V"],[[titles[s],arm,*[scores[s][arm+"_"+k]["I_mae"]["mean"]
                      for k in (native,"F","V")]] for s in SPLITS for arm,native in (("E0","E"),("M","J"))]),
              "校准后 M 减 E0 的流入 MAE 差，按验证、测试顺序，F 为 "
              +seq([values(s,"M_F-E0_F")[0] for s in SPLITS],7)+" 辆，V 为 "
              +seq([values(s,"M_V-E0_V")[0] for s in SPLITS],7)+" 辆。单独替换流入会改变四态可行性。",
              "F 与 V 均预先定义。两套 E0 参数在验证 MAE 上相差极小，测试的细微差异来自连续优化精度。"
              "M 的 V 在验证上优于 F，测试上则由 F 较低，不能据此重新选参。",
              "## 解释边界与追溯",
              "首次输入核验因平铺配置没有 observation_mode 而中断。显式记录模型默认值 none 后沿用原批次恢复。"
              "中断发生在 CPU 输入阶段，实际训练仅启动一次。复审补齐上游标签、QJ 舍入与日期分层解释，沿用已验收的训练、回放和统计原件。",
              "仅训练一个组合。模型间的差包含全套参数和选轮差异，无法辨识 MSE、联合下界的独立主效应及交互。"
              "同头回放只识别即时改动。旧 Adaptive32 的 30min 训练差 +0.1237 和冻结差 −0.0032，以及 D128 等式下 MAE / MSE 的 2.472 / 2.524 仅供背景。"
              "单频、单训练种子不支持跨训练显著性或其他频率的推断。",
              f"GPU4 物理 3，{batch['plan']['uuid']}，PCI `{batch['plan']['pci']}`，进程内 cuda:0。"
              f"准入至少 8,704 MiB 加外部增长余量。锁内复核窗口的 GPU 利用率均值 {gpu['window']['mean']:.2f}%，"
              f"P90 为 {gpu['window']['p90']}%，最低可用 {gpu['window']['min_free']:,} MiB。观察和等待 {gpu['wait']:.1f} 秒，"
              f"锁竞争 {gpu['lock_waits']} 次。有自身占用的 {gpu['own_count']} 个采样中 {gpu['shared']} 次同时观测到外部进程，"
              f"本进程最高 {gpu['own_peak']} MiB，整卡最低可用 {gpu['free_min']} MiB。"
              "设备锁按完整 UUID 继承，首个真实退出后仍限制物理卡 3。后续算术回放与统计在 CPU 执行。",
              f"恢复入口为 `python -B -u -m MSTT.run_timee_bounds --resume`。批次控制目录为 `{OPS.relative_to(OUT)}`。",
              table(["复用","主轮","完整路径","权重 SHA-256"],[[k,v["epoch"]+1,v["path"],v["sha"]]
                     for k,v in batch["controls"].items()]),
              table(["阶段","程序提交","归档路径","回执及摘要"],
                    [[k,v["request"]["source"]["commit"],v["body"]["item"]["archive"]["path"],
                      v["body"]["item"]["archive"]["receipt"]+" "+v["body"]["item"]["archive"]["sha256"]]
                     for k,v in parents.items() if "item" in v["body"]]),
              f"训练提交 `{parents['train']['request']['source']['commit']}`。主权重 `{winners['main']['sha']}`，副权重 `{winners['loss']['sha']}`，"
              f"末轮续训文件 `{winners['last']['sha']}`。",
              "原始键、读出、权重、观测、真值与活跃集见 replay 代次下逐日 NPZ。配置逐项差异见 resolved_diff.json。"
              "analysis 代次的 metrics.csv、closure.csv、physics.json、movement.json、strata.csv、examples.json 分别保留所有读出、未舍入闭合误差、违规和跨片尾部、位移、分层及反例。"
              "metrics.csv 的 s 表示采样，d 和 omit 从 0 开始按各划分日期递增。"]
    (root/"REPORT.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")
    require(sum(qc[s]["blocks"] for s in SPLITS)==len(verify["blocks"])==45,"delivery coverage")
    return dict(blocks=45,epochs=100,probes=list(PROBES),winners=winners,training_source=sources,rounding=rounding,
                paired={s:{k:values(s,k) for k in (*MAIN,"M_J-E0_E","M_J-E0_J")} for s in SPLITS})
