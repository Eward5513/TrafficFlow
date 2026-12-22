"""Build the review copy from verified generations. Publish only Markdown and index rows."""
from pathlib import Path
import time

import numpy as np

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from MSTT.count_protocol import (BATCH, DOCS, FREQ, MODE, NAME, OPS, OUT, product, read, receipt,
                                 require, write)
from .replay import COLS, joint
from .score import PAIRS


def table(lines, header, rows):
    lines.extend(["", "|"+header+"|","|"+"---|"*(header.count("|")+1)])
    for row in rows:
        def fmt(v):
            if isinstance(v,(float,np.floating)):
                return f"{v:.8g}"
            if v is None:
                return "—"
            return str(v)
        lines.append("|"+"|".join(map(fmt,row))+"|")
    lines.append("")


def seq(v):
    return " / ".join(f"{a:+.6f}" for a in v)


def details(f, rows, frozen, lock, qc):
    text = [f"# {f} 配对审计", "所有 MAE 均为辆/5 分钟。差值左减右，正值表示右侧减小。轮次从 1 开始。",
            "## 主权重与成本"]
    models = frozen["models"]
    table(text,"组|主轮|副轮|末轮可用|参数|训练及验证秒|峰值 MiB|主权重 SHA-256",
          ([a,m["epoch"]+1,m["loss_epoch"]+1,"是" if m["last"] else "未用" if a=="H" else "缺失",
            m["parameters"],m["seconds"],m["peak"],m["sha"]] for a,m in models.items()))
    text.extend(f"- {a} 取自 `{m['path']}`，回执 `{m['archive']['receipt']}`。" for a,m in models.items())
    text += ["","## 在线梯度与硬前向","A 无本轮在线探针。下表为同批样本、裁剪前的参数梯度 L2 范数，"
             "单候选和多候选分别记 single 和 multi。near 为原残差绝对值不超过 0.001，"
             "各子集沿用整批分母。无样本时不估计，原始辅助项已乘 0.5。"]
    gradients, rt = [],[]
    for a in "BCD":
        model = models[a]
        for probe in model["probes"]:
            for mask,g in probe["groups"].items():
                for name in ("final","raw_half","selection","fixed","total"):
                    if name in g:
                        gradients.append([a,probe["epoch"]+1,mask,g["roads"],name,
                                          *[g[name][k]["norm"] for k in ("mlp","head","tsf")],
                                          *[g[name][k]["zero"] for k in ("mlp","head","tsf")],
                                          g.get("path_delta"),g.get("total_delta"),probe["actual_delta"]])
        stats = model["final_stats"]["train"]
        rt.append([a,stats["n"],stats["maxima"]["roundtrip"],sum(stats["sums"]["hit_gradient_changed"]),
                   sum(stats["sums"]["hits"]),stats["gap_conditional"],
                   stats["sums"].get("entropy",0)/stats["n"] if a!="B" else None])
    table(text,"组|末轮道路点|往返最大偏差|命中后梯度会改变的通道点|命中通道点|多候选平均代价差|平均熵",rt)
    table(text,"组|轮|子集|点数|路径|投影 MLP|Head|TSF|MLP 零比例|Head 零比例|TSF 零比例|路径差|两项监督差|正式梯度差",gradients)
    text += ["## 验证锁",f"训练集 c = {lock['c']:.12g}，Y 与 X 总数为 {lock['train_totals_Y_X']}。"
             "F 固定 A/E，V 分格独立拟合。λ 为零时 K 不可识别。"]
    table(text,"格|K|λ|β|验证 MAE|最优性差上界|迭代",
          ([k,v["K"],v["alpha"],v["beta"],v["objective"],v["gap"],v["iterations"]] for k,v in lock["cells"].items()))
    text += ["## 验证宽搜索","每个采样日按真值档与 N 是否触零的交叉层，按槽和节点顺序等距取最多 16 点。"
             "按现有代价向外取流量界，遍历界内所有可能的净流量，对每个净流量独立解析求解并比较相邻整数。"
             "漏解指代价差超过 1e−10。以下均为抽样统计，不能推断全局最优。"]
    table(text,"格|覆盖|漏解数|漏解率|流量翻转|最大代价差|平均差|流入 MAE 减少|最大差样例",
          ([k,r["n"],r["miss"],r["miss"]/r["n"],r["flip"],r["max_gap"],r["mean_gap"],r["gain"],
            str({n:r["example"][n] for n in ("date","seed","slot","road","local","exact")}) if r["miss"] else None]
           for k,r in qc["search"].items()))
    for split,body in rows.items():
        n = body["n"]
        text.extend([f"## {split} 全量 {n:,} 点", "日期顺序为 "+"、".join(body["days"])+"。采样顺序为 42–46。"
                     "U 为原始，F 与 V 只替换流入，R0 只有流入。交互为相对 A/E 的改善减去 U 下同一改善。"])
        matrix,checks = [],[]
        for k,r in body["main"].items():
            s = r["sums"]
            matrix.append([k,r["mae"],r["std"],seq(r["seed"]),seq(r["daily"]),r["rmse"],s["bias"],
                           *[s[v]/n if v in s else None for v in ("O","start","end")],r.get("four"),
                           r["vs_U"],r["vs_F"],r["vs_base"],r["interaction"]])
            checks.append([k,s["neg"]/n,s["max_negative"],s["flow_fractional"]/n,s["max_fractional_I"],
                           *[s[v]/n if v in s else None for v in ("fractional_pair","fractional_state","violations","residual")],
                           s.get("max_state"),s.get("max_residual")])
        table(text,"格|I MAE|采样 SD|逐采样|逐日|I RMSE|累计偏差|O|起|止|四态|相对 U|相对 F|同口径相对 A/E|交互",matrix)
        table(text,"格|含负比例|最大负幅|I 非整数率|I 最大偏差|流量对非整数率|四态非整数率|守恒违规率|平均绝对残差|最大整数偏差|最大残差",checks)
        text.append(f"以 A/E 为锚核对固定系数的预测差恒等式，最大偏差 {body['fixed_identity_max']:.3g}。"
                    "任意两格的误差上界为该值的两倍。以下负值样例每格各取首例，负值允许与否取决于读出。")
        table(text,"格或路径|采样|日期|目标槽|道路 ID|车辆数",
              ([k,r["seed"],r["date"],r["slot"],r["road"],seq(r["x"])] for k,r in body["anomalies"].items()))
        fields = ("I","O","start","end")
        table(text,"末轮或 Head|I|O|起|止|四态",
              ([k,*[r[t]/n if t in r else None for t in fields],
                sum(r[t] for t in fields)/(4*n) if "O" in r else None] for k,r in body["extras"].items()))
        text += ["### 配对方向与敏感性","区间为整日有放回穷举重采样 2.5%–97.5% 分位。仅描述当前日期，不把种子视为重复训练。"]
        table(text,"比较|改善|相对|采样 SD|逐采样|逐日|剔除当日|日期区间|获益率|受损率|正贡献|损害",
              ([k,r["gain"],r["relative"],r["std"],seq(r["per_seed"]),seq(r["daily"]),seq(r["leave_one"]),
                seq(r["interval"]),r["better"],r["worse"],r["benefit"],r["harm"]] for k,r in body["pairs"].items()))
        table(text,"口径|C/J2 − D/J4|经 C/J4|经 D/J2|读出收益 D 减 C",
              ([k,v["total"],seq(v["via_C4"]),seq(v["via_D2"]),v["interaction"]] for k,v in body["paths"].items()))
        text += ["### 候选与改判","p 以全部道路点为分母，a 以改判为分母。净减少除以总点数得到贡献。"
                 "相邻时逐点核对 p × (2a − 1)。固定 J2 流量再舍入存量，已检查流量不变。"]
        changes,support = [],[]
        for a,d in body["choices"].items():
            for mode in ("J2","J4"):
                for channel in ("I","O"):
                    stat = {k.split("_")[-1]:v for k,v in d.items() if k.startswith(mode+"_"+channel+"_")}
                    m = stat["change"]
                    changes.append([a,mode,channel,m/n,stat["win"],stat["tie"],stat["loss"],
                                    stat["win"]/m if m else None,stat["far"],stat["gain"],stat["gain"]/n])
                support.append([a,mode,d["flip"]/n,d["net"]/n,d["net_abs"]/n,d["fixed_mae"]/n,d["floor_hits"],
                                d["boundary"]/n,d[mode+"_ties"],*[d[mode+"_"+k]/n for k in
                                ("flow_oracle","flow_regret","flow_unsupported","flow_missed","all_oracle","all_regret",
                                 "all_unsupported","all_missed")]])
        table(text,"组|读出|通道|p|益|平|损|a|非相邻|净减少|贡献",changes)
        table(text,"组|读出|流量对翻转率|净流变化|平均绝对变化|固定流量舍入四态 MAE|极小权重数|边界率|并列数|流入候选下界|选择差|无法命中率|未择优率|四态候选下界|选择差|无法命中率|未择优率",support)
        text.append("流量翻转与净流变化由 J2 到 J4。下界以标签回看有效候选，选择差为硬解误差减候选下界，"
                    "无法命中率与未择优率分别按下界和选择差超过 1e−5 的点数占比计算。")
        table(text,"组|1 候选|2 候选|3 候选|4 候选|原残差近零",
              ([a,*[r[f"J2_n{i}"]/n for i in range(1,5)],r["near"]/n] for a,r in body["choices"].items()))
        text += ["### 校准顺序","G 只以同频 F 替换 I。下划线按外到内读，G_E 为校准连续输出。"
                 "保留量是终值减起点在修正方向的投影。末次投影可能反向或放大。"]
        table(text,"路径|I MAE|平均净流变化|平均请求量|平均保留量|完全抵消率|非负率|I 整数率|四态整数率|守恒残差",
              ([k,r["I"]/n,r["net_shift"]/n if "net_shift" in r else None,r["requested"]/n,r["retained"]/n,
                r["undone"]/r["nonzero"] if r["nonzero"] else None,1-r["neg"]/n,1-r["flow_fractional"]/n,
                1-r["fractional_state"]/n if "fractional_state" in r else None,
                r["residual"]/n if "residual" in r else None] for k,r in body["order"].items()))
        text += ["### 改善重叠","从 A/E 经该格 U 到校准输出。任一步持平独列。贡献等于档内总误差减少除以全体点数。"]
        table(text,"口径|格|都益|仅方法|仅校准|都损|持平|依次贡献",
              ([v,k,*[int(r[j]) for j in ("both","method","calibration","harmed","tied")],
                seq([r[j+"_net"]/n for j in ("both","method","calibration","harmed","tied")])]
               for v,x in body["overlaps"].items() for k,r in x.items()))
        text += ["### 固定分层","真值上界 0、4、19，观测上界 0、1、4。四小时一段，从零点起。"
                 "道路按训练平均流入上界 1、5、20。残差取 C 绝对值，上界 0.001、0.1、1。候选数取 C 的 1–4。"]
        table(text,"U 配对|分层|从低至高占比|净贡献",
              ([k,g,seq([x[0]/n for x in vals]),seq([x[1]/n for x in vals])]
               for k,fields in body["layers"].items() for g,vals in fields.items()))
    return "\n".join(text)


def stability(batch, folder, text):
    records, summary = {}, []
    for key, job in batch["jobs"].items():
        root = OUT/job["relative_path"]
        history = read(root/"training_history.json")
        rows = records[key] = []
        for i,row in enumerate(history):
            epoch = read(root/"count_evidence"/f"epoch_{i:03d}.json")
            t = epoch["train"]
            for split in ("train","validation"):
                entry = epoch[split]
                s = entry["sums"]
                require(not entry["skipped"] and not entry["nonfinite"] and not s.get("invalid")
                        and sum(s["face"])==entry["n"] and not any(s["final_negative"])
                        and entry["maxima"]["final_residual"]<=1e-4, (key,split,i))
                if job["arm"]!="B":
                    require(sum(s["candidate_count"])==sum(s["hard"])==entry["n"],(key,split,i))
            g = np.asarray(t["preclip"])
            require(len(g)==row["train_batches"]==347 and np.isfinite(g).all()
                    and np.isclose(g.max(),row["grad_norm_max"]), (key,i))
            rows.append(dict(epoch=i+1,peak=float(g.max()),peak_step=int(g.argmax()),clipped=int((g>5).sum()),
                             val=row["val_inflow_mae"],floor=sum(t["sums"]["weight_floor"]),weights=t["n"]*4,
                             hits=sum(t["sums"]["hits"]),gradient_changes=sum(t["sums"]["hit_gradient_changed"]),
                             roundtrip=t["maxima"]["roundtrip"],seconds=row["epoch_total_seconds"]))
        top = max(rows,key=lambda r:r["peak"])
        nxt = rows[top["epoch"]]["val"] if top["epoch"]<len(rows) else None
        require(len(rows)==100, key)
        def total(k):
            return sum(r[k] for r in rows)
        summary.append([key,total("clipped")/34700,top["peak"],top["epoch"],top["peak_step"],top["val"],nxt,
                        total("floor")/total("weights"),top["floor"]/top["weights"],total("hits"),
                        total("gradient_changes"),max(r["roundtrip"] for r in rows),total("seconds")/3600])
    write(folder/"stability.json",records)
    text.extend(["","### 训练稳定性和硬值监督",
                 "每项 34,700 步，裁剪占比按裁剪前范数超过 5 计，峰值步从 0 计。"
                 "极小权重按原 Softmax 值低于 1e−12 的通道点统计。表内命中、梯度改变和往返偏差均取训练全程。"
                 "梯度改变数是假如用标准化往返结果监督，硬解已命中真值却将得到非零 MAE 次梯度的次数。"
                 "所有记录均无非有限梯度或跳步，硬值实际直接用车辆数监督。"])
    table(text,"运行|裁剪占比|范数峰值|峰值轮|峰值步|该轮验证流入|下一轮|极小权重率|峰值轮极小权重率|命中|假设往返的梯度改变|往返最大偏差|训练验证卡时",summary)
    peak = max(summary,key=lambda r:r[2])
    text.append(f"裁剪前最大范数出现在 {peak[0]} 第 {peak[3]} 轮。极小权重会放大加权代价对状态的敏感度。"
                "表中按轮汇总的共现不能证明某个权重导致某个梯度峰值。所有运行使用相同裁剪和预算。"
                f"训练与逐轮验证合计 {sum(r[-1] for r in summary):.2f} 卡时，未计入排队、最终重放和归档。")


def interpret(metrics, pins, locked, investigations):
    """Answer the predeclared questions without optimizing over test results."""
    tests = [metrics[f]["test"] for f in FREQ]

    def mean(xs):
        return float(np.mean(list(xs)))

    def effect(pair, v="U"):
        return mean(r["pairs"][v+"/"+pair]["gain"] for r in tests)

    def mae(k, v="U"):
        return mean(r["main"][v+"/"+k]["mae"] for r in tests)

    def last(r,k):
        return r["extras"][k[0]+"_100"+k[1:]]["I"]/r["n"]

    def direction(x):
        return "降低" if x>0 else "升高" if x<0 else "持平"

    core = "C/J2 − D/J4"
    net = effect(core)
    label = "D/J4" if net>0 else "C/J2" if net<0 else "两者一致"
    wins = sum(r["pairs"]["U/"+core]["gain"]>0 for r in tests)
    dates = tests[0]["days"]
    require(all(r["days"]==dates for r in tests), dates)
    daily = np.mean([r["pairs"]["U/"+core]["daily"] for r in tests],axis=0)
    loo = np.mean([r["pairs"]["U/"+core]["leave_one"] for r in tests],axis=0)
    text = ["","## 如何选择", "",
            f"按预设的原生主对照，四频等权测试流入 MAE 为 C/J2 {mae('C/J2'):.7f}、D/J4 {mae('D/J4'):.7f}。"
            f"较低者为 {label}，C 减 D 为 {net:+.7f}，D 在 {wins}/4 个频率较低。"
            "若两项存量也必须为整数，应使用以 J4 收尾的路径。只改流入的结果单列。",
            "", "下文差值均取左减右，正值有利于右侧。逐日使用同一天的全部道路、时段、种子与四种频率。"]
    table(text,"频率|主 C/J2|主 D/J4|主轮差|第 100 轮差|主 C/E − D/E|末 C/E − D/E|主 C/N − D/N|末 C/N − D/N",
          ([f,*[r["main"]["U/"+k]["mae"] for k in ("C/J2","D/J4")],
            r["pairs"]["U/"+core]["gain"],last(r,"C/J2")-last(r,"D/J4"),
            *[g for col in ("E","N") for g in (r["pairs"][f"U/C/{col} − D/{col}"]["gain"],
                                              last(r,"C/"+col)-last(r,"D/"+col))]]
           for f,r in zip(FREQ,tests)))
    table(text,"测试日|30min|1h|2h|day|当日等权 C 减 D|剔除该日",
          ([date,*[r["pairs"]["U/"+core]["daily"][i] for r in tests],daily[i],loo[i]] for i,date in enumerate(dates)))
    text += [f"剔除任一日后差值范围为 {min(loo):+.7f} 至 {max(loo):+.7f}。"
             +("方向随日期改变。" if min(loo)<0<max(loo) else "剔除单日未见方向翻转。"),
             "", "### 1. 非负约束与重训"]
    instant, retrain = effect("A/E − A/N"),effect("A/N − B/N")
    text += [f"给 A 加零下界使流入 MAE {direction(instant)} {abs(instant):.7f}，"
             f"从 A/N 换成 B/N 又使它{direction(retrain)} {abs(retrain):.7f}。"
             +("两项同向。" if instant*retrain>0 else "两项反向。" if instant*retrain<0 else "其中至少一项为零。")
             +f"去掉零下界后 A/E 减 B/E 为 {effect('A/E − B/E'):+.7f}。",
             "","### 2. 联合选择与独立取整",
             f"A 只舍入流入的收益为 {effect('A/E − A/R0'):+.7f}，B 两流量独立取整的收益为 "
             f"{effect('B/N − B/R+'):+.7f}。在未经 STE 训练的 B 上，把 R+ 换成 J2 使误差"
             f"{direction(effect('B/R+ − B/J2'))} {abs(effect('B/R+ − B/J2')):.7f}。"
             f"保持 J2 不变再换 C 权重，收益为 {effect('B/J2 − C/J2'):+.7f}。"]
    changes = []
    for a in "ABCD":
        for p in ("J2","J4"):
            n = sum(r["n"] for r in tests)
            def count(name):
                return sum(r["choices"][a][p+"_I_"+name] for r in tests)
            k = count("change")
            records = [investigations[f]["search"][a+"/"+p] for f in FREQ]
            changes.append([a+"/"+p,effect(f"{a}/R+ − {a}/{p}"),k/n,count("win")/k if k else None,
                            sum(v["n"] for v in records),sum(v["miss"] for v in records),
                            max(v["max_gap"] for v in records)])
    table(text,"格|测试 R+ 减该格|改判率|改判后赢率|验证宽搜索点|漏解|最大代价差",changes)
    text += ["宽搜索只检查按真值及边界分层的验证子样本。各格分母见表。邻域内改判可以改善四态代价并损害流入。"
             "漏解以受保护权重下代价下降超过 1e−10 为准。样本内未见漏解亦不能证明全局最优。",
             "", "### 3. 先舍入共同存量对选择与学习的影响"]
    for a in "CD":
        flips = mean(r["choices"][a]["flip"]/r["n"] for r in tests)
        text.append(f"- 在 {a} 权重下，J2 换 J4 改变 {flips:.4%} 的流量对。"
                    f"流入 MAE 改善 {effect(f'{a}/J2 − {a}/J4'):+.7f}。")
    tail = mean(last(r,"C/E")-last(r,"D/E") for r in tests)
    text.extend(["",f"保持 E 连续读出时 C 减 D 为 {effect('C/E − D/E'):+.7f}，末轮为 {tail:+.7f}。"
                 f"保持 N 时为 {effect('C/N − D/N'):+.7f}。固定 J2 选择后再舍入存量的流量变化为零。"
                 "主轮差异合并训练和选轮效应，末轮固定了预算。两者都不能分离梯度估计器的独立因果作用。"])
    table(text,"读出规则|经 C/J4 的读出项|训练项|经 D/J2 的训练项|读出项|交互|合计",
          ([v,*[mean(r["paths"][v][path][i] for r in tests) for path in ("via_C4","via_D2") for i in (0,1)],
            mean(r["paths"][v]["interaction"] for r in tests),effect(core,v)] for v in "UFV"))
    text += ["### 4. 原始残差近零时的实际反传",
             "下表汇总第 1、10、50、90、100 轮首批的裁剪前梯度。整批分母 89,984 个通道点，"
             "近零阈值 0.001 辆。子集有样本才计入范数中位数。选择和固定选择后的存量分别反传。"]
    grads = []
    for a in "CD":
        all_probes = [p for f in FREQ for p in pins[f]["models"][a]["probes"]]
        for part in ("near_single","near_multi","away","all"):
            nonempty = [p["groups"][part] for p in all_probes if p["groups"][part]["roads"]]
            def norms(path):
                return [g[path]["mlp"]["norm"] for g in nonempty]
            grads.append([a,part,len(nonempty),sum(g["roads"] for g in nonempty),
                          sum(v>0 for v in norms("selection")),
                          *[np.median(norms(k)) if nonempty else None for k in ("selection","fixed","final")],
                          max((p["actual_delta"] for p in all_probes))])
    table(text,"组|子集|非空批次|道路点|选择梯度非零批次|MLP 选择|MLP 存量|MLP 最终项|整批正式梯度最大差",grads)
    for row in (g for g in grads if g[1]=="near_multi"):
        text.append(f"- {row[0]} 在近零且多候选时，{row[2]} 个非空探针中有 {row[4]} 个给投影 MLP 传回非零选择梯度。")
    text += ["", "单候选的选择概率恒为一。多候选时，相邻整数与原始预测的差仍会进入加权代价，"
             "即使原始守恒残差很小，代价也可随修正权重改变。有梯度只能说明这条路径传递了信号，精度需看配对误差。",
             "", "### 5. 冻结校准、叠加与先后顺序",
             "先封存每频原生主权重、选轮记录及校验摘要。c 只用训练采样 42 的全量缺失比例，H 取同频历史模型前 11 片。"
             "验证五采样等权，以 FP64 在 0≤λ≤1、0≤λK≤8λ 的三角形上连续求解。"
             "每次用 MAE 次梯度的仿射下界裁剪可行域，最优性差上界不超过 1e−9。对应测试在参数封存后重放。"]
    table(text,"频率|c|A/E 的 K|λ|锁定时间 UTC|24 格最大最优性差上界",
          ([f,l["c"],l["cells"]["A/E"]["K"],l["cells"]["A/E"]["alpha"],
            time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime(l["timestamp"])),max(i["gap"] for i in l["cells"].values())]
           for f,l in locked.items()))
    table(text,"格|U|F|V|U 减 F|F 减 V|相对 A/E 的 U 收益|F 收益|V 收益|F 交互",
          ([k,*[mae(k,v) for v in "UFV"],mae(k)-mae(k,"F"),mae(k,"F")-mae(k,"V"),
            *[mae("A/E",v)-mae(k,v) for v in "UFV"],mae("A/E","F")-mae(k,"F")-mae("A/E")+mae(k)]
           for k in ("A/E","A/R0","B/N","C/J2","D/J4")))
    for k in ("C/J2","D/J4"):
        g = mae(k)-mae(k,"F")
        diff = mae("A/E","F")-mae(k,"F")
        text.append(f"- {k} 再加固定校准使误差{direction(g)} {abs(g):.7f}。相比已校准的 A/E，"
                    f"该组合收益 {diff:+.7f}。固定系数交互为 {diff-mae('A/E')+mae(k):+.7f}。")
    text += ["", "顺序表按四频等权。G 只作一次 F 流入修正，末次 J 使用原权重并以修改后的四态为新中心。"
             "净流变化以流入减流出计。守恒容差为 1e−4，整数性按精确值检查。"]
    def order(k):
        for field in ("I","net_shift","flow_fractional","fractional_state","violations","residual"):
            yield mean(r["order"][k][field]/r["n"] for r in tests) if field in tests[0]["order"][k] else None
    table(text,"路径|流入 MAE|净流变化|流入非整数率|四态非整数率|守恒违规率|平均绝对残差",
          ([k,*order(k)] for k in tests[0]["order"]))
    text += [f"先对 A 的连续输出校准再取整为 {mean(r['order']['A/round_G_E']['I']/r['n'] for r in tests):.7f}，"
             f"先取整再校准为 {mae('A/R0','F'):.7f}。两条简单路径只定义流入。"]
    return text


def generate(batch,req):
    folder = joint(req,"all")
    sources, metrics, audit, reports = {},{}, {}, ["REPORT.md"]
    pins, locked, investigations = {},{},{}
    for f in FREQ:
        pin = product("score",f)["archive"]
        path = ar.verify(pin)
        audit[f] = pin
        rows = metrics[f] = {k:read(path/(k+".json")) for k in ("validation","test")}
        require(rows["validation"]["n"]==7789240 and rows["test"]["n"]==9736550, f)
        lock = locked[f] = read(ar.verify(product("lock",f)["archive"])/"lock.json")
        frozen = pins[f] = product("freeze",f)
        investigations[f] = read(path/"qc.json")
        sources.update({m["path"]:m["archive"] for m in frozen["models"].values()})
        doc = folder/f/"FULL_REPORT.md"
        doc.parent.mkdir()
        doc.write_text(details(f,rows,frozen,lock,investigations[f]),encoding="utf-8")
        reports.append(str(doc.relative_to(folder)))
    require(len(sources)==20 and len(batch["jobs"])==12, "sources")
    require(len({pins[f]["models"][a]["initialization"] for f in FREQ for a in "BCD"})==1 and
            len({pins[f]["models"][a]["shuffle"] for f in FREQ for a in "BCD"})==1, "paired protocol")
    text = ["# TimeE 四状态约束与冻结校准",f"批次 `{BATCH}`。训练种子与模型种子为 42。"
            "任务为 5 分钟全路网当前片四状态重建。每频验证 7,789,240 点、测试 9,736,550 点，均保留零标签。"
            "主表是五采样等权流入 MAE，单位为辆/5 分钟。历史 A 为 Temporal Mix E，H 仅取旧历史先验。", "",
            "12 个新增条件各训练 100 轮，五采样原生验证流入 MAE 最小者胜出，同分取早。"
            "同一权重下的六列共享 Head 与修正权重。E 为等式，N 加零下界，R0 只取整 E 流入，R+ 独立取整 N 流量并解存量。"
            "J2 在邻域联合选择，J4 先对每个候选的共同存量取整再评分。训练仅 B/N、C/J2、D/J4，"
            "STE 是温度 1 的近似导数。验证拟合和顺序重投影均在冻结后进行。"]
    text += [f"- [{f} 的来源、逐采样、日期、分层、梯度、参数、宽搜索及顺序]({f}/FULL_REPORT.md)" for f in FREQ]
    text += interpret(metrics,pins,locked,investigations)
    stability(batch,folder,text)
    summaries = {}
    for split in ("validation","test"):
        def mean(k):
            return float(np.mean([metrics[f][split]["main"][k]["mae"] for f in FREQ]))
        text += ["", "## "+split]
        summaries[split] = {k:mean(k) for k in metrics[FREQ[0]][split]["main"]}
        for v in "UFV":
            text.append("### "+dict(U="U 未校准",F="F 共用 A/E 验证参数",V="V 每格独立验证参数")[v])
            table(text,"频率|组|"+"|".join(COLS),
                  ([f,a,*[mean(v+"/"+a+"/"+k) if f=="等权" else metrics[f][split]["main"][v+"/"+a+"/"+k]["mae"]
                           for k in COLS]] for f in (*FREQ,"等权") for a in "ABCD"))
        table(text,"左减右|U|F|V",
              ([a+" − "+b,*[mean(v+"/"+a)-mean(v+"/"+b) for v in "UFV"]] for a,b in PAIRS))
        for v in "UFV":
            c,d = mean(v+"/C/J2"),mean(v+"/D/J4")
            text.append(f"- {v} 下 C/J2 减 D/J4 为 {c-d:+.7f}。")
    text += ["","## 解读边界","非负效应用 A/E→A/N 衡量，重训用 A/N→B/N 衡量。"
             "固定读出仍包含训练与选轮的共同变化。末轮及梯度不能单独识别 STE 的因果效应。"
             "验证集兼做选轮和校准，测试日期已有历史探索。五个日块的区间只描述这些日期。"
             "仅替换流入的方案不保证四态可行，要求可行时需检查最后一次投影。"]
    failures = []
    for p in sorted((OPS/"attempts").glob("*/*/*/failure.json")):
        row = read(p.parent/"request.json")
        failures.append(dict(stage=row["stage"],key=row["key"],attempt=row["attempt"],head=row["head"],
                             error=read(p)["error"]))
    text += ["","## 执行与恢复",f"记录到 {len(failures)} 个工作进程失败尝试。"]
    log = (OPS/"controller.log").read_text()
    if "FileNotFoundError" in log and "audit/release.json" in log:
        text.append("首次预检时 GPU4 镜像缺少发布审计元数据。bf5fb91c4 比对五份本地元数据与 CPU2 原件，"
                    "再核对后者的发布记录、725 个窗口及失败清单。")
    if "TypeError: 'PosixPath' object is not callable" in log:
        text.append("路径预检遇到同名参数遮蔽输出根函数。0781bdfe6 恢复按环境解析正式根。"
                    "两次预检退出时均未训练，随后按同一批次重新预检。")
    text += [f"分支 `{batch['branch']}`，汇总版本 `{req['head']}`，GPU4，物理定义 independent_fcd_v1，"
             "任务 AllSpC2All，部分观测 p5_p15。训练 20 日，验证 4 日，测试 5 日。"
             "每个日块含目标槽 11–287 和 1406 条道路。按清单保留字符串道路 ID，五采样为 42–46。",
             "12 项运行的参数初值和 100 轮样本顺序摘要各自完全一致。按原生物理车辆数监督，"
             "四态等权 MAE 加 0.5 倍原始 Head 四态 MAE。硬解保留物理零点，避免标准化往返改变命中梯度。"
             "权重下限 1e−12，代价相差不超过 1e−10 时优先 R+ 后按流量字典序，最近整数半值取偶。",
             "B、C、D 从相同初始化分别训练，未加载 A 的训练权重。历史 A 缺少配对训练探针，末轮可用性见分频表。"
             "逐采样校验主权重、节点序、标签、原生输出与正式指标。H 用末片扰动重放检查隔离。"]
    table(text,"频率|训练集日程 SHA-256|输入状态归一化 SHA-256|划分 SHA-256|评分原件回执",
          ([f,batch["data"][f]["schedule"],batch["data"][f]["state_normalization_sha256"],
            batch["data"][f]["split_manifest_sha256"],audit[f]["receipt"]] for f in FREQ))
    table(text,"运行|代码|恢复阶段|尝试|核验文件|字节|回执 SHA-256",
          ([k,read(receipt("train",k))["head"],product("train",k).get("recovery",{}).get("phase","已发布"),
            read(receipt("train",k))["attempt"],obj["files"],obj["bytes"],obj["sha256"]]
           for k,j in batch["jobs"].items() for obj in [sources[j["relative_path"]]]))
    write(folder/"parent_diff.json",{k:{n:[batch["reuse"]["A_"+j["frequency"]]["config"].get(n),v]
                                         for n,v in j["config"].items()
                                         if v!=batch["reuse"]["A_"+j["frequency"]]["config"].get(n)}
                                     for k,j in batch["jobs"].items()})
    text.extend(f"- {r['stage']} / {r['key']} / {r['attempt']} / {r['head']}，"
                +delivery.public(r["error"].splitlines()[-1])[:190] for r in failures)
    (folder/"REPORT.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    write(folder/"summary.json",dict(summaries=summaries,request=req,failures=failures,audit=audit,sources=sources))
    write(folder/"batch.json",batch)
    for group in ("controllers","receipts","attempts"):
        for src in (OPS/group).rglob("*"):
            if src.is_file() and "uncommitted_epoch_zero" not in src.parts and src.suffix in (".json",".log"):
                if src.is_relative_to(Path(req["folder"])):
                    continue
                ar.atomic(folder/"operations"/src.relative_to(OPS),src.read_bytes())
    for p in (OPS/"controller.log", *OPS.glob("failure_*.json")):
        if p.is_file():
            ar.atomic(folder/"operations"/p.name,p.read_bytes())
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(9,4))
    for v in "UFV":
        ax.plot(FREQ,[metrics[f]["test"]["pairs"][v+"/C/J2 − D/J4"]["gain"] for f in FREQ],marker="o",label=v)
    ax.axhline(0,color="grey")
    ax.set_ylabel("Inflow MAE, C/J2 minus D/J4")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder/"paired.png")
    plt.close(fig)
    return dict(folder=str(folder),reports=reports,sources=list(sources),hashes={p:ar.sha(folder/p) for p in reports})


def deliver(batch,req):
    result = product("report","all")
    folder = Path(result["folder"])
    require(all(ar.sha(folder/p)==v for p,v in result["hashes"].items()),"report changed")
    item = delivery.deliver(folder,DOCS/folder.name,module=NAME,batch=BATCH,generation=folder.name,
                            runs=result["sources"],reports=result["reports"],scope="四频、96 个未校准格、共 288 格及顺序复核")
    require(delivery.accepted(item),"delivery")
    return dict(archive=item["archive"],reports=item["reports"],index=item["key"],time=time.time())
