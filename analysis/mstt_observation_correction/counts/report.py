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
                                          g[name]["mlp"]["zero"],g.get("path_delta"),probe["actual_delta"]])
        stats = model["final_stats"]["train"]
        rt.append([a,stats["n"],stats["maxima"]["roundtrip"],sum(stats["sums"]["hit_gradient_changed"]),
                   sum(stats["sums"]["hits"]),stats["gap_conditional"],
                   stats["sums"].get("entropy",0)/stats["n"] if a!="B" else None])
    table(text,"组|末轮道路点|往返最大偏差|命中后梯度会改变的通道点|命中通道点|多候选平均代价差|平均熵",rt)
    table(text,"组|轮|子集|点数|路径|投影 MLP|Head|TSF|MLP 零比例|分解 L2 误差|正式梯度差",gradients)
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
            matrix.append([k,r["mae"],r["std"],seq(r["seed"]),r["rmse"],s["bias"],
                           *[s[v]/n if v in s else None for v in ("O","start","end")],r.get("four"),
                           r["vs_U"],r["vs_F"],r["vs_base"],r["interaction"]])
            checks.append([k,s["neg"]/n,s["max_negative"],s["flow_fractional"]/n,s["max_fractional_I"],
                           *[s[v]/n if v in s else None for v in ("fractional_pair","fractional_state","violations","residual")],
                           s.get("max_state"),s.get("max_residual")])
        table(text,"格|I MAE|采样 SD|逐采样|I RMSE|累计偏差|O|起|止|四态|相对 U|相对 F|同口径相对 A/E|交互",matrix)
        table(text,"格|含负比例|最大负幅|I 非整数率|I 最大偏差|流量对非整数率|四态非整数率|守恒违规率|平均绝对残差|最大整数偏差|最大残差",checks)
        table(text,"末轮或 Head|I|O|起|止|四态",
              ([k,*[r[t]/n for t in ("I","O","start","end")],sum(r[t] for t in ("I","O","start","end"))/(4*n)]
               for k,r in body["extras"].items()))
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
                                ("flow_oracle","flow_regret","flow_unsupported","flow_missed","all_oracle","all_regret")]])
        table(text,"组|读出|通道|p|益|平|损|a|非相邻|净减少|贡献",changes)
        table(text,"组|读出|流量对翻转率|净流变化|平均绝对变化|固定流量舍入四态 MAE|极小权重数|边界率|并列数|流入候选下界|选择差|无法命中率|未择优率|四态候选下界|选择差",support)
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


def generate(batch,req):
    folder = joint(req,"all")
    sources, metrics, audit, reports = {},{}, {}, ["REPORT.md"]
    for f in FREQ:
        pin = product("score",f)["archive"]
        path = ar.verify(pin)
        audit[f] = pin
        rows = metrics[f] = {k:read(path/(k+".json")) for k in ("validation","test")}
        require(rows["validation"]["n"]==7789240 and rows["test"]["n"]==9736550, f)
        lock = read(ar.verify(product("lock",f)["archive"])/"lock.json")
        frozen = product("freeze",f)
        sources.update({m["path"]:m["archive"] for m in frozen["models"].values()})
        doc = folder/f/"FULL_REPORT.md"
        doc.parent.mkdir()
        doc.write_text(details(f,rows,frozen,lock,read(path/"qc.json")),encoding="utf-8")
        reports.append(str(doc.relative_to(folder)))
    require(len(sources)==20 and len(batch["jobs"])==12, "sources")
    text = ["# TimeE 四状态约束与冻结校准",f"批次 `{BATCH}`。训练种子与模型种子为 42。"
            "任务为 5 分钟全路网当前片四状态重建。每频验证 7,789,240 点、测试 9,736,550 点，均保留零标签。"
            "主表是五采样等权流入 MAE，单位为辆/5 分钟。历史 A 为 Temporal Mix E，H 仅取旧历史先验。", "",
            "12 个新增条件各训练 100 轮，五采样原生验证流入 MAE 最小者胜出，同分取早。"
            "同一权重下的六列共享 Head 与修正权重。E 为等式，N 加零下界，R0 只取整 E 流入，R+ 独立取整 N 流量并解存量。"
            "J2 在邻域联合选择，J4 先对每个候选的共同存量取整再评分。训练仅 B/N、C/J2、D/J4，"
            "STE 是温度 1 的近似导数。验证拟合和顺序重投影均在冻结后进行。"]
    text += [f"- [{f} 的来源、逐采样、日期、分层、梯度、参数、宽搜索及顺序]({f}/FULL_REPORT.md)" for f in FREQ]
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
    text += ["","## 执行与恢复",f"记录到 {len(failures)} 个失败尝试。"]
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
