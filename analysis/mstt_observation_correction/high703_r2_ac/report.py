"""Chinese narrative and audit tables from the verified daily summaries only."""
import os
from pathlib import Path

from experiment_archive import require
from . import BATCH, DATES, FIELDS, FREQ, LAYERS, POLICIES, SEEDS, STAGES, STATES

LABEL = {"all":"四频等权","test":"测试","validation":"验证","net":"净流量","common":"共同流量","four":"四量"}
GROUP = dict(half="半区",cls="类别",trigger="R2触发",changed="R2实改",observed="观测",truth="真实流入",
             sign="增量差",spread="差绝对值",trade="流量权衡",only_out="仅出交集")


def fmt(x):
    return "—" if x is None else f"{x:.10f}" if isinstance(x,float) else str(x)


def vec(items):
    return " / ".join(map(fmt,items))


def percent(x):
    return f"{100*x:.8f}%"


def key(a):
    return " · ".join(map(str,a)) if a else "无"


def table(doc,header,rows):
    names = header.split()
    doc.extend(["","| "+" | ".join(names)+" |","|"+"---|"*len(names)])
    for row in rows:
        require(len(row)==len(names),(header,row))
        doc.append("| "+" | ".join(map(fmt,row))+" |")
    doc.append("")


def summary(doc,results,freqs,s):
    for w in POLICIES:
        doc.append(f"### {LABEL[s]} · {w} 高半"+("等权" if w=="EQ" else "验证固定权重"))
        rows = []
        for f in freqs:
            p = results[s][f]["pairs"]
            row = [LABEL.get(f,f)]
            for st in "RZ":
                v = p[w+"."+st]
                row.extend([v["A"]["mean"],v["C"]["mean"],v["G"]["mean"],fmt(v["relative"])+"%"])
            rows.append(row)
        table(doc,"周期 A+R2 C+R2 收益 相对收益 A+R2+X4 C+R2+X4 收益 相对收益",rows)


def stages(doc,results,freqs,s):
    doc.extend(["### 分步归因","",
        "P 为先融合的四态，Q 为卡尔曼后，R 为低半收缩后，Z 为四量下界后。下表各组按 A / C 列出流入 MAE。"
        "旧版单改流入与 A 的流入在各阶段完全相同。"])
    rows,compare = [],[]
    for f in freqs:
        r = results[s][f]
        p = r["pairs"]
        for w in POLICIES:
            q,b,z = (p[w+"."+k] for k in "QRZ")
            gq,gr,gz = (v["G"]["mean"] for v in (q,b,z))
            lift = b["C"]["mean"]-z["C"]["mean"]
            rows.append([LABEL.get(f,f),w,r["metrics"][w+".P"]["I"]["mae"],
                         *(vec([v["A"]["mean"],v["C"]["mean"]]) for v in (q,b,z)),
                         gq,gr,gz,gr-gq,gz-gr,lift,gr+lift])
        compare.append([LABEL.get(f,f),*(p["EQ."+k]["G"]["mean"]-p["FIX."+k]["G"]["mean"] for k in "QRZ")])
    table(doc,"周期 方案 P Q R Z G_Q G_R G_Z R2影响 X4影响 C单加X4 R_A到Z_C总收益",rows)
    table(doc,"EQ减FIX的净收益差 Q R Z",compare)


def pairing(doc,r,edges):
    doc.extend(["### 日期、采样与稳定性","",
        "采样 42–46 共用真值和道路。表内 A / C / G 均先按未舍入值配对。汇总页同一日、采样格先等频，"
        "原日块胜负与最差块保留实际频率。严格与 1e−9 容差均按胜 / 平 / 负。"])
    pairs = [(k,v) for k,v in r["pairs"].items() if k[-1]!="Q"]
    table(doc,"口径 日块严格 日块容差 日期严格 日期容差 采样严格 采样容差 最差块 最差收益",(
        [name,*(vec(x) for group in ("blocks","days","seeds") for x in v["wins"][group]),
         key(v["worst"][0]),v["worst"][1]] for name,v in pairs))
    def counts(v,offset):
        win,loss = v["point_counts"][offset:offset+2]
        return vec([win,r["n"]-win-loss,loss])
    table(doc,"口径 逐点严格 逐点容差",([k,counts(v,0),counts(v,2)] for k,v in pairs))
    table(doc,"口径 同步删除 剩余最小 剩余最大 变号",(
        [name,{"days":"一日","seeds":"一采样","frequency":"一频"}[k],*vv["range"],"是" if vv["flip"] else "否"]
        for name,v in pairs for k,vv in v["omissions"].items()))
    table(doc,"口径 采样 A C G",(
        [k,seed,*(v[m]["seeds"][i] for m in "ACG")] for k,v in pairs for i,seed in
        enumerate(SEEDS)))
    table(doc,"口径 A采样标准差 C采样标准差 G采样标准差",([k,*(v[m]["sd"] for m in "ACG")] for k,v in pairs))
    table(doc,"口径 日期 日均A/C/G "+" ".join(str(i)+"的A/C/G" for i in SEEDS),(
        [k,date,vec(v[m]["days"][j] for m in "ACG"),
         *(vec(v[m]["matrix"][i][j] for m in "ACG") for i in range(5))]
        for k,v in pairs for j,date in enumerate(DATES[r["split"]])))
    doc.extend(["### 道路贡献","",
        "按原道路序打破并列。前十、末十为对全网 G 的贡献。删前十重新按剩余道路归一。全正路要求所列周期逐个改善。"])
    table(doc,"口径 正路 负路 全正路 前十 末十 删前十 删单路范围 前三路 末三路",(
        [k,u["positive"],u["negative"],u["always"],u["top10"],u["bottom10"],u["drop10"],vec(u["single_range"]),
         *(vec(edges[j] for j in u[q][:3]) for q in ("top","bottom"))] for k,v in pairs for u in [v["roads"]]))


def layers(doc,r):
    doc.extend(["### 收益落在哪些点","",
        "各分层独立覆盖全网。条件 MAE 除以该层点数，正负贡献及净贡献均除以全网点数，空层不定义条件均值。"
        "增量差取 δO−δI。R2 实改按 Q 与 R 的实际差异统计。入好出坏要求流入严格改善且流出严格恶化。"
        "仅出交集再要求只观测到流出。"])
    for name,v in sorted(r["pairs"].items()):
        doc.append("#### "+name)
        table(doc,"分层 组 点数 占比 A C 获益 损害 正贡献 负贡献 净贡献",(
            [GROUP[k],label,int(d["n"]),percent(d["share"]),d["A"],d["C"],int(d["win"]),int(d["loss"]),
             d["positive"],d["negative"],d["gain"]] for k,names in LAYERS.items()
             for label in names for d in [v["layers"][k][label]]))


def physical(doc,r):
    n = r["n"]
    links = r["blocks"]*1406*276
    doc.extend(["### 四量和守恒","",
        f"每分量 {n:,} 点，四量按 {n*4:,} 个标量等权。净流量 I−O，共同流量 (I+O)/2。偏差为预测减真值。"
        "RMSE 频内由 MSE 开方再等频。P95、P99 合并所列范围的原始绝对误差后线性插值。"
        "old 只改流入，A 同步单路，C 同步双路。"])
    m = r["metrics"]
    names = [w+"."+k for w in POLICIES for k in STAGES]
    table(doc,"端点 分量 MAE MSE RMSE 偏差 P95 P99",(
        [k,LABEL.get(field,field),*(m[k][field][a] for a in ("mae","mse","rmse","bias","p95","p99"))]
        for k in names for field in FIELDS))
    table(doc,"阶段 MAE收益 I O N0 N1 四量 净流量 共同流量",(
        [k,label,*(m[k+a][field]["mae"]-m[k+b][field]["mae"] for field in FIELDS)]
        for k in r["pairs"] for label,a,b in (("同步","old","A"),("双路","A","C"),("合计","old","C"))))
    doc.extend(["单片残差 e=N1−N0−I+O。Q_old 比 P 少 δI，Q_A 与 Q_C 保留 P 的投影尾差。"
        "R2 单改流入，残差变化为 Q_I−R_I。X4 按本次抬升的新增残差补偿，保留 R 既有残差。"
        f"跨片只比较同日同路相邻槽，合计 {links:,} 对。"])
    table(doc,"端点 绝对残差均值 P99 最大 严格非零 超1e−4 相邻绝对差均值 最大 超1e−4",(
        [k,a[0]/n,v["p99"],a[1],percent(a[2]/n),percent(a[3]/n),g[0]/links,g[1],percent(g[2]/links)]
        for k in names for v in [r["diagnostics"][k]] for a,g in [(v["res"],v["adjacent"])]))
    doc.extend(["负值按升至零单独诊断。低于观测按抬至 X 计，R 行即真实下界抬升。"
        "补偿按 Z 相对逐通道最大值计。幅度与误差成本均按本分量全网平均，正成本表示误差增加。"
        "诊断用的零下界不进入预测。"])
    table(doc,"端点 动作 分量 比例 平均幅度 最大幅度 MAE成本 MSE成本",(
        [k,label,STATES[j],percent(v[0]/n),v[1]/n,v[2],v[3]/n,v[4]/n] for k in names
        for field,label in (("negative","负值"),("below","低于观测"),("comp","补偿"))
        for j,v in enumerate(r["diagnostics"][k][field]) if field!="comp" or (j>=2 and ".R" in k)))


def examples(doc,r):
    doc.extend(["### 极值与反例","",
        "并列按频率、采样、日期、槽、原序道路取首。键为周期、划分、采样、日期、目标槽、道路 ID。"
        "向量为 I / O / N0 / N1。损害显示增加量，补偿成本为两项存量绝对误差增量之和。"])
    titles = dict(best="最大改善",harm="最大损害",comp="最大补偿成本",trade="入好出坏中最大流出损害",only_out="仅见出时最大流入改善")
    for name,v in sorted(r["cases"].items()):
        w,k,case = name.split(".")
        doc.extend([f"#### {w} {k} · {titles[case]} {fmt(v['value'])}","",
                    f"{key(v['key'])} · C{v['cls']} · δI / δO 为 {vec(v['delta'])} · r 为 {fmt(v['r'])}"])
        table(doc,"字段 四态",([k,vec(v[k])] for k in ("H","X","y",*STAGES)))


def proof(doc,r):
    doc.extend(["### 复核","",
        "原 AS 同源核对限 1e−10，跨批投影预测上限 2e−4，原生投影守恒限 1e−3。"
        "本次 FP64 恒等式限 1e−9。独立回读从正式 T、S、H、X 与锁按凸组合和展开的新息项复算。"
        "最大差与首个非零键均按固定顺序记录，向量分量编号从 0 开始。"])
    table(doc,"核对项 最大差 上限 最大差键 分量 首个差异键",(
        [prefix+k,f"{v['max']:.10e}",f"{v['tol']:.1e}",key(v["at"]),v["component"],key(v["first"])]
        for prefix,data in (("",r["qc"]),("回读.",r["readback"])) for k,v in sorted(data.items())))
    doc.extend([f"全量回读分层和误差均值最大差 {r['readback_stats']:.10e}。仅作背景的裸 TimeE 归档 A / C 为 "
                f"{vec(r['bare'][k] for k in ('A','C'))}，加 X4 为 {vec(r['bare'][k] for k in ('A-X4','C-X4'))}。"
                "该批参数与主方法不同，跨批差值无法单独识别 High703 的因果作用。",""])


def frequency_notes(doc,r,validation):
    doc.extend(["### 如何理解本周期的结果",""])
    p = r["pairs"]
    for w in POLICIES:
        q,b,z = [p[w+"."+k] for k in "QRZ"]
        g = z["G"]["mean"]
        daily = z["G"]["days"]
        date = DATES["test"][daily.index(min(daily))]
        lo,hi = (z["layers"]["half"][k]["gain"] for k in ("低半","高半"))
        doc.extend([f"**{w}**　R2 令流入收益变化 {b['G']['mean']-q['G']['mean']:+.10f}，"
            f"X4 再改变 {g-b['G']['mean']:+.10f}。X4 后，高半贡献 {hi:+.10f}，低半贡献 {lo:+.10f}。"
            f"其中 C3 贡献 {z['layers']['cls']['C3']['gain']:+.10f}。"
            f"测试 25 块中 {z['wins']['blocks'][0][0]} 块改善。最弱日 {date} 收益 {min(daily):+.10f}，"
            f"逐日删除后最小收益 {min(z['omissions']['days']['values']):+.10f}。"
            f"同口径验证收益 {validation['pairs'][w+'.Z']['G']['mean']:+.10f}。",""])
    z = p["FIX.Z"]
    m = r["metrics"]
    def gain(field):
        return m["FIX.ZA"][field]["mae"]-m["FIX.ZC"][field]["mae"]
    harm = r["cases"]["FIX.Z.harm"]
    doc.extend([f"FIX 加 X4 后，流出和四量 MAE 收益依次为 {gain('O'):+.10f}、{gain('four'):+.10f}，"
        f"期初、期末存量分别为 {gain('N0'):+.10f}、{gain('N1'):+.10f}。"
        f"有 {int(z['layers']['trade']['入好出坏']['n']):,} 点流入改善而流出恶化。"
        f"流入反例见 {key(harm['key'])}，真值 {fmt(harm['y'][0])}，"
        f"预测从 {fmt(harm['ZA'][0])} 变为 {fmt(harm['ZC'][0])}，绝对误差增加 {fmt(harm['value'])}。",""])


def render(review,base,plan,evidence,results):
    reports = {}
    head,story = review.strip().split("\n---\n",1)
    for f in ("all",*FREQ):
        all_f = f=="all"
        freqs = [*FREQ,"all"] if all_f else [f]
        sub = FREQ if all_f else [f]
        file = base/("REPORT.md" if all_f else f+"/FULL_REPORT.md")
        def link(name,target):
            return "["+name+"]("+os.path.relpath(target,file.parent)+")"
        r = results["test"][f]
        doc = ["# High703 与 R2 保持不变时，双路卡尔曼改变多少流入误差 · "+LABEL.get(f,f),""]
        if all_f:
            doc.extend([head,""])
        else:
            doc.extend([link("四频总报告",base/"REPORT.md"),""])
            for w in POLICIES:
                a,z = (r["pairs"][w+"."+k] for k in "RZ")
                doc.extend([f"{w} 的测试流入净收益在无下界和 X4 下分别为 {fmt(a['G']['mean'])} 与 {fmt(z['G']['mean'])}。"
                            f"无下界低半 / 高半贡献为 {vec(v['gain'] for v in a['layers']['half'].values())}。"
                            f"最差块为 {key(a['worst'][0])}，收益 {fmt(a['worst'][1])}。",""])
        doc.extend(["流入 MAE 单位为辆／路／5 分钟。G = MAE(A)−MAE(C)，正值改善。相对收益为 100G/MAE(A)%。"
                    "EQ 高半等权，FIX 高半沿用各频验证权重。C 的流入、流出增量各占 1/2。",""])
        summary(doc,results,freqs,"test")
        if all_f:
            doc.extend([" · ".join(link(v,base/v/"FULL_REPORT.md") for v in FREQ),"",story,""])
        else:
            frequency_notes(doc,r,results["validation"][f])
        doc.extend(["## 配对范围与冻结条件","",
            "宣城 3 秒仿真 independent_fcd_v1，variable_{30min,1h,2h,day}_p5_p15。周期指 5%–15% 渗透率变化周期。"
            "MSTT AllSpC2All，12 片重建末片。模型、日程、训练采样各 42。2023 年 4 月 1–21 日去掉 9 日，"
            "验证 22–25 日，测试 26–30 日。每频验证 20 块、测试 25 块，采样 42–46，槽 11–287，"
            "每块 277 × 1,406 = 389,462 点。全批验证 80 块，测试 100 块，8 项主输出共 1,440 项，全部回读。","",
            "先同日平均采样，再平均日期，最后等频。收益用逐点绝对误差差值，另核全点和。五次采样共享真值与道路，"
            "各频共享日期。这里仅有同一模型种子、同一反复查看的测试期。删项用于检查集中度，不能把日块或点当作独立训练。","",
            "T 取 AS 锚点回放的 E，S 取独立从头 High703，均使用主轮投影后四态。H 只看前 11 片。"
            "道路训练均值按原序稳定分位，C0–C3 各 421、282、281、422 路。低半保留 T，高半按同一系数混合四态。"
            "对各自 P 同时算两路 λ[H+K(X−(1−c)H)−P]。A 取流入增量，C 取均值，均同步平移进出。"
            "低半且原始流入观测为零时 R2 仅乘本路径流入。最后 X4 抬到观测并只补本次新增残差。"
            "负预测与微小增量均保留。真值只参与核验、计分和事后分层。"])
        table(doc,"周期 FIX b0 b1 c K λ 裸模型α",(
            [v,str(z["FIX"]),*map(str,z["beta"]),*(str(z[k]) for k in ("c","K","lam")),
             str(z["bare"]["alpha"])] for v in sub for z in [plan["locks"][v]]))
        table(doc,"周期 模型 主轮 运行 权重SHA-256",(
            [v,k,p["epoch"]+1,p["run"],p["sha"]] for v in sub for k,p in plan["frequencies"][v]["models"].items()))
        doc.extend(["## 验证集",""])
        summary(doc,results,freqs,"validation")
        for s in ("test","validation"):
            r = results[s][f]
            doc.extend([f"## {LABEL[s]} · {r['blocks']} 块 · 每种方法 {r['n']:,} 点",""])
            stages(doc,results,freqs,s)
            pairing(doc,r,plan["frequencies"]["30min"]["edges"])
            layers(doc,r)
            physical(doc,r)
            examples(doc,r)
            proof(doc,r)
        doc.extend(["## 原件与复现","",
            " · ".join([link("实验索引",Path("analysis/EXPERIMENT_INDEX.md")),
                link("执行和恢复",Path("analysis/mstt_observation_correction/high703_r2_ac/README.md"))]),"",
            f"批次 {BATCH}，终稿 {base.name}。初始 {plan['initial']}，功能路由只读 {plan['routing']}，"
            f"科学执行 {evidence['head']}。无新增训练、前向、拟合、搜索或 GPU 工作。"
            "联合原件位于 CPU2 输出根，回执键相对 xuancheng26/training_results_3s/registry/experiment_delivery/objects，"
            "每键下 verified.json。终稿对应回执、修复与失败阶段见实验索引。"])
        items = [evidence["input"],evidence["opening"]]
        for s in DATES:
            items.extend(evidence["points"][s][v] for v in sub)
            items.append(evidence["summaries"][s][f])
        table(doc,"原件相对路径 文件 字节 回执键 回执SHA-256",(
            [v["path"],v["files"],v["bytes"],Path(v["receipt"]).parent.name,v["sha256"]] for v in items))
        reports[str(file)] = ("\n".join(doc).rstrip("\n")+"\n").encode()
    return reports
