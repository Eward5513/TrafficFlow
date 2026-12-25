"""Render the reviewed interpretation and the exact tables together, with no Git side effects."""
from pathlib import Path
from experiment_archive import read
import data_root as dr
from . import BATCH, DATES, DIRECTIONS, FREQ, MAIN, NAME, OLD, PROJECT, SEEDS, STATES
from .science import LABELS, METRICS, MOVES, RESULT


def num(x):
    if x is None:
        return "NA"
    if isinstance(x,(list,tuple)):
        return " / ".join(map(num,x))
    if isinstance(x,float):
        return f"{x:.4e}" if 0<abs(x)<.00001 else f"{x:.7f}"
    return str(x)


def pct(x):
    return "NA" if x is None else f"{100*x:.5f}%"


def table(doc, columns, rows):
    doc.extend(["","| "+" | ".join(columns.split())+" |","|"+"---|"*len(columns.split())])
    for row in rows:
        doc.append("| "+" | ".join(map(num,row))+" |")
    doc.append("")


def model_tables(doc, panel, details):
    models = panel["models"]
    doc += ["### 读出和四向分解","",
            "R 为头部，Q 为同头 FP32 均分，U 为原生。流量按每 5 分钟计，存量按片边界计，MAE 用辆，MSE 用辆²。"
            "残差列给绝对均值与平方均值。P3 即 30min E0。MAE、MSE 两行专指 D128 的两种训练损失。"]
    table(doc,"组 读出 流入MAE 四态MSE 流入RMSE 流出MAE 期初MAE 期末MAE 四态MAE 残差绝对均值 残差平方均值",
          [(a,v,*[m["mean"][v+"."+k] for k in ("I","mse","rmse","O","N0","N1","four","r","r2")])
           for a,m in models.items() for v in "RQU"])
    doc += ["各行列出四态 MSE 贡献、能量占比、流入 MAE 带符号分摊、真值逐项消除的流入收益。"
            "法向、流量共同、存量共同、同步变化依次记为法、流、存、变。占比按全部点的平方和相除。"
            "括号内为等频均值。真值消除量不可相加，也不能直接部署。"]
    table(doc,"组 阶段 方向 平方和分子 总平方和 MSE贡献 占比 流入分摊 四态分摊 消除流入收益 系数均值 绝对均值",
          [(a,v,label,m["sums"][k+".energy"],m["derived"][v+".energy"],m["mean"][k+".mse"],
            pct(m["derived"][k+".share"])+(" ("+pct(m["derived"][k+".equal"])+")" if not details else ""),
            *[m["mean"][k+"."+field] for field in ("I","four","remove","c","abs")])
           for a,m in models.items() for v in ("R","U") for d,label in zip(DIRECTIONS,"法流存变") for k in [v+"."+d]])
    doc += ["### 候选减参考，负值表示改善","",
            "三项依次为头部差、均分相对头部的增量差、原生相对均分的增量差。末四列分解头部差。"
            "P0 保留恒等读出。其 Q 是离线反事实，Q 到 U 只表示撤销均分。"]
    table(doc,"配对 指标 ΔR Δ(Q−R) Δ(U−Q) ΔU 法 流 存 变",
          [(pair,k,val["R"],val["Q_R"],val["U_Q"],val["U"],*val["directions"])
           for pair,rows in panel["contrasts"].items() for k in ("I","four","mse") for val in [rows[k]]])
    doc += ["I 为流入 MAE，four 为四态 MAE，mse 为四态 MSE。以下给 U 的同向数、范围及逐日留一翻转数。"
            "采样依次为 42–46，日期按日历升序。四频表在每个相同采样及日期内先合并频率。"]
    table(doc,"配对 指标 采样同向/5 采样范围 日期同向 日期范围 采样×日同向 联合范围 留一范围 翻转",
          [(pair,k,d["seeds"]["same"],[d["seeds"][x] for x in ("low","high")],d["days"]["same"],
            [d["days"][x] for x in ("low","high")],d["matrix"]["same"],[d["matrix"][x] for x in ("low","high")],
            [d["loo"][x] for x in ("low","high")],d["loo"]["flip"])
           for pair,rows in panel["contrasts"].items() for k in ("I","four","mse") for d in [rows["U."+k]]])
    if details:
        table(doc,"组 读出 流入均值 采样SD 逐采样流入 逐日流入",
              [(a,v,p["mean"],p["sd"],p["seeds"],p["days"]) for a,c in panel["panels"].items()
               for v in "RQU" for p in [c[v+".I"]]])
    doc += ["### 同头修正，正值表示改善","",
            "RQ、QU、RU 表示从首字母到末字母。净收益为修正前误差减修正后误差，正收益和损害为总量，"
            "改善、持平、恶化按未舍入逐点损失判定。I2、O2、N02、N12 分别是四个通道的平方误差。"]
    table(doc,"组 步骤 指标 平均净收益 正收益和 损害绝对和 改善 持平 恶化",
          [(a,v,k,m["mean"][pre+"net"],m["sums"][pre+"benefit"],m["sums"][pre+"damage"],
            *[pct(m["mean"][pre+t]) for t in ("better","tie","worse")])
           for a,m in models.items() if details or a=="E0" for v in ("RQ","QU","RU")
           for k in METRICS for pre in [v+"."+k+"."]])
    doc += ["几何使用 FP64 理想均分 Q*。方向项减位移代价等于平面净收益，和实际法向收益相加得到 RU 四态 MSE 收益。"
            "末三列是平面内三个方向的净贡献。"]
    table(doc,"组 法向收益 方向项 位移代价 平面净收益 净收益 流 存 变",
          [(a,*[m["mean"]["geometry."+k] for k in ("normal","alignment","cost","plane","net")],
            *[m["mean"]["move."+d+".mse"] for d in DIRECTIONS[1:]]) for a,m in models.items()])
    e=models["E0"]
    m,s=e["mean"],e["sums"]
    doc += ["### E0 的冲突与抵消","",
            "流入与四态相反变化的发生率、对全量流入 MAE 和四态误差的净贡献。"]
    table(doc,"步骤 四态指标 流入/四态 频率 流入贡献 四态贡献",
          [(v,k,label,pct(m[pre+"n"]),m[pre+"I"],m[pre+"joint"]) for v in ("RQ","QU","RU")
           for k in ("four","mse") for label in ("better_worse","worse_better")
           for pre in [f"{v}.trade.{k}.{label}."]])
    table(doc,"阶段 通道对 符号 点数 比例 流入绝对误差份额 通道对绝对误差份额",
          [(v,pair,label,int(s[pre+"n"]),pct(m[pre+"n"]),pct(e["derived"][pre+"I_share"]),
            pct(e["derived"][pre+"pair_share"])) for v in ("R","U") for pair in ("IO","stock")
           for t,label in zip(LABELS,("同正","同负","异号","至少一个零")) for pre in [f"{v}.sign.{pair}.{t}."]])
    if details:
        doc += ["t 为 U−Q* 去掉法向舍入后的位移。按初始系数与移动方向分组，列出平方误差损益。"
                "越过真值仍可能改善，朝真值移动超过两倍起始误差才恶化。"]
        table(doc,"方向 t均值 绝对均值 对齐收益 位移代价 净贡献",
              [(d,*[m[f"move.{d}.{k}"] for k in ("t","abs","alignment","cost","mse")]) for d in DIRECTIONS[1:]])
        table(doc,"方向 修正 恶化数 持平数 改善数 四态MSE贡献",
              [(d,label,*[int(s[f"move.{d}.{k}_{g}.n"]) for g in RESULT],
                sum(m[f"move.{d}.{k}_{g}.gain"] for g in RESULT)) for d in DIRECTIONS[1:]
               for k,label in zip(MOVES,("不动","起始零且不动","起始零且移动","远离","趋近","到达","越过"))])
    doc += ["### E0 的真值理论界与边界诊断","",
            "固定 z，权重取非负闭单纯形。流入最优值是标签到两端 zᵢ、zᵢ+r 的闭区间距离。"
            "四态总绝对位移为 |r|，至多节省这么多绝对误差。沿正确方向的容量为 max(0,sign(r)·aᵢ·eᵢ)，"
            "和至少为 |r|，逐项分完预算且不越真值可达下界。流入与联合分别优化，不另施加下界。"]
    table(doc,"指标 R U 真值下界 R至界 U至界 实际R至U",
          [(k,m["R."+k],m["U."+k],*[m[f"oracle.{k}.{t}"] for t in ("limit","R_gap","U_gap","actual")])
           for k in ("I","four")])
    table(doc,"流入可达性 点数 比例 对原生流入MAE贡献 对RU贡献",
          [(label,int(s[pre+"n"]),pct(m[pre+"n"]),m[pre+"I"],m[pre+"gain"])
           for k,label in zip(("reverse","beyond","hit","zero"),("反向","同向超出","可达","零残差")) for pre in ["reach."+k+"."]])
    doc += ["低于 x 的后两行按流入是否为负互斥拆分。缺口列均相对本行阈值，误差总量按该通道累计。"]
    table(doc,"读出 条件 点数 比例 条件平均缺口 全量平均缺口 绝对误差和 误差份额",
          [(v,label,int(s[pre+"n"]),pct(m[pre+"n"]),e["derived"][pre+"conditional"],m[pre+"gap"],
            s[pre+"error"],pct(e["derived"][pre+"error_share"])) for v in "RQU" for key,label in
           ([(f"negative.{k}",k+"<0") for k in STATES]+[("below_x","I<x"),("below_x_negative","I<0至x"),
            ("below_x_nonnegative","0≤I<x")]) for pre in [v+"."+key+"."]])
    table(doc,"只抬流入至x MAE降幅 原残差绝对均值 新残差绝对均值 新超1e−4点数",
          [(v,m[v+".below_x.gap"],m[v+".r"],m[v+".lift_residual"],int(s[v+".lift_over"])) for v in "RQU"])
    doc += ["### 固定 E0 掩码的两个独立分层","",
            "r 按 E0 绝对残差分档，非零档左开右闭。y 是真实流入。各方向为 R 四态 MSE 贡献。"
            "层内收益和全量贡献均按流入 R 减 U。空层指标为 NA。"]
    table(doc,"组 分层 上界或范围 点数 R流入 U流入 R误差份额 法向占比 流 存 变 层内收益 全量贡献",
          [(a,k,label,g["n"],c["R"],c["U"],pct(g["I_share"]),pct(g["normal_share"]),c["flow"],c["stock"],
            c["change"],c["I_gain"],g["contribution"]["I_gain"]) for a in (MAIN if details else ("E0",))
           for k,labels in (("r",("0","1e−4","1e−3","0.01","0.1","1",">1")),("y",("0","1–4","5–19","≥20")))
           for label,g in zip(labels,models[a]["strata"][k]) for c in [g["conditional"]]])
    doc += ["在 |r|≤0.01 的同号与异号点中，分别最大化两项流量绝对误差的较小者，平局按频率、采样、日期、槽和道路原序取首点。"
            "下列按 I、O、N0、N1 排列，p 即 U。"]
    for label,case in e["examples"].items():
        p=case["point"]
        doc.append(f"- {label} · E0 {p['split']} {p['frequency']} 采样 {p['seed']} {p['date']} 槽 {p['slot']} "
                   f"道路 `{p['road']}`，x={p['x']}，z={p['z']}，y={p['y']}，r={p['r']}，w={p['w']}，p={p['native']}。")
    doc += ["","### 最大偏差与原生权重范围",""]
    table(doc,"组 最小/最大权重 权重和 回放 原生残差 FP64代数 能量重构 收益恒等式",
          [(a,q.get("range","NA"),*[q[k]["max"] if k in q else "NA" for k in
            ("weight","replay","native","algebra","R.energy","gain_identity")]) for a,v in models.items() for q in [v["qc"]]])
    if details:
        table(doc,"检查 组 偏差 采样 日期 槽 道路",
              [(k,q["group"],q["max"],q["seed"],q["date"],q["slot"],q["road"]) for k in e["qc"] if k!="range"
               for q in [max((v["qc"][k] for v in models.values() if k in v["qc"]),key=lambda v:v["max"])]])


def render(review,path,plan,evidence,results,parents):
    base=Path("analysis")/NAME/"report/cpu2"/BATCH/path.name
    reports={}
    common=["","## 口径与复核","",
        "宣城 3 秒 independent_fcd_v1，variable_〈频率〉_p5_p15，AllSpC2All，12 片重建末片。"
        "验证 4 月 22–25 日，测试 26–30 日。每天 277 槽 × 1,406 路，保留零标签、尾批、负值与微小残差。"
        "模型和训练采样 42，验证测试采样 42–46。按五采样验证原生流入 MAE 选最小，平局取早。"
        "每频全点算 RMSE 再跨频等权，其他主指标先采样等权再频率等权。未用测试选参。",
        "", "法向为 (−1,1,−1,1)/2，流、存分别是两项同向的单位向量，变为 (1,−1,−1,1)/2。"
        "各方向系数是误差在单位向量上的内积。四态 MSE 分摊为系数平方均值除以四。"
        "流入分摊为流入误差符号乘该方向的流入分量再取均值，零取零，负值表示抵消。"
        "方向真值消除收益按消除前后绝对误差之差算。二阶矩含偏差，另存总体协方差和精确尾分位。",
        "", "权重和、FP32 回放与原生残差、FP64 代数的容差依次为 1e−6、1e−4、1e−9。"
        "几何另加 2e−13 倍点能量。P0 无原生守恒要求。各采样、日期与单元差异见 summary.json 的 panels 和 contrasts。"
        "五次采样共享训练，道路点也有关联，胜负与留一只描述稳定性。",
        "", "在 CPU2 已配置环境和指定工作树按[实现说明](../../../../conservation_error/README.md)执行。"
        "原件相对 TRAFFICFLOW_OUTPUT_ROOT，清单逐文件记录字节和 SHA-256。旧 D128 的 epoch 按零起点存档，表中均加一。",
        "", "```bash",'export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"',
        f"export TRAFFICFLOW_BATCH_ID={BATCH}",
        "python -B -u -m analysis.mstt_observation_correction.conservation_error.controller --run",
        'python -B -u -m analysis.mstt_observation_correction.conservation_error.controller --review "$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID/review.md"',
        "```","",f"实现 `{evidence['head']}`，证据基线 `{plan['anchor']}`。"]
    for f,panels in results.items():
        details=f!="all"
        if details:
            doc=[f"# {f} 守恒投影误差分解","",f"[总报告](../REPORT.md) · {BATCH} · {path.name}",""]
            name=base/f/"FULL_REPORT.md"
        else:
            doc=[review.strip(),""," · ".join(f"[{freq}](./{freq}/FULL_REPORT.md)" for freq in FREQ),
                 "",f"有效代次 `{path.name}`，见[实验索引](../../../../../EXPERIMENT_INDEX.md)。"]
            name=base/"REPORT.md"
        doc.extend(common if not details else [line.replace("../../../../conservation_error","../../../../../conservation_error") for line in common])
        pin=evidence["summaries"][f]
        doc += ["",f"复用清单 `{evidence['input']['path']}/inputs.json`，回执 `{evidence['input']['receipt']}`。",
                "",f"本表原件 `{pin['path']}`，回执 `{pin['receipt']}`。"]
        if details:
            info=plan["frequencies"][f]
            check=read(dr.output_root()/pin["path"]/"reconciliation.json")
            doc += ["","## 逐运行来源与核验","",
                    "每组验证 7,789,240、测试 9,736,550 点。训练路径、检查点 SHA 和父回执在 inputs.json。"
                    "历史两组没有独立预测身份侧车，依据正式运行目录、元数据、历史选轮、同键真值和五采样指标验收。"]
            table(doc,"组 运行 展示轮 主权重SHA-256 逐点代次",[(a,p["run"],p["epoch"]+1,p["sha"],
                  Path(parents[f][a]["path"]).name) for a,p in info["models"].items()])
            table(doc,"来源容差 最大偏差键 新值 来源值 有符号偏差",
                  [(v["atol"],v["key"],v["new"],v["source"],v["delta"]) for v in check["worst"].values()])
            doc.append(f"共核对 {len(check['checks'])} 项。原表按末位半单位对账，未舍入值见 reconciliation.json。")
            tails=read(dr.output_root()/pin["path"]/"tails.json")
        for split,title in (("test","测试"),("validation","验证")):
            doc += ["",f"## {title} · 每组 {panels[split]['models']['E0']['n']:,} 点",""]
            model_tables(doc,panels[split],details)
            if details:
                table(doc,"组 方向 有符号P01/P05/P50/P95/P99/P99.9 绝对P01/P05/P50/P95/P99/P99.9",
                      [(a,k,x["signed"],x["absolute"]) for a,v in tails["values"][split].items() for k,x in v.items()])
        reports[str(name)]=("\n".join(doc).strip()+"\n").encode()
    return reports
