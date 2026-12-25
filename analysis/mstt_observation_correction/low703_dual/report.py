"""Reviewed Chinese summaries, traceable to the post-readback frequency receipts."""
from pathlib import Path

from experiment_archive import require
from ..high703_r2_ac.report import fmt, key, table, vec
from . import BASE, BATCH, DATES, FLOW, FREQ, LAYERS, POLICIES, ROUTING, SEEDS, STAGES

NAMES = {"all":"四频等权","test":"测试","validation":"验证"}
FINAL = [w+"."+k for w in POLICIES for k in ("ZC","RC")]
GROUPS = dict(half="半区",zero="R2",floor="X4",truth="流入",cross="交叉",**{"class":"道路类"})


def label(f):
    return NAMES.get(f,f)


def front(doc,results,freqs,s):
    for w in POLICIES:
        doc.append(f"### {label(s)} · {w} "+("两半各等权" if w=="EQ" else "两半沿用各频直接验证权重"))
        rows = []
        for stage in ("ZC","RC"):
            for f in freqs:
                p = results[s][f]["pairs"][w+"."+stage]
                rows.append([stage,label(f),p["two"]["mean"],p["three"]["mean"],p["G"]["mean"],
                             fmt(p["relative"])+"%","/".join(map(str,p["wins"]["blocks"]))])
        table(doc,"终点 周期 两专家 三专家 G 相对收益 胜/平/负",rows)


def effects(doc,r):
    doc.extend(["### 流入收益如何变化","",
        "P 是直接融合，QA 用流入增量同步两路，QC 用流入和流出增量的均值同步两路。"
        "R 仅将低半零观测流入乘保留比例。Z 在 R 上取四量观测下界并抵消这次抬升新增的残差。"
        "每行的两列自身降幅为上一阶段 MAE 减本阶段 MAE，G 的变化为三专家自身降幅减两专家自身降幅。"])
    rows,contrast = [],[]
    for w in POLICIES:
        p = {k:r["pairs"][w+"."+k] for k in STAGES}
        for stage in ("P","QC","RC","ZC","QA","RA","ZA"):
            v = p[stage]
            before = {"Q":"P","R":"Q"+stage[-1],"Z":"R"+stage[-1]}.get(stage[0])
            delta = [p[before][k]["mean"]-v[k]["mean"] for k in ("two","three")] if before else [None,None]
            lo = v["layers"]["half"]["低半"]
            rows.append([w,stage,v["two"]["mean"],v["three"]["mean"],v["G"]["mean"],*delta,
                         v["G"]["mean"]-p[before]["G"]["mean"] if before else None, lo["two"],lo["three"],lo["G"]])
        z = r["steps"][w]
        contrast.append([w,*z["changes"],sum(z["changes"]),z["Q_C_minus_A"],z["Z_C_minus_A"]])
    table(doc,"策略 阶段 两专家 三专家 G 二自身降幅 三自身降幅 G变化 低半二 低半三 低半G",rows)
    table(doc,"策略 G(P) 双路影响 R2影响 X4影响 合计 G(QC)−G(QA) G(ZC)−G(ZA)",contrast)
    doc.extend(["令 D=P₃−P₂。QC 的流入差依次拆为 (1−λ/2)D_I 与 −λD_O/2。"
        "从两专家 QC 开始，先加第一项，再加第二项，分别计算绝对误差下降。两项之和等于 G(QC)。"
        "该拆分依赖顺序，用于描述流出信息如何改变误差。每条路径再独立乘 r、取下界。"])
    table(doc,"策略 流入项收益 流出项追加收益 流入项平均绝对幅度 流出项平均绝对幅度",
          [[w,*r["attribution"][w]] for w in POLICIES])
    doc.append("### 四量 MAE 与平均绝对守恒残差")
    rows = []
    for w in POLICIES:
        for stage in STAGES:
            a,b = r["pairs"][w+"."+stage]["metrics"]
            for k,values in (("二",a),("三",b),("二减三",[u-v for u,v in zip(a,b,strict=True)])):
                rows.append([w,stage,k,*values])
    table(doc,"策略 阶段 专家 流入 流出 期初 期末 四量等权 绝对残差",rows)


def stability(doc,r,s):
    doc.extend(["### 配对稳定性","",
        "每格依次为两专家 / 三专家 / G。总报告按同一日期和采样先平均四频，分频报告保留对应的原始块。"
        "同日各采样共享真值。日均与采样均分别对另一维平均，标准差取五个采样均值的样本标准差。"])
    pairs = [r["pairs"][k] for k in FINAL]
    rows = []
    for j,day in enumerate(DATES[s]):
        for i,seed in enumerate(SEEDS):
            rows.append([day,seed,*[vec(p[k]["matrix"][i][j] for k in ("two","three","G")) for p in pairs]])
        rows.append([day,"日均",*[vec(p[k]["days"][j] for k in ("two","three","G")) for p in pairs]])
    for i,seed in enumerate(SEEDS):
        rows.append(["采样均",seed,*[vec(p[k]["seeds"][i] for k in ("two","three","G")) for p in pairs]])
    rows.append(["采样标准差","全部",*[vec(p[k]["sd"] for k in ("two","three","G")) for p in pairs]])
    table(doc,"日期 采样 "+" ".join(FINAL),rows)
    rows = []
    for name,p in zip(FINAL,pairs,strict=True):
        counts = ["/".join(map(str,p["wins"][k])) for k in ("blocks","sync","days","seeds")]
        extremes = [key(p[k][0])+" · "+fmt(p[k][1]) for k in ("worst","best")]
        rows.append([name,*counts,vec(p["omit"]["days"]),vec(p["omit"].get("frequency",["—"])),*extremes])
    table(doc,"策略 全部块 同步块 按日 按采样 删日范围 删频范围 最差原块及G 最佳原块及G",rows)


def layers(doc,r):
    doc.extend(["### 低半收益分解","",
        "各维度分别切分低半，同一维度内互斥。贡献以全网全部点为分母，每个维度的贡献之和均为该阶段全网 G。"
        "半区另列高半。按原始 X_I=0 标记 R2 触发，r=1 仍算触发。X4 按各自流入是否被抬升分四种，"
        "P、QC、RC、ZC 共用 RC 的标志。真零指 y_I=0，漏观有量指 X_I=0 且 y_I>0，观测正指 X_I>0。"])
    for w in POLICIES:
        doc.append("#### "+w)
        rows = []
        for stage in ("P","QC","RC","ZC"):
            p = r["pairs"][w+"."+stage]
            for g,names in LAYERS.items():
                for name in names:
                    v = p["layers"][g][name]
                    rows.append([stage,GROUPS[g],name,v["n"],v["two"],v["three"],v["G"],v["contribution"]])
        table(doc,"阶段 维度 分层 点数 两专家 三专家 层内G 全网贡献",rows)


def cases(doc,r):
    doc.extend(["### 最大改善与恶化的逐点回查","",
        "键顺序为频率、划分、采样、日期、目标槽、字符串道路 ID。输入输出顺序为 I、O、N0、N1，增量为 δI、δO。"
        "并列取频率、采样、日期、槽和原路序最前者。"])
    for name in FINAL:
        for tag,title in (("best","改善"),("worst","恶化")):
            case = r["cases"][name+"."+tag]
            doc.extend([f"#### {name} · 最大{title}","",
                f'{key(case["key"])} · C{case["cls"]} · r={fmt(case["r"])} · G={fmt(case["gain"])}'])
            table(doc,"X y T S L H",[[vec(case["inputs"][k]) for k in ("X","y","T","S","L","H")]])
            table(doc,"阶段 两专家 三专家",[[k,*[vec(v[k]) for v in case["paths"]]] for k in ("delta",*STAGES)])


def checks(doc,r):
    doc.extend(["### 对账与回读","",
        f'本页 {len(r["keys"])} 个共享日块，每种方法 {r["n"]:,} 点。ZC 终值 {r["outputs"]} 份、配对 {r["comparisons"]} 组。'
        f'七阶段高半四量逐点相同，低半流入收益折半与全网收益闭合。C0 零观测流入经 R2 后均为 0。'
        f'恒等式最大误差 {r["identity"]:.4g}，独立重建最大误差 {r["readback"]:.4g}，分层与计分最大误差 {r["recount"]:.4g}。'
        f'父批两专家七阶段逐点对账相同，Flow12 的 S、LS 逐块 P 和 QA 流入 MAE 最大差 {r["flow"]:.4g}。'
        "同实现容差 1e−10，跨来源预测容差 2e−4、指标容差 2e−5。"])
    rows = []
    for k,v in r["source"].items():
        rows.append([k,v["count"],v["different"],v["above_1e_10"],v["above_1e_6"],
                     f'{v["total"]/v["count"]:.4g}',f'{v["peak"]:.4g}',key(v["first"])])
    table(doc,"对齐对象 标量数 非零 逾1e−10 逾1e−6 平均绝对差 最大绝对差 首个不一致键",rows)
    rows = []
    for name,value in r["controls"].items():
        if name.endswith(".display"):
            w,stage,arm,_ = name.split(".")
            rows.append([w,stage,"二" if arm=="two" else "三",value,r["pairs"][w+"."+stage][arm]["mean"]])
    if rows:
        table(doc,"策略 阶段 专家 历史显示值 本次复算",rows)


def provenance(doc,freqs,plan,evidence,generation):
    doc.extend(["## 来源和复核入口","",
        "宣城 3 秒信号，independent_fcd_v1，variable_周期_p5_p15，MSTT AllSpC2All。12 片重建末片。"
        "模型、训练采样和日程种子均为 42。训练期 2023 年 4 月 1–21 日剔除 9 日，验证 22–25 日，测试 26–30 日。"
        "评估采样 42–46，目标槽 11–287。按训练均值稳定排序的四类依次有 421、282、281、422 路，同值保留原序。","",
        "两专家低半只用 T，三专家低半用 T+w(L−T)。高半都用 T+w(S−T)。EQ 的 w 为 0.5，FIX 从对应验证锁取完整精度。"
        "T 为锚点 E，S 为独立 High703，L 为独立 Low703，均取投影后四量。历史先验 H 仅看前 11 片，独立列示。"
        "两条增量各为 λ[H+K(X−(1−c)H)−P]，每个配置独立计算。"
        "R2 后的原有残差保留，X4 只补偿本次下界新增残差。没有重训、前向、拟合、搜参或 GPU 作业。"])
    rows,pins = [],[]
    for f in freqs:
        v = plan["locks"][f]
        rows.append([f,*[str(v[k]) for k in ("FIX","low_fixed","c","K","lam")],*map(str,v["beta"])])
        for k,role in (("E0","T"),("S","S"),("L","L"),("H","先验 H")):
            p = plan["frequencies"][f]["models"][k]
            pins.append([f,role,p["experiment"],p["run"],p["epoch"]+1,p["sha"]])
    table(doc,"频率 aH aL c K λ r(C0) r(C1)",rows)
    table(doc,"频率 角色 实验号 run 主轮 主权重SHA-256",pins)
    doc.extend([f'观测矫正父批提交 {BASE}，训练与回放来源为功能路由提交 {ROUTING} 的 Flow12 批次 {FLOW}。'
        "30min 单路 RA、ZA 只核对历史独立专家流入。所有新数值均逐点复算。","",
        f'本批 {BATCH}，执行提交 {evidence["head"]}，报告代次 {generation}。'
        "输入清单含训练路径及各代回执，阶段清单在 CPU2 输出根的 registry/experiment_delivery/objects 下。"
        "复核、异常与恢复记录随终稿保存在 execution 目录。","",
        "以下路径相对 CPU2 输出根。终稿回执由实验索引定位。"])
    refs = [("父批",plan["ac"]["review"]),("输入",evidence["input"]),("开放测试",evidence["opening"])]
    for s in DATES:
        refs.extend([(label(s)+" "+f,evidence["points"][s][f]) for f in freqs])
        refs.append((label(s)+"汇总",evidence["summaries"][s]["all" if len(freqs)>1 else freqs[0]]))
    table(doc,"阶段 原件 回执",[[k,v["path"],v["receipt"]] for k,v in refs])


def render(review,base,plan,evidence,results):
    lead,discussion = review.strip().split("\n---\n")
    reports = {}
    for f in ("all",*FREQ):
        joint = f=="all"
        freqs = FREQ if joint else [f]
        rows = [*freqs,"all"] if joint else freqs
        file = base/("REPORT.md" if joint else f+"/FULL_REPORT.md")
        pair = results["test"][f]["pairs"]
        if joint:
            links = " · ".join(f"[{v}]({v}/FULL_REPORT.md)" for v in FREQ)
            answer = lead
        else:
            links = "[四频总报告](../REPORT.md)"
            answer = " ".join(f'{w} 的 ZC 全网收益为 {fmt(pair[w+".ZC"]["G"]["mean"])}，'
                f'低半自身收益为 {fmt(pair[w+".ZC"]["layers"]["half"]["低半"]["G"])}，'
                f'最差日块收益为 {fmt(pair[w+".ZC"]["worst"][1])}。' for w in POLICIES)
        doc = [f"# 双路卡尔曼加入独立 Low703 的净收益 · {label(f)}","",answer,"",
               "全网流入 MAE 单位为辆／路／5 分钟。G=两专家−三专家，正值改善，相对收益为 100G/两专家 MAE。"
               "ZC 含 R2 与 X4，RC 只含 R2。按日内五次采样、日期、频率依次等权。胜平负按原始配对日块，1e−10 以内计平。",""]
        front(doc,results,rows,"test")
        doc.extend([links,""])
        if joint:
            doc.extend(["## 如何解读净收益","",discussion,""])
        else:
            for w in POLICIES:
                p = pair[w+".ZC"]
                costs = p["layers"]["truth"]
                doc.extend([f'{w} 从 P、QC、RC 到 ZC 的 G 为 '+vec(pair[w+"."+k]["G"]["mean"] for k in ("P","QC","RC","ZC"))+
                    "。真零、漏观有量、观测正三组的终值贡献依次为 "+vec(costs[k]["contribution"] for k in LAYERS["truth"])+
                    "。删日均值范围为 "+vec(p["omit"]["days"])+"。",""])
        for s in ("test","validation"):
            r = results[s][f]
            doc.extend(["## "+label(s)+"明细",""])
            if s=="validation":
                front(doc,results,rows,s)
            effects(doc,r)
            stability(doc,r,s)
            layers(doc,r)
            checks(doc,r)
            cases(doc,r)
        provenance(doc,freqs,plan,evidence,base.name)
        doc.extend(["本结论限于当前独立主轮、5%–15% 区间和已封存系数。五个测试日不足以说明其他月份或学习式路由的表现。"])
        reports[str(file)] = ("\n".join(doc).rstrip()+"\n").encode("utf-8")
    require(len(reports)==5 and all(Path(k).is_relative_to(base) for k in reports),base)
    return reports
