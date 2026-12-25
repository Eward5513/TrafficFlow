"""Generate reviewed Chinese narratives from the sealed, paired reductions."""
from datetime import datetime, timezone

import data_root as dr
from experiment_archive import read
from ..kalman_io_bounds.report import table
from . import ARMS, BATCH, DATES, FOCUS, FREQ, GROUPS, MODES, PAIRS, SEEDS, STATES
from .reduce import ratio
from .science import CELLS, MOVES, PARTS, STRATA


def num(v):
    if v is None:
        return "NA"
    return f"{v:.9e}" if 0 < abs(v) < 1e-7 else f"{v:.10f}"


def pct(v):
    return "NA" if v is None else f"{v*100:.8f}%"


def vec(v,fmt=num):
    return " / ".join(fmt(i) for i in v)


def utc(time):
    return datetime.fromtimestamp(time,timezone.utc).isoformat()


def gain(cell):
    return num(cell["gain"])+" ("+pct(cell["relative"])+")"


def leading(doc,results,locks,freqs):
    doc.extend(["## 流入 MAE 与同口径收益", "",
                "每格收益为参考减候选，正值改善，括号是相对参考降幅。单位为辆/5 分钟。"
                +("末行 λ 仅列分频参数均值，未用它评分。" if "all" in freqs else ""), ""])
    for s,label in (("test","测试"),("validation","验证")):
        for mode in MODES:
            doc.extend(["### "+label+(" · X4" if mode else " · 无下界"),""])
            rows = []
            for f in freqs:
                result = results[f][s]
                w = locks[f]["D"]["weight"] if f!="all" else sum(v["D"]["weight"] for v in locks.values())/4
                rows.append(["四频等权" if f=="all" else f,num(w),
                             *[num(result["mean"][k+mode+".I"]) for k in GROUPS],
                             *[gain(result["contrasts"][k+mode]["I"]) for k in ("AC","AD","AE","DE")]])
            table(doc,"周期 λ A B C D E A→C A→D A→E D→E",rows)


def method(doc,locks,freqs):
    doc.extend(["## 设计与验证锁", "",
        "宣城 3 秒 independent_fcd_v1，variable_周期_p5_p15，观测键 p5_p15。周期指渗透率波动周期。"
        "MSTT AllSpC2All 用 12 片重建末片。模型、训练采样及日程种子各 42。"
        "验证为 2023 年 4 月 22–25 日，测试为 26–30 日。采样 42–46，每天槽 11–287，1,406 条原序道路。"
        "每频验证 7,789,240 点，测试 9,736,550 点。保留零、负预测、微小增量和全部道路。", "",
        "U 是 TimeE E0 主轮投影后四态，H 为只读前 11 片的先验主轮，X 是同窗末片 x_raw 前四项。"
        "两路均按 u=H−U，v=X−pH，δ=αu+βv。p=1−c 来自训练采样 42 的总量，β=αK。"
        "A 直接用归档 F 及 δI=F−U_I，B 用流出 δO，C 各半，D 用 δI+λd，d=δO−δI。"
        "E 为 aI uI+bI vI+aO uO+bO vO。每组从 U 起算，两个流量同步加这一个有符号增量，存量保持。", "",
        "每频只最小化未加下界的验证流入 MAE。D 在非零 d 上按 −eA/d、权重绝对 d 求中位区间，裁到 [0,1]，"
        "取最左端。全零时取 0。零差点仍进目标。eA=F−y_I。右导数在零残差处取绝对 d。"
        "E 的约束为 aI、aO 非负且和不超过 1，各路 0≤b≤8a。D 映入四维系数作为起点。"
        "全量 FP64 误差符号给出仿射下界，HiGHS 双单纯形求小主问题。取非负归一对偶组合在五个顶点的最小值，"
        "再扣 5e−11 数值余量。按目标再按系数字典序保留已访问的最佳可行点。"
        "重新分块核算目标，gap 要求 ≤1e−9。约束余量次序为 aI、aO、1−aI−aO、bI、8aI−bI、bO、8aO−bO。", ""])
    for f in freqs:
        lock = locks[f]
        c,d,e = [lock[k] for k in ("constants","D","E")]
        doc.extend([f"### {f} 的两个解","",
                    f"c={c['c']}，p={c['p']}，α={c['alpha']}，β={c['beta']}。D 最优区间 {d['interval']}，"
                    f"λ={d['weight']}，零差 {d['zero']:,} 点，唯一解{'是' if d['identifiable'] else '否'}。", ""])
        table(doc,"D位置 λ 流入MAE 左斜率 右斜率 回代最大差",(
            [label,num(t["t"]),num(t["loss"]),num(t["left"]),num(t["right"]),num(t.get("max_replay"))]
            for label,t in zip(("A","C","B","区间左","区间右"),d["fixed"]+d["endpoints"])))
        doc.extend([f"E 的 aI / bI / aO / bO 为 {vec(e['q'])}。历史权重和 {num(e['total'])}，"
            f"流出份额 {pct(e['out_share'])}，K 入 / 出为 {vec(e['K'])}。约束余量 {vec(e['slack'])}。"
            f"迭代 {e['iterations']} 次，上界 {e['upper']}，下界 {e['lower']}，gap {num(e['gap'])}。"
            f"列归一化设计矩阵条件数 {num(lock['condition'])}。相关特征可相互替代，目标精度不保证系数唯一或跨日稳定。"
            f"独立复算 A 至 E 为 {vec(lock['checked'][a] for a in GROUPS)}。封存于 {utc(lock['timestamp'])}。",""])
    doc.extend(["四频全部封存后开放测试。无下界 P 经 B0=max(P,X)，ρ=r(B0−P)，r=N1−N0−I+O。"
                "ρ 正补期初，负补期末，X4 只抵消抬升新增的残差。每组单独做一次。"
                "四态为 I、O、N0、N1，依次是流入、流出、期初、期末。流量用辆/5 分钟，存量用辆，平方指标用对应单位平方。"
                "M=(I+O)/2。每频五采样等权，再四频等权，RMSE 每频合并 MSE 开方后再等权。"
                "分位数、Pearson、协方差、分层和点数按所列范围合并点计算。标准差用总体口径，采样间另用样本标准差。"
                "常量相关、空层或零分母记 NA。五个采样共享交通真值与模型，无法当作独立训练或逐点独立显著性试验。",""])


def results_table(doc,r):
    m,p,t = r["mean"],r["panels"],r["tails"]
    doc.extend(["### 全点指标","",f"共 {r['n']:,} 点。向量顺序 I / O / N0 / N1。偏差是预测减真值。",""])
    table(doc,"输出 四项MAE 四项RMSE 四项偏差 四态MAE 四态MSE M的MAE",(
        [a,vec(m[a+"."+k] for k in STATES),vec(p[a][k+"rmse"]["mean"] for k in STATES),
         vec(m[a+".bias."+k] for k in STATES),*[num(m[a+"."+k]) for k in ("four","mse","M")]] for a in ("U",*ARMS)))
    table(doc,"输出 严格负值率 低于观测率 绝对残差均值/P99/最大 超1e−4率",(
        [a,*[vec((m[a+"."+field+"."+k] for k in STATES),pct) for field in ("negative","below")],
         vec([m[a+".r"],t[a+".r"]["p99"],t[a+".r"]["max"]]),pct(m[a+".over"])] for a in ("U",*ARMS)))
    doc.extend(["X4 先抬升后补偿。下表各幅度按全体点数平均，补偿代价为补后相对仅抬升的 MAE 增加量。"
                "末列是相对本组无下界的期末 MAE 增加量。",""])
    table(doc,"组 任一抬升率 四项抬升率 四项抬升量 补期初/末率 补期初/末量 补偿代价N0/N1 期末净代价",(
        [a,pct(m[a+".active"]),*[vec((m[a+"."+field+"."+k] for k in keys),fmt) for keys in
             (STATES,("start","end")) for field,fmt in (("rate",pct),("lift",num))],
         vec(m[a+".comp."+k] for k in STATES[2:]),num(m[a+".N1"]-m[a[0]+".N1"])] for a in ARMS if a.endswith("-X4")))
    doc.extend(["对同一组逐点核 X4 的两项流量绝对误差和四态等权绝对误差均不增加。"
                "以下按通道绝对误差变化取平均，严格大于零含 FP64 尾差。单独的存量误差及平方误差没有此保证。",""])
    table(doc,"组 四态严格增加数 最大增加量 超1e−9数 最大守恒变化",(
        [a,int(r["sums"][a+".worse_strict"]),num(v["max"]),v["over"],num(r["qc"][a+".balance"]["max"])]
        for a in ARMS if a.endswith("-X4") for v in [r["qc"][a+".four"]]))
    doc.extend(["### 配对收益","", "U→A 单列为原修正收益。标 X4 的两端均用同一规则。",""])
    table(doc,"对照 流入及相对收益 流出及相对收益 N0 N1 四态MAE 四态MSE M的MAE",(
        [pair[0]+pair[2:]+"→"+pair[1:],gain(v["I"]),gain(v["O"]),*[num(v[k]["gain"]) for k in ("N0","N1","four","mse","M")]]
        for pair in ("UA",*(k+mode for mode in MODES for k in PAIRS)) for v in (r["contrasts"][pair],)))
    table(doc,"X4收益减原收益 I O N0 N1 四态",(
        [k,*[num(v[j]) for j in (*STATES,"four")]] for k,v in r["interaction"].items()))


def stability(doc,r,s):
    doc.extend(["### 采样日配对","", "日期依次为 "+"、".join(DATES[s])+"。合并表先跨频平均同一采样日。"
        "留一日只重算均值。最小块列为最差收益及采样、日期。胜平负按未舍入值严格计数。",""])
    table(doc,"组 流入五采样MAE 样本标准差",([a,vec(v["seeds"]),num(v["sd"])]
        for a in ("U",*ARMS) for v in [r["panels"][a]["I"]]))
    rows = []
    for k in ("UA",*(pair+mode for mode in MODES for pair in PAIRS)):
        v = r["contrasts"][k]["I"]
        a = v["matrix"]
        worst = min((x,seed,date) for seed,row in zip(SEEDS,a["values"]) for date,x in zip(DATES[s],row))
        rows.append([k,vec((a[k] for k in ("wins","ties","losses")),str),
                     vec(v["seeds"]["values"]),vec(v["days"]["values"]),
                     f"{num(worst[0])} · {worst[1]} · {worst[2]}",vec([v["loo"]["low"],v["loo"]["high"]])])
    table(doc,"对照 胜/平/负 采样42至46 逐日 最小块 留一日范围",rows)
    table(doc,"对照 采样 各日期流入收益 各日期流出收益",(
        [pair+mode,seed,*[vec(r["contrasts"][pair+mode][k]["matrix"]["values"][i]) for k in ("I","O")]]
        for mode in MODES for pair in FOCUS for i,seed in enumerate(SEEDS)))


def signal(doc,r):
    m,v,t = r["mean"],r["signals"],r["tails"]
    doc.extend(["### 两路分歧与所需修正","",
        "D_U、D_H、D_X 各取 I−O。g=D_U−D_H，s=pD_H−D_X，故 uO−uI=g，vO−vI=s，d=αg+βs。"
        "X 守恒时 D_X 也是观测存量变化。下表差异取净流量减存量变化的绝对值。",""])
    table(doc,"对象 差异均值 最大值 超1e−4率",([a,num(m[a+".stock_gap"]),num(t[a+".stock_gap"]["max"]),
                                             pct(m[a+".stock_over"])] for a in ("U","H","X")))
    table(doc,"变量对 Pearson 均值 标准差 绝对均值 总体协方差",(
        [label,num(b["corr"]),vec([b["x"],b["y"]]),vec([b["sx"],b["sy"]]),vec([b["ax"],b["ay"]]),num(b["cov"])]
        for key,label in zip(("Uerr","Aerr","delta","needed","net","features_hist","features_obs"),
        ("U进出误差","A进出误差","δI与δO","d与yI−F","αg与βs","uI与uO","vI与vO")) for b in [v[key]]))
    cancel = ratio(v["needed"]["ax"],v["net"]["ax"]+v["net"]["ay"])
    doc.extend([f"δI 与 δO 同号 / 反号 / 含零 {vec((m['sign.'+k] for k in STRATA['sign']),pct)}。"
        f"d 的 P50 / P95 / P99 为 {vec(t['d'][k] for k in ('p50','p95','p99'))}，"
        f"绝对 d 为 {vec(t['abs_d'][k] for k in ('p50','p95','p99'))}。"
        f"αg 与 βs 反向占 {pct(m['opposite'])}，抵消率 {pct(1-cancel if cancel is not None else None)}"
        "（1 减 d 绝对和除以两项绝对和之和）。","",
        f"d 为零 / 所需修正为零 / 同时为零 {vec((m[k] for k in ('zero_d','zero_e','both_zero')),pct)}。"
        f"双非零覆盖 {pct(m['valid'])}，其中命中 {pct(ratio(m['hit'],m['valid']))}。"
        f"命中 / 未中点的平均绝对 d 为 {vec([ratio(m['hit_amp'],m['hit']),ratio(m['miss_amp'],m['valid']-m['hit'])])}，"
        f"平均所需幅度 {vec([ratio(m['hit_need'],m['hit']),ratio(m['miss_need'],m['valid']-m['hit'])])}。"
        f"λ=0 处 MAE 右导数 {num(m['slope'])}。测试只作事后说明。",""])


def decomposition(doc,r):
    m = r["mean"]
    doc.extend(["### 移动方向与分量", "",
        "以下对 A 的无下界变化 m 按方向分类，触及真值计入未越过。核验绝对收益和平方收益 −2eA m−m²。"
        "正贡献和损害均列正量，净收益为前者减后者。",""])
    table(doc,"候选 类别 点数 改善总量 损害总量 净总量 平方净总量",(
        [a,label,int(v["n"][i]),*[num(v[k][i]) for k in ("plus","minus","net","square")]]
        for a in PARTS for v in [r["layers"]["moves.A"+a]] for i,label in enumerate(MOVES)))
    doc.extend(["D 的两项是 λαg、λβs。E 的四项是 (aI+aO−α)uI、(bI+bO−β)vI、aO g、bO s。"
        "下面按所有分量同比例移动分摊，系数为绝对误差降低量除以 m。两端同号或 m=0 时取 −sign(eA)，sign(0)=0。"
        "幅度和收益都除以全体点数。分摊依赖路径，属于固定预测的代数解释。TimeE 本已读流出，"
        "只能评价校准显式使用它的边际价值，无法由权重或分摊单独推断因果作用。",""])
    table(doc,"组 分量 平均位移 平均绝对位移 正贡献 损害 净贡献",(
        [a,k,*[num(m[a+".part."+k+"."+v]) for v in ("mean","abs","plus","minus","net")]]
        for a,ks in PARTS.items() for k in ks))
    for a in PARTS:
        doc.extend([f"{a} 平均绝对移动 {num(m[a+'.move'])}，分量非零但总移动为零 {int(r['sums'][a+'.cancel'])} 点，"
                    f"这些点各分量绝对幅度总和 {num(r['sums'][a+'.cancel_size'])}。",""])
    doc.extend(["### 流入与流出联动", "", "行按流入，列按流出，+ 改善，= 持平，− 恶化。格内为点数及按全体点数归一的入 / 出净贡献。",""])
    def cell(v,j):
        return str(int(v["n"][j]))+" · "+vec(v[k][j]/r["n"] for k in ("I","O"))
    table(doc,"对照 流入 流出+ 流出= 流出−",(
        [pair+mode,CELLS[i][0],*[cell(v,j) for j in range(i,i+3)]]
        for mode in MODES for pair in FOCUS for v in [r["layers"]["joint."+pair+mode]] for i in (0,3,6)))


def strata(doc,r):
    doc.extend(["### 逐维分层", "", "观测位序为流入、流出，0 表示零，1 表示正。分歧按绝对 d 的固定车辆数区间分层。"
        "A 偏差取无下界的流入。所有比较和口径共用掩码，逐维闭合。真值层只作解释。"
        "下表层内 MAE 与差用层分母，正贡献 / 损害 / 净贡献用全体分母。流出和四态的同样统计保存在 summary.json 的 layers。",""])
    rows = []
    for mode in MODES:
        for pair in FOCUS:
            v = r["layers"]["truth."+pair+mode]
            net = v["I.net"]
            rows.append([pair+mode,num(net[-1]/r["n"]),pct(ratio(net[-1],sum(net))),
                         num(ratio(sum(net[:-1]),sum(v["n"][:-1])))])
    doc.extend(["先看高流量尾部。占净收益比例超过 100% 表示其余点合计反向，分母接近零时应看绝对量。",""])
    table(doc,"对照 至少20辆贡献 占净收益 其余点层内收益",rows)
    for mode in MODES:
        for pair in FOCUS:
            rows = []
            for layer,title in zip(STRATA,("观测","观测净流","增量","分歧","真实流入","A偏差")):
                v = r["layers"][layer+"."+pair+mode]
                for i,label in enumerate(STRATA[layer]):
                    n = int(v["n"][i])
                    rows.append([title+" "+label,n,pct(n/r["n"]),
                        *[num(ratio(v["I."+k][i],n)) for k in ("left","right","net")],
                        vec(v["I."+k][i]/r["n"] for k in ("plus","minus","net")),
                        vec(v[k+".net"][i]/r["n"] for k in ("O","four"))])
            doc.extend(["#### "+pair[0]+"→"+pair[1]+(" 同为 X4" if mode else " 无下界"),""])
            table(doc,"层 点数 占比 参考MAE 候选MAE 层内收益 正/损/净 流出/四态净贡献",rows)


def examples(doc,r):
    doc.extend(["### 同键实例与核验", "",
        "逐对照、逐口径从全部点取最大流入改善、最大损害、入好出坏中流出最大损害、仅流出有观测中最大流入改善。"
        "无满足点则省略。并列按频率、采样、日期、槽和道路原序取首。示例不能说明出现频率。所有端点和分量见 cases。",""])
    rows = []
    for key,v in sorted(r["cases"].items()):
        pair,label = key.split(".")
        j = [v["key"][0],*v["key"][2:],v["slot"],v["road"]]
        a,b = [k+pair[2:] for k in pair[:2]]
        out = v["outputs"]
        rows.append([pair+" "+label,vec(j,str),vec(v["y"]),vec(v["X"]),vec(out["U"]),vec(v["H"]),
                     vec(v["delta"][k] for k in "AB"),vec(out[a]),vec(out[b]),vec(v["parts"][pair[1]])])
    table(doc,"选点 周期/采样/日期/槽/道路 y X U H δI/δO 参考 候选 候选分量",rows)
    doc.extend([f"所有恒等式超差数为零。A 与 A-X4 按输入、预测、相对 U 的绝对及平方误差差值逐字节对账。"
        f"父批面板和验证回算最大差 {num(max(r['reconciliation'].values()))}，"
        f"配对、分层、分量闭合最大差 {num(max(r['closure'].values()))}。"
        "恒等式一般阈值 1e−9，平方另加两端平方和的 2e−13，整数和下界精确核对。"
        "下表列各类最大绝对差及样本，完整逐项见 qc。",""])
    rows = []
    for group in ("来源与分歧",*GROUPS):
        items = [(k,v) for k,v in r["qc"].items() if (k[0] if k[0] in GROUPS and k[1:2] in (".","-")
                 else "来源与分歧")==group]
        k,v = max(items,key=lambda item:item[1]["max"])
        rows.append([group,k,num(v["max"]),v["over"],vec([*v["key"],v["slot"],v["road"]],str)])
    table(doc,"类别 项 最大绝对差 超差数 频率/划分/采样/日期/槽/道路",rows)


def provenance(doc,base,plan,ev,freqs):
    doc.extend(["## 证据和恢复", "", f"批次 {BATCH}，终稿 {base.name}，分支 exp/mstt-observation-correction，"
        f"计算提交 {ev['head']}。四频封存屏障 {utc(ev['barrier']['sealed'])}。"
        "复用 8 份训练和 4 把旧锁，新增训练、前向和 GPU 各 0。8 项验证求解、180 共享日、900 组日、"
        "1,800 项输出完成计算和回读，缺失 0。以下路径相对 CPU2 输出根，终稿同代 acceptance.json、"
        "execution 及实验索引可追查回执、版本、用时、资源与失败记录。",""])
    def obj(label,v):
        doc.append(f"- {label} `{v['path']}` · {v['files']} 文件，{v['bytes']:,} 字节 · `{v['receipt']}` · {v['sha256']}")
    for f in freqs:
        info = plan["frequencies"][f]
        train = info["train"]
        doc.extend([f"### {f} 来源","",f"训练 42 的 Y={train['Y']}，X={train['X']}，train42.json SHA-256 {info['training']}。"
            f"旧锁 {info['fit']['sha']}，新锁 {ev['barrier']['sha'][f]}。H 末片隔离 20 面板最大变化 "
            f"{info['models']['H']['isolation']['max_change']}。",""])
        for a,pin in info["models"].items():
            obj(f"{a} 主轮 {pin['epoch']+1} 权重 {pin['sha']}",pin["archive"])
        for label,v in (("旧锁",info["fit"]["archive"]),("父逐点",plan["points"][f]),
                        ("验证封存",ev["fits"][f]),("逐点",ev["points"][f]),("分频",ev["summaries"][f])):
            obj(label,v)
        doc.append("")
    obj("父终稿",plan["delivery"]["archive"])
    obj("复用",ev["input"])
    obj("跨频",ev["summaries"]["all"])
    doc.extend(["","先查 state.json、心跳和进程启动时间。旧进程退出后仅恢复所需阶段，已验收分片保持原位。"
        "第一条恢复计算，第二条补交复核稿，精确本地提交后用第三条确认。","",
        "~~~bash",'export TRAFFICFLOW_CODE_ROOT="$(git rev-parse --show-toplevel)"',
        f"export TRAFFICFLOW_BATCH_ID={BATCH} CUDA_VISIBLE_DEVICES=''",
        'WORK="$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/$TRAFFICFLOW_BATCH_ID"',
        f"RUN=(python -B -u -m {__package__}.controller)",'"${RUN[@]}" --run',
        '"${RUN[@]}" --review "$WORK/review.md"','"${RUN[@]}" --confirm "$(git rev-parse HEAD)"',"~~~",""])


def render(review,base,plan,ev,results):
    locks = {f:read(dr.output_root()/v["path"]/"lock.json") for f,v in ev["fits"].items()}
    lead,detail = review.strip().split("\n---\n",1)
    reports = {}
    for f in ("all",*FREQ):
        whole = f=="all"
        freqs = FREQ if whole else [f]
        if whole:
            doc = [lead.strip(),""]
            leading(doc,results,locks,[*FREQ,"all"])
            doc.extend([" · ".join(f"[{v} 详表]({v}/FULL_REPORT.md)" for v in freqs),"",detail.strip(),""])
        else:
            doc = [f"# {f} 的双路卡尔曼修正与流入误差","","[总报告](../REPORT.md)",""]
            leading(doc,results,locks,[f])
            v = results[f]["test"]
            val = results[f]["validation"]
            c = v["contrasts"]
            doc.extend([f"本频 A→D 验证收益 {num(val['contrasts']['AD']['I']['gain'])}，"
                        f"测试 {c['AD']['I']['matrix']['wins']}/25 个采样日改善，留一日最小收益 "
                        f"{num(c['AD']['I']['loo']['low'])}。D→E 验证收益 "
                        f"{num(val['contrasts']['DE']['I']['gain'])}，测试 {c['DE']['I']['matrix']['wins']}/25 个采样日改善。"
                        f"加 X4 后 D→E 测试收益 {num(c['DE-X4']['I']['gain'])}。",""])
            doc.extend(["本频测试 A→D / A→E / D→E 的流出收益 "
                        +vec(v["contrasts"][k]["O"]["gain"] for k in FOCUS)+"，X4 后 "
                        +vec(v["contrasts"][k+"-X4"]["O"]["gain"] for k in FOCUS)+"。",""])
        method(doc,locks,freqs)
        for s,title in (("test","测试"),("validation","验证")):
            r = results[f][s]
            doc.extend(["## "+title,""])
            results_table(doc,r)
            stability(doc,r,s)
            signal(doc,r)
            decomposition(doc,r)
            strata(doc,r)
            examples(doc,r)
        provenance(doc,base,plan,ev,freqs)
        target = base/"REPORT.md" if whole else base/f/"FULL_REPORT.md"
        reports[str(target)] = "\n".join(doc).encode()
    return reports
