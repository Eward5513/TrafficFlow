"""Markdown tables from the accepted generations. Keep authored conclusions separate."""
from pathlib import Path

import numpy as np

import experiment_archive as ar
from MSTT.fusion4.extension import ALL, FREQ, history_paths
from MSTT.fusion4.protocol import (DAYS, MODULE, SEEDS, product, read, receipt, require, scratch, sha)
from .continuation import evidence
from .continuation_points import CORE, LEVELS, POST, TIE
from .tables import table, cell

LABELS = {"new":"新增三频","all":"四频等权"}
SPLITS = {"validation":"验证","test":"测试"}


def chart(s,out):
    """Standalone SVG for CPU2, in the same fixed order as the primary table."""
    rows = []
    for f in ALL:
        pairs = read(evidence(s,f,"test")/"pairs.json")
        for key in ("0_cal-A","0_cal-A_cal"):
            rows.append((f+"  "+key,*(pairs[key+k]["mean"] for k in ("","_R2"))))
    scale = 230/max(TIE,max(abs(v) for row in rows for v in row[1:]))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="520">',
           '<rect width="880" height="520" fill="white"/><g font-family="sans-serif" font-size="14">',
           '<text x="20" y="30">Test MAE decrease vs. direct calibration · positive favors adaptation</text>',
           '<text x="20" y="55" fill="#166499">Q</text><text x="60" y="55" fill="#9a492e">Q + R2</text>',
           '<path d="M500 68 V500" stroke="#777"/>']
    for i,(name,*values) in enumerate(rows):
        y = 75+i*53
        svg.append(f'<text x="20" y="{y+20}">{name}</text>')
        for j,(val,color) in enumerate(zip(values,("#166499","#9a492e"))):
            start = 500+min(val*scale,0)
            svg.append(f'<rect x="{start}" y="{y+17*j}" width="{abs(val*scale)}" height="14" fill="{color}"/>')
            svg.append(f'<text x="758" y="{y+12+17*j}" fill="{color}">{val:+.7f}</text>')
    ar.atomic(out/"paired.svg",("\n".join(svg)+"</g></svg>").encode())


def row(lines,head,rows):
    lines.extend(["","|"+head.replace(" ","|")+"|","|"+"---|"*len(head.split())])
    for v in rows:
        require(len(v)==len(head.split()),head)
        lines.append("|"+"|".join(map(cell,v))+"|")
    lines.append("")


def trajectory(lines,root,validation):
    h = [read(root/"epoch_zero.json"),*read(root/"training_history.json")]
    traj = read(validation/"trajectory.json")
    e = read(root/"selection.json")["epochs"]["I"]
    curves,scalars,branches,panels = [],[],[],[]
    for i,r in enumerate(h):
        vals = {k:np.mean([d["mae"][k] for d in r["draws"]],0) for k in ("Q","P","H","L")}
        curves.append((i,r.get("lr"),r.get("train"),vals["P"],vals["Q"],r["I_std"],vals["H"][2],vals["L"][1],
                       r["gains"],.5*(1-r["gains"][1]),r.get("seconds")))
        panels.append((i,r["panel"]["current_max"],r["panel"]["history_mae"],
                       [r.get("displacement",{}).get(k,0.) for k in "TRHL"],
                       [np.mean([d["drift"].get(k,0.) for d in r["draws"]]) for k in "TRHL"]))
        if i:
            v = traj[i]["scalar"]
            rows = read(root/f"monitoring/steps_{i}.json")
            norms = np.array([[j["branches"][k]["pre"] for k in "HL"] for j in rows])
            scalars.append((i,v["minimum"],v["maximum"],v["boundary"],v["clipped"],*v["signed"],v["opposite"],
                            v["effective"],norms.mean(0),(norms>5).sum(0)))
        if i in (1,5,10):
            probe = read(validation/f"probe_{i}.json")
            for k,m in probe["modules"].items():
                parts = m["modules"]
                share = [(parts[a]["F_actual"]["fusion"]/m["pre"])**2 for a in ("head","without_head")]
                move = [(parts[a]["movement"]/m["movement"])**2 for a in ("head","without_head")]
                branches.append((i,k,m["pre"],m["post"],m["movement"],share,move,m["sum_check"]["max"],
                                 m["analytic"]["F"]["max"],m["analytic"]["gain"]["max"],
                                 parts["all"]["F1_F"]["cosine"],parts["all"]["J_F"]["cosine"]))
    lines.extend(["## 十轮续训与梯度","",f"第 {e} 轮入选，第 10 轮验证 Q 减主轮为 {h[10]['I']-h[e]['I']:+.12f}。"
                  "P、Q 的三个数依次为全网、低半、高半。训练 F 按实际窗数加权。"])
    row(lines,"轮 LR 训练F 验证P 验证Q Q样本标准差 H高 L低 K/λ 单专家系数 秒",curves)
    table(lines,"参数相对位移与投影流入平均绝对漂移按 T/R/H/L，历史干预按投影后/前",
          "轮 R末片最大差 R历史干预MAE 参数位移 输出漂移",panels)
    table(lines,"逐步统计，标量按 K/λ，网络按 H/L，L、H 列是各半自身分母下的平均梯度",
          "轮 最小 最大 触边 限幅 L H 实际合并 异号率 平均专家系数 平均梯度范数 裁剪步数",scalars)
    lines.append("第 1、5、10 轮首批同图检查。头与其余参数列为平方范数占比。F1 与原生 J 只作诊断，"
                 "探针不代表其他批次。逐步检查 T/R 保持 eval、无梯度。责任外输出梯度逐点为零才通过。")
    row(lines,"轮 支 裁前L2 裁后L2 位移 头/其余梯度 头/其余位移 合梯度最大差 责任内差 标量差 cos(F1,F) cos(J,F)",branches)


def paired_table(lines,title,pairs,macro=False):
    head = "左减右 左均值 差 相对% 胜/平/负 最差块 逐日 逐抽样 删一日范围 去28 去28及29"
    if macro:
        head += " 原块胜/平/负 原最差块 删频"
    rows = []
    for name,v in pairs.items():
        values = [name,v["left"],v["mean"],100*v["relative"],v["count"],v["worst"],v["days"],
                  v["draws"],v["span"],v.get("drop28"),v.get("drop2829")]
        if macro:
            values.extend([v["raw"],v["raw_worst"],[k+" "+format(d,"+.9f") for k,d in v["drop_freq"].items()]])
        rows.append(values)
    table(lines,title,head,rows)


def results(lines,folder,split):
    title = SPLITS[split]
    lines.extend([f"## {title}同点比较","",
        "未标后缀为连续 Q，_R2 为低半收缩，_Qbound 只取观测下界，_bound 先收缩再取下界。"
        "P、Z、T、R、H、L 为单独输出，H、L 只计其责任区。抽样顺序 42–46，每日 389,462 点。"])
    with np.load(folder/"blocks.npz") as raw:
        b = {k:raw[k] for k in raw.files}
    table(lines,title+"全部方案与五抽样原值","方法 MAE 42 43 44 45 46 样本标准差",
          [(k,v.mean(),*v.mean(0),v.mean(0).std(ddof=1)) for k,v in sorted(b.items())])
    for post in ("","_R2"):
        table(lines,title+"日期 × 观测抽样 · Q"+post,"日期 抽样 "+" ".join(CORE),
              [(day,seed,*[f"{b[k+post][i,j]:.12f}" for k in CORE])
               for i,day in enumerate(DAYS[split]) for j,seed in enumerate(SEEDS)])
    paired_table(lines,title+"配对。_R2 同时作用于双方，裸 T 保持原值",read(folder/"pairs.json"))
    stats = read(folder/"statistics.json")
    cells = stats["cells"]
    lines.append("切片的全网误差贡献等于条件 MAE 乘以全网占比。偏差按预测减真值。"
                 "zero 为真零，miss 为 X=0 且 Y>0，seen 为 X>0，positive 为后两者并集。"
                 "C3small、C3large 按 X<5 与 X≥5 分。日期后缀 C3 限当日该类。H/L 单支的占比以全网作分母。")
    for label,keys in (("主方法",[*CORE,*(k+"_R2" for k in CORE)]),
                       ("原生预测、第一层与历史修正",[k for k in cells if k not in CORE and not k.endswith("_R2")])):
        table(lines,title+label+"条件误差，累计为五抽样合计，严重错误阈值含等号",
              "方法 层 点数 占比 MAE 偏差 贡献 RMSE P90/P99 ≥10 低估/高估 低估10/高估10 累计 负率 低于X 缺口",
              [(k,tag,v["n"],v["share"],v["mae"],v["bias"],v["contribution"],v["rmse"],v["tail"],v["big10"],
                [v["under"],v["over"]],[v["under10"],v["over10"]],v["volume"],v["negative"],v["below"],v["gap"])
               for k in keys for tag,v in cells[k].items()])
    comparisons = [(l+p,r+p) for l,r in (("0_cal","A"),("0_cal","A_cal"),("0","A"),("3_cal","0_cal"),
                   ("3_cal","A_cal")) for p in ("","_R2")]
    comparisons += [(k+"_P",k) for k in CORE]+[(k,k+"_R2") for k in CORE]+[("0_H","A_H"),("0_L","A_L")]
    table(lines,title+"条件改善与全网改善贡献。按互斥分组相加，其他行可重叠",
          "左 右 层 条件差 全网贡献 左偏差 右偏差",
          [(l,r,key,v["mae"]-cells[r][key]["mae"],v["contribution"]-cells[r][key]["contribution"],
            v["bias"],cells[r][key]["bias"]) for l,r in comparisons for key,v in cells[l].items()])
    table(lines,title+"低半符号与抵消。夹真值看两支误差异号，抵消量为两支 MAE 均值减 P 的 MAE",
          "网络与层 点数 T均值 L均值 L负率 T正L负 夹真值 抵消量",
          [(k,v["n"],v["T"],v["L"],v["negative"],v["signs"],v["bracket"],v["triangle"])
           for k,v in stats["cancellation"].items()])
    table(lines,title+"按道路和小时，小时 0 仅含 00:55 的目标槽。逐路原值在 dimensions.npz",
          "左减右 改善 持平 退化 最差UID 最差差值 最差小时 0至23时",
          [(k,v["improved"],v["tied"],v["degraded"],v["worst"],v["minimum"],v["worst_hour"],v["hours"])
           for k,v in stats["roads"].items()])
    table(lines,title+"流入、流出、期初、期末四态，raw 为投影前。守恒只检查各分支投影与第一层",
          "输出 范围 守恒绝对均值 最大值 四态负率 低于X 缺口",
          [(k,tag,v["mean"],v["maximum"],v["negative_by_channel"],v["below"],v["gap"])
           for k,rows in stats["physics"].items() for tag,v in rows.items()])
    table(lines,title+"历史对账最大差，anchor 为本批减历史摘要","检查 差",sorted(read(folder/"checks.json").items()))


def detail(s,f):
    old = f=="30min"
    paths = history_paths(s["plan"]) if old else {k:product(s,f+"_"+k) for k in ("initial","A_training","A_validation")}
    if old:
        paths = {k:ar.cpu_root()/v for k,v in paths.items()}
    z = read(product(s,f+("_reuse" if old else "_calibration"))/"parameters.json")
    qc = read(product(s,f+("_reuse" if old else "_review"))/"acceptance.json")
    ident = read(paths["initial"]/"inputs.json")
    init = read(paths["initial"]/"initial.json")
    sel = z["selected"]["A"]
    lines = [f"# {f} · 四分支 A 与独立标定","",f"[联合报告](../REPORT.md) · 批次 `{s['batch']}` · "+
             ("只读复用原网络和原解，重新统计逐点结果。" if old else "同频四个独立父模型，十轮联合续训。"),
             "",f"主轮 {sel['epochs']['I']}，允许回退时取第 {sel['fallback']} 轮。"
             f"有效训练窗 5,540，c = {init['numerator']:.0f}/{init['denominator']:.0f} = {z['c']:.17g}，"
             f"与历史差 {init['c_delta']:+.12g}。训练解 K/λ 为 {init['fit']['gains']}，存储差 {init['cast_error']}。"
             f"λ 非零可识别为 {init['fit']['identifiable']}，原式最大差 {init['fit']['identity']:.3g}，"
             f"独立训练解下界差 {qc['training']:.3g}。R2 保留比例 {z['historical']['beta']}。","",
             "## 封存方法","","模型 0 表示四父代，A 表示同轮网络。swap 指换回的原专家，omit 指低半仅 T，α 为高半专家权重，"
             "低半保留 L 时权重固定一半。源 0 用实际存储初值，A 用联合值，cal 用完整验证，old 用历史参数。"]
    row(lines,"方法 模型 swap omit α 来源 c K λ",[(k,v["model"],v["swap"] or "无",v["omit"],v["alpha"],v["source"],
         *[format(v[j],".17g") for j in ("c","K","lam")]) for k,v in z["methods"].items()])
    table(lines,"全验证与同步留日。留日分数只诊断标定，网络选轮已见完整验证",
          "模型 留日 点数 K λ 拟合MAE 折外MAE 下界差",
          [(g,key,v["n"],*v["gains"],v["mae"],v.get("held"),qc["validation"]["dual"][g+"_cal"]["U"+key])
           for g,scopes in z["fits"].items() for key,v in scopes["U"].items()])
    checks = []
    for split,title in SPLITS.items():
        alignment = read(evidence(s,f,split)/"alignment.json")
        checks.append((title,qc[split]["n"],qc[split]["blocks"],qc[split]["maximum"],
                       *[max(v[k]["max"] for key,v in alignment.items() if key.startswith("0")) for k in "TRHL"]))
    table(lines,"独立复算与原点逐点对账最大绝对差","划分 点数 块数 点/块/分层最大差 T R H L",checks)
    for split in SPLITS:
        results(lines,evidence(s,f,split),split)
    trajectory(lines,paths["A_training"],paths["A_validation"])
    lines.extend(["## 版本和数据来源","","父代主轮从 1 起算。T 提交由启动记录、配置与时间线推断，"
                  "R 按历史源文件摘要核对，H、L 按选择回执核对。CPU2 路径以核实的输出根为起点。"])
    for k in "TRHL":
        v,rec = ident["parents"][k],ident["refs"][k]
        lines.extend(["",f"### {k} · 主轮 {v['epoch_zero_based']+1}","",f"- `{v['path']}`",
                      f"- 源版本 `{v['source']['revision']}`，来源凭据 `{v['source']['path']}`，SHA-256 `{v['source']['sha256']}`",
                      f"- 主权重 `{v['checkpoint']}`，配置 `{v['config']}`",
                      f"- CPU2 验收回执 `{rec['receipt']}`，SHA-256 `{rec['sha256']}`"])
    table(lines,"共享定义与分频输入身份，按 inputs.json 回查窗口清单","项目 SHA-256",
          [(k,v) for k,v in ident["sources"].items() if isinstance(v,str)]+
          [("train",ident["train_sha256"]),("high",ident["high_mask"]),("decile",ident["deciles_sha"])])
    return "\n".join(lines)


def reports(s,review=None):
    base = f"analysis/{MODULE}/report/{s['batch']}"
    if review is None:
        review = (scratch(s)/"reviewed.md").read_text(encoding="utf-8")
    main = review.strip()
    require(main.startswith("# ") and all(f in main for f in ALL),"reviewed interpretation")
    lines = [main,""," · ".join(f"[{f} 详表]({f}/REPORT.md)" for f in ALL),
             "",f"[30min 原始四组报告](../{s['plan']['reuse']['batch']}/30min/REPORT.md) · [索引](../../../EXPERIMENT_INDEX.md)",
             "","## 同口径比较","",
             "单位为辆／路／5 分钟。每格依次为 Q 和 Q＋R2。差值取左减右，正值表示右侧 MAE 更低。"
             "相对改善以左侧均值作分母。先按频率求均值再等权平均。抽样共享同日真值。"]
    for split,title in SPLITS.items():
        overall = read(product(s,"summary")/(split+".json"))
        values = {f:read(evidence(s,f,split)/"results.json") for f in ALL}
        values.update({LABELS[k]:v["means"] for k,v in overall.items()})
        lines.append("### "+title)
        row(lines,"频率 裸T "+" ".join(CORE),
            [(f,v["0_T"],*[[v[k],v[k+"_R2"]] for k in CORE]) for f,v in values.items()])
        row(lines,"频率 0_cal−A 0_cal−A_cal 3_cal−0_cal A−3_cal_R2 A_cal−3_cal_R2 A−3_alpha_R2",
            [(f,*[[v[l+p]-v[r+p] for p in ("","_R2")] for l,r in (("0_cal","A"),("0_cal","A_cal"),("3_cal","0_cal"))],
              v["A"]-v["3_cal_R2"],v["A_cal"]-v["3_cal_R2"],v["A"]-v["3_alpha_R2"]) for f,v in values.items()])
        lines.append("末三列比较完整方案，正值表示带收缩的三模型更优。原块按频率、日和抽样分别计，"
                     "其余胜平负先在同日同抽样上跨频平均，平局阈值 1e−10。最差块为左减右最小的块。")
        for k,label in LABELS.items():
            paired_table(lines,title+" · "+label,overall[k]["pairs"],True)
        table(lines,title+"跨频等权后的逐抽样 MAE 与样本标准差","范围 方法 均值 42 43 44 45 46 标准差",
              [(LABELS[k],key,v["means"][key],*draws,np.std(draws,ddof=1))
               for k,v in overall.items() for key,draws in v["draws"].items()])
    lines.extend(["## 选轮与成本","",
                  "T、R 冻结，H、L 各自更新 699,464 个参数，两标量每批只更新一次。"
                  "有效专家比例为 (1−λ)/2。每频 3,470 步。秒数取训练历史中的各轮合计，含验证，不含原点、发布与审计。"])
    rows = []
    for f in ALL:
        if f=="30min":
            root = ar.cpu_root()/history_paths(s["plan"])["A_training"]
            folder = product(s,"30min_reuse")
        else:
            root = product(s,f+"_A_training")
            folder = product(s,f+"_calibration")
        z = read(folder/"parameters.json")
        sel = z["selected"]["A"]
        h = read(root/"training_history.json")
        rows.append((f,sel["epochs"]["I"],sel["fallback"],z["c"],z["gains"]["0"],z["gains"]["A"],h[-1]["gains"],
                     *[z["fits"][g]["U"]["full"]["gains"] for g in "0A3"],sum(v["seconds"] for v in h)))
    row(lines,"频率 主轮 回退 c 初值 主轮值 末轮值 原四标定 A标定 三模型标定 秒",rows)
    opening = read(product(s,"seal")/"opening.json")
    lines.extend(["## 复算、调度与归档","",
           f"批次 `{s['batch']}`，代次 `{s['generation']}`，分支 exp/mstt-functional-routing。"
           f"远端 `{s['base']}`，起始实现 `{s['revision']}`，验收执行 `{s['code']}`。"
           f"测试开启于 {opening['utc']}，freeze.json SHA-256 为 `{opening['sha256']}`。",
           "",f"GPU1 初始上限解除后仍限 4–7。峰值预留 {s['peak']}，实测并发 {s['observed']}，"
           f"首退 {s['first_exit']['token']}，锁竞争 {s['contention']} 次。"
           "遥测、退出、撤回和重启的原件在 summary 中。下表显存为 MiB。"])
    table(lines,"控制器启动","时间 PID 启动时钟 代码 命令",
          [(v["time"],v["pid"],v["ticks"],v["code"]," ".join(v["argv"])) for v in s["attempts"]])
    table(lines,"各次派发与资源","任务 PID 时钟 开始 结束 状态 物理卡 UUID 驻留PID 利用均值/峰值 最低空闲 预算 进程峰值",
          [(w["token"],w.get("pid"),w.get("ticks"),w["started"],w.get("ended"),w["status"],
            next((i for i,v in s["inventory"].items() if v["uuid"]==w["gpu_uuid"]),"CPU"),w["gpu_uuid"],
            list(w["budget"].get("pids",{})),[w["budget"].get("mean"),w["budget"].get("util_peak")],
            w["budget"].get("min_free"),w["budget"].get("need"),w.get("driver_peak")) for w in s["workers"].values()])
    lines.extend(["CPU2 路径相对正式输出根。每个 verified.json 的 files 包含全部相对路径、字节和 SHA-256。"
                  "training 的 epochs/轮号/seed_抽样.npz 和 origin、A_test 中同名文件保留投影后、投影前四态。"
                  "前两轴为窗、道路，第四轴为流入、流出、期初、期末。按道路字符串 ID 对齐，同日 277 窗覆盖槽 11–287。",
                  "","calibration 和 score 分别保留验证和测试的逐点 P、Z、Q、R2，30min 对应 reuse 下同名划分。"
                  "axes.npz 先抽样、再日、再槽，行末为道路。blocks.npz 按日、抽样排列。"
                  "用条件 MAE 差乘层点数再除全网点数得到贡献。dimensions.npz 各行记录点数、带符号误差和、绝对误差和、"
                  "严重低估和高估次数、绝对误差 P90 与 P99。单专家只取责任路。"
                  "review 含独立下界与逐点对账。summary 含分频配对矩阵、等权汇总与 paired.svg。"])
    table(lines,"本批 CPU2 原件与回执","对象 路径 文件数 字节 回执 回执SHA-256",
          [(k,v["path"],v["files"],v["bytes"],v["receipt"],v["sha256"])
           for k in sorted(s["paths"]) for v in [receipt(k)]])
    table(lines,"只读复用的历史对象","对象 路径 文件数 字节 回执 回执SHA-256",
          [(k,v["path"],v["files"],v["bytes"],v["receipt"],v["sha256"])
           for k,v in read(product(s,"30min_reuse")/"historical.json").items()])
    files = {"REPORT.md":"\n".join(lines),**{f+"/REPORT.md":detail(s,f) for f in ALL}}
    pages = {base+"/"+k:(v.rstrip()+"\n").encode() for k,v in sorted(files.items())}
    for data in pages.values():
        require(len(data)<4_000_000,"report length")
    return pages
