"""Human-readable evidence appendix. Conclusions are reviewed separately."""
from datetime import datetime

import numpy as np

from MSTT.fusion4.protocol import (DAYS, GROUPS, SEEDS, inputs, initial_values, opened, product,
                                   read, receipt, require, sha)
from .metrics import ARMS, NETWORK


def cell(x):
    if isinstance(x,(tuple,list,np.ndarray)):
        return " / ".join(map(cell,x))
    if x is None:
        return "无定义"
    if isinstance(x,(float,np.floating)):
        return f"{x:.10g}"
    return str(x).replace("|","／")


def table(lines,title,headers,rows):
    lines.extend(["",f"<details><summary>{title}</summary>","",
                  "|"+"|".join(headers.split())+"|","|"+"---|"*len(headers.split())])
    for row in rows:
        require(len(row)==len(headers.split()),(title,row))
        lines.append("|"+"|".join(map(cell,row))+"|")
    lines.extend(["","</details>",""])


def directions(v):
    n = v["n"]
    return (n,v["Pzero"],v["Qzero"],v["cross"]/n,v["nonzero"],
            v["conflict"]/v["nonzero"] if v["nonzero"] else None,
            [v["counts"][k]/n for k in ("same","closer","farther","equal","degenerate")],
            [v["gain_sum"][k]/n for k in ("same","closer","farther","equal","degenerate")])


def split_tables(lines,s,stage,title):
    path = product(s,stage)
    split = "validation" if stage=="seal" else "test"
    lines.extend([f"## {title}逐点汇总","",
        "按日 × 观测抽样配对，列内均值为连续流入 MAE。0 表示四父模型，3 表示低半用 T 的三模型，cal 为全验证重标定，"
        "split 为 L/H 分开标定。old 取历史 c、K、λ，3_alpha 还采用旧高半专家权重。init 换初值，parent 固定四父模型换本组标量，"
        "back 换回所列分支，omit 低半只用当轮 T。其余直接用同一轮实际标量。bound 在 R2 后加下界，Qbound 直接给 Q 加下界。",""])
    with np.load(path/"blocks.npz") as f:
        blocks = {k:f[k] for k in f.files}
    with np.load(path/"axes.npz") as f:
        roads,cls = f["road_id"],f["cls"]
    keys = ["0","A","B","C","D","0_cal","3","3_cal","3_old","3_alpha","0_split","3_split"]
    for post in ("","_R2"):
        table(lines,title+"日期与抽样配对 · Q"+post,"日期 抽样 "+" ".join(keys),
              [(day,seed,*[f"{blocks[k+post][i,j]:.12f}" for k in keys])
               for i,day in enumerate(DAYS[split]) for j,seed in enumerate(SEEDS)])
    scope = read(path/"scope.json")
    table(lines,title+"离线对照与交叉替换","组合 全期 五抽样 标准差 L H",
          [(k,a.mean(),a.mean(0),a.mean(0).std(ddof=1),*scope.get(k,[None,None])) for k,a in sorted(blocks.items())])
    pairs = read(path/"pairs.json")
    lines.append("左减右为正表示右侧改善。base 为 (A−C+B−D)/2，supervision 为 (A−B+C−D)/2，"
                 "interaction 为 (A−C)−(B−D)。相对量以左侧均值为分母，交互以 A+D 为分母。胜平负的平局阈值为 1e−10。")
    table(lines,title+"配对稳定性","左减右 差 相对 胜平负 最差日期/种子/差 逐日 逐抽样 删日范围 去28 去28和29",
          [(k,v["mean"],v["relative"],v["count"],v["worst"],v["days"],v["draws"],v["span"],
            v.get("drop28"),v.get("drop2829")) for k,v in pairs.items()])
    metrics,draws,slices,conflicts,physical,convex,changes = [],[],[],[],[],[],[]
    for g in ARMS:
        result = read(path/(g+"_metrics.json"))
        for k,rows in result["metrics"].items():
            for name,r in rows.items():
                if name in NETWORK:
                    metrics.append((g,k,name,r["n"],r["mu"],r["std"],r["volume"],r["conditional_gap"]))
                    draws.extend((g,k,name,seed,*v) for seed,v in zip(SEEDS,r["seeds"]))
                slices.append((g,k,name,r["n"],r["share"],r["mae"],r["bias"],r["tail"],r["contribution"],
                               r["under10"],r["over10"],r["big10"]))
        for name,r in result["direction"].items():
            conflicts.append((g,name,*directions(r)))
        for name,items in result["physics"].items():
            for key,v in items.items():
                physical.append((g,name,key,v["mean"],v["maximum"],v["negative_by_channel"],v["below"],v["gap"]))
        for name,items in result["convex"].items():
            for key,v in items.items():
                convex.append((g,name,key,v["correlation"],v["same"],v["bracket"],v["quality"],v["diversity"],v["gain"]))
        with np.load(path/(g+"_dimensions.npz")) as dims,np.load(path/"0_dimensions.npz") as base:
            for k in ("T","R","L","H","P","corr","Q","R2","bound"):
                ix = cls<2 if k=="L" else cls>=2 if k=="H" else np.ones(len(cls),bool)
                def compare(suffix):
                    name = k+"_"+suffix
                    ref,now = base[name],dims[name]
                    require(np.array_equal(ref[:,0],now[:,0]),name)
                    return (ref[:,2]-now[:,2])/ref[:,0]
                gain = compare("roads")[ix]
                h = compare("hours")
                worst = int(np.argmin(gain))
                changes.append((g,k,int((gain>1e-10).sum()),int((gain< -1e-10).sum()),roads[ix][worst],
                                gain[worst],int(h.argmin()),h.min()))
    lines.append("下表七元组依次为 MAE、RMSE、平均预测减真值、单抽样累计偏差、负值率、低于 X 比例、"
                 "全体平均缺口。均值和样本标准差先按五个抽样跨日计算。累计列为五抽样合计。L、H 单模只计责任道路。")
    table(lines,title+"网络与两层结果","组 输出 范围 点数 均值 样本标准差 累计 条件平均缺口",metrics)
    table(lines,title+"五抽样原值","组 输出 范围 种子 MAE RMSE 偏差 累计 负率 低于X 缺口",draws)
    table(lines,title+"分层与严重误差，正负阈值含等号，重叠切片不可相加",
          "组 输出 范围 点数 占全网 MAE 偏差 P90/P99 全网贡献 低估10 高估10 绝对10",slices)
    table(lines,title+"相对原点同一输出的道路和时段变化","组 输出 改善路数 退化路数 最差道路UID 增益 最差整点小时 增益",changes)
    lines.append("方向分类的五项依次为同向、跨越后更近、更远、等距和梯度退化。每项贡献为切片内 P 减 Q 的绝对误差和除以切片点数。"
                 "day 序号从 0 开始，先按抽样 42–46，再按日期升序。")
    table(lines,title+"第一层与最终层输出方向","组 切片 点数 P零 Q零 跨越率 双非零 冲突率 分类比例 分类贡献",conflicts)
    table(lines,title+"投影与仅替换流入的守恒残差","组 范围 输出 平均绝对 最大绝对 四状态负率 低于X 缺口",physical)
    table(lines,title+"凸组合分解，first 比较 T 与责任专家，second 比较 P 与修正历史",
          "组 范围 层 残差相关 同侧 严格夹真值 单模质量 凸性增益 净收益",convex)


def training_tables(lines,s):
    lines.extend(["## 训练轨迹和梯度","",
        "训练采样、日程和模型种子各 42。每轮 346 个 16 窗批和 1 个 4 窗批。各可训练网络使用单独 AdamW 和分支内 L2 裁剪 5。"
        "共享标量单独 Adam，学习率 0.001。每一步先对更新前的 T、R 做确定性前向并截断，"
        "两个专家按责任半网依次反传，全网误差分母相同，最后统一更新。A、B 冻结 T 和 R，C、D 只用各自 J 更新二者。"
        "B、D 还加两专家原生 J。J 为投影后四状态 MAE 加 0.5 倍投影前 MAE。F1 仅供探针。",""])
    curves,scalar,branches,probes,panel,conflicts = [],[],[],[],[],[]
    for g in GROUPS:
        root = product(s,g+"_training")
        audit = product(s,g+"_validation")
        history = [read(root/"epoch_zero.json"),*read(root/"training_history.json")]
        traj = read(audit/"trajectory.json")
        for e,h in enumerate(history):
            values = {k:np.mean([r["mae"][k] for r in h["draws"]],0) for k in ("T","R","H","L","P","Q")}
            curves.append((g,e,h.get("lr"),h.get("train"),h["J"],h["gains"],values["T"][0],values["R"][0],
                           values["H"][2],values["L"][1],values["P"],values["Q"],h["I_std"]))
            panel.append((g,e,h["panel"]["current_max"],h["panel"]["history_mae"],
                          [h.get("displacement",{}).get(k,0) for k in "TRHL"],
                          [np.mean([r["drift"].get(k,0) for r in h["draws"]]) for k in "TRHL"]))
            for seed,items in traj[e]["direction"].items():
                conflicts.append((g,e,seed,*directions(items["U"])))
            if e:
                v = traj[e]["scalar"]
                scalar.append((g,e,*v["signed"],*v["absolute"],v["opposite"],v["cancel"],v["angle"],
                               v["clipped"],v["boundary"],v["effective"]))
            if e in (1,5,10):
                obj = read(root/f"monitoring/probe_{e}.json")
                for k,rec in obj["modules"].items():
                    branches.append((g,e,k,obj["samples"],rec["j_count"],rec["j_physical"],rec["pre"],rec["post"],
                                     rec["movement"],rec["sum_check"]["relative"],rec["sum_check"]["max"],
                                     len(obj["loss"]["branches"][k]["missing"])))
                    for name,stats in rec["modules"].items():
                        for kind,d in stats.items():
                            if kind!="movement":
                                probes.append((g,e,k,name,kind,d["independent"],d["fusion"],d["dot"],d["cosine"],
                                               d["ratio"],d["conflict"],stats["movement"]))
    table(lines,"逐轮验证，P/Q 为全网、低半、高半","组 轮 LR 训练总目标 验证总目标 K/λ T R 高专家 低专家 P Q Q标准差",curves)
    matched = read(product(s,"seal")/"matched.json")
    same = []
    for i in range(1,11):
        v = matched[str(i)]
        a,b,c,d = [v["metrics"][g][0] for g in GROUPS]
        same.append((i,a-c,b-d,a-b,c-d,(a-c+b-d)/2,(a-b+c-d)/2,(a-c)-(b-d),
                     *[[v[k]["max_weight"],v[k]["prediction"]] for k in "TR"]))
    table(lines,"同轮验证的 2×2 设计，C/D 的 T、R 列为权重和预测最大绝对差",
          "轮 A−C B−D A−B C−D 基础 专家 交互 T R",same)
    table(lines,"R 的末片扰动与完整历史置换，参数相对 L2 和预测平均绝对漂移均按 T/R/H/L 排列",
          "组 轮 末片最大差 历史置换后final/raw 参数漂移 预测漂移",panel)
    table(lines,"全验证轨迹的输出方向","组 轮 抽样 点数 P零 Q零 跨越率 双非零 冲突率 分类比例 分类贡献",conflicts)
    table(lines,"逐轮共享梯度，双列为 K 和 λ。抵消量为半网绝对梯度均值减合并绝对梯度",
          "组 轮 L H 合并 L绝对 H绝对 合并绝对 异号率 抵消量 夹角度 投影次数 触边次数 专家系数",scalar)
    table(lines,"每组第 1、5、10 轮首批的真实反传，窗口 ID 从 0 开始",
          "组 轮 角色 窗口ID J分母 final/raw 裁前 裁后 位移 合梯度相对差 最大差 缺梯度参数数",branches)
    table(lines,"同图分项探针，actual 为实际裁前梯度。零范数时余弦无定义，异号率只计双非零坐标",
          "组 轮 角色 模块 左_右 左L2 右L2 点积 余弦 右除左 异号率 位移",probes)


def draft(s):
    z = opened(s)
    init = initial_values(s)
    review = read(product(s,"review")/"acceptance.json")
    lines = ["## 复算范围","",
             f"批次 `{s['batch']}`，初始分支版本 `{s['base']}`，实现 `{s['revision']}`，复核 `{s['code']}`。",
             "宣城 independent_fcd_v1，variable_30min_p5_p15，AllSpC2All，每 5 分钟一片。"
             "4 月 1–21 日去掉 9 日训练，22–25 日验证，26–30 日测试。每天读取 12 片重建末片，槽位 11–287。"
             "全路 1,406 条，C0–C3 为 421、282、281、422 条。每个抽样跨日汇总，五次抽样共享标签。"
             "既往分析已使用同一测试期，本次比较属探索性研究。","",
             f"训练期 c = {init['numerator']:.0f}/{init['denominator']:.0f} = {init['c']:.13f}，含 288 槽为 {init['all_slots']['c']:.13f}。"
             f"旧 c/K/λ 为 {cell(init['old'])}。训练初值 K/λ 为 {cell(init['fit']['gains'])}，FP32 转换差 {cell(init['cast_error'])}。"
             f"样本内 MAE {init['fit']['mae']:.10f}，独立下界差 {init['fit']['certificate']['gap']:.3g}。"
             "固定 a=λ，以绝对新息作权重求 b=λK 的较小中位数，在 [0,8a] 内截断。对凸轮廓二分 39 次，平局先取小 a 再取小 b。"
             "保留零方向样本，核查各边、邻近点、等价公式和支持平面下界。","",
             f"封存 {z['utc']}，开启 {read(product(s,'seal')/'opening.json')['utc']}，freeze.json SHA-256 为 "
             f"`{sha(product(s,'seal')/'freeze.json')}`。独立复核验证及测试的最大分块差分别为 "
             f"{review['validation']['max']:.3g} 和 {review['test']['max']:.3g}。"]
    table(lines,"复用的主检查点，T 的提交由历史调度日志与配置推定","角色 轮次 路径 文件SHA-256 来源版本 回执SHA-256",
          [(k,v["epoch_zero_based"]+1,v["path"],v["checkpoint"],v["source"]["revision"],inputs(s)["refs"][k]["sha256"])
           for k,v in init["parents"].items()])
    fits = []
    for g,group in z["fits"].items():
        for key,folds in group.items():
            full = folds["full"]
            held = [folds[d] for d in DAYS["validation"]]
            gain = np.asarray([r["gains"] for r in held])
            fits.append((g,key,full["n"],full["gains"],full["mae"],[r["held"] for r in held],
                         np.mean([r["held"] for r in held]),gain.min(0),gain.max(0)))
    table(lines,"验证集标定及同步留一日，折外值按 22–25 日排列","组 范围 点数 K/λ 全验证 折外 折外均值 折内最小 折内最大",fits)
    for stage,title in (("seal","验证"),("score","测试")):
        split_tables(lines,s,stage,title)
    training_tables(lines,s)
    lines.extend(["## 原件与资源","",
        "以下路径相对于 CPU2 正式输出根。各训练 epochs/轮号/seed_抽样.npz 和终评 seed_抽样.npz 以窗口、路、"
        "final/raw、流入/流出/期初/期末为轴，四分支均为 [窗数,1406,2,4]，另有 X、Y、日期、时槽与字符串 UID。"
        "训练初值目录按角色保存 5,540 窗。验证每抽样 1,108 窗，测试 1,385 窗。Q 采用两层连续等权首融及历史修正。"
        "校准仅替换 P 的流入。其余三量不变。blocks.npz 以日期、抽样为轴。"
        "各组 dimensions 存点数、偏差和、绝对误差和、严重低估及高估计数、P90 和 P99。"
        "训练 monitoring 保留每步及梯度证据。audit.review 通过已开启的批次复核原件，confirm 检查本地提交。","",
        f"峰值并发 {s['observed']} 张，锁争用 {s['contention']} 次。首个真实退出 {s['first_exit']['token']}。"
        "各主干均有 699,464 个参数。三主干和四主干部署每批分别需三次和四次独立前向。共卡时间不代表结构速度。"])
    usage = []
    for token,w in s["workers"].items():
        if not w["gpu_uuid"]:
            continue
        elapsed = (datetime.fromisoformat(w["ended"])-datetime.fromisoformat(w["started"])).total_seconds()
        usage.append((token,w["status"],w["gpu_uuid"],w["budget"]["kind"],w["budget"]["mean"],
                      elapsed/3600,w.get("driver_peak"),w.get("rss_peak",0)/2**20,w["code"][:12]))
    table(lines,"实际用卡记录，含撤卡尝试","任务 结局 UUID 类型 派发前利用率 卡时 峰值MiB 主存MiB 代码",usage)
    table(lines,"正式原件及独立验收","阶段 CPU2相对路径 文件数 字节 回执 回执SHA-256",
          [(k,r["path"],r["files"],r["bytes"],r["receipt"],r["sha256"]) for k in sorted(s["paths"]) for r in [receipt(k)]])
    return "\n".join(lines)+"\n"
