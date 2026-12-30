"""Reproducible, paired summaries of the locked 2×2 design."""
import statistics as st

import data_root as dr
from experiment_archive import identifier, read, require, sha
from . import bundle, dispatch, panels
from .metrics import PAIRS
from .protocol import ARMS, FREQ, NEW, OLD, PANEL, control, immutable, product

ALL = "四频等权"
SEEDS = tuple(map(str,PANEL))
SPLITS = ("validation","test")


def summary(xs):
    return dict(mean=st.mean(xs),std=st.stdev(xs))


def differences(v):
    row = {p:v[p[0]]-v[p[1]] for p in PAIRS}
    require(abs(row["AB"]+row["BD"]-row["AD"])<1e-10 and
            abs(row["AC"]+row["CD"]-row["AD"])<1e-10,"paired decomposition")
    return dict(row,interaction=row["BD"]-row["AC"])


def paired(scores):
    cells = {}
    daily = {}
    for freq in FREQ:
        s = scores[freq]
        cells[freq] = {seed:{a:s["per_seed"][seed][a]["I_mae"] for a in ARMS} for seed in SEEDS}
        dates = sorted(s["truth"])
        daily[freq] = {}
        for day in dates:
            rows = [r["strata"]["all"] for r in s["daily"] if r["key"]["date"]==day]
            require(len(rows)==5,day)
            daily[freq][day] = {a:st.mean([r["absolute"][a]/r["count"] for r in rows]) for a in ARMS}
    for table,keys in ((cells,SEEDS),(daily,dates)):
        table[ALL] = {j:{a:st.mean([table[f][j][a] for f in FREQ]) for a in ARMS} for j in keys}
    result = {}
    for f,rows in cells.items():
        by_draw = {e:dict(v,**differences(v)) for e,v in rows.items()}
        agg = {k:summary([r[k] for r in by_draw.values()]) for k in by_draw["42"]}
        delta = agg["AD"]["mean"]
        gains = {d:differences(v) for d,v in daily[f].items()}
        drop = {d:{p:st.mean([r[p] for day,r in gains.items() if day!=d]) for p in PAIRS} for d in dates}
        for p in PAIRS:
            require(abs(st.mean([r[p] for r in gains.values()])-agg[p]["mean"])<1e-10,(f,p))
        result[f] = dict(per_seed=by_draw,metrics=agg,days=gains,exclude=drop,
                         improvement=100*delta/agg["A"]["mean"])
    return result


def summarize(plan):
    opening = bundle.verify_opening(plan)
    root = product(plan,"test")
    immutable(root/"dispatch.json",dispatch.audit(plan))
    immutable(root/"plan.json",plan)
    details = {}
    for split in SPLITS:
        scores = {}
        for key,case in plan["cases"].items():
            folder = product(plan,split)/key
            path = folder/"scores.json"
            ok = read(folder/("verified.json" if split=="validation" else "scored.json"))
            require(ok["passed"] and ok["scores"]==sha(path),path)
            s = read(path)
            require(s["case"]==key and s["split"]==split and set(s["parent_s42"])==set(SEEDS)
                    and (split=="validation" or s["native_primary_checked"]),key)
            require(all(s["per_seed"][e][a]["points"]==(1557848 if split=="validation" else 1947310)
                        for a in ARMS for e in SEEDS),path)
            scores[case["frequency"]] = s
        require(set(scores)==set(FREQ) and len({identifier(s["truth"]) for s in scores.values()})==1,split)
        details[split] = paired(scores)
    immutable(root/"paired.json",dict(opening=opening,plan=identifier(plan),results=details))
    immutable(root/"acceptance.json",dict(cells_per_split=16,samples_per_split=80,
              parameters=24,alphas=8,trained=8,reused=16,paired=sha(root/"paired.json"),
              sources={k:bundle.contents(bundle.package(plan,c),c) for k,c in plan["cases"].items()}))


def render(plan):
    bundle.verify_opening(plan)
    root = product(plan,"test")
    result = read(root/"paired.json")["results"]
    scores, fits, manifests = {},{},{}
    for k,c in plan["cases"].items():
        f = c["frequency"]
        scores[f] = read(root/k/"scores.json")
        fits[f] = read(product(plan,"validation")/k/"calibration.json")
        manifests[f] = {r:read(bundle.package(plan,c)/(r+".json")) for r in OLD+NEW}
    lines = ["# 宣城 5%–15% 同片补全的高低流量历史先验与双路修正", "",
             "主比较为 D 对 A。表中流入 MAE 单位为辆/道路/5 分钟，含真零。差值按起点减终点计算，正值表示改善。", ""]
    def emit(*values):
        lines.append("| "+" | ".join(str(v) for v in values)+" |")
    def table(headers):
        lines.append("")
        emit(*headers)
        emit(*(["---"]*len(headers)))
    def fmt(x):
        return "不可识别" if x is None else f"{x:.7f}"
    def spread(m):
        return fmt(m["mean"])+" ± "+fmt(m["std"])
    def text(*items):
        lines.extend(["",*items])
    counts = lambda xs:"/".join(str(sum(fn(x) for x in xs)) for fn in
                                (lambda x:x>0,lambda x:x==0,lambda x:x<0))
    def mean(f,k,metric="I_mae"):
        return scores[f]["summary"][k][metric]["mean"]
    def average(k):
        return st.mean([mean(f,k) for f in FREQ])
    def gain(f,p):
        return result["test"][f]["metrics"][p]["mean"]
    def sections(f,scope):
        data = [d["strata"][scope] for d in scores[f]["daily"]]
        n = sum(r["count"] for r in data)
        values = {a:sum(r["absolute"][a] for r in data)/n if n else None for a in ("R","U","P",*ARMS)}
        contrib = {p:st.mean([d["contributions"][p] for d in data]) for p in PAIRS}
        return n,values,contrib

    for split,title in (("test","测试"),("validation","验证")):
        text("## "+title+"流入 MAE")
        table(["频率",*ARMS,"A−D","相对改善"])
        for f in (*FREQ,ALL):
            row = result[split][f]
            emit(f,*(spread(row["metrics"][a]) for a in ARMS),spread(row["metrics"]["AD"]),
                 f'{row["improvement"]:.5f}%')
        if split=="test":
            prior = average("R")-average("U")
            after = gain(ALL,"AD")
            fixed = gain(ALL,"AC")
            neg = [f for f in FREQ if gain(f,"AD")<0]
            vals = [(r["AD"],f,e) for f in FREQ for e,r in result["test"][f]["per_seed"].items()]
            worst = min(vals)
            text("### 主结论",
                 f"高低半拼接先验 U 相对 R 的四频流入 MAE 变化为 {fmt(prior)}，"
                 f"流出变化为 {fmt(st.mean([mean(f,'R','O_mae')-mean(f,'U','O_mae') for f in FREQ]))}。"
                 f"保留共享修正参数时 A−C 为 {fmt(fixed)}，采用分区修正时 B−D 为 {fmt(gain(ALL,'BD'))}。"
                 + (f"共享参数下，双路修正后保留的带符号流入差值占先验差值 {fixed/prior*100:.3f}%。" if prior else ""),
                 f"分参数在全网先验下的边际改善 A−B 为 {fmt(gain(ALL,'AB'))}，"
                 f"在拼接先验下 C−D 为 {fmt(gain(ALL,'CD'))}。"
                 + ("在本批平均误差上，分区参数对拼接先验有帮助。" if gain(ALL,"CD")>0 else
                    "在本批平均误差上，拼接先验没有显示出使用两套参数的必要性。"),
                 f"D 对 A 的全网改善为 {fmt(after)}。退化频率为 {'、'.join(neg) or '无'}。"
                 f"最差配对是 {worst[1]} 的 e{worst[2]}，A−D 为 {fmt(worst[0])}。"
                 + ("以压低平均 MAE 为目标时，多一次先验前向有收益。" if after>0 else
                    "仅按本批平均 MAE，多一次先验前向不值得。")
                 + "没有独立测量部署延迟，无法由此推断实时服务的性价比。")
            for h,title_h in (("H","高"),("L","低")):
                contribution = st.mean([sections(f,h)[2]["AD"] for f in FREQ])
                text(f"{title_h}半 R−U 为 {fmt(average('R_'+h)-average('U_'+h))}，"
                     f"对全网 A−D 贡献 {fmt(contribution)}。")
    text("## 设计与配对分解",
         "T、H、L 看 12 片，R、RH、RL 只看前 11 片，统一补全末片。训练为 4 月 1–21 日排除 9 日，"
         "验证 22–25 日，测试 26–30 日。完整训练日 288 槽定义固定道路类，277 个末片目标用于训练与流入总量。"
         "1,406 条道路中 C0–C3 各有 421、282、281、422 条，保留训练均值为零的道路。"
         "每角色训练损失为责任区四态投影后 MAE 加 0.5 倍投影前 MAE。主轮按验证流入，副轮按同轮目标函数择最早最小值。",
         "A、B 使用 T/H/L/R，C、D 使用 T/H/L/RH/RL。A、C 全网共用一对参数，B、D 逐半标定。"
         "每频在全部验证采样上按道路半区拟合 α。六次三角域求解均以 T 为基准，实际两路等量修正基于共享 P，存量不变。"
         "不裁剪负值。每频每组每个 e 有 1,557,848 个验证点和 1,947,310 个测试点。",
         "固定训练采样、日程、scaler 拟合和模型种子各 42。按 e 完全配对。四频先在同一 e 内等权，再取五个 e 的均值与样本标准差。"
         "标准差只反映车辆评估抽样差异。交互为 (B−D)−(A−C)，两个路径和逐 e 核对误差小于 1e−10。")
    table(["划分","频率","A−B","A−C","B−D","C−D","A−D","交互"])
    for split in SPLITS:
        for f in (*FREQ,ALL):
            emit(split,f,*(spread(result[split][f]["metrics"][p]) for p in (*PAIRS,"interaction")))
    text("## 验证标定与主副选轮","参数表的边界依次为 λ=0、λ=1、b=0、b=8λ，b=λK。高低半各用 3,894,620 点，全网用 7,789,240 点。")
    table(["频率","SX","SY","p","α 高","α 低",*OLD,*NEW])
    for f in FREQ:
        fit = fits[f]
        train = fit["proof"]["training"]
        emit(f,int(train["SX"]),int(train["SY"]),*(fmt(fit["params"][k]) for k in ("p","alpha_H","alpha_L")),
             *("/".join(str(manifests[f][r]["selection"]["winners"][k]["number"]) for k in ("I","J")) for r in OLD+NEW))
    text("选轮从 1 起算，主轮/副轮。仅主轮参与融合。")
    table(["频率","组","范围","λ","b","K","边界","绝对 gap","共线"])
    for f in FREQ:
        for a,pairs in fits[f]["proof"]["solves"].items():
            for scope,v in pairs.items():
                emit(f,a,scope,fmt(v["a"]),fmt(v["b"]),fmt(v["K"]),"".join(str(int(x)) for x in v["boundary"]),
                     f'{v["gap"]:.2e}',v["collinear_directions"])
    text("## 测试误差与分区贡献","U 表示 RH/RL 按道路拼接的四态。P 为共同修正前输出。贡献以全网点数为分母，两半相加等于全网改善。")
    table(["频率","区域","R 流入","U 流入","R 流出","U 流出","P 流入",*ARMS,"A−D 贡献"])
    for f in FREQ:
        for scope in ("all","H","L"):
            k = "" if scope=="all" else "_"+scope
            emit(f,scope,*(fmt(mean(f,r+k,m+"_mae")) for m in ("I","O") for r in ("R","U")),
                 *(fmt(mean(f,r+k)) for r in ("P",*ARMS)),fmt(sections(f,scope)[2]["AD"]))
    text("### 事后分层","按测试真值为零、正流入且漏观、部分观测流入为正划分。各分层独立列出实际点数和全网贡献。")
    table(["频率","层","点数","R","U","P",*ARMS,*[p[0]+"−"+p[1]+" 贡献" for p in PAIRS]])
    for f in FREQ:
        for scope in ("H","L","C0","C1","C2","C3","zero","missed","seen"):
            n,v,c = sections(f,scope)
            emit(f,scope,n,*(fmt(x) for x in v.values()),*(fmt(x) for x in c.values()))
    for f in FREQ:
        worst,layer = (min((sections(f,k)[2]["AD"],k) for k in keys)
                       for keys in (("C0","C1","C2","C3"),("zero","missed","seen")))
        text(f"{f} 的最小道路类贡献来自 {worst[1]}（{fmt(worst[0])}），最小观测分层贡献来自 {layer[1]}（{fmt(layer[0])}）。")
    text("### 测试补充指标","WAPE 以百分比计，守恒残差列为五采样最大绝对残差。")
    table(["频率","组","流入 RMSE","流入 WAPE","流出 MAE","期初 MAE","期末 MAE","最大残差"])
    for f in FREQ:
        for a in ARMS:
            emit(f,a,*(fmt(mean(f,a,k)) for k in ("I_rmse","I_wape","O_mae","N0_mae","N1_mae")),
                 fmt(max(s[a]["residual_max"] for s in scores[f]["per_seed"].values())))
    text("## 各采样与逐日反例")
    for split in SPLITS:
        text("### "+split)
        table(["频率","e",*ARMS,"A−D"])
        for f in (*FREQ,ALL):
            for seed,r in result[split][f]["per_seed"].items():
                emit(f,seed,*(fmt(r[k]) for k in (*ARMS,"AD")))
        text("以下每格是五采样逐日平均 A−D / 去掉该日后 A−D，星号表示去日后方向逆转。")
        table(["频率","日胜/平/负",*list(result[split][ALL]["days"])])
        for f in (*FREQ,ALL):
            row = result[split][f]
            values = [v["AD"] for v in row["days"].values()]
            emit(f,counts(values),*(fmt(d["AD"])+" / "+fmt(row["exclude"][day]["AD"])+
                 ("＊" if row["exclude"][day]["AD"]*row["metrics"]["AD"]["mean"]<0 else "")
                 for day,d in row["days"].items()))
    text("## 复现、成本与证据",
         "同频同训练采样逐点比较父批 T、P、Q，流入 MAE 按五个 e 分别复算。点值容差 2e−4，指标容差 2e−5，"
         "参数绝对容差 1e−10，p 使用未舍入精确值。独立公式容差 1e−10。末片干预要求所有先验隐状态、投影前后最大差值为零，历史干预须有变化。")
    table(["频率","T 最大指标差","P 最大指标差","Q 最大指标差","Q 最大逐点差","最大参数差"])
    for f in FREQ:
        key = scores[f]["case"]
        qc = read(root/key/"predictions_qc.json")
        gaps = read(product(plan,"validation")/key/"parent_parameters.json")["gaps"]
        emit(f,*(f'{max(r[k]["gap"] for r in scores[f]["parent_s42"].values()):.3g}' for k in ("T","P","A")),
             f'{max(r["parent"]["A"]["max_abs"] for r in qc.values()):.3g}',f'{max(gaps.values()):.3g}')
    gpu = read(root/"dispatch.json")
    text(f"本批 8 个新角色各训练 100 轮，复用 16 个冻结角色，推理每个条件 A/B 各需 4 次模型前向，C/D 各需 5 次。"
         f"GPU4 全程并发峰值 {gpu['peak']}。故障尝试 {len(gpu['failed'])} 次，记录见 controller/failures 和 dispatch.json。"
         "验证确定全部参数后一次统一开测，测试只用于评估。单城市、单训练抽样和单模型种子的结果不支持训练稳定性或跨城市外推。",
         f"功能分化分支 `{plan['branch']}`，计划提交 `{plan['code']}`。父批 `{plan['config']['parent']['batch']}`，"
         f"只读参考 `{plan['config']['parent']['ref']}`。CPU2 联合原件位于 `{root.parent.relative_to(dr.output_root())}`，"
         f"代次 `{plan['generation']}` 加 _validation、_seal、_test。"
         "plan.json 绑定正式 run、采样与回执。calibration.json 保留轨迹和界，scores.json、paired.json 与逐日 NPZ 可复算。"
         "A/B 的 U 引用 R，C/D 共用 U。每组同名数组为 Q，后缀 _delta、_shift 分别是两路增量和等量修正。"
         f"训练就绪和运行记录位于 `.trafficflow-snapshots/{plan['batch']}/{plan['generation']}/`。")
    return "\n".join(lines)+"\n"
