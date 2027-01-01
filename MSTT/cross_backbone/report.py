"""Paired tables from verified original-scale, per-draw scores."""
from datetime import datetime

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import read, require, sha
from .protocol import BATCH, BASE, FREQ, ROLES, SEEDS, SPEC, final, freeze, information, product, scratch
from .references import MEASURES

MODELS = ("staeformer","stid","graph_wavenet")
LABEL = dict(staeformer="STAEformer", stid="STID", graph_wavenet="GWN", timee="TimeE")
STAGES = dict(T="T", P="four_P", Q="four")
PAIRS = (("I2I","T"),("T","P"),("P","Q"),("T","Q"),("I2I","Q"))
ALL = ("I2I","T","P","Q","TimeE_T","TimeE_P","TimeE_Q")


def fmt(value, n=5):
    return "—" if value is None else f"{value:.{n}f}"


def table(lines, header, rows):
    lines.extend(["", "| " + " | ".join(header) + " |", "|" + "---|"*len(header)])
    for row in rows:
        require(len(row) == len(header), (header, row))
        lines.append("| " + " | ".join(str(x).replace("|", "／") for x in row) + " |")
    lines.append("")


def summary(v):
    return fmt(np.mean(v))+" ± "+fmt(np.std(v, ddof=1))


def directions(v):
    a = np.asarray(v)
    return "/".join(str(int(c.sum())) for c in (a>0, a==0, a<0))


def cost_table(lines, plan, dispatch):
    lines += ["## 成本和主轮来源", "",
              "每格按 T、H、L、R 排列，轮次从 1 开始。训练秒数合计每轮更新和五采样验证。"
              "GPU 时累加成功进程从进入计算到输出的墙钟，含装载、回放、写盘和测试。"
              "中断后续跑的任务另计中断进程从首次实际更新至控制器确认退出的近似占卡时间，已计入总数。"
              "显存为单任务 PyTorch 峰值分配。历史记录缺项留空，异机时间只供参考。"]
    attempts = read(product("test") / "dispatch.json")["exits"]
    interrupted = {}
    for t in attempts:
        if t["status"] == "failed" and t["actual"]:
            start = read(scratch()/"attempts"/t["token"]/"started.json")["time"]
            duration = (datetime.fromisoformat(t["ended"])-datetime.fromisoformat(start)).total_seconds()
            name = t["job"]["name"]
            interrupted[name] = interrupted.get(name, 0) + duration
            lines.append(f"- {name} 的中断尝试 `{t['token']}` 计入 {duration/3600:.3f} GPU 时。")
    costs, details, controls = [], [], []
    for model in MODELS:
        for f in FREQ:
            key = model+"_"+f
            jobs = [plan["cases"][key]["jobs"][r] for r in ROLES]
            roots = [final(j) for j in jobs]
            rows = [read(p/"run_metadata.json") for p in roots]
            gpu = [dispatch["successes"][stage+"_"+j["name"]] for j in jobs for stage in ("train","test")]
            duration = sum(v["seconds"] for v in gpu) + sum(interrupted.get(j["name"], 0) for j in jobs)
            params = [v["parameter_count"] for v in rows]
            require(len(set(params)) == 1, key)
            costs.append([LABEL[model], f, params[0], sum(params), "/".join(str(v["epochs"]) for v in rows),
                          fmt(sum(v["train_seconds"] for v in rows),1),
                          fmt(duration/3600,3), fmt(max(v["peak_mib"] for v in gpu+rows),1)])
            for job, row in zip(jobs, rows):
                details.append([job["name"], row["epochs"], row["winners"]["I"]["epoch"],
                                row["winners"]["J"]["epoch"], fmt(row["train_seconds"],1),
                                fmt(row["peak_mib"],1), row["hashes"]["I"][:14]])
            src = plan["references"]["native"]["cases"][key]
            old = read(dr.output_root()/src["path"]/"run_metadata.json")
            controls.append([LABEL[model], f, src["run"], src["epoch"], old.get("gpu_name","—"),
                             old.get("parameter_count","—"), old.get("epochs_executed","—"),
                             fmt(old.get("train_wall_time_sec"),1), fmt(old.get("peak_gpu_memory_allocated_mb"),1)])
    table(lines, ["主干","频率","单角色参数","系统参数","实际轮次","训练秒","GPU 时","峰值 MiB"], costs)
    table(lines, ["本批运行号后缀","轮数","主轮","副轮","训练秒","峰值 MiB","主权重 SHA-256 前缀"], details)
    table(lines, ["I2I","频率","原运行号","主轮原索引","硬件","参数","轮数","训练秒","峰值 MiB"], controls)
    lines += ["TimeE 同条件 s42 的历史运行耗时采用原记录 wall_seconds，含义与本批训练秒不同。"]
    rows = []
    for f, source in plan["references"]["timee"]["cases"].items():
        files = [dr.output_root()/source["jobs"][r]["path"]/"run_metadata.json" for r in ROLES]
        meta = [read(v) for v in files]
        rows.append([f, source["key"], meta[0]["parameter_count"], sum(v["parameter_count"] for v in meta),
                     "/".join(str(v["epochs_in_history"]) for v in meta),
                     "/".join(str(v["best_epoch"]) for v in meta), fmt(sum(v["wall_seconds"] for v in meta),1)])
    table(lines, ["频率","TimeE 条件","T 参数","系统参数","实际轮次","主轮原索引","历史总秒"], rows)


def write(plan, old, dispatch):
    folder = product("test")
    keys = [m+"_"+f for m in MODELS for f in FREQ]
    scores = {k:read(folder/k/"scores.json") for k in keys}
    val = {k:read(product("validation")/k/"scores.json") for k in keys}
    proof = {k:read(product("validation")/k/"verified.json") for k in keys}
    fits = {k:read(product("validation")/k/"calibration.json") for k in keys}
    opening = read(folder/"opening.json")
    observations = {}
    for k in keys:
        observations[k] = {}
        for s in map(str,SEEDS):
            sample = scores[k]["per_seed"][s]
            observations[k][s] = {**old[k][s], **{label:{m:sample[stage]["I_"+m] for m in MEASURES}
                                                      for label,stage in STAGES.items()}}
    def v(k, stage, metric="mae"):
        return np.asarray([observations[k][str(s)][stage][metric] for s in SEEDS], dtype="f8")
    def avg(kk, stage, metric="mae"):
        return np.mean([v(k,stage,metric).mean() for k in kk])
    def diff(k,a,b,m="mae"):
        return v(k,a,m).mean()-v(k,b,m).mean()
    def gain(kk, a, b, m="mae"):
        start = avg(kk,a,m)
        return f"{start-avg(kk,b,m):+.5f} ({100*(start-avg(kk,b,m))/start:+.2f}%)"
    def pair(kk, stage):
        return " / ".join(fmt(avg(kk,stage,m)) for m in ("mae","rmse"))
    def group(model):
        return [model+"_"+f for f in FREQ]
    def names(kk):
        return "、".join(kk) if kk else "无"
    def wins(kk,a,b):
        return sum(diff(k,a,b)>0 for k in kk)
    overview = {m:{stage:{metric:float(avg(group(m),stage,metric)) for metric in MEASURES}
                   for stage in ALL} for m in MODELS}
    freeze(folder/"paired.json", dict(per_seed=observations, equal_frequency=overview))
    worst = min(keys, key=lambda k:diff(k,"I2I","Q"))
    best = min(MODELS, key=lambda m:avg(group(m),"Q"))
    relative = max(MODELS, key=lambda m:1-avg(group(m),"Q")/avg(group(m),"I2I"))
    lines = ["# 宣城 5%–15% 四频重建的跨主干比较", "",
             f"批次 `{BATCH}` · GPU4 · `{plan['site']['branch']}` · 实现 `{plan['code']}`", "",
             f"完整方法在 {wins(keys,'I2I','Q')}/12 个条件降低了自身 I2I 的流入 MAE。"
             f"差值最小的是 {worst}，改善 {gain([worst],'I2I','Q')}。"
             f"三种新主干中，四频平均 Q 最低的是 {LABEL[best]}，相对自身基线改善比例最大的是 {LABEL[relative]}。", "",
             "## 论文简表", "",
             "每格为 MAE / RMSE，先在各评估采样内算两项指标，再等权平均五采样和四频。"
             "末片全网流入含真零，保留负值，单位为辆/路段/5 分钟。正改善等于起点误差减终点误差。"]
    table(lines, ["主干","原生 I2I","T","P","Q","I2I→Q MAE 改善","改善频率"],
          [[LABEL[m], *[pair(group(m),a) for a in ALL[:4]], gain(group(m),"I2I","Q"), wins(group(m),"I2I","Q")]
           for m in MODELS] + [["TimeE s42","—",*[pair(group("stid"),s) for s in ALL[4:]],"—","—"]])
    lines += ["## 十二条件主表", ""]
    table(lines, ["主干","日程","I2I","T","P","Q","MAE 改善","RMSE 改善"],
          [[LABEL[m],f,*[pair([m+"_"+f],s) for s in ALL[:4]],
            *[gain([m+"_"+f],"I2I","Q",a) for a in ("mae","rmse")]] for m in MODELS for f in FREQ])
    table(lines, ["同条件日程","TimeE T","TimeE P","TimeE Q","Q 最低主干","与次名 MAE 差"],
          [timee_rank(f, pair, avg) for f in FREQ])
    lines += ["## 增量及稳定性", "",
              "胜/平/负按未舍入值统计。每个条件以同频同采样相减，百分数使用配对起点均值作分母。"
              "H/L 与 R 共增加三次训练。T→P 衡量加入两位专家后的变化，P→Q 衡量按 T 标定、在 P 上双路修正的变化。"
              "I2I→T 同时改变六通道、门控、联合监督与动态守恒，无法归因到单一组件。"]
    table(lines, ["条件","I2I→T","T→P","P→Q","T→Q","I2I→Q"],
          [[k,*[gain([k],a,b) for a,b in PAIRS]] for k in keys])
    rows = []
    for model in (*MODELS,"all"):
        kk = keys if model == "all" else group(model)
        for a,b in PAIRS:
            rows.append([LABEL.get(model,"合计"), a+"→"+b, gain(kk,a,b), gain(kk,a,b,"rmse"),
                directions([diff(k,a,b) for k in kk]), directions([v(k,a)-v(k,b) for k in kk]),
                directions([diff(k,a,b,"rmse") for k in kk]), directions([v(k,a,"rmse")-v(k,b,"rmse") for k in kk])])
    table(lines, ["主干","阶段","MAE 改善","RMSE 改善","MAE 格","MAE 采样","RMSE 格","RMSE 采样"],rows)
    for a,b in PAIRS:
        lines += [f"- {a}→{b} 的 MAE 退化格为 {names([k for k in keys if diff(k,a,b)<0])}。"]
    lines += ["", "去掉单个频率后的最小与最大三频平均 MAE 改善如下。区间跨零时，方向随频率组合改变。"]
    def leave(model,a,b):
        gains = [diff(k,a,b) for k in group(model)]
        subset = [(sum(gains)-x)/3 for x in gains]
        return fmt(min(subset))+" 至 "+fmt(max(subset))
    table(lines, ["主干",*[a+"→"+b for a,b in PAIRS]], [[LABEL[m],*[leave(m,a,b) for a,b in PAIRS]] for m in MODELS])
    lines += ["## 验证与标定", "",
              "按训练日有效末片去重计算 c 和 p。高低半各自使用验证集加权下中位数。"
              "校正以全网 T 标定 λ=a 和 b，部署时换用 P。a=0 时 K 不可识别，修正量为零。"
              "间隙证明目标值精度，参数唯一性需另证。"]
    calibration, validation, regions = [], [], []
    for k in keys:
        p, cert = fits[k]["params"], fits[k]["proof"]["reference"]
        errors = proof[k]["selection"]
        gap = max(max(v["selection"], v["objective"], *[e for row in v["per_seed"].values()
                                                      for e in row.values()]) for v in errors.values())
        boundary = [s for s,flag in zip(("a=0","a=1","b=0","b=8a"),cert["boundary"]) if flag]
        boundary += [f"α{r}={p['alpha_'+r]:g}" for r in "HL" if p["alpha_"+r] in (0,1)]
        calibration.append([k,*[fmt(p[name],8) for name in ("c","p","alpha_H","alpha_L","lambda","b","K")],
                            f"{cert['gap']:.3g}", f"{gap:.3g}", "、".join(boundary) or "内部"])
        stages = val[k]["summary"]
        validation.append([k,*[fmt(stages[s]["I_mae"]["mean"]) for s in STAGES.values()],
                           *[fmt(diff(k,a,b)) for a,b in PAIRS[1:4]]])
        for a,b in PAIRS[1:4]:
            pair_key = STAGES[b]+" vs "+STAGES[a]
            r = scores[k]["pairs"][pair_key]
            regions.append([k,a+"→"+b,fmt(val[k]["pairs"][pair_key]["gain"]),fmt(r["gain"]),
                            *[fmt(r["layers"][area]["all"]["gain"]) for area in ("high","low")],
                            *[fmt(r["days"][d]) for d in sorted(r["days"])]])
    table(lines, ["条件","c","p","αH","αL","λ","b","K","间隙","选轮回放最大差","边界"],calibration)
    table(lines, ["条件","验证 T","验证 P","验证 Q","测试 T→P","测试 P→Q","测试 T→Q"],validation)
    table(lines, ["条件","阶段","验证改善","测试改善","高半","低半","04-26","04-27","04-28","04-29","04-30"],regions)
    for a,b in PAIRS[1:4]:
        sign = [k for k in keys if val[k]["pairs"][STAGES[b]+" vs "+STAGES[a]]["gain"] > 0 and diff(k,a,b)<0]
        lines += [f"- {a}→{b} 在验证改善、测试退化的组合为 {names(sign)}。"]
    lines += ["", "α=0 时对应半区使用 T，α=1 时完全使用专家。验证优化针对流入，"
              "部署同时更新流入与流出且换用融合基底，验证目标的下降无法保证测试 Q 改善。日期与观测抽样也会改变误差分布。"]
    lines += ["", "## 逐采样和四态诊断", "",
              "验证和测试的逐日、各通道、守恒及负预测详表保存在各条件 scores.json。"
              "下表按测试采样 42–46 排列，均值 ± 样本标准差使用 ddof=1。五次评估共享训练、日期和真值。"
              "WAPE 与正真值 MAPE 的单位为 %。TimeE 只列一次。"]
    seed_rows, states = [], []
    for k in keys:
        for s in (ALL if k.startswith("staeformer") else ALL[:4]):
            label = k if not s.startswith("TimeE") else k.split("_")[-1]
            seed_rows.append([label,s,*[summary(v(k,s,m)) for m in MEASURES],
                              *[" / ".join(fmt(x) for x in v(k,s,m)) for m in ("mae","rmse")]])
        for name in ("T","H_supervised","H","L_supervised","L","R","four_P","four"):
            row = scores[k]["summary"][name]
            states.append([k,name,*[fmt(row[a+"_mae"]["mean"]) for a in ("I","O","N0","N1","all")],
                          fmt(row["I_negative_prediction_fraction"]["mean"]*100,3),
                          f"{row['residual_mae']['mean']:.2e}",
                          f"{max(r[name]['residual_max'] for r in scores[k]['per_seed'].values()):.2e}"])
    table(lines, ["条件","方法","MAE","RMSE","WAPE","MAPE+","逐采样 MAE","逐采样 RMSE"],seed_rows)
    lines += ["H_supervised 和 L_supervised 各 703 路，H、L 单独行是全网诊断。four_P 是 P，four 是 Q。"]
    table(lines, ["条件","阶段","I","O","N₀","N₁","四态","负流入 %","残差绝对均值","残差最大绝对值"],states)
    cost_table(lines, plan, dispatch)
    provenance(lines, plan, dispatch, proof, opening)
    lines += ["## 结论与边界", ""]
    for m in MODELS:
        kk = group(m)
        transfer = [k.split("_")[-1] for k in kk if diff(k,"I2I","Q")>0]
        single = [k.split("_")[-1] for k in kk if diff(k,"I2I","T")>0 and diff(k,"T","Q")<=0]
        lines += [f"- {LABEL[m]} 的 Q 优于 I2I 的频率为 {names(transfer)}。"
                  f"T 优于 I2I 而继续到 Q 未再改善的频率为 {names(single)}。"
                  f"专家和修正分别改善 {wins(kk,'T','P')}/4、{wins(kk,'P','Q')}/4，"
                  f"相对 T 增训三个角色的净收益为 {gain(kk,'T','Q')}。"]
    lines += ["", "结果限于宣城本区间、这套四频和一个训练随机种子。原生 I2I 为历史标量，"
              "未作逐路配对、显著性外推或额外组件归因。"]
    body = ("\n".join(lines).rstrip()+"\n").encode()
    if (folder / "REPORT.md").exists():
        require((folder / "REPORT.md").read_bytes() == body, "report conflict")
    else:
        ar.atomic(folder / "REPORT.md", body)
    return body


def timee_rank(f, pair, avg):
    names = {LABEL[m]:avg([m+"_"+f],"Q") for m in MODELS}
    keys = ["stid_"+f]
    names["TimeE"] = avg(keys, "TimeE_Q")
    order = sorted(names, key=names.get)
    return [f,*[pair(keys,s) for s in ALL[4:]],order[0],fmt(names[order[1]]-names[order[0]])]


def provenance(lines, plan, dispatch, proof, opening):
    refs = plan["references"]
    state = read(product("test")/"dispatch.json")
    workers = dispatch["successes"]
    lines += ["## 设计与验收证据", "",
        f"沿用 main `{SPEC['main_source']}` 的 four，历史交付 `{SPEC['main_delivery']}`。"
        "本批仅 m42、s42。原始训练为 20 日，验证 4 日，测试 5 日。每日 288 片，末槽 11–287，"
        "每个采样验证 1,108 窗，测试 1,385 窗。五采样每格分别 7,789,240 和 9,736,550 个流入点。"
        "日程和归一化拟合种子为 42，统计粒度始终为 5 分钟。", "",
        "按训练全日均值稳定排序，四组 421、282、281、422，含 254 条训练真零道路。"
        f"掩码摘要 `{information('1h')['groups']['class_array_sha256']}`。"
        "输入依次为 I、O、N₀、N₁、零填充平均速度与计数。四个 1→8→8 MLP 经 2×sigmoid 门控得到 32 维值，初始乘数 1。"
        "H/L 只对责任区直接监督与选轮。R 切掉末片六通道后编码 11 片并补零。"
        "取逐路特征和标准化 raw 四态生成动态 softmax 权重，在物理量上投影。损失为末片四态 MAE(final) 加 0.5 MAE(raw)。"
        "每轮五采样责任区 final 流入 MAE 取最早最小，副轮按同次目标，严格回载主轮。", "",
        "TimeE 的训练预算为 AdamW、批量 16/32、100 轮、预热后余弦。"
        "STAEformer 使用 Adam 0.001、权重衰减 0.0005、批量 6、第 15/30/50 轮后乘 0.1、"
        "上限 300 轮、耐心 20、不裁梯度。STID 采用 Adam 0.002，第 1/50/80 轮后乘 0.5。"
        "GWN 为 Adam 0.001 固定。后两者均批量 64、权重衰减 0.0001、梯度范数上限 5、固定 100 轮。", "",
        "STAEformer 的数值投影含一次日内分数和星期整数，另有各 24 维身份和 80 维自适应嵌入。"
        "三层时间再三层空间，全局四头注意力，混合读出 12×152。STID 展平每片 32+2，特征维最快，"
        "末槽显式时间索引和节点各 32 维，三层残差 MLP。GWN 输入轴 B,C,N,T，左补一片，"
        "感受野 13，膨胀 1/2 重复四次，静态支撑为有向 W 和转置各自行归一化，另有自适应邻接。"
        "原生图路径绕过 residual_convs，末层跳连在最后图卷积前取出，故最后 gconv 和 BN 不接收输出梯度。"
        "逐参数梯度和真实形状见各角色 gradients.json。"]
    shapes = []
    for m in MODELS:
        job = plan["cases"][m+"_30min"]["jobs"]["T"]
        tr = read(final(job)/"gradients.json")["trace"]
        shapes.append([LABEL[m],*[str(tr[k]) for k in ("dynamic","gate","value","head_in","readout","aligned")]])
    table(lines, ["主干","T 输入","门控","门控值","原生头输入","四态","守恒特征"], shapes)
    lines += ["每个评估采样在首批验证窗口将末槽六通道标准化值整体加一。原始和投影输出最大绝对变化如下。"
              "R 的独立输出必须不变，Q 通过创新项读取 X。"]
    rows, findings = [], []
    for key,c in plan["cases"].items():
        values = []
        for r in ROLES:
            changes = read(final(c["jobs"][r])/"validation_sampling_metrics.json")["interventions"].values()
            values.append(" / ".join(fmt(max(x["max_abs"][a] for x in changes),7) for a in ("raw","final")))
            weights = read(product("seal") / key / (r+".json"))["encoder_max"]
            if all(x.get("full_panel") for x in changes):
                initial = min(x["initial_max_abs"]["final"] for x in changes)
                findings.append(f"- {key} {r} 主轮对末片无响应。五采样各 1,108 窗 raw、final、投影权重变化均为 0。"
                    f"首批钩子验证六通道到达四个值编码器与门控，原始初始化同一干预下 final 最大变化的采样最小值为 {initial:.6g}。"
                    f"主轮五个入口权重绝对值最大仅 {max(weights.values()):.3e}，低于 FP32 最小正规数，门控值表示未变。"
                    "保留原主轮与全部分数。不能据此认定该专家利用了动态观测。")
            elif weights["gate"] < np.finfo("f4").tiny:
                findings.append(f"- {key} {r} 主轮的门控输入权重绝对值最大为 {weights['gate']:.3e}，"
                                "低于 FP32 最小正规数。联合扰动的结果无法证明速度门控单独有效。")
        rows.append([key,*values])
    table(lines, ["条件","T raw / final","H","L","R"], rows)
    lines += findings + [""]
    lines += [f"整批开放时间 {opening['time']}，代码 `{opening['code']}`，记录摘要 `{ar.identifier(opening)}`。"
              f"GPU4 使用 {', '.join(sorted({read(scratch()/'attempts'/t['attempt']/'started.json')['gpu'] for t in workers.values()}))}。"
              f"派发成功 {len(workers)} 项，尝试 {dispatch['attempts']} 次，预留及运行峰值 {dispatch['peak']} 张。"
              f"锁竞争或锁内回退 {dispatch['waits']} 次。"
              "同机以物理 UUID 争用系统统一锁，未由锁路径相同推断跨队列实测互斥。", "",
              f"联合原件均相对 CPU2 输出根，公共前缀 `{BASE}`。"
              "g01_plan/plan.json 列出全部身份。g01_seal 含主轮、参数、输入与角色来源。"
              "g01_validation 与 g01_test 逐条件包含 scores.json、verified.json 及逐点数组。"
              "g01_test/runs.json 绑定各完整训练目录与回执。g01_test/dispatch.json 和 attempts 保存派发和进程证据。"
              "每项正式训练路径为清单中的 result_rel，运行号为批次加下划线与成本表后缀。", "",
              "对照证据来自下列回执。I2I 从 inventory_168、sampling_840、anchors_96 按完整路径反查 60 条 per_seed，"
              "证据 A。原运行已清理权重和逐点预测。TimeE 由同代次 opening、manifest、验证证明、输入、真值与逐采样评分配对。"]
    table(lines, ["对照","原件","回执"], [[k,v["path"],v["receipt"]] for k,v in
          {"I2I":refs["native"]["receipt"], **refs["timee"]["receipts"]}.items()])
    lines += ["I2I 叶子遵循 `datasets/variable_<频率>_p5_p15/physical_independent_fcd_v1/<主干>/"
              "in_inflow__out_inflow/p5_p15/variable_p5_p15_train42_eval5/seed_42/<原运行号>`。"
              "TimeE 的运行号为 g1f5d27a、条件与角色以下划线连接。完整相对路径见 g01_plan/references.json。"]
    errors = [t for t in state["exits"] if t["status"] == "failed"]
    lines += ["", f"失败的 GPU 尝试共 {len(errors)} 次。修复记录见相应代次的 repairs 和 failures（若有）。"]
    for repair in sorted((scratch()/"repairs").glob("*.json")):
        entry = read(repair)
        lines += [f"- `{entry['code']}` {entry['reason']}"]
