"""Per-frequency paired tables, cross-frequency estimates and the serial-dispatch ledger."""
import json
from pathlib import Path
import shutil
import time

import numpy as np

import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from MSTT.stepwise_protocol import (ARMS, AUDIT, BATCH, CONTROL, DOCS, FREQ, KEYS, NEW, OPS, OUT, PLAN,
                                    ROOT, inputs, read, receipt, register, require, version)
from . import audit

PAIRS = ("AB","BC","CD","DE","AE")
AVG = "四频等权"
INDEX = "../../../../../EXPERIMENT_INDEX.md"


def summarize(values):
    return dict(draws=values.tolist(), mean=float(values.mean()), std=float(values.std(ddof=1)))


def tables(data):
    areas = list(data)
    if tuple(data) == FREQ:
        areas.append(AVG)
    result = {}
    for area in areas:
        take = FREQ if area == AVG else [area]
        cells, deltas = {}, {}
        for a in ARMS:
            if not all(a in data[f] for f in take):
                continue
            cell = cells[a] = {}
            for split, key, name in (("test","inflow_mae","mae"),("test","inflow_rmse","rmse"),
                                     ("validation","inflow_mae","validation")):
                aligned = np.array([[r[key] for r in data[f][a][split]] for f in take])
                require(aligned.shape == (len(take),5) and np.isfinite(aligned).all(), (area,a))
                cell[name] = summarize(aligned.mean(0))
            if a in "CDE":
                rows = [r for f in take for r in data[f][a]["test"]]
                cell["physical"] = {k:float(np.mean([r[k] for r in rows])) for k in (
                    "inflow_mae","outflow_mae","accumulation_start_mae","accumulation_end_mae","residual_mae")}
                cell["physical"]["residual_max"] = max(r["residual_max"] for r in rows)
        for label in PAIRS:
            a,b = label
            if a not in cells or b not in cells:
                continue
            x, y = cells[a]["mae"], cells[b]["mae"]
            diff = np.subtract(x["draws"],y["draws"])
            delta = x["mean"]-y["mean"]
            require(abs(diff.mean()-delta) < 1e-12,label)
            deltas[label] = dict(**summarize(diff),absolute=delta,improved=int((diff>0).sum()),
                                 percent=100*delta/x["mean"] if x["mean"] else None)
        if "AE" in deltas:
            for field in ("absolute","draws"):
                gap = sum(np.asarray(deltas[k][field]) for k in PAIRS[:4])-deltas["AE"][field]
                require(np.max(np.abs(gap)) < 1e-12, (area,field))
        result[area] = dict(cells=cells,deltas=deltas)
    return result


def line(*cells):
    return "| "+" | ".join(map(str,cells))+" |"


def table(headers, rows):
    return "\n".join([line(*headers),line(*(["---"]*len(headers))),*(line(*r) for r in rows)])


def signed(d):
    if not d:
        return "缺失"
    rel = "未定义" if d["percent"] is None else f'{d["percent"]:+.3f}%'
    return f'{d["absolute"]:+.6f} ({rel})，{d["improved"]}/5'


def means(cell, field):
    return f'{cell[field]["mean"]:.6f} ± {cell[field]["std"]:.6f}' if cell else "缺失"


def narrative(results):
    text = []
    for p,label in zip(PAIRS,("增加三种状态观测并改用分路编码","联合预测和监督四态","同时引入速度、计数及原版门控",
                               "加入动态守恒投影及双项监督","从单流入到完整 TimeE")):
        values = {f:v["deltas"][p]["absolute"] for f,v in results.items() if f != AVG and p in v["deltas"]}
        if not values:
            text.append(f"- {p[0]}→{p[1]} 缺同频配对。")
            continue
        def detail(f):
            change = values[f]
            word = "下降" if change > 0 else "升高" if change < 0 else "变化"
            return f"{f} 的 MAE {word} {abs(change):.6f}"
        lo,hi = min(values,key=values.get),max(values,key=values.get)
        body = detail(hi) if len(values) == 1 else f"{detail(hi)}，{detail(lo)}"
        if len(values)>1:
            worse = [f for f,v in values.items() if v < 0]
            if worse:
                body += "。误差升高的频率为 "+"、".join(worse)
                if values[hi] > 0:
                    body += "，各频方向不一致"
            else:
                body += f"。{sum(v>0 for v in values.values())}/{len(values)} 个频率的平均误差下降"
        text.append(f"- {p[0]}→{p[1]} {label}后，{body}。")
    return "\n".join(text)


def report(title, stats, evidence, checks, dispatch=None, links=()):
    areas = list(stats)
    def grid(field):
        return table(["组别",*areas], ([a,*[means(v["cells"].get(a),field) for v in stats.values()]] for a in ARMS))
    gains = table(["变化",*areas], ([p[0]+"→"+p[1],*[signed(v["deltas"].get(p)) for v in stats.values()]] for p in PAIRS))
    paired = []
    for area,v in stats.items():
        for p,d in v["deltas"].items():
            paired.append([area,p[0]+"→"+p[1],*[f"{n:+.6f}" for n in d["draws"]],f'{d["std"]:.6f}'])
    physical = []
    for area,v in stats.items():
        for a in "CDE":
            if a in v["cells"]:
                values = v["cells"][a]["physical"]
                physical.append([area,a,*[f"{values[k]:.8g}" for k in ("inflow_mae","outflow_mae","accumulation_start_mae",
                                                                       "accumulation_end_mae","residual_mae","residual_max")]])
    conditions = []
    for f,group in evidence.items():
        for arm,e in group.items():
            conditions.append([f,arm,e["task"],e["parameters"],e["primary"],e["secondary"],
                               e["run_id"],e["checkpoint"]["best_checkpoint.pt"]])
    last = stats[areas[-1]]["cells"]
    d = last["D"]["physical"]
    body = [
        "# "+title, f"[实验索引]({INDEX}) · 批次 `{BATCH}` · 观测区间 5%–15% · 宣城 3 秒相位",
        "## 测试流入 MAE",grid("mae"),
        "单位为辆/道路/5 分钟。各格为五个观测采样的均值 ± 样本标准差（ddof=1）。每个采样按 1,385 窗 × 1,406 道路逐点计分。"
        "同号采样先在四频等权平均，再跨采样汇总。四频配对不全时不计算相应平均。真零和负预测全部计入，无后处理。",
        "## 条件差异",gains,
        "每格依次给出前组减后组、相对前组下降百分比和改善采样数。正值为改善。分母为零时百分比未定义。"
        "每个完整配对均以未舍入值检查四步差之和等于 A→E，包括每个同号采样，容差 10⁻¹²。",
        narrative(stats),
        "## 配对差明细",table(["频率","变化",42,43,44,45,46,"样本标准差"],paired),
        "## 验证流入 MAE 与测试流入 RMSE", "验证 MAE 决定主轮。",grid("validation"),
        "下表为测试 RMSE，逐采样开方后沿用主表汇总方式。",grid("rmse"),
        "## 物理一致性","A、B 只有流入输出，四状态及守恒审计不适用。下表为主轮测试结果。"
        "各状态报告 MAE。残差 r=(期末−期初)−(流入−流出)，报告 |r| 的逐点均值和全部点的最大值。"
        "四频最大值取所有频率和采样的极值。",
        table(["频率","组","流入","流出","期初","期末","平均绝对残差","最大绝对残差"],physical)]
    if "E" in last:
        e = last["E"]["physical"]
        body.append(f'{areas[-1]} 下，D、E 的平均绝对残差分别为 {d["residual_mae"]:.8g}、{e["residual_mae"]:.8g}。'
                    f'流入误差变化为 {d["inflow_mae"]-e["inflow_mae"]:+.6f}。守恒约束只限制四状态的线性组合，单个状态的误差仍须单独评价。')
    if any(v["missing_E"] for v in checks.values()):
        body.append("只读 E 未通过核验的频率缺少 D→E 和 A→E。失败证据见批次调度记录。")
    body.extend(["## 设计与复核",
        "使用 independent_fcd_v1 的正式 20/4/5 日划分。每日 288 片，从 12 片部分观测重建第 12 片的全量状态，"
        "不跨日。日程、模型、训练采样种子分别为 42。验证与测试采样为 42–46，每个条件只有一个模型。每频沿用其训练日输入尺度及共享目标尺度。",
        "A 以 joint_linear 从单流入映射到 32 维。B、C 对流入、流出、期初、期末分别用 1→8→8 的 SiLU 网络。"
        "A、B 单输出，C、D 四态等权。D、E 额外用标准化速度和观测数经 2→32→32 网络及两倍 sigmoid 调制四态表示。"
        "A–D 只用物理 MAE。E 只读复用原始动态投影，隐藏维 32，优化最终 MAE 加 0.5 倍原始 MAE，按投影后结果评价。",
        "沿用 TimeE 的 Value32、NID16、TOD8、JointHour8、Adaptive32，按调休日历编码小时。"
        "单层 96 维、4 头，时间 RoPE、QK-Norm、全局空间注意力、SwiGLU 176、展平头。"
        "AdamW 训练 100 轮，批量 16/32，学习率 0.001，预热 5 轮后余弦衰减，权重衰减 0.0001，梯度裁剪 5，三处 dropout 均 0.1。关闭 AMP、TF32 和早停。",
        "主轮按五采样验证流入 MAE 最小值选取，平局取早，表内从 1 计数。A 的损失即流入 MAE，两份权重同轮。"
        "B–E 的副轮按验证训练目标选取，仅作留档。A–D 公共参数对齐随机初始化，每轮核对样本顺序。"
        "E 的可查初始证据为时间表和自适应表摘要，历史运行未保存全部初始张量。",
        table(["频率","组","任务","参数","主轮","副轮","运行","主权重 SHA-256"],conditions),
        f'独立复算按日期、末槽、划分内窗号、道路原序和采样校验。以 FP64 分日累加，和原生每采样分数的最大绝对差为 '
        f'{max(v["max_delta"] for v in checks.values()):.3g}，容差 10⁻⁵。E 的 FP32 投影回放和最大残差容差为 10⁻⁴。'
        "分频原件中 inputs.json、keys.json、identity.json、scores.csv、scores.json、QC.json 可回查输入、真值、每采样误差与差值。"
        "逐点预测及真值引用各训练清单的 predictions/seed_* 目录。",
        "## 解释范围",
        "每步只反映当前顺序下的条件差异。A→B 连同必要的编码变化，C→D 同时增加速度、计数和门控，D→E 包含投影与训练目标变化。"
        "五次观测采样共享模型、真值和划分，不能估计训练随机性或把各步解释为独立因果贡献。"])
    if dispatch:
        body.extend(["## 执行与归档", f'GPU2 物理卡 `{dispatch["uuid"]}`，峰值并发 {dispatch["peak"]}。'
                     f'成功训练 {dispatch["completed"]} 项，实际用卡 {dispatch["used"]} 次，失败 {dispatch["failed"]} 次，'
                     f'锁竞争 {dispatch["contention"]} 次，锁内忙退 {dispatch["busy"]} 次。'
                     "控制器与进程的时间、版本、显存、锁和接续记录见 dispatch.json 及 operations 目录。"
                     "训练和分频审计分别在 CPU2 验收，所有相对路径与回执见 sources.json。",
                     "## 分频对照", "\n".join(links)])
    return "\n\n".join(body)+"\n"


def generation(label, refs):
    key = ar.identifier([refs,version()["other"]])[:20]
    return AUDIT/(label+"_"+key)


def package(folder, jobs, filename, scope, generate):
    # A complete product can be re-delivered after an interrupted receipt/index update.
    complete = folder/"sealed.json"
    if not complete.exists():
        if folder.exists():
            folder.rename(folder.with_name(folder.name+"_incomplete_"+str(time.time_ns())))
        folder.mkdir(parents=True)
        generate()
        ar.record(complete,dict(time=idx.timestamp(),head=idx.head(),files=ar.snapshot(folder)))
    else:
        inventory = ar.snapshot(folder)
        inventory.pop("sealed.json")
        require(inventory == read(complete)["files"],folder)
    return audit.deliver(folder,jobs,[filename],scope)


def frequency(f,jobs):
    actual = [jobs[a+"_"+f] for a in ARMS if receipt(a+"_"+f).exists()]
    sources = {j["key"]:read(receipt(j["key"]))["archive"] for j in actual}
    folder = generation("paired_"+f,[sources,ar.sha(inputs(f))])

    def generate():
        evidence,scores,checks = audit.stage(f,jobs,folder)
        stats = tables({f:scores})
        ar.record(folder/"tables.json",stats)
        markdown = report("TimeE 逐步消融 · "+f,stats,{f:evidence},{f:checks})
        ar.atomic(folder/"FULL_REPORT.md",markdown.encode())
    result = package(folder,actual,"FULL_REPORT.md",f+" 分频配对与物理残差复核",generate)
    for job in actual:
        source = read(receipt(job["key"]))
        register(job,("只读复用 E" if job["control"] else "新训 100 轮，发布及归档通过")
                 +f" · 主轮 {source['primary']} · 副轮 {source['secondary']}",source,result["archive"])
    ar.record(receipt("score_"+f),result)


def ledger(batch):
    events = [json.loads(s) for s in (OPS/"dispatch.jsonl").read_text().splitlines()]
    releases, successful, used = [], [], []
    for e in events:
        if e["event"] != "released":
            continue
        req = read(Path(e["request"]))
        folder = Path(e["request"]).parent
        require(e["uuid"] == req["uuid"] == batch["uuid"] and e["key"] == req["key"]
                and req["lock"] == batch["locks"][batch["uuid"]], req)
        if releases:
            require(req["reserved"] >= releases[-1]["release"], "concurrent GPU requests")
        if e["actual_gpu"]:
            proof = read(folder/"gpu.json")
            require(proof["device"] == batch["uuid"] and proof["pid"] == e["process"]["pid"], proof)
            used.append(e)
        if e["code"] == 0:
            require(e["actual_gpu"] and read(folder/"exit.json")["code"] == 0, e)
            successful.append(e["key"])
        releases.append(e)
    require(not read(CONTROL/"active.json") and len(set(successful)) == len(KEYS) and set(successful) == set(KEYS),
            successful)
    return dict(uuid=batch["uuid"],lock=batch["locks"][batch["uuid"]],peak=1,used=len(used),first_exit=used[0],
                completed=len(successful),order=successful,failed=sum(e["code"] not in (0,75) for e in releases),
                contention=sum(e["event"]=="contention" for e in events),
                busy=sum(e.get("busy",False) or e["event"]=="busy_recheck" for e in events),
                events=events)


def summary(batch):
    runs = [j for j in batch["jobs"].values() if receipt(j["key"]).is_file()]
    refs = {j["key"]:read(receipt(j["key"])) for j in runs}
    stages = {f:read(receipt("score_"+f)) for f in FREQ}
    dispatch = ledger(batch)
    folder = generation("summary", [s["archive"] for s in stages.values()])

    def generate():
        scores,evidence,checks,links = {},{},{},[]
        for f,stage in stages.items():
            root = ar.verify(stage["archive"])
            scores[f],evidence[f],checks[f] = [read(root/n) for n in ("scores.json","identity.json","QC.json")]
            require(set(scores[f]) == set(evidence[f]) and NEW == "".join(sorted(set(scores[f])-{"E"})), f)
            for a in scores[f]:
                key = a+"_"+f
                require(evidence[f][a]["source"]["archive"] == refs[key]["archive"],key)
            links.append(f"- [{f}](../{root.name}/FULL_REPORT.md) · `{stage['archive']['receipt']}`")
        require(len({evidence[f][a]["order"] for f in FREQ for a in NEW}) == 1, "sample order drift")
        require(len({evidence[f][a]["initial"]["reference"] for f in FREQ for a in NEW}) == 1, "initialization drift")
        stats = tables(scores)
        ar.record(folder/"tables.json",stats)
        ar.record(folder/"sources.json",dict(runs=refs,stages=stages))
        ar.record(folder/"dispatch.json",dispatch)
        operations = folder/"operations"
        operations.mkdir()
        for name in ("batch.json","controller.log","dispatch.jsonl"):
            shutil.copyfile(OPS/name,operations/name)
        for name in ("attempts","controllers"):
            shutil.copytree(OPS/name,operations/name)
        if (CONTROL/"failures").exists():
            shutil.copytree(CONTROL/"failures",operations/"failures")
        body = report("宣城低渗透率波动下的 TimeE 逐步消融",stats,evidence,checks,dispatch,links)
        ar.atomic(folder/"REPORT.md",body.encode())

    result = package(folder,runs,"REPORT.md",f"{len(runs)} 条件、四频流入和物理一致性对账",generate)
    for job in runs:
        item = delivery.training_event(job["relative_path"],BATCH)
        item["reports"].update(stages[job["frequency"]]["reports"])
        item["reports"].update(result["reports"])
        item["linked_audit"] = " · ".join([stages[job["frequency"]]["archive"]["receipt"],
                                           result["archive"]["path"],result["archive"]["receipt"]])
        idx.update(item)
    for stage in [*stages.values(),result]:
        require(all(ar.sha(ROOT/p) == h for p,h in stage["reports"].items()),stage)
    ar.record(receipt("summary"),result)
