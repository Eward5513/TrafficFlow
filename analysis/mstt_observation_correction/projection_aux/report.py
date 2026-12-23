"""Per-frequency tables, equal-frequency contrasts and archive acceptance."""
import json
from pathlib import Path
import shutil

import numpy as np

import experiment_archive as ar
from MSTT.projection_aux_protocol import (ARMS, BATCH, FREQ, OPS, OUT, PAIRS, PLAN, SEEDS, graph,
                                           joint, product, read, receipt, require, seal, write)


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x,(float,np.floating)):
        return f"{x:.7f}" if abs(x)>=.00001 or x==0 else f"{x:.4g}"
    if isinstance(x,(tuple,list,np.ndarray)):
        return " / ".join(map(fmt,x))
    return str(x)


def table(out,header,rows):
    out.extend(["","| "+" | ".join(header.split())+" |","|"+"---|"*len(header.split())])
    for row in rows:
        out.append("| "+" | ".join(map(fmt,row))+" |")
    out.append("")


def appendix(result):
    f = result["frequency"]
    locks = result["models"]
    out = [f"# {f} 渗透率周期 · 逐点配对附表","",
           "每个目标片 5 分钟。四态顺序为流入、流出、期初、期末。下文轮次从 1 起，差为左减右。"
           "所有比率为小数，相对变化列用百分数。采样顺序 42–46。日期为 2023 年 4 月，验证 22–25 日，测试 26–30 日。"]
    table(out,"模型 主轮 副轮 验证流入 参数摘要 主权重文件摘要",
          [(a,m["epoch"]+1,m["loss_epoch"]+1,m["val"],m["state"],m["sha"]) for a,m in locks.items()])
    h = locks["H"]["isolation"]
    out.append(f"H 末片隔离复核 {h['panels']} 个面板，共 {h['checks']} 项，最大变化 {h['max_change']:.3g}。")
    k = result["fit"]
    out.append(f"训练流入总和 Y / X 为 {fmt(k['train_totals_Y_X'])}，c 为 {k['c']:.10f}。")
    table(out,"模型 α β K 验证目标 最优性差 迭代数",
          [(a,v["alpha"],v["beta"],v["K"],v["objective"],v["gap"],v["iterations"]) for a,v in k["cells"].items()])
    out.append("## 训练证据")
    for a in ("A","B"):
        t = locks[a]["training"]
        out += [f"### {a} 组","",f"首批主损失 {t['first']['loss']:.8f}，首批 raw 摘要 {t['first']['raw']}。"
                f"累计 {t['steps']} 步，空批 {t['empty']}，主梯度裁剪 {t['clipped']} 步，合成后超过 5 的有 {t['above_five']} 步，"
                f"最大范数 {t['maximum']:.5g}。MLP 辅助与已裁剪主梯度范数比 P05 / P50 / P95 为 {fmt(t['ratio'])}，"
                f"余弦均值 {fmt(t['cosine'])}，冲突 {t['conflicts']} / {t['defined']}，更新范数均值 {fmt(t['update_mean'])}。"]
        table(out,"轮 有效比例 权重MSE 平均绝对残差 预测均值 教师均值",
              [(e["epoch"]+1,e["valid_rate"],e["mse"],e["residual_mean"],e["predicted"],e["target"]) for e in t["epochs"]])
        table(out,"探针轮 主反传最大差 主反传L2 裁剪系数 裁剪L2 合成最大差 合成L2 MLP增量L2 其余最大差",
              [(p["epoch"]+1,p["backward"]["maximum"],p["backward"]["l2"],p["scale"],p["clipped"]["l2"],
                p["combined"]["maximum"],p["combined"]["l2"],p["delta"]["l2"],
                max(g["maximum"] for g in p["isolation"].values())) for p in t["probes"]])
    for split,label in (("validation","验证"),("test","测试")):
        m, pairs = result[split]["models"], result[split]["pairs"]
        out.append(f"## {label} · 每组 {result[split]['points']:,} 点")
        table(out,"模型 原生四态MAE 等权均值 流入RMSE 负值率 raw残差均值 U残差均值 P99 最大 超差",
              [(a,v["full"]["native"]["channels"],v["full"]["native"]["mae"],v["full"]["native"]["rmse"],
                v["full"]["native"]["negative_rate"],v["full"]["raw"]["residual"]["mean"],
                *[v["residuals"]["U"][k] for k in ("mean","p99","maximum","over")]) for a,v in m.items()])
        if split=="test":
            table(out,"模型 末轮验证流入 末轮测试流入 末轮四态 末轮五采样",
                  [(a,locks[a]["tail_val"],t and t["inflow"]["mean"],t and t["scores"]["channels"],
                    t and t["inflow"]["seeds"]) for a,v in m.items() for t in [v["tail"]]])
        out.append("### 原生 U、共用 E0 系数 F、各自拟合 V")
        table(out,"模型 读出 流入MAE 采样标准差 逐采样 逐日 残差均值 P99 最大 超差",
              [(a,k,r["mean"],r["sd"],r["seeds"],r["days"],*[v["residuals"][k][i] for i in ("mean","p99","maximum","over")])
               for a,v in m.items() for k in "UFV" for r in [v["series"][k]]])
        table(out,"模型 U−F U−V F−V",[(a,*[v["calibration"][k]["mean"] for k in ("U-F","U-V","F-V")]) for a,v in m.items()])
        table(out,"配对 读出 差 相对% 标准差 采样差 日期差 正向采样 正向日期",
              [(a,k,*[v[k][i] for i in ("mean","percent","sd","seeds","days","positive_seeds","positive_days")])
               for a,v in pairs.items() for k in ("U","F","V","four")])
        table(out,"配对 原生各通道差 流入三项 四态三项 F增益变化 V增益变化",
              [(a,v["channels"],v["U"]["components"],v["four"]["components"],v["gain_change"]["F"],v["gain_change"]["V"])
               for a,v in pairs.items()])
        out += ["### 使用真值的理论诊断","",
                "多解、流入可变、权重不同、严格改善及相差至少 0.01 辆均以有效点为分母。保护区全量对照回填原生。"
                "理论并列容差 1e−8。分位数顺序为 5、25、50、75、95、99 百分位。"]
        table(out,"模型 正 负 零 保护区 ≤0.001 有效 多解 流入可变 权重不同 严格改善 ≥0.01 可达 反向 不足",
              [(a,*[t[k] for k in ("positive","negative","zero","protected","near","valid")],
                *[t["rates"][k] for k in ("multiple","variable","disagree","improve","material","reachable","reverse","short")])
               for a,v in m.items() for t in [v["theory"]]])
        table(out,"模型 宽度均值 宽度分位 A减B流入均值 A减B流入分位 最大理论偏差",
              [(a,t["width"]["mean"],t["width"]["q"],t["gain"]["mean"],t["gain"]["q"],max(t["maximum_errors"].values()))
               for a,v in m.items() for t in [v["theory"]]])
        table(out,"模型 范围 点数 读出 流入 四态均值 各通道",
              [(a,scope,x["n"],k,x["inflow"],x["mae"],x["channels"]) for a,v in m.items()
               for scope in ("full","valid","guard","different") for k,x in v[scope].items() if x])
        table(out,"模型 分配 各权重均值 标准差 P05 P50 P95 低于0.01 高于0.99",
              [(a,k,[c["mean"] for c in w],[c["sd"] for c in w],*[[c["q"][i] for c in w] for i in (0,2,4)],
                [c["low"] for c in w],[c["high"] for c in w]) for a,v in m.items()
               for k in ("native","A","B") for w in [v["weights"][k]]])
        table(out,"模型 范围 对照 MSE MAE 各权重MAE 车辆数绝对差",
              [(a,scope,k,x["mse"],x["mae"],x["channel_mae"],x["vehicles"]) for a,v in m.items()
               for scope in ("weights","disagreement_weights") for k,x in v[scope].items() if "_" in k])
        out.append("六个残差档以 0.0001、0.001、0.01、0.1、1 辆为含右端点的上界。own 按本模型划分，common 按 E0 划分。"
                   "权重差只取该层有效样本，空间为原生减教师 B，贡献以全量为分母。")
        table(out,"模型 分层 档 占比 有效数 权重差A/B 原生至A 原生至B 流入空间 空间贡献 相对E0贡献",
              [(a,scope,k,*[r[i] for i in ("share","valid","weight_AB","weight_A","weight_B","oracle_gain",
                                           "oracle_gain_contribution","gain_vs_E0_contribution")])
               for a,v in m.items() for scope in ("own","common") for k,r in v[scope].items()])
        table(out,"E0分层 占比 E0−A贡献 E0−B贡献 A−B贡献",
              [(k,row["share"],*[v["common"][k]["contribution"] for v in pairs.values()])
               for k,row in pairs["E0-A"]["common"].items()])
    return "\n".join(out)


def aggregate(results, split):
    def mean(values):
        return np.mean(values,axis=0).tolist()
    entries = {}
    for a in ARMS:
        rows = [r[split]["models"][a] for r in results.values()]
        model = entries[a] = dict(channels=mean([r["full"]["native"]["channels"] for r in rows]),
                                  val=mean([r["models"][a]["val"] for r in results.values()]),
                                  epochs=[r["models"][a]["epoch"]+1 for r in results.values()])
        for k in ("U","F","V","four"):
            v = [r["series"][k] for r in rows]
            model[k] = mean([x["mean"] for x in v])
            model[k+"_seeds"] = mean([x["seeds"] for x in v])
        if all(r["tail"] for r in rows):
            model["last"] = mean([r["tail"]["inflow"]["mean"] for r in rows])
    contrasts = {}
    for left,right in PAIRS:
        name = left+"-"+right
        pairs = [r[split]["pairs"][name] for r in results.values()]
        diff = contrasts[name] = {}
        for k in ("U","F","V","four"):
            delta = entries[left][k]-entries[right][k]
            values = [p[k]["mean"] for p in pairs]
            require(abs(delta-mean(values))<1e-10,name)
            detail = diff[k] = dict(mean=delta,percent=100*delta/entries[left][k],freq=values,
                                    **{i:mean([p[k][i] for p in pairs]) for i in ("days","seeds","leave_day_out")})
            if k in ("U","four"):
                detail["components"] = mean([p[k]["components"] for p in pairs])
    return dict(models=entries,pairs=contrasts)


def summary(batch,key,req):
    path = joint(req)
    results, pins = {}, {}
    for f in FREQ:
        pins[f] = product("score",f)["archive"]
        results[f] = read(ar.verify(pins[f])/"scores.json")
        require(results[f]["frequency"] == f and len(results[f]["fit"]["cells"])==3,f)
        folder = path/f
        folder.mkdir()
        (folder/"FULL_REPORT.md").write_text(appendix(results[f]),encoding="utf-8")
    result = {s:aggregate(results,s) for s in ("validation","test")}
    baseline = result["test"]["models"]["E0"]
    require(abs(baseline["U"]-2.4118918)<1e-6 and abs(baseline["V"]-2.3757505)<1e-6,baseline)
    write(path/"summary.json",dict(**result,pins=pins,request=req))
    jobs = [*batch["jobs"].values(),*batch["reuse"].values()]
    return dict(archive=seal(path,jobs,"四频等权、配对与逐日剔除完成，待复核正文"))


def acceptance():
    nodes = graph()
    records,objects = {},{}
    for n,parents in nodes.items():
        if n == ("deliver","all") and not receipt(*n).exists():
            continue
        row = read(receipt(*n))
        folder = Path(row["folder"])
        finish = read(folder/"exit.json")
        require(row["batch_sha"] == ar.sha(PLAN) and finish["exit_code"] == row["exit_code"] and
                (finish["exit_code"]==0 or (finish["adopted"] and finish["exit_code"] is None))
                and row["parents"] == {"/".join(p):records["/".join(p)]["sha256"] for p in parents}
                and read(folder/"handshake.json")["pid"] == row["pid"] and not (folder/"failure.json").exists(),n)
        records["/".join(n)] = row
        result = product(*n)
        checks = list(result.get("archives",[]))
        if "archive" in result:
            checks.append(result["archive"])
        if n[0]=="freeze":
            checks.extend(result["models"][a]["archive"] for a in ("E0","H"))
        for obj in checks:
            root = ar.verify(obj)
            files = read(OUT/obj["receipt"])["files"]
            require(len(files)==obj["files"] and sum(v["bytes"] for v in files.values())==obj["bytes"],root)
            objects[obj["path"]] = obj
    events = [json.loads(line) for line in (OPS/"dispatch.jsonl").read_text().splitlines()]
    peak = max(len(e.get("occupied",[])) for e in events)
    require(peak<=4 and all(e["batch"] == BATCH for e in events),peak)
    return dict(records=records, objects=objects, peak=peak, first_exit=read(OPS/"first_exit.json"),
                contention=sum(e["event"]=="contention" for e in events),
                busy=sum(e["event"]=="busy" for e in events), events=len(events))


def deliver(batch,key,req):
    path = joint(req)
    write(path/"acceptance.json",acceptance())
    for name in ("batch.json","dispatch.jsonl","controller.log"):
        if (OPS/name).exists():
            shutil.copyfile(OPS/name,path/name)
    jobs = [*batch["jobs"].values(),*batch["reuse"].values()]
    return dict(archive=seal(path,jobs,"训练与分频原件逐文件回读通过，待人工研究结论"))
