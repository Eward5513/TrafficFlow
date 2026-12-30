"""Training and joint products have distinct receipts. No automatic Git commits."""
from __future__ import annotations

from collections import defaultdict
import shutil
import time

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from .protocol import MODULE, control, immutable, product
from .scheduler import log_root


def runs(plan):
    return [job["result_rel"] for case in plan["cases"].values() for job in case["jobs"].values()]


def update(plan, stage, *, receipt=None, failure=None, detail=""):
    item = idx.event("audit",[MODULE,plan["generation"],stage],plan["batch"])
    conditions = plan["config"]
    names = [f"{c['key']} {j['role']} {'新训练' if j['train'] else '复用'} {j['run_id']}"
             for c in plan["cases"].values() for j in c["jobs"].values()]
    interval = ([r["observation_key"] for r in conditions["settings"]] if "settings" in conditions
                else conditions.get("observation_keys") or [conditions.get("observation_key")])
    item.update(identity=f"{MODULE} / {plan['generation']} / {stage}", code=plan["code"], time=idx.timestamp(),
                runs=" · ".join(names), inputs=runs(plan),
                conditions=(f"{','.join(interval)} 日程 {conditions['schedule_seed']} "
                            f"验证 {conditions['validation_sampling_seeds']} 测试 {conditions['test_sampling_seeds']} "
                            f"{conditions['variants']}"),
                scope=delivery.public(detail or stage))
    if "storage" in plan:
        item["runs"] = f"{plan['counts']['train']} 条新训 · 详见同代次 validation/plan.json"
        item["conditions"] = ("independent_fcd_v1 · AllSpC2All · p5_p15/p5_p35 · 30min/1h/2h/day "
                              "· m42 · s/e42–46 · THLR · four")
        if "settings" in conditions:
            item["conditions"] = ("independent_fcd_v1 · MSTT AllSpC2All · fixed_uniform p10、p20 · "
                                  "p10_p30 30min/1h/2h/day · m42 · s/e42–46 · THLR · four")
        item["inputs"] = []
        if stage=="delivery":
            state = control(plan["batch"])
            repairs = [ar.read(p)["code"] for p in sorted((state/"repairs").glob("*.json"))]
            if repairs:
                base = f".trafficflow-snapshots/{plan['batch']}/{plan['generation']}"
                item["scope"] += (f" · 修复提交 {', '.join(repairs)}，版本映射见 {base}/repairs，"
                                  "故障记录见同代次 controller/control/failures，"
                                  "退避与补转存按测试归档 transfers.json 的 run_id 关联")
        if failure is not None:
            item = dict(item,key=ar.identifier([item["key"],"failure",idx.timestamp()]))
    item.pop("failure",None)
    if failure is not None:
        item["failure"] = delivery.public(str(failure))[:600]
    if receipt:
        item["archive"] = receipt
    idx.update(item,commit=False)


def retry(operation, *args, **kwargs):
    for attempt in range(3):
        try:
            return operation(*args,**kwargs)
        except (TimeoutError, ConnectionError, BlockingIOError):
            if attempt == 2:
                raise
            time.sleep(10*(attempt+1))


def freeze(plan, stage):
    root = product(plan,stage)
    info = dict(plan=ar.identifier(plan),runs=runs(plan),stage=stage,code=plan["code"])
    receipt = retry(ar.archive,root,root.relative_to(ar.cpu_root()),info)
    ar.require(ar.verify(receipt)==root, stage)
    immutable(control(plan["batch"])/(stage+"_archive.json"),receipt)
    hashes = " ".join(k+"="+ar.sha(root/k/"manifest.json") for k in plan["cases"]) if stage=="seal" and "storage" not in plan else ""
    update(plan,stage,receipt=receipt,detail=f"完整验收 {receipt['sha256']} {hashes}")
    return receipt


def _fmt(value):
    return "—" if value is None else f"{value:.7f}"


def _label(name):
    if name in ("H_supervised","L_supervised"):
        return f"{name[0]}（责任 703 路）"
    if name in ("H","L"):
        return f"{name}（全网 1,406 路，仅诊断）"
    return f"{name}（全网 1,406 路）"


def report(plan):
    if "settings" in plan["config"]:
        from .main6_report import render
        return render(plan)
    if "storage" in plan:
        from .report import generalization
        return generalization(plan)
    lines = ["# TimeE 四态重建", "", f"批次 {plan['batch']}，代码 {plan['code']}。", "",
             "单位为辆/路/5 分钟。流入 MAE 保留真零。标准差按评估采样计算，单采样不定义。"
             "验证行包含标定样本，测试行使用封存参数。不同采样共享真值。", "",
             "默认终点 four 采用高低半专家与双路同步增量。带 r2 的输出只用于对照。"
             "原生投影和同步增量保留浮点残差，R2 还可能改变净流量。", "",
             "H 的责任路为 C2+C3，L 为 C0+C1。两者各用 703 路的验证流入 MAE 选主轮。"]
    totals = defaultdict(list)
    for key,case in plan["cases"].items():
        folder = product(plan,"seal")/key
        manifest = ar.read(folder/"manifest.json")
        lines.extend(["",f"## {case['dataset_id']} · 模型 {case['model_seed']} · 训练采样 {case['train_sampling_seed']}",
                      "",f"包 {key}，摘要 {ar.sha(folder/'manifest.json')}。", "",
                      " | ".join(f"{k} = {v}" for k,v in manifest["params"].items()), "",
                      "| 角色 | 训练来源 | 主轮 | 副轮 | 历史测试文件 | 验证复核 |","|---|---|---:|---:|---|---|"])
        replay = ar.read(product(plan,"validation")/key/"verified.json")["selection"]
        for role,job in case["jobs"].items():
            body = ar.read(folder/(role+".json"))
            w = body["selection"]["winners"]
            lines.append(f"| {role} | {job['run_id']} | {w['I']['number']} | {w['J']['number']} | "
                         f"{'有' if body['prior_test_artifacts'] else '未见'} | "
                         f"{'仅均值' if replay[role]['coverage']=='mean_only' else '逐采样及均值'} |")
        primary = [r for role in case["jobs"] for r in
                   ((role+"_supervised",role) if role in "HL" else (role,))]
        outputs = primary + case["variants"]
        for split in ("validation","test"):
            results = ar.read(product(plan,split)/key/"scores.json")
            lines += ["","### "+("验证拟合" if split=="validation" else "测试"), "",
                      "| 输出 | 流入 MAE ± s | 流出 | 期初 | 期末 | 四态 | 流入 RMSE | MAPE % | WAPE % | 残差均值 | 最大 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            stages = [n for n in results["summary"] if n.endswith(("_P","_single"))]
            for name in outputs + stages:
                values = results["summary"][name]
                m = values["I_mae"]
                row = [_fmt(values[k]["mean"]) for k in ("O_mae","N0_mae","N1_mae","all_mae","I_rmse",
                                                          "I_mape_nonzero","I_wape","residual_mae")]
                row.append(_fmt(max(v[name]["residual_max"] for v in results["per_seed"].values())))
                lines.append(f"| {_label(name)} | {_fmt(m['mean'])} ± {_fmt(m['std'])} | "+" | ".join(row)+" |")
                totals[(case["model_seed"],case["train_sampling_seed"],split,name)].append(m["mean"])
            seeds = list(results["per_seed"])
            lines += ["","| 流入 MAE | "+" | ".join(seeds)+" |","|---|"+"---:|"*len(seeds)]
            for name in outputs:
                lines.append(f"| {_label(name)} | "+" | ".join(_fmt(results["per_seed"][s][name]["I_mae"]) for s in seeds)+" |")
            for pair,row in results["pairs"].items():
                lines += ["",f"**{pair}** 的平均改善为 {_fmt(row['gain'])}，逐日胜平负为 "
                          f"{row['wins']}/{row['ties']}/{row['losses']}。","",
                          "| 日期 | 改善 | 留一日 |","|---|---:|---:|"]
                for d,v in row["days"].items():
                    lines.append(f"| {d} | {_fmt(v)} | {_fmt(row['leave_one_out'].get(d))} |")
                lines += ["","| 贡献 | 全部 | 真零 | 漏观 | 已观测 |","|---|---:|---:|---:|---:|"]
                for region, cells in row["layers"].items():
                    lines.append(f"| {region} | "+" | ".join(_fmt(cells[k]["contribution"])
                                 for k in ("all","zero","missed","observed"))+" |")
    lines += ["","## 各频等权流入 MAE","","| 模型种子 | 训练采样 | 划分 | 输出 | 均值 |","|---|---|---|---|---:|"]
    for (m,s,split,name),values in sorted(totals.items()):
        ar.require(len(values)==len(plan["config"]["frequencies"]),name)
        lines.append(f"| {m} | {s} | {split} | {_label(name)} | {_fmt(np.mean(values))} |")
    lines += ["","各日道路窗点数、四态逐通道指标、配对分层分母及留日结果见各条件 scores.json。"
              "历史对账限同源同口径的 FIX/QC，带 R2 的四模型对应 RC。未据测试成绩选型。",""]
    return "\n".join(lines)


def conclude(plan):
    root = product(plan,"test")
    batch = plan["batch"]
    if not (root/"REPORT.md").exists():
        immutable(root/"plan.json",plan)
        for name in ("dispatch.json","progress.json"):
            path = control(batch)/name
            if path.exists():
                shutil.copyfile(path,root/name)
        for source in (control(batch)/"workers",log_root(batch),control(batch)/"published"):
            if source.exists():
                shutil.copytree(source,root/source.name,dirs_exist_ok=True)
        ar.atomic(root/"REPORT.md",report(plan).encode())
    manifest = ar.read(root/"opening.json")
    item = retry(delivery.deliver,root,dr.code_root()/"analysis"/MODULE/"report"/batch/root.name,
                 batch=batch,generation=root.name,runs=runs(plan),module=MODULE,reports=["REPORT.md"],
                 scope="验证与测试完成，方法包 "+manifest["receipts"]["seal"]["path"]+
                       "，开放记录 "+ar.sha(root/"opening.json"),commit=False)
    ar.require(item["index"]=="written" and item["reports"] and ar.verify(item["archive"]) == root, item["key"])
    return dict(key=item["key"],receipt=item["archive"],reports=item["reports"],index=item["index"])


def verify_complete(plan, result):
    from .bundle import package, verify_opening
    verify_opening(plan)
    test = product(plan,"test")
    if "storage" in plan:
        from . import transfer, workflow
        transfer.verify_all(plan)
        state = control(plan["batch"])
        expected = {j["name"] for stage in ("train","base","replay","finish","predictions")
                    for j in workflow.jobs(plan,stage)}
        from .protocol import matrix
        matrix(plan)
        counts = plan["counts"]
        total = sum(counts[k] for k in ("train","fit","replay","finish","test"))
        ar.require(len(expected)==total and expected=={p.stem for p in (state/"done").glob("*.json")}
                   and {p.stem for p in (state/"published").glob("*.json")}==
                   {n for n in expected if n.startswith("finish_")}, "stage coverage")
        ledger = ar.read(test/"transfers.json")
        runs = {j["run_id"] for c in plan["cases"].values() for j in c["jobs"].values() if j["train"]}
        ar.require(len(ledger)==counts["train"] and {row["run_id"] for row in ledger}==runs and
                   ar.read(test/"plan.json")==plan, "incomplete run ledger")
        if "settings" in plan["config"]:
            from .main6_report import verify_summary
            verify_summary(plan)
    item = ar.read(idx.control()/(result["key"]+".json"))
    ar.require(item["archive"] == result["receipt"] and item["reports"] == result["reports"]
               and delivery.accepted(item), "report or index mismatch, use deliver")
    for stage, receipt in ar.read(test/"opening.json")["receipts"].items():
        ar.require(ar.verify(receipt) == product(plan,stage), stage)
    for key, case in plan["cases"].items():
        for role, job in case["jobs"].items():
            if job["train"]:
                receipt = ar.read(control(plan["batch"])/"published"/f"finish_{key}_{role}.json")
            else:
                receipt = ar.read(package(plan,case)/(role+".json"))["receipt"]
            ar.require(ar.verify(receipt) == ar.cpu_root()/job["result_rel"], job)
            if "storage" in plan:
                from . import roles, panels
                roles.verify_published(plan,case,panels.metadata(plan,case),role,receipt)
                event = delivery.training_event(job["result_rel"],plan["batch"])
                ar.require(event["index"]=="written" and event["archive"]==receipt and
                           idx.merge(text := (dr.code_root()/idx.INDEX).read_text(encoding="utf-8"),
                                     event["key"],idx.describe(event))==text, "training index")
