"""Predeclared main-table estimands and read-only reconciliation after independent scoring."""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from . import bundle, data, main6 as m, report as r
from .protocol import check_fields, control, immutable, matrix, product

OLD = "g1f5d27a"
GENERATION = "v1_2341ba4514efb24b"
CODE = "cdb796f3b789cc3b0b3245ffdbb12b0a586a90ec"
TEST_ID = "9491654e38982962462adc5ed69fef8c1fdd53f084d8ae7652417396ba6953db"
SPLITS = ("validation","test")
SEEDS = list(map(str, m.SEEDS))
PAIRS = ("TP","PQ","TQ")
FIELDS = ("T","P","Q",*PAIRS)
RANGES = ("p5_p15","p10_p30","p5_p35")
COMPARISONS = (("p5_p15","fixed_p10"), ("p10_p30","fixed_p20"),
               ("p5_p35","fixed_p20"), ("p5_p35","p10_p30"))


def modes(interval):
    return [interval+"_"+f for f in m.FREQUENCIES]


def order():
    return ["fixed_p10", *modes(RANGES[0]), "fixed_p20", *modes(RANGES[1]), *modes(RANGES[2])]


def equal(left, right, context):
    require(math.isclose(left, right, rel_tol=0, abs_tol=1e-10), (left, right, context))


def normalized(doc):
    return json.loads(json.dumps(doc, allow_nan=False))


def validate(rows, cells, labels):
    draws = set(SEEDS)
    expected = {f"{label}_m42_s{s}" for label in labels for s in SEEDS}
    require(set(rows)==expected and set(cells)==set(SPLITS), "condition coverage")
    for split in SPLITS:
        require(set(cells[split]) == set(labels), split)
        for label in labels:
            group = cells[split][label]
            require(set(group)==draws, label)
            for s,panel in group.items():
                key = f"{label}_m42_s{s}"
                row = rows[key]
                require(row["key"]==key and row["s"]==int(s) and row["dataset"]==label
                        and set(panel)==draws, key)
                for e, v in panel.items():
                    require(set(v)==set(FIELDS) and all(math.isfinite(x) for x in v.values())
                            and min(v[k] for k in "TPQ") >= 0, (key,e))
                    for pair in PAIRS:
                        equal(v[pair[0]]-v[pair[1]], v[pair], (key,e,pair))
                    equal(v["TP"]+v["PQ"], v["TQ"], key)
                for k in FIELDS:
                    stats = r.stats([panel[e][k] for e in SEEDS])
                    for name,v in stats.items():
                        equal(row["scores"][split][k][name], v, (key,split,k,name))


def summarize(rows, n, split):
    entry = r.aggregate(rows, n, split)
    entry["sign_by_pair"] = {p:r.triplet([v[p] for v in entry["per_s"].values()]) for p in PAIRS}
    entry["worst_mae"] = {k:max(rows,key=lambda row:r.value(row,k,split))["key"] for k in "TPQ"}
    entry["eval_sd_mean"] = {k:st.mean(x["scores"][split][k]["std"] for x in rows) for k in FIELDS}
    equal(entry["means"]["TP"]["mean"]+entry["means"]["PQ"]["mean"], entry["means"]["TQ"]["mean"], split)
    return normalized(entry)


def tables(rows, labels):
    by_label = {label:[rows[f"{label}_m42_s{s}"] for s in SEEDS] for label in labels}
    summary, frequencies = {}, {}
    for split in SPLITS:
        summary[split] = {k:summarize(group,1,split) for k,group in by_label.items()}
        frequencies[split] = {obs:summarize([r for label in modes(obs) for r in by_label[label]],4,split)
                              for obs in RANGES if set(modes(obs)) <= set(labels)}
    return dict(order=labels,summary=summary,frequencies=frequencies)


def contrasts(summary, frequencies):
    answers = []
    for split in SPLITS:
        for treatment, base in COMPARISONS:
            for f in (*m.FREQUENCIES, "mean"):
                def group(name):
                    if name.startswith("fixed_"):
                        return summary[split][name]
                    return frequencies[split][name] if f=="mean" else summary[split][name+"_"+f]
                one,two = group(treatment), group(base)
                for method in "TPQ":
                    diff = {s:one["per_s"][s][method]-two["per_s"][s][method] for s in SEEDS}
                    estimate = r.stats(list(diff.values()))
                    ref = two["means"][method]["mean"]
                    equal(estimate["mean"], one["means"][method]["mean"]-ref, (treatment,base,f))
                    answers.append(dict(split=split, method=method, treatment=treatment, baseline=base, frequency=f,
                                        delta=estimate, relative=100*estimate["mean"]/ref if ref else None,
                                        per_s=diff, directions=r.triplet(list(diff.values()))))
    require(len(answers)==120,"contrasts")
    return answers


def gate(plan):
    """No historical result access until this generation has completed every score."""
    matrix(plan)
    bundle.verify_opening(plan)
    state = control(plan["batch"])
    require({p.stem for p in (state/"scores").glob("*.json")} == set(plan["cases"]), "test scores incomplete")
    for key in plan["cases"]:
        folder = product(plan,"test")/key
        receipt = read(folder/"scored.json")
        require(receipt==read(state/"scores"/(key+".json")) and receipt["scores"]==sha(folder/"scores.json")
                and receipt["targets"]==sha(folder/"targets.json")
                and receipt["predictions"]==sha(folder/"predictions.json"), key)


class History:
    """Check registry, index, physical location and every consumed file, without writing upstream."""
    def __init__(self):
        self.cpu = ar.cpu_root()
        text = (dr.code_root()/idx.INDEX).read_text(encoding="utf-8").splitlines()
        self.stages, self.docs = {}, {}
        for stage in ("seal",*SPLITS):
            rel = (ar.RESULTS/"audits/mstt_reconstruction"/OLD/"products/report/all"/(GENERATION+"_"+stage))
            token = identifier(str(rel))
            require(stage!="test" or token==TEST_ID, "historical registry path")
            receipt = ar.REGISTRY/"objects"/token/"verified.json"
            lines = [line for line in text if OLD in line and str(rel) in line and str(receipt) in line]
            require(len(lines)==1, f"historical index {stage}")
            row,tag = lines[0].rsplit(" <!-- experiment-",1)
            require(tag.split(":")[-1]==identifier(row)+" --> |", "changed historical index row")
            marker = ar.safe(self.cpu,receipt)
            digest = sha(marker)
            if stage!="test":
                require(digest in lines[0], receipt)
            doc = read(marker)
            require(doc["path"]==str(rel) and doc["files"] and self.cpu.stat().st_dev==marker.stat().st_dev,marker)
            self.docs[stage] = doc
            self.stages[stage] = dict(path=str(rel), receipt=str(receipt), sha256=digest, index=identifier(row),
                                      files=len(doc["files"]),members={})

    def get(self, stage, name):
        evidence = self.stages[stage]
        path = ar.safe(self.cpu,Path(evidence["path"])/name)
        member = self.docs[stage]["files"][name]
        require(path.stat().st_dev==self.cpu.stat().st_dev and path.stat().st_size==member["bytes"]
                and sha(path)==member["sha256"], path)
        evidence["members"][name] = member
        return read(path)


def truth(blocks, split, case):
    result = {}
    actual = []
    for block in blocks:
        key = block["binding"]["key"]
        require(key["case"]==case and key["split"]==split and result.setdefault(key["date"],block["Y"])==block["Y"], key)
        actual.append((key["seed"],key["date"]))
    require(actual==[(s,d) for s in m.SEEDS for d in m.DAYS[split]],case)
    return result


def historical(plan):
    h = History()
    prior = h.get("test","plan.json")
    check_fields(prior,dict(batch=OLD, generation=GENERATION, code=CODE, branch="main", version=plan["version"]),OLD)
    matrix(prior)
    require(prior==h.get("validation","plan.json") and identifier(prior["files"])==prior["source"], OLD)
    opening = h.get("test","opening.json")
    require(opening["plan"]==identifier(prior) and set(opening["cases"])==set(prior["cases"])
            and opening["digest"]==identifier({k:v for k,v in opening.items() if k!="digest"}),OLD)
    originals = [j["result_rel"] for c in prior["cases"].values() for j in c["jobs"].values()]
    for stage, doc in h.docs.items():
        require(len(doc["identity"]["runs"])==160 and set(doc["identity"]["runs"])==set(originals), stage)
        if stage != "test":
            require(doc["identity"]["plan"]==identifier(prior) and
                    opening["receipts"][stage]["sha256"]==h.stages[stage]["sha256"],stage)
    for name in ("MSTT/configs/time_decomposition/tod_jointhour.json","MSTT/reconstruction/preprocessing.py",
                 "MSTT/reconstruction/calibration.py", "MSTT/trainer.py","MSTT/model/mstt.py",
                 "MSTT/model/reconstruction.py","MSTT/time_tables.py"):
        require(prior["files"][name]==plan["files"][name], f"changed scientific definition {name}")
    current_key = next(iter(plan["cases"]))
    current = read(product(plan,"validation")/current_key/"data.json")
    fields = ("edges","version","definition_sha","days","counts","history","windows","inputs","outputs","unit",
              "target_mode","node_sha","graph_sha","calendar_sha","target_sha","target_scaler","validation_truth")
    common = {k:current[k] for k in fields}
    truth_keys = {sp:truth(read(product(plan,sp)/current_key/"targets.json")["blocks"],sp,current_key) for sp in SPLITS}
    doc = h.get("test","generalization.json")
    require(set(doc["conditions"])==set(prior["cases"]) and set(doc["cells"])==set(SPLITS),OLD)
    labels = modes(RANGES[0])+modes(RANGES[2])
    mapping = {c["dataset_id"]:key.rsplit("_m42_s",1)[0] for key,c in prior["cases"].items()}
    require(len(mapping)==8 and set(mapping.values())==set(labels), "historical settings")
    cells, conditions = {}, {}
    for sp in SPLITS:
        require(set(doc["cells"][sp])==set(mapping), sp)
        cells[sp] = {mapping[ds]:v for ds,v in doc["cells"][sp].items()}
    for key,c in prior["cases"].items():
        ds = c["dataset_id"]
        row = doc["conditions"][key]
        check_fields(row, dict(dataset=ds, interval=c["observation_key"], frequency=c["frequency"],
                     s=c["train_sampling_seed"], key=key, manifest=opening["cases"][key]["manifest"]), key)
        meta = h.get("validation",key+"/data.json")
        check_fields(meta,common,key)
        require(meta["groups"]["class_array_sha256"]==current["groups"]["class_array_sha256"] and
                [t["Y"] for t in meta["training"]["rows"]]==[t["Y"] for t in current["training"]["rows"]], key)
        for sp in SPLITS:
            blocks = h.get(sp,key+"/targets.json")["blocks"]
            require(truth(blocks,sp,key)==truth_keys[sp],key)
        conditions[key] = dict(row,dataset=mapping[ds],dataset_id=ds,setting=mapping[ds],
                               kind="variable",observation_key=c["observation_key"])
    validate(conditions,cells,labels)
    old_summary = {}
    rows = list(doc["conditions"].values())
    for obs in ("p5_p15","p5_p35"):
        group = [v for v in rows if v["interval"]==obs]
        for f in m.FREQUENCIES:
            old_summary[obs+" "+f] = r.aggregate([v for v in group if v["frequency"]==f],1)
        old_summary[obs+" 四频"] = r.aggregate(group,4)
    old_summary["总体 八格"] = r.aggregate(rows,8)
    require(normalized(old_summary)==doc["summary"],"historical unrounded aggregate mismatch")
    require(ar.cpu_root()==h.cpu and all(sha(ar.safe(h.cpu,v["receipt"]))==v["sha256"] for v in h.stages.values()), OLD)
    return conditions,cells,dict(batch=OLD,generation=GENERATION,code=CODE,plan=identifier(prior),
        stages=h.stages, labels=mapping, runs={Path(p).name:identifier(p) for p in originals}, truth=truth_keys, shared=identifier(common),
        changed_files=sorted(k for k in prior["files"].keys() | plan["files"].keys()
                             if prior["files"].get(k)!=plan["files"].get(k)))

def coverage_total(rows):
    counts = {k:sum(v[k] for v in rows) for k in ("all_vehicles","eligible","selected","SX","SY","missed","positive")}
    require(counts["SY"]>0 and counts["positive"]>0 and 0<=counts["selected"]<=counts["eligible"],counts)
    segment_p = [p for row in rows for p in row["probabilities"]]
    return dict(**counts, planned_mean=st.mean(segment_p), planned_min=min(segment_p), planned_max=max(segment_p),
                planned_sd=st.stdev(segment_p) if len(segment_p)>1 else None,
                vehicle_fraction=counts["selected"]/counts["eligible"], inflow=counts["SX"]/counts["SY"],
                missed_share=counts["missed"]/counts["positive"])


def coverage(plan, conditions):
    """The first calculation of test coverage takes place after scoring. Count each seed-day once."""
    root = product(plan,"test")
    path = root/"coverage.json"
    evidence = ar.verify(plan["data_receipt"])
    proof = dict(plan=identifier(plan),opening=sha(root/"opening.json"),data=plan["data_receipt"]["sha256"])
    if path.exists():
        result = read(path)
        require(result["proof"]==proof and len(result["daily"])==870, path)
        return result
    daily = []
    for day in m.DATES:
        checked = read(evidence/"checked"/(day+".json"))
        for u in checked["units"]:
            seed, name, split = u["sampling_seed"], u["setting"], u["split"]
            case = plan["cases"][f"{name}_m42_s{seed}"]
            folder = data.directory(case,dict(seed=seed,date=day,split=split))
            source = folder/"all.npz"
            pin = u["files"]["all"]
            require(str(source)==pin["path"] and data.file_digest(source)==pin["sha256"],source)
            with np.load(source, allow_pickle=False) as z:
                x = z["x_raw"][:,-1,:,0].copy()
                y = z["y_raw"][:,0,:,0].copy()
            require(x.shape==y.shape==(277,1406) and np.all(x<=y) and np.all(x>=0),source)
            segment = u.get("segments")
            if segment:
                require(sum(v["selected_count"] for v in segment)==u["selected"] and
                        sum(v["eligible_count"] for v in segment)==u["eligible"],name)
            rates = [v["target_p"] for v in segment] if segment else [u["probability"]]
            item = dict(date=day, split=split, setting=name, seed=seed, probabilities=rates,
                        SX=int(x.sum(dtype="f8")), SY=int(y.sum(dtype="f8")), positive=int((y>0).sum()),
                        missed=int(((y>0)&(x==0)).sum()), **{k:u[k] for k in ("eligible","selected","all_vehicles")})
            daily.append(dict(item,**coverage_total([item])))
    require(len({(v["setting"],v["seed"],v["date"]) for v in daily})==len(daily)==870,"coverage")
    summary, by_seed, by_date = {}, {}, {}
    for spec in plan["config"]["settings"]:
        label = m.setting(spec)
        group = [v for v in daily if v["setting"]==label]
        summary[label] = {}
        by_date[label] = {d:coverage_total([v for v in group if v["date"]==d]) for d in m.DATES}
        by_seed[label] = {}
        for split, days in m.DAYS.items():
            items = [v for v in group if v["split"]==split]
            require(len(items)==5*len(days), label)
            summary[label][split] = coverage_total(items)
            draws = by_seed[label][split] = {s:coverage_total([x for x in items if x["seed"]==int(s)]) for s in SEEDS}
            if split=="train":
                for s in SEEDS:
                    equal(draws[s]["inflow"], conditions[f"{label}_m42_s{s}"]["params"]["p"],label)
    result = dict(proof=proof, daily=daily, by_date=by_date, summary=summary, by_seed=by_seed)
    immutable(path,result)
    return result


def summarize_new(plan):
    cells, conditions = r.collect(plan)
    labels = [m.setting(s) for s in plan["config"]["settings"]]
    validate(conditions,cells,labels)
    for row in conditions.values():
        for pair in r.PAIRS:
            stats = row["paired"][pair]
            layers = stats["layers"]
            for partition in ([layers[k]["all"] for k in ("high","low")],
                              [layers[k]["all"] for k in ("C0","C1","C2","C3")],
                              [layers["network"][k] for k in ("zero","missed","observed")]):
                require(sum(v["n"] for v in partition)==9736550 and
                        all(v["n"] or v["gain"] is None for v in partition),row["key"])
                equal(sum(v["contribution"] for v in partition), stats["gain"],row["key"])
            for day,drop in stats["leave_one_out"].items():
                equal(st.mean(x for d,x in stats["days"].items() if d!=day),drop,day)
    root = product(plan,"test")
    result = dict(cells=cells, conditions=conditions, **tables(conditions,labels))
    immutable(root/"generalization.json",result)
    return result


def combine(plan, fresh):
    old_rows, old_cells, old_source = historical(plan)
    root = product(plan,"test")
    runs = {j["run_id"]:identifier(j["result_rel"]) for c in plan["cases"].values() for j in c["jobs"].values()}
    require(len(runs)==120 and len(old_source["runs"])==160 and not runs.keys() & old_source["runs"].keys(), "runs")
    rows = old_rows | fresh["conditions"]
    cells = {sp:old_cells[sp] | fresh["cells"][sp] for sp in SPLITS}
    labels = order()
    validate(rows,cells,labels)
    result = tables(rows,labels)
    for sp in SPLITS:
        for label in fresh["order"]:
            require(fresh["summary"][sp][label]==result["summary"][sp][label],label)
    result["comparisons"] = contrasts(result["summary"],result["frequencies"])
    new_source = dict(batch=plan["batch"], generation=plan["generation"], code=plan["code"], plan=identifier(plan),
                      runs=runs, generalization=sha(root/"generalization.json"), coverage=sha(root/"coverage.json"))
    result.update(sources={OLD:old_source,plan["batch"]:new_source}, cells=cells, conditions=rows,
                  mapping={k:dict(batch=OLD if k in old_rows else plan["batch"], dataset_id=v["dataset_id"],
                                  observation_key=v["interval"], setting=v["dataset"], frequency=v["frequency"],
                                  s=v["s"], manifest=v["manifest"]) for k,v in rows.items()})
    immutable(root/"combined.json",result)
    return result


def verify_summary(plan):
    gate(plan)
    root = product(plan,"test")
    fresh = read(root/"generalization.json")
    combined = read(root/"combined.json")
    for doc,labels in ((fresh,[m.setting(row) for row in m.recipe()["settings"]]),(combined,order())):
        validate(doc["conditions"],doc["cells"],labels)
        for k,v in tables(doc["conditions"],labels).items():
            require(v==doc[k], k)
    require(combined["comparisons"]==contrasts(combined["summary"],combined["frequencies"]), "directions")
    source = combined["sources"][plan["batch"]]
    require(source["generalization"]==sha(root/"generalization.json") and source["coverage"]==sha(root/"coverage.json")
            and source["plan"]==identifier(plan) and len(source["runs"])==120
            and len(combined["sources"][OLD]["runs"])==160 and len(combined["mapping"])==70, "main table lineage")
    for key,row in fresh["conditions"].items():
        require(combined["conditions"][key]==row, key)
    require(len(read(root/"coverage.json")["daily"])==870, "data coverage")


def method_table(lines, title, labels, entries):
    lines.extend(["","### "+title])
    r.table(lines,["设置","T","P","Q","Q 评估波动","T→P","P→Q","T→Q","改善率 %（依次）",
                   "各步 s 胜/平/负","Q 误差最大","总改善最小"])
    for label in labels:
        a = entries[label]
        v = a["means"]
        r.line(lines,label,*(r.describe(v[k]) for k in "TPQ"),r.fmt(a["eval_sd"]),
               *(r.describe(v[k]) for k in PAIRS)," · ".join(r.fmt(a["relative"][k]) for k in PAIRS),
               " · ".join(a["sign_by_pair"][k] for k in PAIRS),a["worst_mae"]["Q"],
               a["worst"]+" "+r.fmt(a["minimum"]))


def render(plan):
    gate(plan)
    fresh = summarize_new(plan)
    cov = coverage(plan,fresh["conditions"])
    combined = combine(plan,fresh)
    verify_summary(plan)
    old = combined["sources"][OLD]
    rows = [fresh["conditions"][f"{label}_m42_s{s}"] for label in fresh["order"] for s in SEEDS]
    groups = {label:[v for v in rows if v["dataset"]==label] for label in fresh["order"]}
    groups["全部六行"] = rows
    test = product(plan,"test")
    inputs = read(ar.cpu_root()/plan["data_receipt"]["path"]/"accepted.json")
    gains = [r.value(v) for v in rows]
    low = min(rows,key=r.value)
    worst = max(rows,key=lambda row:r.value(row,"Q"))
    flips = [v["key"] for v in rows if r.value(v)*r.value(v,split="validation")<0]
    lines = ["# 宣城 5 分钟流入重建主表","",
        f"GPU1 · main · 批次 `{plan['batch']}` · 代次 `{plan['generation']}` · 训练提交 `{plan['code']}`。","",
        "## 同条件重训的结果","",
        f"本批六个设置等权，Q 相对 T 的测试流入 MAE 改善 {r.fmt(st.mean(gains))} 辆/路/5 分钟，"
        f"30 条件胜/平/负为 {r.triplet(gains)}。改善最小的是 {low['key']}（{r.fmt(r.value(low))}），"
        f"Q 误差最大的是 {worst['key']}（{r.fmt(r.value(worst,'Q'))}）。"
        f"从验证到测试有 {len(flips)} 个条件的总改善正负反转。{'、'.join(flips)}","",
        "考察固定与分段整车抽样下的全量重建。输入为当前及此前 11 片的 I、O、N0、N1、速度和有效快照数，"
        "标签为当前片全量四态。采用宣城 3 秒相位 independent_fcd_v1，原序 1,406 条道路含 254 条训练全零路。"
        "4 月 1–21 日去掉 9 日用于训练，22–25 日验证，26–30 日测试。每个自然日只评目标槽 11–287。","",
        "四个 699,464 参数网络各重置 m42，学习 100 轮。T 全网，H、L 全网前向且只监督各自的 703 路，"
        "R 只看前 11 片动态输入。按责任路投影四态 MAE 加 0.5 倍原始四态 MAE 训练。"
        "验证五采样平均投影流入 MAE 最早最小轮为主轮，平均损失的最早最小轮只归档。"
        "P 采用两半验证加权中位数融合。训练 277 窗实测 p，验证中基于 T、R 与观测联合拟合 λ、b，"
        "再给 P 的 I 和 O 加同一双路平均增量得到 Q。验证参与标定，测试按联合封存结果一次开放。","",
        "每格用完整日期与全路，含零流入。先对 e42–46 等权，再对训练采样 s42–46 的五个均值取均值和样本标准差。"
        "波动区间先在同 s 内等权四频。Q 评估波动是各条件内 e 间样本标准差的均值。两类标准差均用 ddof=1。"
        "T→P、P→Q、T→Q 为前项减后项的绝对误差均值，正数表示改善，百分比以对应前项均值为分母。"
        "零分母记未定义。每个条件训练与验证各 7,789,240 个全网点，测试 9,736,550 个。"]
    for sp,title in (("test","测试"),("validation","验证")):
        method_table(lines,title+" · 本批六行",fresh["order"],fresh["summary"][sp])
        lines.extend(["",title+" 30 条件的 T→P、P→Q、T→Q 胜/平/负依次为 "+
                      "、".join(r.triplet([r.value(v,k,sp) for v in rows]) for k in PAIRS)+"。"])
    lines.extend(["","## 十四行主表","",
        f"在本批 150 个验证格及 150 个测试格分别计分后，按索引读取 `{OLD}` 的 `{GENERATION}`。"
        f"旧训练提交 `{CODE}`，测试回执 `{old['stages']['test']['receipt']}`。"
        "核对同一物理版本、日期、图、道路类、目标尺度、训练和评估真值、选轮与损失、模型和标定代码。"
        "旧批两次监控中断恢复修复沿用至本批。当前增加两档固定观测与一个四频区间，输入绑定和汇总按设置区分。"
        "合计 70 个条件和 280 个模型来源，验证和测试各 350 格。旧 160 个模型只贡献已归档的统计与证明。"])
    for sp,title in (("test","测试"),("validation","验证")):
        method_table(lines,title+" · 十四行",order(),combined["summary"][sp])
        method_table(lines,title+" · 波动区间四频等权",RANGES,combined["frequencies"][sp])
    lines.extend(["","## 同名义均值的比较","",
        "差值为前者 MAE 减基准 MAE，正数表示误差增加。相对变化以基准聚合 MAE 为分母。"
        "方向按五个 s 统计增加、相同、减少。固定行在各频率共用一次训练证据。相同编号不保证车辆集合相同。"])
    r.table(lines,["划分","前者","基准","频率","方法","差值 ± s 标准差","变化 %","增/平/减","s42 至 s46"])
    for v in combined["comparisons"]:
        r.line(lines,v["split"],v["treatment"],v["baseline"],v["frequency"],v["method"],r.describe(v["delta"]),
               r.fmt(v["relative"]),v["directions"],"、".join(r.fmt(v["per_s"][s]) for s in SEEDS))
    for v in combined["comparisons"]:
        if v["method"]=="Q" and v["split"]=="test" and v["frequency"]=="mean":
            lines.extend(["",f"{v['treatment']} 的四频平均 Q 相对 {v['baseline']} 的测试误差变化为 "
                          f"{r.fmt(v['delta']['mean'])}，相对变化 {r.fmt(v['relative'])}%。"])
    lines.extend(["","## 数据生产与实测覆盖","",
        f"CPU2 正式输入 `{inputs['root']}`，数据验收 `{plan['data_receipt']['path']}`，"
        f"回执 `{plan['data_receipt']['receipt']}`。每天从 FCD 的前两个 300 秒片独立复核。"
        "各栏为原位复用 / 本批生成。四态指 all.npz，附加特征按相同车辆集合提取。"])
    r.table(lines,["设置","车辆名单","四态","速度及快照数","六通道","附加尺度","就绪凭据"])
    for label in fresh["order"]:
        actions = inputs["actions"][label]
        r.line(lines,label,*(f"{actions[k]['reused']} / {actions[k]['generated']}" for k in
                             ("members","all","daily","six","scaler","ready")))
    lines.extend(["","计划概率为自然日内各等时段的均值，固定档按全日计。分段日程种子和特征拟合采样均为 42。"
        "速度与快照数按训练期原始 288 格拟合，含零。按采样日期累加全部 tripinfo 与 depart ≥ 0 的 eligible，"
        "车辆率为选中数除以 eligible。流入覆盖为 277 个目标格的 ΣX_I / ΣY_I，漏观为真值正且观测零的点数"
        "除以全部真值正的点数。验证与测试对每个 e 只计一次，未重复乘五个训练采样。"])
    r.table(lines,["设置","划分","计划均值","计划最小至最大","车辆全集","eligible","抽中","车辆率","流入覆盖","漏观比例"])
    for label in fresh["order"]:
        for sp,v in cov["summary"][label].items():
            r.line(lines,label,sp,r.fmt(v["planned_mean"]),r.fmt(v["planned_min"])+" 至 "+r.fmt(v["planned_max"]),
                   v["all_vehicles"],v["eligible"],v["selected"],r.fmt(v["vehicle_fraction"]),
                   r.fmt(v["inflow"]),r.fmt(v["missed_share"]))
    r.table(lines,["设置","测试日","计划均值","车辆率","流入覆盖","漏观比例"])
    for label in fresh["order"]:
        for day in m.DAYS["test"]:
            v = cov["by_date"][label][day]
            r.line(lines,label,day,*(r.fmt(v[k]) for k in ("planned_mean","vehicle_fraction","inflow","missed_share")))
    for obs in RANGES:
        selected = [a for a in combined["conditions"].values() if a["interval"]==obs]
        fixed = "fixed_p10" if obs=="p5_p15" else "fixed_p20"
        reference = cov["summary"][fixed]["train"]["inflow"]
        rates = [st.mean(a["params"]["p"] for a in selected if a["frequency"]==f) for f in m.FREQUENCIES]
        lines.extend(["",f"{obs} 按 30min、1h、2h、day 的训练流入覆盖分别为 "
                      f"{'、'.join(r.fmt(v) for v in rates)}。{fixed} 实测为 {r.fmt(reference)}。"])
    lines.extend(["","以上覆盖按本批实际抽样与旧批已封存的训练 p 计算。日程与进场时间分布共同影响覆盖，"
                  "同名义均值的差异不能单独归因于波动幅度。逐日逐采样车辆数与漏观分层只对本批六行计算。"])
    r.strata(lines,groups)
    r.interpretation(lines,groups)
    r.details(lines,rows)
    r.resources(plan,lines)
    lines.extend(["","## 复算与局限","",
        f"测试证据位于 `{test.relative_to(ar.cpu_root())}`。本批未舍入格、条件和两级汇总见 "
        "`generalization.json`，跨批来源、版本差异、14 行及各个配对差见 `combined.json`。"
        "逐设置、日期与 s 或 e 的分子分母在 `coverage.json`，训练、验证、测试覆盖 600、120、150 个单元。"
        "各条件的 scores.json 和 targets.json 保存分层、日期块及真值证明。验证代次的 calibration.json "
        "保存 α 最优区间、方向退化与凸求解证书，目标值间隙无法单独证明 K 唯一。","",
        "每个设置分别重训和标定，结果描述同城同划分的抽样稳定性。共享评估真值与模型的 25 格不能视为 "
        "25 次独立训练。未检验模型初始化方差、零样本迁移或独立消融。硬件、库与浮点顺序可影响末位。",""])
    return "\n".join(lines)
