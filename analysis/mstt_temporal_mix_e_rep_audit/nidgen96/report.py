"""Pair by exact support, seal per-model evidence, compare frequencies, then verify the batch."""
from itertools import combinations
import os
from pathlib import Path

import numpy as np

import experiment_delivery as delivery
import experiment_index as idx
from ..share96.parts import verify
from . import (ARMS, BATCH, FREQ, GROUPS, LIMIT, LOSS, MAIN, REPORT, ROLES, SPEC, SPLITS,
               check, csv_table, digest, matrix, ops, read, sha, write)
from .review import conclusions, mechanisms, physical_checks, training_notes

PAIRS = ("AE", "BE", "CE", "DE", "BA", "DC", "CA", "DB", "DCAB")
INTERACTION = "(D−C)−(B−A)"


def product(study, out, runs, scope, reports=()):
    data = out/"product"
    generation = study.state["jobs"][study.key]["generation"]
    module = "nidgen96"
    request = dict(batch=BATCH, generation=generation, runs=sorted(runs), scope=scope,
                   reports=list(reports), module=module)
    write(data/"delivery_request.json", request)
    send = delivery.handoff if reports else delivery.deliver
    item = send(data, REPORT, **request)
    check(delivery.accepted(item), "unverified delivery")
    write(out/"delivery.json", item)
    return dict(key=item["key"], receipt=item["archive"], generation=generation)


def include(src, dst):
    # All staging is on one CPU2 device. Hard links only reference immutable completed files.
    if dst.exists():
        check(sha(src) == sha(dst), f"immutable member changed {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.link(src, dst)


def collect(study, key, dest):
    source = study.path(key)
    job = study.state["jobs"][key]
    done = verify(source, job["signature"])
    check(done["checksum"] == job["checksum"], key)
    for name in (*done["files"], "done.json"):
        include(source/name, dest/name)
    for attempt in job["attempts"]:
        include(Path(attempt["log"]), dest/"logs"/(attempt["token"]+".log"))
    write(dest/"attempts.json", job["attempts"])


def archive(study, out):
    root = out/"product"
    f, a = study.freq, study.arm
    job = study.source()
    for stage in (["history"] if a == "E" else ["train", "publish"])+["replay", "score"]:
        collect(study, f+"/"+a+"/"+stage, root/stage)
    # Small immutable index copies allow standalone lookup by road ID, date and sample.
    for name in ("groups.json", "index.csv", "windows.csv", "test_windows.csv", "data.json", "history_check.json"):
        include(study.prep(f)/name, root/"lookup"/name)
    check(study.state["jobs"][f+"/"+a+"/score"]["summary"]["units"] == 20, "score units")
    write(root/"QC.json", dict(passed=True, source=job, units=20, probes=256,
          layout="[final,raw] × window × road × state, CPU2 训练目录及两角色 SHA 见 source"))
    return product(study, out, [job["relative"]], f"{f} {a} {job['run_id']}，双角色 20 单元，探针 256 窗，QC 通过")


def init_pairs(study, out):
    from MSTT.rep_evidence import ROOT
    from MSTT.run_contract import _torch_load
    from .audit import close
    common = None
    for a in ARMS:
        root = study.run(study.freq+"/"+a)/ROOT
        identity = read(root/"identity.json")
        equal = [identity[k] for k in ("rng", "input_hashes", "data", "sample")]
        equal.append({k:v for k,v in identity["initial_hashes"].items() if not k.startswith("adaptive.")})
        if common is None:
            common = equal
        check(equal == common and identity["matched_fresh_E"], "fresh E consistency")
    for a,b in ("AC", "BD"):
        left, right = [study.run(study.freq+"/"+k)/ROOT for k in (a,b)]
        first, second = [read(p/"identity.json")["initial_hashes"] for p in (left, right)]
        check(all(second[k] == v for k,v in first.items()), "paired Linear draws")
        l, r = [_torch_load(p/"pair.pt") for p in (left, right)]
        for field in ("H", "F", "raw_pred", "final_pred"):
            close(l[field].numpy(), r[field].numpy(), out/(a+b+"_"+field+".json"))


def contrast(v, pair):
    return v[pair[0]]-v[pair[1]] if len(pair) == 2 else (v["D"]-v["C"])-(v["B"]-v["A"])


def label(pair):
    return "−".join(pair) if len(pair) == 2 else INTERACTION


def cka(study, role):
    grams = {}
    for a in GROUPS:
        with np.load(study.part("replay", a)/role/"tables.npz") as src:
            x = src["F"].reshape(1406, -1).astype(float)
        x -= x.mean(0)
        gram = x @ x.T
        grams[a] = gram/np.linalg.norm(gram)
    return {a+b: float((grams[a]*grams[b]).sum()) for a,b in combinations(GROUPS, 2)}


def compare(study, out):
    f = study.freq
    root = out/"product"
    collect(study, f+"/data/prepare", root/"input")
    init_pairs(study, root)
    summaries = {a: read(study.part("score", a)/"summary.json") for a in GROUPS}
    sources = {a: read(study.part("archive", a)/"delivery.json")["archive"] for a in GROUPS}
    write(root/"archives.json", sources)
    write(root/"cka.json", {r: cka(study,r) for r in ROLES})
    records = {}
    for role in ROLES:
        for split in SPLITS:
            name = role+"/"+split
            aligned = {a: summaries[a][name] for a in GROUPS}
            check(len({digest(v["identity"]) for v in aligned.values()}) == 1, "mismatched dates, roads or truth")
            paths = {a: study.part("score", a)/name for a in GROUPS}
            axes = read(paths["E"]/"axes.json")
            check(all(read(p/"axes.json") == axes for p in paths.values()), name)
            values = {}
            for a, path in paths.items():
                with np.load(path/"moments.npz") as src:
                    values[a] = {key: src[key][:,:,0] for key in src.files}
            effects, slices = {}, []
            for pair in PAIRS:
                seeds = {a: np.asarray(aligned[a]["final"]["seeds"]) for a in GROUPS}
                dif = contrast(seeds, pair)
                denom = seeds[pair[1]] if len(pair) == 2 else abs(seeds["B"]-seeds["A"])
                relative = np.divide(dif, denom, out=np.full_like(dif, np.nan), where=denom != 0)
                effects[pair] = dict(delta=dif.mean(), sd=dif.std(ddof=1), seeds=dif,
                                     relative=relative.mean() if np.isfinite(relative).all() else None)
                for kind in ("final", "raw"):
                    total = None
                    for axis in ("all", "date", "day_type", "period", "peak", "level", "decile",
                                 "band", "observed", "road"):
                        key = kind+"_"+axis
                        count = values["E"][key][...,4]
                        check(all(np.array_equal(count, v[key][...,4]) for v in values.values()), key)
                        delta = contrast({a:v[key][...,0] for a,v in values.items()}, pair)
                        sizes = count.sum(1, keepdims=True)
                        contribution = (delta/sizes).mean(0)
                        per_point = np.divide(delta, count, out=np.full_like(delta, np.nan), where=count > 0)
                        if axis == "all":
                            total = float(contribution[0])
                            if kind == "final":
                                check(abs(total-dif.mean()) < 1e-9, pair)
                        check(abs(contribution.sum()-total) < 1e-9, (pair, axis))
                        part = []
                        for i,group in enumerate(axes[axis]):
                            part.append(dict(output=kind, pair=label(pair), axis=axis, group=group,
                                count=int(count[:,i].sum()), share=float((count/sizes)[:,i].mean()),
                                delta=float(per_point[:,i].mean()) if count[:,i].min() else None,
                                contribution=float(contribution[i])))
                        slices.extend(part)
                        if kind == "final" and axis in ("date", "road", "level", "peak", "observed", "day_type", "band"):
                            effects[pair][axis] = (sorted(part, key=lambda r:r["delta"])[:3] +
                                                   sorted(part, key=lambda r:-r["delta"])[:3] if axis=="road" else part)
            records[name] = effects
            csv_table(root/name/"contributions.csv", slices)
    write(root/"effects.json", records)
    write(root/"QC.json", dict(passed=True, frequency=f, scores=100, paired_initializations=["AC", "BD"]))
    return product(study, out, [s["source"]["relative"] for s in summaries.values()],
                   f"{f} 五组，100 个评分单元，初始化、同窗配对及分组贡献闭合")


def verify_all(state, final=True):
    from .queue import leases
    from ..share96.scheduler import group_alive
    peak, _ = leases(state["events"], final=True)
    check(state["plan"] == matrix() and state["jobs"].keys() == state["plan"].keys()
          and peak <= LIMIT, "matrix or peak")
    report_key = "joint/all/report"
    receipts, count, probes, failed = {}, 0, 0, []
    for key, job in state["jobs"].items():
        if key == report_key and not final:
            continue
        check(job["status"] == "ok", (key, job["status"]))
        folder = Path(state["root"])/"evidence"/key/job["generation"]
        done = verify(folder, job["signature"])
        check(done["checksum"] == job["checksum"] and done["result"] == job["summary"], key)
        stage = key.split("/")[-1]
        if stage == "train":
            result = job["summary"]
            check(result["training"] and result["evaluation"] and result["epochs"] == 100
                  and result["run_id"] == state["runs"][key.rsplit("/", 1)[0]]["run_id"], key)
        if stage == "history":
            check(job["summary"]["reuse"] and job["summary"]["run"] == SPEC["sources"][key.split("/")[0]], key)
        if stage in ("replay", "score"):
            check(job["summary"]["units"] == 20 and job["summary"]["probes"] == 256, key)
        for attempt in job["attempts"]:
            if not attempt["receipt"]["ok"]:
                failed.append([key, attempt["token"], attempt["receipt"].get("error")])
        if job.get("pid"):
            check(not group_alive(job["pid"]), "live process group "+key)
        if stage == "score":
            check(job["summary"]["scientific_qc"], key)
            count += job["summary"]["units"]
            probes += job["summary"]["probes"]
        if stage in ("archive", "compare", "publish", "report"):
            item = read(idx.control()/(job["summary"]["key"]+".json"))
            check(item["batch"] == BATCH and delivery.accepted(item) and item["archive"] == job["summary"]["receipt"],
                  "unverified CPU2 product "+key)
            if stage == "publish":
                check(job["summary"]["published"] and job["summary"]["verified"]
                      and item["archive"]["path"] == state["runs"][key.rsplit("/", 1)[0]]["relative"], key)
            else:
                check(item["generation"] == job["generation"] == Path(item["archive"]["path"]).name, key)
            receipts[key] = item["archive"]
    check(len(receipts) == (41 if final else 40) and count == 400 and probes == 5120, "coverage")
    return dict(batch=BATCH, verified=len(receipts), peak=peak, units=count, probes=probes,
                attempts_failed=failed, receipts=receipts)


def link_archives(study, receipts):
    """Only link products after verification. Keep the original publication receipt intact."""
    for f in FREQ:
        prep = idx.event("audit", ["progress", f+"/data"], BATCH)
        prep.update(archive=receipts[f+"/all/compare"], runs="同频五组共用输入，见分频原件 input/")
        idx.update(prep)
        for a in GROUPS:
            key = f+"/"+a
            audit = receipts[key+"/archive"]
            if a == "E":
                item = idx.event("audit", [BATCH, f, "historical"], BATCH)
                item["archive"] = audit
            else:
                item = delivery.training_event(study.state["runs"][key]["relative"], BATCH)
                check(item["archive"] == receipts[key+"/publish"], key)
                item["audit_archive"] = audit
            idx.update(item)


def mark_previous(study, generation):
    # Old archives, sealed delivery.json and the hashes of their original reports stay available.
    for old in study.state.get("superseded", []):
        if old["key"] != study.key or old["job"]["status"] != "ok":
            continue
        prior = old["job"]["summary"]
        item = read(idx.control()/(prior["key"]+".json"))
        check(item["batch"] == BATCH and item["archive"] == prior["receipt"], prior["key"])
        if not item["reports"]:
            continue
        item["archived_reports"], item["reports"] = item["reports"], {}
        item["scope"] += f"。此版仅供追溯，后续联合报告代次为 {generation}"
        idx.update(item)


def report(study, out):
    root = out/"product"
    root.mkdir(exist_ok=True)
    qc = verify_all(study.state, final=False)
    link_archives(study, qc["receipts"])
    effects = {f: read(study.part("compare", "all", f)/"product/effects.json") for f in FREQ}
    def decision(split):
        values = {}
        for a in ARMS:
            deltas = [effects[f][MAIN+"/"+split][a+"E"]["delta"] for f in FREQ]
            mean, worst = float(np.mean(deltas)), max(deltas)
            values[a] = dict(mean=mean, worst=worst, frequency=FREQ[deltas.index(worst)],
                             passed=mean <= SPEC["review_mean"] and worst <= SPEC["review_max"])
        return values
    locked = decision("validation")
    write(root/"validation_lock.json", locked)
    validation_sha = sha(root/"validation_lock.json")
    repeat = decision("test")
    summary, geometry = {}, {}
    for f in FREQ:
        summary[f] = {a: read(study.part("score", a, f)/"summary.json") for a in GROUPS}
        geometry[f] = {a: {r: read(study.part("replay", a, f)/r/"geometry.json") for r in ROLES} for a in GROUPS}
    write(root/"QC.json", dict(qc, validation_lock=validation_sha, validation=locked, test=repeat))
    write(root/"manifest.json", dict(registration=read(ops()/"registration.json"), jobs=study.state["jobs"],
          events=study.state["events"], versions=study.state["versions"], sources=study.state["runs"],
          superseded=study.state.get("superseded", [])))
    write(root/"summary.json", summary)
    write(root/"effects.json", effects)
    for key, job in study.state["jobs"].items():
        for a in job["attempts"]:
            if "receipt" in a and not a["receipt"]["ok"]:
                folder = ops()/"attempts"/a["token"]
                for p in folder.glob("*.json"):
                    include(p, root/"failures"/a["token"]/p.name)
                include(Path(a["log"]), root/"failures"/a["token"]/"worker.log")
    text = markdown(study, summary, effects, geometry, locked, repeat, qc)
    (root/"REPORT.md").write_text(text, encoding="utf-8")
    result = product(study, out, [r["relative"] for r in study.state["runs"].values()],
                     "16 次新训练与 4 个历史 E，400 个评分单元，5120 个模型探针窗，双角色科学 QC 通过", ["REPORT.md"])
    mark_previous(study, result["generation"])
    return result


def markdown(study, results, effects, geometry, locked, repeat, qc):
    valid = [a for a in ARMS if locked[a]["passed"]]
    choice = min(valid, key=lambda a: SPEC["arms"][a][3]) if valid else None
    lines = ["# NID16 生成 Adaptive32 能否替代 Temporal Mix E", "",
             (f"按验证集门槛，参数最少的工程复核候选是 **{choice}**。" if choice else
              "**四组均未达到替换 E 的工程复核门槛。**"),
             "主指标为末步全量流入 MAE，使用守恒投影后的原车数。只用主角色验证集筛查。"
             "按候选减 E 计算，四频平均差不超过 +0.010、最大单频差不超过 +0.020 才通过。"
             "测试列给出相同门槛下的复现情况。单个模型种子无法证明统计等价。", ""]

    def table(head, records):
        lines.extend(["|"+head+"|", "|"+"---|"*(head.count("|")+1)])
        for row in records:
            lines.append("|"+"|".join("NA" if v is None else f"{v:.6f}" if isinstance(v,float) else str(v)
                                     for v in row)+"|")
        lines.append("")

    table("组|结构|参数|较 E 减少|验证 Δ|最差频率|最大 Δ|复核结果|测试 Δ|测试最大 Δ|测试复现", [
        [a, SPEC["arms"][a][0], SPEC["arms"][a][3], f'{1-SPEC["arms"][a][3]/699464:.2%}',
         locked[a]["mean"], locked[a]["frequency"], locked[a]["worst"],
         "通过" if locked[a]["passed"] else "、".join(s for s,b in (
             ("均值超限",locked[a]["mean"]>.010), ("单频超限",locked[a]["worst"]>.020)) if b),
         repeat[a]["mean"], repeat[a]["worst"], "是" if repeat[a]["passed"] else "否"] for a in ARMS])
    lines.extend(["E 共 699,464 个参数，其中 539,904 个自由表参数由 A/C 的 6,528 或 B/D 的 26,048 个生成器参数替代。"
                  "C/D 另有 44,992 个道路均值参数。A/B 直接生成，C/D 按路减去 12 步均值后加 S。"
                  "四组均保留直接 NID。A/C、B/D 已核对初始有效表和输出，均从头训练。"
                  "B/D 同时增加容量和 GELU，C/D 同时释放均值与增加参数，比较解释为整体结构效果。", ""])
    conclusions(lines, table, results, effects, locked)
    lines.extend(["## 全量配对评价", "",
                  "宣城 3 秒相位，5 分钟粒度，过去 12 步重建末步，官方 20/4/5 天划分。"
                  "AllSpC2All，independent_fcd_v1，渗透率波动 5%–15%。训练抽样与模型种子各为 42。"
                  "验证、测试每个种子分别有 1,108、1,385 窗，每窗 1,406 条路。"
                  "每个采样种子先在全量窗口和道路上计分，随后五种子等权，标准差用 n−1。"
                  "选优取验证最低值，同分保留最早轮，辅助角色用同次验证 objective。"
                  "人类轮次等于 epoch 索引加 1。差值为前项减后项，负值为改善。"
                  "相对差先按配对种子除以后项绝对值，再等权平均，交互项分母为 |B−A|，零分母记 NA。", ""])
    for role in ROLES:
        for split in SPLITS:
            key = role+"/"+split
            lines.extend([f"### {role} · {split}", ""])
            table("组|30min|1h|2h|day|四频均值|最差频率|最差日与误差", [
                [a, *v, float(np.mean(v)), FREQ[np.argmax(v)], "%s/%s %.5f"%(f,d,y)] for a in GROUPS
                for v in [[results[t][a][key]["final"]["mean"][0][0] for t in FREQ]]
                for y,f,d in [max((float(err),t,date) for t in FREQ for date,err in
                              zip(results[t][a][key]["final"]["dates"], results[t][a][key]["final"]["daily"]))]])
            table("对照|30min|1h|2h|day|均值|最大差频率|改善频数|最差日 Δ|相对差均值", [
                [label(pair), *v, float(np.mean(v)), FREQ[np.argmax(v)], sum(d < 0 for d in v),
                 "%s/%s %+.5f"%(f,d,y), f"{np.mean(rel):+.3%}" if None not in rel else None]
                for pair in PAIRS for parts in [[effects[t][key][pair] for t in FREQ]]
                for v in [[p["delta"] for p in parts]] for rel in [[p["relative"] for p in parts]]
                for y,f,d in [max((r["delta"],t,r["group"]) for t,p in zip(FREQ,parts) for r in p["date"])]])
            table("相对差|30min|1h|2h|day", [
                [label(pair), *[f"{p:+.3%}" if p is not None else None for p in
                               (effects[f][key][pair]["relative"] for f in FREQ)]] for pair in PAIRS])
            table("频率|组|轮次|验证选优值|42|43|44|45|46|标准差|逐日等权|投影前|四状态均值|平均预测绝对偏差|两两差|总体方差", [
                [f,a,s["roles"][role]["epoch"]+1,s["roles"][role]["validation_value"],
                 *q["final"]["seeds"],q["final"]["std"][0][0],q["final"]["daily_equal"][0][0],
                 q["raw"]["mean"][0][0],float(np.mean([x[0] for x in q["final"]["mean"]])),
                 sen[0],sen[2],sen[3]] for f in FREQ for a in GROUPS for s in [results[f][a]] for q in [s[key]]
                for sen in [q["sensitivity"][0][0]]])
    physical_checks(study, lines, table)
    main = MAIN+"/validation"
    lines.extend(["## 分层定位", "", "下表取主角色验证集。低流为非零且十分位 1–3，中流 4–7，高流 8–10，零均流单列。"
                  "并列按 node_index。C0 按训练末步均流降序取前 422 和连续三组 328。"
                  "早峰 07–09、晚峰 17–19，平峰指其余已覆盖时刻。另存 00–06、06–10、10–16、16–20、20–24 分段。"
                  "时间均左闭右开，每日首个可评分的末步为 00:55。日期按调休日历，当前观测取末步部分流入。"
                  "各轴独立闭合，轴间有重叠。贡献为分组有符号绝对误差差总和除以全网点数，分组位置不能解释退化成因。", ""])
    def group_text(values):
        return "，".join(f'{r["group"]} {r["contribution"]:+.5f} ({r["share"]:.1%})' for r in values)
    table("频率|对照|流量贡献与占比|时段贡献与占比|观测贡献与占比|最低道路 Δ|最高道路 Δ", [
        [f,label(pair),group_text(g["level"]),group_text(g["peak"]),group_text(g["observed"]),
         *[f'{r["group"]} {r["delta"]:+.4f}' for r in (g["road"][0],g["road"][3])]]
        for f in FREQ for pair in PAIRS for g in [effects[f][main][pair]]])
    lines.extend(["同窗计算五个预测均值相对真值的绝对偏差、十对预测平均绝对差和总体方差。"
                  "逐点核对 MSE 等于偏差平方加总体方差。采样波动只反映同一权重的观测敏感性。", "",
                  "## 表结构和固定窗干预", "",
                  "主角色 F 在道路与位置轴等权分解。表列平方范数占比、跨路列中心化的熵有效秩、90% 和 95% 能量秩。"
                  "生成部分在最大奇异值的 1e−5 处截断，线性和 MLP 上界分别为 16 和 64，C/D 完整表不受该上界限制。"
                  "线性解释率取带截距的自身 Z 最小二乘，C/D 只拟合去时间均值的 H，E 列为整表参照。", ""])
    table("频率|组|全局|道路 R|位置 P|交互 I|有效秩|90%|95%|生成秩|线性解释率|残差范数", [
        [f,a,*[f'{e[k]/sum(e.values()):.2%}' for k in ("mu","R","P","I")],
         g["full"]["effective"], g["full"]["r90"], g["full"]["r95"],
         g.get("generated",{}).get("numerical_rank"), g["linear"]["explained"], g["linear"]["residual"]]
        for f in FREQ for a in GROUPS for g in [geometry[f][a][MAIN]] for e in [g["energy"]]])
    lines.extend(["两切分各 128 个窗口，按 26/26/26/25/25 分配。每项从原模型出发，按五种子等权。"
                  "下表为相对原生探针的投影后流入 ΔMAE，正数表示干预使预测变差。两条 NID 路径分别换路，S 独立换路。"
                  "线性替换保留 S。能量、秩和探针不代表全量泛化表现。", ""])
    table("切分|频率|组|去 R|去 P|去 I|末段清零|直接 NID|生成 NID|S|线性替换|替换预测绝对变化", [
        [sp,f,a,*[p[k]["delta"][0][0] if k in p else None for k in
                  ("drop_R","drop_P","drop_I","zero","base_nid","generator_nid","shuffle_s","linear")],
         p["linear"]["change"][0][0] if "linear" in p else None]
        for sp in SPLITS for f in FREQ for a in GROUPS for p in [results[f][a][MAIN+"/"+sp]["probe"]]])
    mechanisms(lines, table, results, geometry)
    lines.extend(["## 真实更新与效率", "", "同一真实首批、同一 dropout 记录裁剪前梯度。两路和已对总梯度，C/D 的 H 梯度按位置求和核零。"
                  "负余弦比例只统计两路均非零的道路。梯度方向不能单独说明验证差异。"
                  "在线训练有 dropout 和步间更新，验证固定权重。吞吐按 554000 个窗口除以累计训练秒数，包含监控开销。"
                  "实测环境、预热和同步未统一，禁止据此推断加速。临时生成表不计入参数量。",""])
    table("频率|组|末轮在线|末轮验证|末轮减最佳|平均裁剪率|墙钟小时|峰值 MiB|训练窗每秒|主 checkpoint 字节", [
        [f,a,t["last"]["online"],t["last"]["validation"],t["gap"],t["clip"],t["wall"]/3600,t["peak"],
         t["throughput"],t["bytes"][MAIN]] for f in FREQ for a in GROUPS for t in [results[f][a]["training"]]])
    table("频率|组|轮次|直接范数|生成范数|余弦|负率|零范数路数|生成器更新|S 更新", [
        [f,a,*[g[k] for k in ("epoch","direct","generated","cosine","negative","zero","generator_update","s_update")]]
        for f in FREQ for a in ARMS for g in results[f][a]["training"]["gradients"]])
    training_notes(study, lines, table, results)
    jobs = study.state["jobs"]
    starts = sum(len(j["attempts"]) for k, j in jobs.items() if k.endswith("/train"))
    same = sum(results[f][a]["source"]["same_epoch"] for f in FREQ for a in ARMS)
    lines.extend(["## 逐格验收与原件定位", "",
                  f"计划 16 格，训练启动 {starts} 次，{same} 格主辅同轮，核对权重后保留两份逻辑评分。"
                  f"四频各 4 次新训练、1 个历史 E。320 个新单元和 80 个历史单元，"
                  f"探针共 {qc['probes']} 个模型窗口。租约时间线峰值 {qc['peak']}，失败尝试 {len(qc['attempts_failed'])}。"
                  "主、辅轮次分别按验证流入 MAE 和验证 objective 选取。发布到 CPU2 正式位置后原位验收。", ""])
    table("频率|组|训练轮数|主 / 辅轮次|主验证|主测试|评价单元|发布|训练归档件数|回放与评分|审计归档件数|科学 QC|报告", [
        [f, a, jobs[k+"train"]["summary"]["epochs"],
         f'{q["roles"][MAIN]["epoch"]+1} / {q["roles"][LOSS]["epoch"]+1}',
         *[q[MAIN+"/"+sp]["final"]["mean"][0][0] for sp in SPLITS], jobs[k+"score"]["summary"]["units"],
         "通过", qc["receipts"][k+"publish"]["files"], "通过", qc["receipts"][k+"archive"]["files"], "通过", "已列入"]
        for f in FREQ for a in ARMS for k in [f+"/"+a+"/"] for q in [results[f][a]]])
    lines.extend(["### 如何从 CPU2 复查", "",
                  f"批次 `{BATCH}`。训练执行版本 `{jobs['30min/A/train']['summary']['code']}`，"
                  f"本次汇总版本 `{study.state['code']}`。各任务用实际版本，见联合 manifest.json 中的 attempts。"
                  "联合 QC.json 索引报告封存前的 40 份回执，含 16 份训练、20 份单模型审计、4 份分频比较。"
                  "第 41 份联合回执由交付程序生成，见文末及[实验索引](../../../EXPERIMENT_INDEX.md)。", "",
                  "以下路径相对于 CPU2 输出根的 `xuancheng26/training_results_3s/`。"
                  "实验前缀为 `datasets/variable_<频率>_p5_p15/physical_independent_fcd_v1/MSTT/in_all_sp_c__out_all/p5_p15/<实验名>/`。"
                  "A–D 的实验名为 `state_aux_gate_nidgen96_v1_` 加首表结构名，训练目录为 `training/seed_42/<运行号>/`。"
                  "E 沿用 `state_aux_gate_tod8_jointhour8_projected_all/seed_42/<运行号>/`。", "",
                  f"各实验审计在 `audit/nidgen96/{BATCH}/<代次>/`。"
                  "replay 含两角色原车数预测、真值和主角色干预，lookup 含道路、日期与探针索引。"
                  "score/metrics.csv 按种子列出投影前后四状态及均值的 MAE、RMSE、偏差与 WAPE，"
                  "diagnostics.json 列守恒残差、负值与低于观测的次数、比例和幅度。"
                  "curve.csv 与 gradients.csv 分别记录逐轮训练和分流量梯度。"
                  "回执位置为 `registry/experiment_delivery/objects/<回执键>/verified.json`，逐件记录字节与 SHA-256。", ""])
    table("频率|组|运行号|训练回执键|独立审计代次|审计回执键", [
        [f,a,results[f][a]["source"]["run_id"],
         Path(qc["receipts"][f+"/"+a+"/publish"]["receipt"]).parent.name if a in ARMS else "历史只读",
         Path(v["path"]).name,Path(v["receipt"]).parent.name]
        for f in FREQ for a in GROUPS for v in [qc["receipts"][f+"/"+a+"/archive"]]])
    lines.extend([f"分频及联合产品位于 `audits/nidgen96/{BATCH}/products/report/all/<代次>/`。"
                  "分频产品的 input/roads.csv 保存排序与并列，input/history_check.json 保存历史名单检查和换路置换。"
                  "各角色和切分目录的 contributions.csv 给出样本数、占比与贡献。", ""])
    table("频率|调度种子|旧 C0 名单相同|置换固定点|分频代次|回执键", [
        [f, prep["schedule_seed"], {True:"是", False:"否", None:"未能核对"}[prep["c0"]["match"]],
         read(study.prep(f)/"history_check.json")["permutation"]["fixed"],
         Path(v["path"]).name, Path(v["receipt"]).parent.name]
        for f in FREQ for prep in [jobs[f+"/data/prepare"]["summary"]] for v in [qc["receipts"][f+"/all/compare"]]])
    for prior in study.state.get("superseded", []):
        if prior["key"] == study.key:
            lines.extend([f"本次汇总取代联合报告代次 `{prior['job']['generation']}`。该代次的证据与回执保留供追溯。", ""])
    return "\n".join(lines)
