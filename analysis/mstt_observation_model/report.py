"""Verify the delivered point blocks independently and report paired results in Chinese."""
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

from MSTT.afr_runtime import check_mount
from MSTT.observation_model import (
    BATCH, DAYS, DELIVERY, FREQ, KEYS, OPS, OUT, SCRATCH, SEEDS, SPEC, SPLITS, read, receipt, require, write,
)
from MSTT.run_contract import assess_run, sha256_file


def reconstruct(root, batch, freq, split):
    """Separate implementation of all primary errors, using only the delivered data."""
    folder = root/freq
    gains = read(folder/"gains.json")["gains"]
    index = pd.read_csv(folder/f"{split}_metrics_seed.csv")
    index = index[index.group == "all"].set_index(["seed", "target", "method"], verify_integrity=True)
    pairs = pd.read_csv(folder/f"{split}_paired_seed.csv")
    pairs = pairs[pairs.group == "all"]
    require(len(index) == (3+4+16)*5 and len(pairs) > 0, (freq, split, len(index)))
    summary = pd.read_csv(root/f"{split}_metrics.csv")
    summary = summary[summary.group == "all"].set_index(["freq", "target", "method"], verify_integrity=True)
    paired = pd.read_csv(root/f"{split}_paired.csv")
    paired = paired[paired.group == "all"].set_index(
        ["freq", "target", "candidate", "control"], verify_integrity=True)
    metric_samples, pair_samples = {}, {}
    maximum, checked = 0., 0
    slopes = {s: np.zeros(2) for s in gains}
    for seed in SEEDS:
        totals = {}
        for date in DAYS[split]:
            path = folder/f"{split}_{date}_{seed}.npz"
            with np.load(path) as z:
                require((str(z["freq"]), str(z["split"]), str(z["date"]), int(z["seed"])) == (freq, split, date, seed)
                        and np.array_equal(z["target_slot"], np.arange(11, 288))
                        and z["edge_id"].tolist() == batch["data"][freq]["edges"], path)
                x, y, a, t, old, new, direct = (z[k].astype(float) for k in ("X", "Y", "A", "T", "q", "Q", "Uhat"))
            require(all(v.shape == (277, 1406) and np.isfinite(v).all() for v in (x, y, a, t, old, new, direct))
                    and np.all((x >= 0) & (x <= y)), path)
            checked += 1
            err = {("Y", "A"): a-y, ("Y", "T"): t-y}
            u = {"U": direct}
            for label, s in (("nom", a/10), ("q", old), ("Q", new)):
                k = gains[label]["K"]
                err["X", label] = s-x
                u[label] = a-s
                err["Y", "D1_"+label] = x+u[label]-y
                err["Y", "DK_"+label] = (a-y)-k*(s-x)
                if split == "validation":
                    # A convex weighted L1 minimum has at most half its mass on either side.
                    nz = x != s
                    ratios = (y-a)[nz]/(x-s)[nz]
                    weights = abs((x-s)[nz])
                    slopes[label] += [weights[ratios < k-1e-10].sum(), weights[ratios > k+1e-10].sum()]
            for label, m in u.items():
                err["U", label] = m-(y-x)
                err["Y", "X_"+label] = x+m-y
                err["Y", "P_"+label] = (2*t+x+m)/3-y
            for key, v in err.items():
                totals.setdefault(key, np.zeros(4))
                totals[key] += [v.size, abs(v).sum(), np.square(v).sum(), v.sum()]
        for key, (n, sae, sse, se) in totals.items():
            row = index.loc[(seed, *key)]
            require(row.n == n, key)
            metric_samples.setdefault(key, []).append([sae/n, np.sqrt(sse/n), se/n])
            maximum = max(maximum, abs(row.mae-sae/n), abs(row.rmse-np.sqrt(sse/n)), abs(row.bias-se/n))
        for row in pairs[pairs.seed == seed].itertuples():
            l, r = (totals[row.target, k] for k in (row.candidate, row.control))
            pair_samples.setdefault((row.target, row.candidate, row.control), []).append([(l[1]-r[1])/l[0]])
            maximum = max(maximum, abs(row.delta_mae-(l[1]-r[1])/l[0]), abs(row.harm-row.gain-row.delta_mae))
    for samples, table, fields in ((metric_samples, summary, ("mae", "rmse", "bias")),
                                   (pair_samples, paired, ("delta_mae",))):
        require(len(samples)*5 == len(table), split)
        for key, vals in samples.items():
            require(len(vals) == 5 and np.isfinite(vals).all(), key)
            for j, field in enumerate(fields):
                values = np.asarray(vals)[:, j]
                row = table.loc[(freq, *key)]
                means = [table.loc[(f, *key)][field+"_mean"] for f in FREQ]
                errors = [row[field+"_mean"]-values.mean(), row[field+"_std"]-values.std(ddof=1),
                          table.loc[("equal4", *key)][field+"_mean"]-np.mean(means)]
                require(np.isfinite(errors).all(), key)
                maximum = max(maximum, *map(abs, errors))
    require(maximum < 1e-9, (freq, split, maximum))
    if split == "validation":
        for name, (below, above) in slopes.items():
            k = gains[name]["K"]
            half = gains[name]["weight_sum"]/2
            require(k >= 0 and (k == 0 or below <= half+1e-6) and above <= half+1e-6, name)
    return dict(freq=freq, split=split, blocks=checked, points=checked*389462, max_error=maximum,
                gain_optimum_checked=split == "validation")


def combine(root, split):
    tables = {}
    for kind, keys in (("metrics", ["target", "method", "group"]), ("paired", ["target", "candidate", "control", "group"]),
                       ("innovation", ["source"])):
        t = pd.concat([pd.read_csv(root/f/f"{split}_{kind}_summary.csv") for f in FREQ], ignore_index=True)
        means = [k for k in t if k.endswith("_mean")]
        require(t.groupby(keys).size().eq(4).all(), kind)
        avg = t.groupby(["split", *keys], as_index=False, sort=False)[means].mean()
        avg["freq"] = "equal4"
        joined = pd.concat([t, avg], ignore_index=True)
        joined.to_csv(root/f"{split}_{kind}.csv", index=False)
        tables[kind] = joined
    for kind in ("stability", "paired_day"):
        t = pd.concat([pd.read_csv(root/f/f"{split}_{kind}.csv") for f in FREQ], ignore_index=True)
        t.to_csv(root/f"{split}_{kind}.csv", index=False)
        tables[kind] = t
    return tables


def conclusions(tables, split):
    metrics = tables["metrics"]
    m = metrics[metrics.group == "all"].set_index(["freq", "target", "method"])["mae_mean"]
    paired = tables["paired"]
    p = paired[paired.group == "all"].set_index(["freq", "target", "candidate", "control"])["delta_mae_mean"]
    innovation = tables["innovation"].set_index(["freq", "source"])
    day = tables["paired_day"]
    day = day[(day.group == "all") & (day.target == "Y")]
    lines = ["## "+("验证集" if split == "validation" else "测试集"), "",
             "### 观测预测与新息", "",
             "|频率|0.1A|q|Q|Q−q|Q−0.1A|A|D1(Q)|DK(Q)|DK(Q)−DK(q)|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    freqs = (*FREQ, "equal4")

    def row(f, values):
        lines.append("|"+str(f)+"|"+"|".join(f"{v:.6f}" for v in values)+"|")

    def compare(target, left, right):
        return [p[f, target, left, right] for f in freqs]

    def verdict(target, left, right):
        diffs = compare(target, left, right)
        groups = ["、".join(f for f, v in zip(FREQ, diffs[:4]) if np.sign(v) == sign) or "无"
                  for sign in (-1, 0, 1)]
        lines.append(f"- {left} 相对 {right} 的等权 ΔMAE 为 {diffs[-1]:+.6f}。改善频率为{groups[0]}，"
                     f"持平频率为{groups[1]}，退化频率为{groups[2]}。")

    for f in freqs:
        row(f, [m[f, "X", k] for k in ("nom", "q", "Q")] +
            [p[f, "X", "Q", k] for k in ("q", "nom")] +
            [m[f, "Y", k] for k in ("A", "D1_Q", "DK_Q")] + [p[f, "Y", "DK_Q", "DK_q"]])
    lines.append("")
    for s in ("q", "nom"):
        verdict("X", "Q", s)
    strata = metrics[metrics.target == "X"].set_index(["freq", "group", "method"])
    lines.extend(["", "|频率|观测分组|0.1A MAE|q MAE|Q MAE|Q 偏差|",
                  "|---|---|---:|---:|---:|---:|"])
    for f in freqs:
        for group in ("X=0", "X>0"):
            row(f+"|"+group, [strata.loc[(f, group, s), "mae_mean"] for s in ("nom", "q", "Q")]
                + [strata.loc[(f, group, "Q"), "bias_mean"]])
    lines.extend(["", "|频率|来源|新息相关|同向率|K|D1−A|DK−A|DK−D1|",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for f in FREQ:
        for s in ("nom", "q", "Q"):
            v = innovation.loc[f, s]
            row(f+"|"+s, [v.corr_mean, v.same_sign_mean, tables["gains"][f][s]["K"],
                           p[f, "Y", "D1_"+s, "A"], p[f, "Y", "DK_"+s, "A"],
                           p[f, "Y", "DK_"+s, "D1_"+s]])
    lines.append("")
    for left, right in (("D1_Q", "D1_q"), ("D1_Q", "D1_nom"), ("DK_Q", "DK_q"),
                        ("DK_Q", "DK_nom"), ("DK_Q", "A"), ("DK_Q", "D1_Q")):
        verdict("Y", left, right)
    lines.extend(["", "### 未观测流入与相消", "", "|频率|0.9A|A−q|A−Q|Û|A−Q 相对 Û|",
                  "|---|---:|---:|---:|---:|---:|"])
    for f in freqs:
        row(f, [m[f, "U", k] for k in ("nom", "q", "Q", "U")] + [p[f, "U", "Q", "U"]])
    lines.append("")
    verdict("U", "Q", "U")
    lines.extend(["", "a=A−Y，b=S−X。两项误差同向时交叉项抵消部分平方误差，反向时放大。"
                  "相对只用 a，MSE 下降还要求 2 mean(ab) 大于 mean(b²)。MAE 单独实测。", "",
                  "|频率|来源|mean(a²)|mean(b²)|−2 mean(ab)|MSE|MAE|",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for f in freqs:
        for s in ("nom", "q", "Q"):
            v = innovation.loc[f, s]
            row(f+"|"+s, [v.a2_mean, v.b2_mean, v.minus_2ab_mean, v.mse_mean, v.mae_mean])
    lines.extend(["", "### 固定 TimeE 融合", "", "|频率|T|P_nom|P_q|P_Q|P_U|P_Q−T|P_U−T|P_Q−P_U|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for f in freqs:
        row(f, [m[f, "Y", k] for k in ("T", "P_nom", "P_q", "P_Q", "P_U")] +
            [p[f, "Y", "P_Q", "T"], p[f, "Y", "P_U", "T"], p[f, "Y", "P_Q", "P_U"]])
    lines.append("")
    for a in ("P_Q", "P_U"):
        for b in ("T", "P_nom", "P_q"):
            verdict("Y", a, b)
    verdict("Y", "P_Q", "P_U")
    lines.extend(["", "下表按自然日汇总五采样。日期只写 4 月的日号。", "",
                  "|频率|候选−对照|改善日|持平日|退化日|最差日及 ΔMAE|采样胜/平/负|",
                  "|---|---|---|---|---|---|---|"])
    for rec in tables["stability"].itertuples():
        if rec.target != "Y" or rec.candidate not in ("P_Q", "P_U") or rec.control.startswith("X_"):
            continue
        subset = day[(day.freq == rec.freq) & (day.candidate == rec.candidate) & (day.control == rec.control)]
        dates = ["、".join(str(r.date)[-2:] for r in subset.itertuples() if np.sign(r.delta_mae) == sign) or "无"
                 for sign in (-1, 0, 1)]
        lines.append(f"|{rec.freq}|{rec.candidate}−{rec.control}|{'|'.join(dates)}|"
                     f"{str(rec.worst_date)[-2:]} {rec.worst_date_delta:+.6f}|"
                     f"{rec.seed_wins}/{rec.seed_ties}/{rec.seed_losses}|")
    return lines+[""]


def report(batch, folder):
    from MSTT.run_observation_model import files

    root = folder/"delivery"
    root.mkdir()
    states, runs, attempts, gains = set(), {}, [], {}
    for path in sorted((OPS/"attempts").glob("*/*/*/request.json")):
        req = read(path)
        if req["stage"] == "report" and path.parent == folder:
            continue
        attempts.append(dict(key=req["key"], stage=req["stage"], started=req["started"], attempt=str(path.parent),
                             sha=req["sources"]["commit"], uuid=req["uuid"],
                             outcome="completed" if (path.parent/"result.json").exists() else "interrupted",
                             failure=next((read(path.parent/p) for p in ("failure.json", "exit.json")
                                           if (path.parent/p).exists()), None)))
    for k in KEYS:
        arch = read(receipt(k, "archive"))
        job = batch["jobs"][k]
        dest = OUT/job["relative_path"]
        temp = SCRATCH/"trafficflow/tasks"/job["run_id"]/job["relative_path"]
        require(arch["cpu2_verified"] and check_mount(dest)["source"] == arch["mount"]["source"]
                and assess_run(dest, run_id=job["run_id"], epochs=100)["phase"] == "complete"
                and files(dest) == arch["files"] == files(temp), k)
        train = read(receipt(k, "train"))
        runs[k] = dict(run_id=job["run_id"], training_commit=train["request"]["sources"]["commit"],
                       trained=train["finished"], published=read(receipt(k, "published")), archived=arch["finished"],
                       recovery=train["recovery"], cpu2=arch["mount"], total_bytes=arch["total_bytes"],
                       files=len(arch["files"]), best_checkpoint_sha256=train["best_sha256"])
    for f in FREQ:
        audit = read(receipt(f, "audit"))
        target = root/f
        shutil.copytree(audit["tables"], target)
        require(files(target) == audit["files"], target)
        weights = read(target/"weights.json")
        gains[f] = read(target/"gains.json")["gains"]
        for a in "QU":
            states.add(weights[a]["state_sha256"])
            runs[a+"_"+f].update(epoch=weights[a]["epoch"], selection=weights[a]["selection"])
    require(len(states) == len(runs) == 8, "eight independent winners")
    write(root/"runs.json", runs)
    write(root/"attempts.json", attempts)
    write(root/"implementation.json", read(folder/"request.json"))
    write(root/"starts.json", [read(p) for p in sorted((OPS/"starts").glob("*.json"))])
    write(root/"batch.json", batch)
    lines = ["# 同期观测修正与未观测流入直接预测", "",
             f"批次 `{BATCH}`。宣城 3 秒相位，渗透率 5%–15%，流量单位为辆/道路/5 分钟。"
             "4 月 1–21 日剔除 9 日训练，22–25 日验证，26–30 日测试。每个模型从头训练 100 轮，"
             "采样与模型种子 42。验证和测试各五采样，按验证本目标 MAE 五采样均值选最早最小值。"
             "规则在本轮测试前固定，历史测试表现此前已查看。", "",
             "所有 ΔMAE 为候选减对照，负值表示改善。表内为五采样均值，equal4 为四频等权。"
             "保留零值和负预测。D1 固定 K=1，DK 的 K 由该频全验证集下加权中位数确定，"
             "K=0 对应 A。这里仅作一次标量新息修正。T 为历史 E 的正式投影结果，"
             "P 始终以 T 为基准向 X+M 融合 1/3。", "",
             "nom、q、Q 在观测表中分别代表 0.1A、旧头、独立预测。在未观测与融合表中，"
             "nom、q、Q、U 分别使用 0.9A、A−q、A−Q、Û。X_ 表示加回观测，P_ 表示固定融合。", ""]
    for split in SPLITS:
        lines += conclusions(dict(combine(root, split), gains=gains), split)
    lines += ["## 训练与隔离证据", "",
              "每项 34,700 次更新。末槽分别干预标准化六通道、原始六通道、两者。"
              "固定日期、道路和时空身份，在每个验证日、采样的六槽面板上循环置换完整历史。"
              "历史响应为预测绝对变化均值，Δ 为置换后本目标 MAE 减原值。轮次从 0 开始。", "",
              "|任务|主轮|验证 MAE|末槽最大变化|历史响应|置换 Δ|",
              "|---|---:|---:|---:|---:|---:|"]
    for k, run in runs.items():
        a, f = k.split("_")
        probes = [p for p in read(root/f/"qc.json")["probes"] if p["arm"] == a]
        delta = np.mean([p["permuted_mae"]-p["original_mae"] for p in probes])
        current = max(v["max_abs"] for p in probes for v in p["current"].values())
        response = np.mean([p["response_mean"] for p in probes])
        lines.append(f"|{k}|{run['epoch']}|{run['selection']:.6f}|{current:g}|{response:.6f}|{delta:+.6f}|")
    lines.append("")
    lines += ["## 解释范围和复算", "",
              "C 的 q 使用冻结 A 的特征和六通道标准化 MSE。Q 独立训练全部参数，目标为单流入物理 MAE。"
              "Q 是点预测，不能据此认定条件均值，也不能把全部变化归于主干。"
              "采样共用道路与日历，胜负为配对描述，未做独立日期显著性推断。", "",
              "每频 NPZ 的两轴为 target_slot、字符串 edge_id。键还包括 freq、split、date、seed。"
              "X 为实际观测，Y 为全量，U=Y−X，A 和 T 为投影后全量，q=X−e×σX，Q 和 Uhat 为新预测。"
              "gains.json 保存 K 与 λ。D=A+K(X−S)，P=T+(X+M−T)/3。", "",
              "metrics、paired、innovation 依次为误差与分布、配对差、新息与平方分解。"
              "block、day、seed、pool 依次按日期×采样、日期、采样、全频内合并，summary 为采样均值和样本标准差。"
              "四频汇总只平均各频均值。分组 X=0、X>0 和七个 Y 档是两套切分。"
              "gain、harm 为逐点改善与恶化幅度的平均，contribution 为该档有符号误差差之和除以全样本数。"
              "bias 为预测减真值。零分母字段留空。", "",
              "batch.json 记录源与协议，runs.json、attempts.json 分列完成回执与恢复，"
              "各频 weights.json 保存训练证据与完整归档哈希，qc.json 保存隔离、置换和重载。"
              "QC.json 为逐点独立复算。manifest.json 给出除自身外的字节数和 SHA-256。"]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    checks = [reconstruct(root, batch, f, s) for f in FREQ for s in SPLITS]
    totals = {s: sum(r["points"] for r in checks if r["split"] == s) for s in SPLITS}
    require(totals == dict(validation=31156960, test=38946200), totals)
    write(root/"QC.json", dict(verified=len(runs), audits=4, totals=totals, replay=checks,
                               verified_blocks=sum(r["blocks"] for r in checks), unresolved=[]))
    manifest = files(root)
    require(max(v[0] for v in manifest.values()) < 90_000_000, "split oversized outputs before delivery")
    write(root/"manifest.json", manifest)
    listing = files(root)
    require(shutil.disk_usage(DELIVERY.parents[2]).free > 2*sum(v[0] for v in listing.values()), "checkout space")
    DELIVERY.parent.mkdir(parents=True, exist_ok=True)
    if DELIVERY.exists() and files(DELIVERY) != listing:
        previous = read(receipt("combined", "report"))
        require(previous["files"] == files(DELIVERY), "unexpected delivery contents")
        shutil.copytree(DELIVERY, folder/"previous")
        require(files(folder/"previous") == previous["files"], "preserve previous report")
        for name in previous["files"].keys()-listing.keys():
            (DELIVERY/name).unlink()
    shutil.copytree(root, DELIVERY, dirs_exist_ok=True)
    require(files(DELIVERY) == listing, "checkout verification")
    for f in FREQ:
        for s in SPLITS:
            reconstruct(DELIVERY, batch, f, s)
    return dict(accepted=True, blocks=180, totals=totals, files=listing, delivery=str(DELIVERY), verified_at=time.time())
