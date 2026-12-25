"""Deterministic reduction, external comparisons and paired panels."""
from decimal import Decimal
import math
from pathlib import Path
import re

import numpy as np

import data_root as dr
from experiment_archive import read, require
from . import DATES, DIRECTIONS, FREQ, MAIN, N, OLD, PAIRS, PROJECT, SEEDS, STATES
from .science import A, LABELS, METRICS, QC
from .sources import REVIEW

PRIMARY = ("I", "four", "mse")
FIELDS = ("inflow_mae", "outflow_mae", "accumulation_start_mae", "accumulation_end_mae")
REACH = ("reverse", "beyond", "hit", "zero")
LEVELS = (.01, .05, .5, .95, .99, .999)


def divide(a, b):
    return a/b if b else None


def close(x, y, key):
    require(math.isclose(x, y, abs_tol=QC["aggregate"], rel_tol=2e-12), (key, x, y))


def totals(rows):
    first = rows[0]
    require(all(r.keys() == first.keys() for r in rows), "inconsistent reduction columns")
    return {k: math.fsum(r[k] for r in rows) for k in first}


def summarize(rows, equal=None):
    s = totals([r["sums"] for r in rows])
    n = s["n"]
    require(n == len(rows)*N and len({tuple(sorted(r["key"].items())) for r in rows}) == len(rows), n)
    m = {k:v/n for k,v in s.items()}
    derived, qc = {}, {}
    for key in rows[0]["qc"]:
        if key == "range":
            qc[key] = [min(r["qc"][key][0] for r in rows), max(r["qc"][key][1] for r in rows)]
        else:
            row = max(rows, key=lambda r: r["qc"][key]["max"])
            qc[key] = dict(**row["qc"][key], **row["key"])
    for st in ("R", "Q", "U"):
        m[st+".rmse"] = (math.sqrt(m[st+".I2"]) if equal is None else
                        math.fsum(x["mean"][st+".rmse"] for x in equal)/len(equal))
        if st == "Q":
            continue
        den = 4*s[st+".mse"]
        derived[st+".energy"] = den
        derived[st+".zero_denominator"] = int(den == 0)
        for direction in DIRECTIONS:
            pre = st+"."+direction
            derived[pre+".share"] = divide(s[pre+".energy"], den)
            if equal is not None:
                ratios = [x["derived"][pre+".share"] for x in equal]
                derived[pre+".equal"] = None if None in ratios else math.fsum(ratios)/len(equal)
        moments = np.array([[m[f"{st}.moment.{i}.{j}"] for j in STATES] for i in STATES])
        bias = np.array([m[f"{st}.bias.{i}"] for i in STATES])
        derived[st+".covariance"] = (moments-np.outer(bias, bias)).tolist()
        close(float(A@moments@A), m[st+".r2"], st)
        close(m[st+".normal.mse"], m[st+".r2"]/16, st)
        for k in (*STATES, "four", "mse"):
            close(m[st+"."+k], math.fsum(m[f"{st}.{d}.{k}"] for d in DIRECTIONS), (st,k))
        for pair in ("IO", "stock"):
            for label in LABELS:
                pre = f"{st}.sign.{pair}.{label}."
                derived[pre+"I_share"] = divide(s[pre+"I"], s[st+".I"])
                derived[pre+"pair_share"] = divide(s[pre+"both"], (s[st+".I"]+s[st+".O"])/2 if pair=="IO"
                                                    else (s[st+".N0"]+s[st+".N1"])/2)
    for step in ("RQ", "QU", "RU"):
        for metric in METRICS:
            pre = f"{step}.{metric}."
            close(m[pre+"net"], m[step[0]+"."+metric]-m[step[1]+"."+metric], pre)
            close(m[pre+"net"], m[pre+"benefit"]-m[pre+"damage"], pre)
            require(sum(s[pre+k] for k in ("better","tie","worse")) == n, pre)
    close(m["geometry.net"], m["RU.mse.net"], "MSE")
    close(m["geometry.plane"], sum(m["move."+d+".mse"] for d in DIRECTIONS[1:]), "plane")
    if "oracle.I.limit" in m:
        close(m["oracle.four.limit"], m["R.four"]-m["R.r"]/4, "simplex")
        for k in list(s):
            if k.endswith(".gap"):
                pre = k[:-3]
                derived[pre+"conditional"] = divide(s[k], s[pre+"n"])
                state = pre.split(".")[2] if ".negative." in pre else "I"
                derived[pre+"error_share"] = divide(s[pre+"error"], s[pre[0]+"."+state])
        for st in ("R", "Q", "U"):
            for suffix in ("n", "gap", "error"):
                close(m[f"{st}.below_x.{suffix}"], m[f"{st}.below_x_negative.{suffix}"]+
                      m[f"{st}.below_x_nonnegative.{suffix}"], suffix)
    strata = {}
    if "strata.r.0.n" in s:
        for field, size in (("r",7), ("y",4)):
            groups = []
            for j in range(size):
                pre = f"strata.{field}.{j}."
                v = {k[len(pre):]:x for k,x in s.items() if k.startswith(pre)}
                groups.append(dict(n=int(v["n"]), rate=v["n"]/n,
                                   conditional={k:divide(x,v["n"]) for k,x in v.items() if k!="n"},
                                   normal_share=divide(v["normal"],v["mse"]),
                                   I_share=divide(v["R"], s["R.I"]),
                                   contribution={k:x/n for k,x in v.items() if k!="n"}))
            strata[field] = groups
            require(sum(g["n"] for g in groups)==n, field)
            for k, metric in dict(R="R.I", U="U.I", mse="R.mse", I_gain="RU.I.net",
                                  four_gain="RU.four.net", mse_gain="RU.mse.net",
                                  **{d:"R."+d+".mse" for d in DIRECTIONS}).items():
                close(math.fsum(g["contribution"][k] for g in groups), m[metric], (field, k))
    examples = {}
    for label in ("same", "opposite"):
        candidates = [r["examples"][label] for r in rows if label in r["examples"]]
        if candidates:
            examples[label] = max(candidates, key=lambda entry: entry["rank"])
    return dict(n=int(n), mean=m, sums=s, derived=derived, strata=strata, qc=qc, examples=examples)


def panels(rows, split):
    # Rows are a cartesian product, with frequency outermost.
    dates = DATES[split]
    result = {}
    for k in [a+"."+v for a in ("R","Q","U") for v in (*STATES,"four","mse","I2","r","r2")]+[
            f"R.{d}.{m}" for d in DIRECTIONS for m in PRIMARY]:
        cube = np.array([r["sums"][k]/N for r in rows]).reshape(-1,5,len(dates))
        daily = cube.mean((0,1))
        seed = cube.mean((0,2))
        result[k] = dict(mean=float(seed.mean()), sd=float(seed.std(ddof=1)), seeds=seed.tolist(),
                         days=daily.tolist(), matrix=cube.mean(0).tolist(),
                         loo=((daily.sum()-daily)/(len(dates)-1)).tolist())
    return result


def compare(panels_by_arm):
    pairs = list(PAIRS)
    if "P0" in panels_by_arm:
        pairs.extend((a, "E0") for a in PROJECT)
    output = {}
    for a,b in pairs:
        left, right = panels_by_arm[a], panels_by_arm[b]
        delta = {}
        for k in left:
            value = left[k]["mean"]-right[k]["mean"]
            item = {"mean":value}
            for field in ("seeds", "days", "matrix", "loo"):
                d = np.array(left[k][field])-np.array(right[k][field])
                close(float(d.mean()), value, (a,b,k))
                item[field] = dict(values=d.tolist(), same=int((np.sign(d)==np.sign(value)).sum()),
                                   flip=int((d*value<0).sum()), minus=int((d<0).sum()), equal=int((d==0).sum()),
                                   plus=int((d>0).sum()), low=float(d.min()), high=float(d.max()))
            delta[k] = item
        for metric in PRIMARY:
            r,q,u = [delta[v+"."+metric]["mean"] for v in "RQU"]
            parts = [delta["R."+d+"."+metric]["mean"] for d in DIRECTIONS]
            close(math.fsum(parts),r,metric)
            close(math.fsum([r, q-r, u-q]),u,metric)
            delta[metric] = dict(R=r, Q_R=q-r, U_Q=u-q, U=u, directions=parts)
        output[a+"-"+b] = delta
    return output


def reconcile(f, info, results):
    """Compare all cells before rounding, then independently check printed tables."""
    checks = []
    def check(label, x, y, atol=QC["score"]):
        delta = float(x)-float(y)
        require(abs(delta) <= atol, (f, label, x, y, delta, atol))
        checks.append(dict(key=label, new=float(x), source=float(y), delta=delta, atol=atol))

    def printed(label, value, literal):
        half = float(Decimal(1).scaleb(Decimal(literal).as_tuple().exponent))/2
        check(label, value, literal, half+2e-12)

    root = dr.output_root()
    score = read(root/info["score"]["path"]/"scores.json")
    full = next(dr.code_root().glob(f"analysis/mstt_observation_correction/report/gpu1/*/{REVIEW}/{f}/FULL_REPORT.md"))
    sections = re.split(r"^## (?:验证|测试) · ",full.read_text(),flags=re.M)[1:]
    require(len(sections)==2,full)
    for (s, dates), section in zip(DATES.items(), sections):
        models, panel = results[s]["models"], results[s]["panels"]
        for a, pin in info["models"].items():
            path = root/pin["path"]
            published = read(path/f"{s}_sampling_metrics.json")["per_seed"]
            m = models[a]["mean"]
            key = f"{f}/{s}/{a}/"
            for j, seed in enumerate(SEEDS):
                for state,field in zip((*STATES,"four"), (*FIELDS,"mae")):
                    check(key+f"{seed}/published/{field}",panel[a]["U."+state]["seeds"][j],
                          published[str(seed)][field], QC["published"])
            if a in OLD:
                cells = pin["table"].split("|")
                printed(key+"legacy.I",m["U.I"],cells[3 if s=="validation" else 4].strip().split()[0])
                if s=="test":
                    printed(key+"legacy.four",m["U.four"],cells[5].strip().split()[0])
            if a not in MAIN:
                continue
            ref = score[s]["models"][a]
            for v in "RQU":
                old = ref["readouts"][v]
                values = [m[v+"."+k] for k in (*STATES, "rmse", "four")]
                for k,x,y in zip((*STATES,"rmse","four","r"), [*values,m[v+".r"]],
                                 [*old["mae"],old["rmse"],old["four"],old["residual"]["mean"]]):
                    check(key+v+"/"+k,x,y)
                row = next(line for line in section.splitlines() if line.startswith(f"| {a} | {v} |"))
                cols = [c.strip() for c in row.split("|")]
                for k,x,literal in zip((*STATES,"rmse","four"),values,[*cols[3].split(" / "),cols[4],cols[5]]):
                    printed(key+v+"/report/"+k,x,literal)
                for metric, series in (("I",v), ("four","four" if v=="U" else v+"4")):
                    p = panel[a][v+"."+metric]
                    ref_panel = ref["series"][series]
                    for field, labels in (("seeds",SEEDS),("days",dates)):
                        for j,label in enumerate(labels):
                            check(key+f"{series}/{label}",p[field][j],ref_panel[field][j])
                    for j,seed in enumerate(SEEDS):
                        for t,day in enumerate(dates):
                            check(key+f"{series}/{seed}/{day}",p["matrix"][j][t],ref_panel["matrix"][j][t])
                    if v=="U":
                        row = next(line for line in section.splitlines() if line.startswith(f"| {a} | {series} |")
                                   and len(line.split("|"))==8)
                        cols = row.split("|")
                        for j, literal in enumerate(cols[5].strip().split(" / ")):
                            printed(key+f"report/{series}/{SEEDS[j]}",p["seeds"][j],literal)
            if a=="E0":
                chan = ref["channels"]["I"]
                check(key+"simplex", m["oracle.I.limit"], chan["old_bound"])
                for j,label in enumerate(REACH):
                    check(key+label,models[a]["sums"]["reach."+label+".n"],chan["own"]["reach"][j]["n"],0)
                for j,group in enumerate(models[a]["strata"]["r"]):
                    check(key+f"band/{j}",group["n"],chan["own"]["bands"][(j-1)%7]["n"],0)
        if f=="30min":
            for a in (*PROJECT,"E0"):
                m = models[a]["mean"]
                if s=="test":
                    for k, baseline in zip("RQU", {"P0":(2.4684742,2.4690075,2.4684742),
                            "P1":(2.4560638,2.4556173,2.4556173),"P2":(2.4455738,2.4449184,2.4445320),
                            "E0":(2.4463033,2.4445410,2.4433833)}[a]):
                        check(f"30min/test/{a}/{k}/P",m[k+".I"],baseline,5e-8)
    worst = {}
    for c in checks:
        tol = str(c["atol"])
        if tol not in worst or abs(worst[tol]["delta"])<abs(c["delta"]):
            worst[tol] = c
    return dict(worst=worst, checks=checks)


def aggregate(freqs, inventory):
    out = {}
    for split, dates in DATES.items():
        models, data = {}, {}
        for a in inventory[freqs[0]]:
            if len(freqs)>1 and a in PROJECT:
                continue
            groups = [inventory[f][a][split] for f in freqs]
            rows = [r for group in groups for r in group]
            require([(r["key"]["frequency"],r["key"]["seed"],r["key"]["date"]) for r in rows] ==
                    [(f,seed,day) for f in freqs for seed in SEEDS for day in dates], (a,split))
            summaries = [summarize(g) for g in groups] if len(freqs)>1 else None
            models[a] = summarize(rows, summaries)
            data[a] = panels(rows, split)
            for k,p in data[a].items():
                close(models[a]["mean"][k],p["mean"],k)
        out[split] = dict(models=models, panels=data, contrasts=compare(data))
    if len(freqs)==len(FREQ):
        m = out["test"]["models"]["E0"]["mean"]
        for metric, refs in (("I",[2.4136320,2.4124104,2.4118918]),("four",[1.5596059,1.5598869,1.5585371])):
            for v, ref in zip("RQU",refs):
                require(abs(m[v+"."+metric]-ref)<=5e-8, (metric,v,m[v+"."+metric],ref))
    return out


def tails(paths):
    """Exact quantiles after combining points. Rows in coefficients.npy are R then U."""
    result = {}
    for i in range(8):
        values = np.concatenate([np.load(path, mmap_mode="r")[i] for path in paths])
        result[("R" if i<4 else "U")+"."+DIRECTIONS[i%4]] = dict(
            signed=np.quantile(values,LEVELS).tolist(), absolute=np.quantile(abs(values),LEVELS).tolist())
    return result
