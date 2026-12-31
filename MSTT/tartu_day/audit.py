"""CPU float64 checks of archived point arrays and paired, seed-first summaries."""
import json
import shutil
from statistics import mean, stdev

import numpy as np

import experiment_archive as ar
import experiment_index as idx
from experiment_archive import read, record, require, sha, identifier
from dataset.city_training.contract import info, table
from dataset.city_training.windows import scales, normalize
from MSTT.city_reconstruction import inputs
from MSTT.city_reconstruction.acceptance import scores
from MSTT.city_reconstruction.protocol import package
from reimplementation.common.metrics.traffic_metrics import traffic_metrics
from .inference import evidence, marker
from .protocol import (DS, KEY, DAYS, N, SEEDS, MODELS, EXPECTED, run_path, scratch, schedule,
                       truth, official, receipt_file, sealed, index)
from .sources import comparison

SCOPES = ("all", *DAYS)
METRICS = ("mae", "rmse", "wape", "bias", "volume_pct")
ARMS = ("old", "new")


def metric_row(y, pred, early, model, seed, day, arm):
    r = scores(pred, y)
    x, t = pred[..., 0].astype(np.float64), y[..., 0].astype(np.float64)
    signed = x-t
    total = float(t.sum())
    actual = traffic_metrics(pred, y, clip_negative=False)
    prefix = "inflow_" if early is not None else ""
    gaps = [abs(actual[prefix + k]-r["inflow_" + k]) for k in ("mae", "rmse", "wape") if r["inflow_" + k] is not None]
    out = dict(model=model, seed=seed, date=day, arm=arm, points=x.size, zeros=r["zeros"], negative=r["negative"],
               mae=r["inflow_mae"], rmse=r["inflow_rmse"], wape=r["inflow_wape"], bias=float(signed.mean()),
               volume_pct=float(100*signed.sum()/total) if total else None, actual=total, predicted=float(x.sum()),
               zero_volume=not total, channel_mae=r["channel_mae"], mean_mae=r["mae"], metric_gap=max(gaps),
               pre_mae=None, pre_channels=None, residual_max=None, residual_at=None)
    if early is not None:
        pre = scores(early, y)
        residual = np.abs(pred[..., 3]-pred[..., 2]-pred[..., 0]+pred[..., 1])
        out.update(pre_mae=pre["mae"], pre_channels=pre["channel_mae"], residual_max=float(residual.max()),
                   residual_at=list(map(int, np.unravel_index(residual.argmax(), residual.shape))))
        require(out["residual_max"] < 1e-3, "projection")
    require(out["metric_gap"] < 1e-8 and x.size == (554 if day == "all" else 277)*N, out)
    return out


def check(model, seed, src, out=None):
    root = run_path(model)
    job = read(root / "resolved_config.json")
    old = out is None
    ev = evidence(seed)
    if old:
        path = root / f"predictions/seed_{seed}/test.npz"
        native = read(root / "test_sampling_metrics.json")["per_seed"][str(seed)]
        ev = read(root / f"inputs/test_{seed}.json")
        (historic,) = [r for r in read(root / "qc.json")["scores"] if r["split"] == "test" and r["seed"] == seed]
        require(historic["prediction_sha256"] == sha(path) and historic["source"] == identifier(ev), path)
        for item, fresh in zip(ev, evidence(seed), strict=True):
            require(identifier(item) == fresh["old_input"] and item["target_digest"] == fresh["target_digest"], path)
    else:
        proof = read(marker(model, seed))
        native = proof["native"]
        path = ar.safe(scratch(), proof["path"])
        require(proof["file"] == info(path) and proof["schedule_sha256"] == sha(schedule())
                and proof["input_sha256"] == identifier(ev) and proof["checkpoint"] == src["main"]
                and proof["model"] == model and proof["seed"] == seed, path)
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    for key in ("city", "revision", "dataset_id", "observation_key", "run_id", "task", "model_name"):
        require(arrays[key] == job[key], (key, path))
    seq = np.arange(554)
    require(arrays["epoch"] == src["main"]["epoch"] and arrays["checkpoint_sha256"] == src["main"]["sha256"]
            and arrays["sampling_seed"] == seed and arrays["input_sha256"] == identifier(ev) and arrays["split"] == "test"
            and arrays["edge_ids"].tolist() == inputs.city_meta("tartu")["ids"]
            and arrays["channels"].tolist() == job["target_channels"]
            and np.array_equal(arrays["date"], np.repeat(DAYS, 277))
            and np.array_equal(arrays["day_index"], np.repeat([6, 2], 277))
            and np.array_equal(arrays["day_type"], np.repeat([1, 0], 277))
            and np.array_equal(arrays["sample_index"], seq) and np.array_equal(arrays["date_index"], seq//277)
            and np.array_equal(arrays["window_start_slot"], seq%277) and np.array_equal(arrays["target_slot"], seq%277+11)
            and all(np.isfinite(a).all() for a in arrays.values() if a.dtype.kind == "f"), path)
    y, normalized = arrays.pop("y_raw"), arrays.pop("y")
    pred, early = arrays["pred_raw"], arrays.get("raw_pred_physical")
    channels = len(job["target_channels"])
    require((early is not None) == (model == "MSTT") and pred.shape == y.shape == (554, 1, N, channels)
            and pred.dtype == y.dtype == np.float32, path)
    mean_y, std_y = (v[:channels] for v in scales(package("tartu"), DS, KEY)[1])
    require(np.array_equal(normalized, normalize(y, (mean_y, std_y)))
            and np.allclose(arrays["y_pred_normalized"]*std_y+mean_y, pred, rtol=3e-7, atol=2e-5), path)
    for i, day in enumerate(DAYS):
        sl = slice(277*i, 277*(i+1))
        with np.load(truth(day)) as labels:
            require(np.array_equal(labels["full_raw"][11:, :, :channels], y[sl, 0])
                    and inputs.digest(y[sl, ..., :1]) == ev[i]["target_digest"], path)
    result = []
    for i, day in enumerate(SCOPES):
        sl = slice(None) if i == 0 else slice((i-1)*277, i*277)
        r = metric_row(y[sl], pred[sl], None if early is None else early[sl], model, seed, day,
                       "old" if old else "new")
        result.append(r)
    whole = result[0]
    gaps = [abs(whole[k]-native["inflow_"+k]) for k in ("mae", "rmse", "wape") if whole[k] is not None]
    gaps.append(abs(whole["mean_mae"]-native["mae"]))
    gaps.extend(abs(native[k+"_mae"]-v) for k, v in zip(job["target_channels"], whole["channel_mae"], strict=True))
    if early is not None:
        gaps.extend([abs(native["pre_projection_mae"]-whole["pre_mae"]),
                     abs(native["objective_loss"]-whole["mean_mae"]-.5*whole["pre_mae"])])
    whole["metric_gap"] = max(*gaps, whole["metric_gap"])
    require(whole["metric_gap"] < 1e-8 and native["points"] == whole["points"]
            and whole["zeros"] == native[("inflow_" if early is not None else "")+"zero_target_count"]
            and native["tail"] == 554 % job["eval_batch_size"], path)
    if not old:
        # The model archives reference one canonical full-truth NPZ per day.
        target = out / f"predictions/seed_{seed}/test.npz"
        target.parent.mkdir(parents=True)
        np.savez(target, **arrays, schedule_sha256=sha(schedule()), truth=[a["truth"] for a in ev],
                 truth_sha256=[a["truth_sha256"] for a in ev])
        record(target.with_suffix(".json"), dict(**proof, archived=info(target), inputs=ev))
        with np.load(target) as stored:
            require(all(np.array_equal(stored[k], v) for k, v in arrays.items()), target)
    return result


def verify_old(sources):
    values = [r for model in MODELS for s in SEEDS for r in check(model, s, sources[model])]
    rows = [r for r in inputs.rows(comparison() / "scores.csv") if r["frequency"] == "day" and r["split"] == "test"]
    pairs = [r for r in inputs.rows(comparison() / "pairs.csv") if r["frequency"] == "day"]
    require(len(rows) == len(values) == 45 and len(pairs) == 5, "day reference")
    for model, name in zip(MODELS, ("TimeE", "STAEformer", "STID"), strict=True):
        v = []
        for r in values:
            if r["model"] != model:
                continue
            (source,) = [x for x in rows if x["model"] == model and int(x["seed"]) == r["seed"] and x["date"] == r["date"]]
            require(source["run"] == sources[model]["run"] and int(source["points"]) == r["points"]
                    and all(abs(r[k]-float(source[k])) < 1e-8 for k in ("mae", "rmse", "wape", "mean_mae"))
                    and np.max(np.abs(np.array(r["channel_mae"])-json.loads(source["channel_mae"]))) < 1e-8, source)
            if r["date"] == "all":
                (pair,) = [x for x in pairs if int(x["seed"]) == r["seed"]]
                require(abs(float(pair[name])-r["mae"]) < 1e-8, pair)
                v.append(r["mae"])
        require((f"{mean(v):.6f}", f"{stdev(v):.6f}") == EXPECTED[model][2:], model)
        print("old point evidence verified", model, mean(v), stdev(v), flush=True)
    return values


def model_archive(model, sources, old):
    def build(out):
        trials = scratch() / "attempts" / model
        for p in trials.iterdir():
            shutil.copytree(p, out / "execution" / p.name, ignore=shutil.ignore_patterns("predictions"))
        record(out / "source.json", sources[model])
        rows = [r for r in old if r["model"] == model]
        for seed in SEEDS:
            rows.extend(check(model, seed, sources[model], out))
        table(out / "scores.csv", rows)
        record(out / "scores.json", rows)
        marks = [read(marker(model, s)) for s in SEEDS]
        record(out / "qc.json", dict(passed=True, model=model, checkpoint=sources[model]["main"],
            original=5, new=5, daily=10, schedule_sha256=sha(schedule()), observations=read(receipt_file("observations")),
            metric_gap=max(r["metric_gap"] for r in rows), residual=max(r["residual_max"] or 0 for r in rows),
            peak_mib=max(x["peak_mib"] for x in marks), reserved_mib=max(x["reserved_mib"] for x in marks),
            input_sha256=[x["input_sha256"] for x in marks], codes=sorted({x["code"] for x in marks})))
    receipt = sealed(model, sources, build)
    index(model, sources, "主权重严格回载，旧测试 5 组复核，新增 5 组整体及 10 组逐日通过", receipt)
    return receipt


def compare(out, sources, ledger):
    qc = {m: read(official(m) / "qc.json") for m in MODELS}
    require(len({tuple(r["input_sha256"]) for r in qc.values()}) == 1 and
            all(r["schedule_sha256"] == sha(schedule()) and r["passed"] for r in qc.values()), "unpaired")
    rows = sum([read(official(m) / "scores.json") for m in MODELS], [])
    by_key = {(r["model"], r["arm"], r["date"], r["seed"]): r for r in rows}
    require(len(rows) == len(by_key) == 90 and sum(r["points"] for r in rows
            if r["date"] == "all" and r["arm"] == "new") == 34885380, "coverage")
    summary, paired, shifts, contrasts = [], [], [], []
    for day in SCOPES:
        for model in MODELS:
            for s in SEEDS:
                a, b = (by_key[model, arm, day, s] for arm in ARMS)
                shifts.append(dict(model=model, date=day, seed=s,
                    **{k:b[k]-a[k] if not (a["zero_volume"] or b["zero_volume"]) else None for k in METRICS}))
        for arm in ARMS:
            block = {}
            for m in MODELS:
                metrics = dict(date=day, arm=arm, model=m)
                for k in METRICS:
                    v = [by_key[m, arm, day, s][k] for s in SEEDS]
                    metrics[k] = mean(v) if None not in v else None
                    metrics[k+"_sd"] = stdev(v) if None not in v else None
                block[m] = metrics
            for m, r in block.items():
                r["rank"] = 1 + sum(x["mae"] < r["mae"] for x in block.values())
                summary.append(r)
            for baseline in MODELS[1:]:
                diffs = []
                for s in SEEDS:
                    val, ref = (by_key[m, arm, day, s]["mae"] for m in ("MSTT", baseline))
                    diffs.append(ref-val)
                    paired.append(dict(date=day, arm=arm, seed=s, baseline=baseline, timee=val,
                                       reference=ref, delta=ref-val, improvement_pct=100*(ref-val)/ref))
                delta = block[baseline]["mae"] - block["MSTT"]["mae"]
                require(abs(delta-mean(diffs)) < 1e-12, day)
                contrasts.append(dict(date=day, arm=arm, baseline=baseline, delta=delta, sd=stdev(diffs),
                    improvement_pct=100*delta/block[baseline]["mae"], win=sum(x>0 for x in diffs),
                    tie=diffs.count(0), loss=sum(x<0 for x in diffs)))
    contributions = []
    for m in MODELS[1:]:
        def difference(day, arm):
            (r,) = [r for r in contrasts if (r["baseline"], r["date"], r["arm"]) == (m, day, arm)]
            return r["delta"]
        change = difference("all", "new") - difference("all", "old")
        days = [(difference(d, "new")-difference(d, "old"))/2 for d in DAYS]
        require(abs(sum(days)-change) < 1e-12, m)
        contributions.append(dict(baseline=m, delta_change=change, sunday=days[0], wednesday=days[1]))
    for name, data in (("scores", rows), ("summary", summary), ("pairs", paired), ("contrasts", contrasts),
                       ("contributions", contributions), ("new_minus_old", shifts)):
        table(out / (name + ".csv"), data)
    record(out / "dispatch.json", ledger)
    record(out / "sources.json", sources)
    record(out / "receipts.json", {s:read(receipt_file(s)) for s in ("observations", *MODELS)})
    for name in ("plan.json", "admission.jsonl", "events.jsonl"):
        shutil.copyfile(scratch() / name, out / name)
    peak = max(len(r["active"]) for r in ledger["events"])
    require(peak <= 4 and not ledger["active"] and not ledger["events"][-1]["failures"], ledger["batch"])
    record(out / "qc.json", dict(passed=True, old=15, new=15, daily_new=30, points_new=34885380, peak_cards=peak,
           zero_denominators=[r for r in rows if r["zero_volume"]], max_gap=max(r["metric_gap"] for r in rows),
           max_residual=max(r["residual_max"] or 0 for r in rows), schedule=sha(schedule()),
           training=0, validation=0, missing=0, duplicates=0, nonfinite=0, time=idx.timestamp()))
