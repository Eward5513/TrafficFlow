"""Full paired evaluation, archived-batch replay and fixed-probe functional interventions."""
from collections import defaultdict
from contextlib import contextmanager
import csv
import gzip
from itertools import combinations
import json
import tempfile

import numpy as np
import torch

from MSTT.data.road_flow_classes import flow_deciles
from MSTT.rep_evidence import fingerprint
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    MAIN, PROTOCOL, QUOTAS, SEEDS, STATES, check, csv_table, digest, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import (
    aggregate, archive, metrics, moments, numbers, output_rows, physical_diagnostics,
)
from analysis.mstt_temporal_mix_e_stage2_audit.replay import (
    forward_probes, predict, probe_groups, summarize, swapped,
)
from ..functional import probe_support
from . import C, SPEC, conditions
from .geometry import intervention
from .parts import block

OUTPUTS = ("final", "raw")


def index(study, split, seed):
    return [r for r in rows(study.prep(study.freq)/"index.csv")
            if r["split"] == split and int(r["sampling_seed"]) == seed]


@contextmanager
def paired(study, key, role, split, seed):
    job = study.sources[key]
    real = MAIN if job["same_epoch"] else role
    directory = study.run(key)
    base = directory if real == MAIN else directory/"by_loss"
    path = base/f"predictions/seed_{seed}/{split}.npz"
    receipt = study.part(job["kind"], "archive" if job.get("share96") else "history")
    files = (read(receipt/"receipt.json")["files_sha256"] if job.get("share96") else read(receipt/"inventory.json"))
    for source in (path, path.with_suffix(".identity.json")):
        check(sha(source) == files[str(source.relative_to(directory))], source)
    data = study.data(split, seed)
    with archive(study, key, real, split, seed, data, None) as (arrays, grade):
        check(np.array_equal(data.y_raw[:, 0], arrays["y_raw"]), "unpaired target")
        check("raw_pred_physical" in arrays, f"raw prediction missing {path}")
        saved = np.stack([arrays[k] for k in ("pred_raw", "raw_pred_physical")])
        check(np.isfinite(saved).all(), path)
        size = read(directory/"resolved_config.json")["eval_batch_size"]
        with np.load(path) as p:
            if job.get("share96"):
                check("eval_batch" in p, "missing actual boundaries")
            order = p["eval_batch"] if "eval_batch" in p else np.arange(len(data))//size
        check(order.shape == (len(data),) and order[0] == 0 and np.isin(np.diff(order), [0, 1]).all(),
              "formal order")
        boundaries = np.r_[0, np.flatnonzero(np.diff(order))+1, len(order)].tolist()
        physical = directory if role == MAIN else directory/"by_loss"
        official = read(physical/f"{split}_sampling_metrics.json")
        check(official["sampling_seeds"] == list(SEEDS) and official["std_ddof"] == 1, "official seed protocol")
        yield saved, data, boundaries, official, arrays


def strata(pred, data, records, flow, hits, templates):
    truth = data.y_raw[:, 0]
    road = np.zeros((1406, 4, 5))
    window = np.zeros((len(records), 4, 5))
    zero = {name: np.zeros((2, 4, 5)) for name in ("true_zero", "observed_zero")}
    for j in range(0, len(records), 32):
        sl = slice(j, j+32)
        m = moments(pred[sl], truth[sl])
        road += m.sum(0)
        window[sl] = m.sum(1)
        for name, mask in (("true_zero", truth[sl, :, 0] == 0), ("observed_zero", data.x_raw[sl, -1, :, 5] == 0)):
            zero[name] += np.stack([m[~mask].sum(0), m[mask].sum(0)])
    result = dict(road=road, window=window, all=window.sum(0, keepdims=True), **zero)
    axes = {}

    def group(name, values, codes):
        unique, ids = np.unique(codes, return_inverse=True)
        result[name] = np.zeros((len(unique), 4, 5))
        np.add.at(result[name], ids, values)
        axes[name] = unique.tolist()

    group("flow", road, flow)
    group("template", road, templates)
    for field in ("date", "day_type", "period", "target_q"):
        group(field, window, [r[field] for r in records])
    q = np.array([json.loads(r["q"]) for r in records])
    group("cross_hour", window, q[:, 0] != q[:, -1])
    support = hits[np.arange(12), q].min(1)
    group("min_train_dates", window, np.searchsorted([0, 1], support))
    for name, v in result.items():
        check(np.all(v[..., 4].sum(0) == len(records)*1406), f"support {name}")
    return result, axes


def sensitivity(draws, truth):
    road = np.zeros((2, 1406, 4, 5))
    windows = np.zeros((2, len(truth), 4, 5))
    for start in range(0, len(truth), 32):
        sl = slice(start, start+32)
        p = np.stack([v[:, sl] for v in draws]).astype(float)
        y = truth[sl]
        bias = p.mean(0)-y
        pair = sum(abs(p[a]-p[b]) for a, b in combinations(range(5), 2))/10
        var = p.var(0, ddof=0)
        mse = np.square(p-y).mean(0)
        check(np.allclose(mse, bias*bias+var, atol=1e-10, rtol=1e-10), "five-draw MSE closure")
        v = np.stack((abs(bias), bias, pair, var, mse), -1)
        road += v.sum(1)
        windows[:, sl] = v.mean(2)
    return road/len(truth), windows


def prediction(study, arm, role, split, out):
    key, job = study.source_job(arm)
    training = study.training()
    flow = flow_deciles(training["mean"])
    hits = np.array(training["distinct_dates"])
    template = (np.maximum(np.array(study.mapping(arm)), 421)-421 if arm in C else
                np.load(study.packages/job["package_key"]/"road_class_ids.npy") if job["package_key"]
                else np.zeros(1406, int))
    draws, combined = [], defaultdict(list)
    for seed in SEEDS:
        records = index(study, split, seed)
        with paired(study, key, role, split, seed) as (saved, data, boundaries, official, arrays):
            ids = digest([[r[k] for k in ("date", "sample_index", "window_start_slot", "target_slot", "q")]
                          for r in records])
            if not draws:
                common = ids
                truth = data.y_raw[:, 0].copy()
            check(ids == common and np.array_equal(data.y_raw[:, 0], truth), "draws differ in labels or windows")
            draws.append(saved)
            def score(folder):
                sums = {}
                for variant, p in zip(OUTPUTS, saved):
                    item, axes = strata(p, data, records, flow, hits, template)
                    sums.update({variant+"_"+k: v for k, v in item.items()})
                np.savez_compressed(folder/"sums.npz", **sums)
                return dict(axes=axes, seed=seed, windows=ids, boundaries=boundaries,
                            physical=physical_diagnostics(arrays))
            folder = out/str(seed)
            rec = block(study, folder, [role, split, seed, ids], score)
            if seed == 42:
                axes = rec["axes"]
            check(axes == rec["axes"], "different date or class order")
            with np.load(folder/"sums.npz") as src:
                for k in src.files:
                    combined[k].append(src[k])
    tables = {k: np.stack(v) for k, v in combined.items()}
    np.savez_compressed(out/"moments.npz", **tables)
    summary = []
    for k, values in tables.items():
        variant, axis = k.split("_", 1)
        if axis in ("road", "window"):
            continue
        for row in output_rows(values, axes.get(axis, list(range(values.shape[1])))):
            row.update(variant=variant, axis=axis)
            summary.append(row)
    for label, _, m in aggregate(tables["final_all"]):
        if label == "pooled":
            continue
        ref = official[label] if label in ("mean", "std") else official["per_seed"][label]
        for state, scores in zip(STATES, m[0]):
            for metric, value in numbers(scores).items():
                check(value is not None and abs(ref[state+"_"+metric]-value) <= PROTOCOL["mae_atol"],
                      (key, role, split, label, state, metric, value))
    csv_table(out/"metrics.csv", summary)
    by_road, by_window = sensitivity(draws, truth)
    np.savez_compressed(out/"sensitivity.npz", road=by_road, window=by_window,
                        fields=["absolute_bias", "signed_bias", "pair_mae", "variance", "mse"])
    return dict(windows=common, target=fingerprint(torch.from_numpy(truth)), seeds=SEEDS, axes=axes,
                outputs=OUTPUTS, support=len(truth)*1406, same_weight=job["same_epoch"],
                sensitivity=by_road.mean(1), state_metrics=metrics(tables["final_all"]).mean(0))


def formal(run, model, data, split, seed, job, role, bounds):
    """Repeat capture with the training evaluator, a new sequential loader and the original tail."""
    from MSTT.data.dataset import build_loader
    loader = build_loader(data, batch_size=int(run.config["eval_batch_size"]), shuffle=False,
                          seed=run.seed, num_workers=0)
    if bounds != [*range(0, len(data), int(run.config["eval_batch_size"])), len(data)]:
        loader = torch.utils.data.DataLoader(data, batch_sampler=[
            list(range(start, end)) for start, end in zip(bounds, bounds[1:])], num_workers=0)
    with tempfile.TemporaryDirectory(prefix="repeat-") as tmp:
        run.capture_predictions = True
        run.capture_role = "inflow" if role == MAIN else "by_loss"
        run.capture_sha = job["checkpoints"][role]
        run.capture_root = tmp
        try:
            _, captured = run._evaluate_single(model, split, loader, None)
            check(captured["seed"] == seed, "repeat capture seed")
            with np.load(captured["prediction_file"]) as p:
                check(np.array_equal(p["sample_index"], np.arange(len(data))), "repeat capture order")
                return np.stack([p[k].reshape(len(data), 1406, 4) for k in ("pred_raw", "raw_pred_physical")])
        finally:
            run.capture_predictions = False
            run.capture_root = None


@torch.no_grad()
def replay(study, arm, role, split, seed, out):
    key, job = study.source_job(arm)
    run, model, _, counts = study.restore(arm, role)
    check(not model.training and run.config["amp"] == "none" and not torch.backends.cuda.matmul.allow_tf32,
          "replay math mode")

    def one(folder):
        records = index(study, split, seed)
        with paired(study, key, role, split, seed) as (expected, data, bounds, official, _):
            for attempt in range(2):
                repeated = formal(run, model, data, split, seed, job, role, bounds) if attempt else None
                maxima = np.zeros((2, 4))
                scores = np.zeros((2, 4))
                failure = 0
                for start, end in zip(bounds, bounds[1:]):
                    # Use precisely the DataLoader boundaries and the same trainer.predict_with_aux path.
                    values = (repeated[:, start:end] if attempt else
                              predict(run, model, data, list(range(start, end))))
                    check(np.isfinite(values).all(), "nonfinite replay")
                    ref = expected[:, start:end]
                    delta = abs(values-ref)
                    limit = PROTOCOL["atol"]+PROTOCOL["rtol"]*abs(ref)
                    scores += abs(values.astype(float)-data.y_raw[start:end, 0]).sum((1, 2))
                    maxima = np.maximum(maxima, delta.max((1, 2)))
                    if (delta > limit).any():
                        with gzip.open(folder/f"anomalies_{attempt}_{start}.csv.gz", "wt", newline="") as stream:
                            writer = csv.writer(stream)
                            writer.writerow(["key", "role", "split", "seed", "output", "state", "sample",
                                "date", "slot", "road_id", "node_index", "official", "replay",
                                "delta", "threshold", "start", "end"])
                            for output, offset, i, state in np.argwhere(delta > limit):
                                ix = output, offset, i, state
                                row = records[start+offset]
                                writer.writerow([key, role, split, seed, OUTPUTS[output], STATES[state],
                                    start+offset, row["date"], row["target_slot"], run.graph_info["node_ids"][i],
                                    i, ref[ix], values[ix], delta[ix], limit[ix], start, end])
                    failure += int((delta > limit).sum())
                actual = scores/(len(data)*1406)
                target = abs(expected.astype(float)-data.y_raw[:, 0]).mean((1, 2))
                printed = [official["per_seed"][str(seed)][state+"_mae"] for state in STATES]
                ok = failure == 0 and np.max(abs(actual-target)) <= PROTOCOL["mae_atol"] and np.max(
                    abs(actual[0]-printed)) <= PROTOCOL["mae_atol"]
                rec = dict(source=key, role=role, split=split, seed=seed, checkpoint=job["checkpoints"][role],
                           attempt=attempt, boundaries=bounds, raw_final_order=OUTPUTS, passed=bool(ok),
                           max_abs=maxima, mae=actual, archive_mae=target, reported=printed, failures=failure)
                write(folder/f"pass_{attempt}.json", rec)
                if ok:
                    return rec
                if attempt == 0:
                    # Rebuild a clean model and the formal evaluation loader including its true tail.
                    _, fresh, _, _ = study.restore(arm, role)
                    model.load_state_dict(fresh.state_dict(), strict=True)
                    del fresh
            raise ValueError(f"{key}/{role}/{split}/{seed} replay mismatch after two passes")

    rec = block(study, out/"verification", [role, split, seed, job["checkpoints"][role]], one)
    return dict(rec, epoch=counts["epoch"])


def labels_for(study, arm, run):
    if arm in C:
        return np.maximum(np.array(study.mapping(arm)), 421)-421
    if run.class_time_ids is not None:
        return run.class_time_ids
    return flow_deciles(study.training()["mean"]).astype(int)-1


@torch.no_grad()
def intervene(study, arm, role, split, seed, out):
    from .runtime import failure_kind, persist
    run, model, tables, counts = study.restore(arm, role)
    manifest = study.prep(study.freq)/("windows.csv" if split == "validation" else "test_windows.csv")
    probes = list(rows(manifest))
    ids = [(int(r["sampling_seed"]), int(r["sample_index"])) for r in probes]
    check(len(ids) == len(set(ids)) == 128 and ids == sorted(ids), "probe manifest")
    labels = labels_for(study, arm, run)
    indexed = probe_groups(probes, labels)
    support = probe_support(indexed, labels, [arm, role, split])
    # Reindex only this draw, retaining the common date and class vocabulary for pooling.
    selected = [r for r in probes if int(r["sampling_seed"]) == seed]
    local = indexed[0], probe_groups(selected, labels)[1]
    groups = {key: list(names) for key, names in indexed[0].items()}
    sizes = {k: [support[str(seed), k, label] for label in names] for k, names in groups.items()}
    quota = QUOTAS[SEEDS.index(seed)]
    check(len(selected) == quota, seed)
    data = study.data(split, seed)
    truth = np.stack([data.y_raw[int(r["sample_index"]), 0] for r in selected])

    def infer():
        return forward_probes(run, model, {seed: data}, SPEC["probe_batch"], selected)

    original = {k: v.detach().clone() for k, v in tables.items()}
    hashes = {k: fingerprint(v) for k, v in original.items()}
    base = infer()
    check(np.isfinite(base).all(), "nonfinite intervention baseline")
    identity = dict(manifest=sha(manifest), seed=seed, tables=hashes, baseline=fingerprint(torch.from_numpy(base)))
    train_eval = None
    if seed == SEEDS[0]:
        train_ids = [r["sample_index"] for r in study.training()["screen"]]
        train = study.data()
        train_pred = predict(run, model, train, train_ids)
        train_error = abs(train_pred-train.y_raw[train_ids, 0])
        np.savez_compressed(out/"train_eval.npz", samples=train_ids, absolute=train_error)
        train_eval = train_error.mean((1, 2))
    passed, failures = [], {}
    for name in ["baseline", *conditions(arm)]:
        def evaluate(folder):
            changes = {}
            if name != "baseline":
                key, op = name.split("/")
                if key in ("all", "tail"):
                    changes = {k: torch.zeros_like(v) for k, v in original.items() if key == "all" or k in ("st", "pe")}
                else:
                    changes = {key: intervention(key, op, original[key])}
            with swapped(tables, original, changes):
                pred = infer() if changes else base
            check(all(fingerprint(tables[k]) == hashes[k] for k in changes), f"restore failed {name}")
            records = {}
            for (variant, field), names, sums in summarize(pred, truth, selected, labels, indexed=local):
                stats = sums[SEEDS.index(seed)]
                for row, (windows, roads) in zip(stats, sizes[field], strict=True):
                    check(np.all(row[:, 4] == windows*roads), (name, field, seed))
                records[variant+"_"+field] = stats
            np.savez_compressed(folder/"sums.npz", **records)
            return dict(name=name, seed=seed, windows=quota, parameter_space="raw before any centering",
                        noop=bool(np.array_equal(base, pred)), shift=abs(pred-base).mean((1, 2), dtype=float))

        try:
            block(study, out/name.replace("/", "-"), [identity, name], evaluate)
            passed.append(name)
        except Exception as exc:
            kind = failure_kind(exc)
            if kind == "mount" or name == "baseline":
                raise
            # A failed operation may continue only with fully restored input tables.
            check(all(fingerprint(tables[k]) == hashes[k] for k in tables), f"corrupt tables after {name}")
            failures[name] = dict(kind=kind, error=repr(exc))
    check(np.allclose(infer(), base, rtol=PROTOCOL["rtol"], atol=PROTOCOL["atol"]), "restored replay")
    persist(out/"conditions.json", dict(signature=study.signature, identity=identity, groups=groups, sizes=sizes,
                                       passed=passed, failures=failures, restored=True))
    if failures:
        if any(f["kind"] == "permanent" for f in failures.values()):
            raise ValueError(f"failed intervention conditions {failures}")
        raise RuntimeError(f"retry intervention conditions {failures}")
    return dict(seed=seed, windows=quota, sha=identity["manifest"], epoch=counts["epoch"],
                conditions=passed, eval_train_mae=train_eval)
