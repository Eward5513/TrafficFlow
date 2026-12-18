"""One frozen model per worker. No optimizer, persistent hooks or edits to inputs."""
from collections import defaultdict
from contextlib import contextmanager
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import default_collate

from .common import (
    CONDITIONS, MAIN, PROTOCOL, QUOTAS, SEEDS, STATES, WEIGHTS, check, csv_table, digest, read, rows, sha, write,
)
from .metrics import metrics, moments, numbers, output_rows
from .model import restore
from .prepare import PERIODS, open_data
from MSTT.trainer import move_batch, predict_with_aux


def inputs(audit, key):
    freq = audit.sources[key]["frequency"]
    prep, static = audit.prep(freq), audit.shard("static", key)
    for name, value in read(prep / "data.json")["files"].items():
        check(sha(prep / name) == value, name)
    probes = list(rows(prep / "windows.csv"))
    grad = list(rows(prep / "gradient_windows.csv"))
    for seed, count in zip(SEEDS, QUOTAS):
        picked, selected = ({int(r["sample_index"]) for r in data if int(r["sampling_seed"]) == seed}
                            for data in (probes, grad))
        check(len(picked) == count and len(selected) == 4 and selected <= picked, "probe manifest")
    check(len(probes) == 128 and len(grad) == 20, "probe size")
    maps = read(prep / "permutations.json")
    for name, item in maps.items():
        check(digest(item["index"]) == item["sha256"], name)
    parts = {}
    for row in rows(static / "st_decomposition.csv"):
        if row["snapshot"] == MAIN:
            mode = row["weight"]
            file = static / f"{MAIN}_{mode}.npz"
            check(sha(file) == row["file_sha256"], file)
            with np.load(file) as arrays:
                parts[mode] = dict(arrays)
    check(set(parts) == set(WEIGHTS), "missing decomposition")
    return probes, grad, maps, parts


def replacements(name, original, maps, parts):
    if name.startswith("zero_"):
        return {k: torch.zeros_like(original[k]) for k in name.split("_")[1:]}
    if name.startswith("permute_"):
        key = name.split("_")[1]
        return {key: original[key][maps[name]["index"]]}
    mode = next(m for m in WEIGHTS if name.startswith(f"st_{m}_"))
    suffix = name.removeprefix(f"st_{mode}_")
    p = parts[mode]
    terms = dict(mean=(), drop_space=("time", "interaction"), drop_time=("space", "interaction"),
                 drop_interaction=("space", "time"), space_only=("space",), time_only=("time",))
    value = p["mu"] + sum(p[k] for k in terms[suffix])
    st = original["st"]
    return dict(st=torch.as_tensor(value, device=st.device, dtype=st.dtype).expand_as(st))


@contextmanager
def swapped(tables, original, changes):
    try:
        with torch.no_grad():
            for k, value in changes.items():
                tables[k].copy_(value)
        yield
    finally:
        with torch.no_grad():
            for k in changes:
                tables[k].copy_(original[k])


def batch(run, data, ids):
    return move_batch(default_collate([data[i] for i in ids]), run.device)


def output(run, model, moved):
    return predict_with_aux(model, moved, amp=run.config["amp"], device=run.device)


@torch.no_grad()
def predict(run, model, data, ids):
    result = output(run, model, batch(run, data, ids))
    return np.stack([run.criterion.denormalize(result[k])[:, 0].cpu().numpy()
                     for k in ("final_pred", "raw_pred")])


def baseline(audit, key, run, model, datasets, size, probes, out, *, split="validation", role=MAIN):
    directory = audit.shard("prediction", key)
    if getattr(audit, "dual", False):
        directory = directory / role / split
    root = audit.run(key) if role == MAIN else audit.run(key) / "by_loss"
    official = read(root / f"{split}_sampling_metrics.json")["per_seed"]
    captured, qc = {}, []
    passed = True
    for seed, data in datasets.items():
        wanted = {int(r["sample_index"]) for r in probes if int(r["sampling_seed"]) == seed}
        fields = ["pred_raw", "raw_pred_physical"]
        if getattr(audit, "dual", False) and not (directory / f"seed_{seed}/raw_pred_physical.npy").exists():
            fields.pop()
        saved = [np.load(directory / f"seed_{seed}/{field}.npy", mmap_mode="r").reshape(len(data), 1406, 4)
                 for field in fields]
        totals = np.zeros((len(saved), 4, 5))
        expected = np.zeros_like(totals)
        maxima = np.zeros((len(saved), 4))
        failed = np.zeros((len(saved), 4), dtype=int)
        for i in range(0, len(data), size):
            ids = range(i, min(len(data), i+size))
            pred = predict(run, model, data, ids)
            sl = slice(i, i+size)
            # Both physical predictions have the same [batch, node, state] target.
            truth = np.broadcast_to(data.y_raw[sl, 0], pred[:len(saved)].shape)
            archived = np.stack([x[sl] for x in saved])
            delta = abs(pred[:len(saved)] - archived)
            maxima = np.maximum(maxima, delta.max((1, 2)))
            failed += (delta > PROTOCOL["atol"] + PROTOCOL["rtol"]*abs(archived)).sum((1, 2))
            totals += moments(pred[:len(saved)], truth).sum((1, 2))
            expected += moments(archived, truth).sum((1, 2))
            for n in ids:
                if n in wanted:
                    captured[seed, n] = pred[:, n-i].copy()
        for k, variant in enumerate(("final", "raw")[:len(saved)]):
            for j, state in enumerate(STATES):
                actual = metrics(totals[k, j])
                target = metrics(expected[k, j])
                reported = official[str(seed)][state+"_mae"] if variant == "final" else None
                ok = (failed[k, j] == 0 and abs(actual[0]-target[0]) <= PROTOCOL["mae_atol"]
                      and (reported is None or abs(actual[0]-reported) <= PROTOCOL["mae_atol"]))
                passed &= bool(ok)
                qc.append(dict(scope="full_"+split, sampling_seed=seed, variant=variant, state=state,
                               windows=len(data), max_abs=maxima[k, j], failures=failed[k, j], passed=ok,
                               archive_mae=target[0], reported_mae=reported,
                               delta_mae=actual[0]-target[0], **numbers(actual)))
    csv_table(out / "gpu_baseline_reconciliation.csv", qc)
    check(passed, "full validation mismatch; see gpu_baseline_reconciliation.csv")
    return np.stack([captured[int(r["sampling_seed"]), int(r["sample_index"])] for r in probes], 1)


def forward_probes(run, model, datasets, size, probes, *, sample_ids=None):
    outputs = []
    for seed, data in datasets.items():
        ids = (sample_ids[seed] if sample_ids is not None else
               [int(r["sample_index"]) for r in probes if int(r["sampling_seed"]) == seed])
        for i in range(0, len(ids), size):
            outputs.append(predict(run, model, data, ids[i:i+size]))
    return np.concatenate(outputs, axis=1)


def probe_groups(probes, labels):
    """Index rows in manifest order. A class selects roads within every window."""
    dates = sorted({r["date"] for r in probes})
    groups = {"all": ["all"], "date": dates, "period": PERIODS}
    if labels is not None:
        groups["class"] = range(int(labels.max())+1)
    positions = defaultdict(list)
    for i, row in enumerate(probes):
        seed = int(row["sampling_seed"])
        positions[seed, "all", "all"].append(i)
        for field in ("date", "period"):
            positions[seed, field, row[field]].append(i)
    return groups, positions


def summarize(pred, truth, probes, labels, *, indexed=None):
    groups, positions = indexed if indexed is not None else probe_groups(probes, labels)
    for variant, value in zip(("final", "raw"), pred):
        m = moments(value, truth)
        for field, names in groups.items():
            by_seed = []
            for seed in SEEDS:
                if field == "class":
                    chunk = m[positions[seed, "all", "all"]]
                    group = [chunk[:, labels == c].sum((0, 1)) for c in names]
                else:
                    group = [m[positions[seed, field, name]].sum((0, 1)) for name in names]
                by_seed.append(group)
            yield (variant, field), names, np.array(by_seed)


def gradients(run, model, tables, datasets, records, out, *, diagnostic=False):
    coeff = run.config["projection_raw_loss_weight"]
    windows = []
    pairs = defaultdict(list)
    norms = defaultdict(list)
    for record in records:
        seed, i = int(record["sampling_seed"]), int(record["sample_index"])
        moved = batch(run, datasets[seed], [i])
        result = output(run, model, moved)
        losses = [run.criterion.elementwise(result[k], moved["y_raw"]).mean((0, 1, 2))
                  for k in ("final_pred", "raw_pred")]
        objective = losses[0] + coeff * losses[1]
        grads = [torch.autograd.grad(objective[j], tuple(tables.values()), retain_graph=j < 3, allow_unused=True)
                 for j in range(4)]
        grouped = list(zip(tables, zip(*grads)))
        for name, group in grouped:
            row = dict(sampling_seed=seed, sample_index=i, date=record["date"], table=name, raw_weight=coeff)
            if diagnostic:
                check(all(g is not None for g in group), f"disconnected diagnostic gradient {name}")
                row.update(kind="diagnostic_gradient", period=record["period"])
            vectors = {}
            for state, g in zip(STATES, group):
                row[state+"_disconnected"] = g is None
                norm = None
                if g is not None:
                    v = g.detach().double().flatten()
                    norm = float(v.norm())
                    check(np.isfinite(norm), f"nonfinite gradient {name}")
                    if norm:
                        vectors[state] = v / norm
                    norms[name, state].append(norm)
                row[state+"_zero"] = norm == 0
                row[state+"_norm"] = norm
                row[state+"_rms"] = None if norm is None else norm / np.sqrt(tables[name].numel())
                if diagnostic and name.endswith(".qkv.weight"):
                    for part, tensor in zip("qkv", g.chunk(3, dim=0)):
                        row[f"{state}_{part}_l2"] = float(tensor.norm())
            valid = []
            for a, b in combinations(STATES, 2):
                cos = float(vectors[a] @ vectors[b]) if a in vectors and b in vectors else None
                row[f"cos_{a}_{b}"] = cos
                values = pairs[name, a, b]
                if cos is not None:
                    values.append(cos)
                    valid.append(cos)
            row["negative_fraction"] = np.mean(np.array(valid) < 0) if valid else None
            windows.append(row)
    summary = []
    for (name, a, b), v in pairs.items():
        row = dict(table=name, left=a, right=b, supported=len(v), windows=len(records),
                   mean=None, median=None, q10=None, q90=None, negative_fraction=None)
        if v:
            row.update(mean=np.mean(v), median=np.median(v), q10=np.quantile(v, .1), q90=np.quantile(v, .9),
                       negative_fraction=np.mean(np.array(v) < 0))
        for side, state in (("left", a), ("right", b)):
            if norms[name, state]:
                avg = np.mean(norms[name, state])
                row[side + "_norm"] = avg
                row[side + "_rms"] = avg / np.sqrt(tables[name].numel())
        summary.append(row)
    check(all(p.grad is None for p in model.parameters()), "unexpected accumulated gradient")
    csv_table(out / "embedding_gradient_windows.csv", windows)
    csv_table(out / "embedding_gradient_summary.csv", summary)


def replay(audit, key, out):
    freq = audit.sources[key]["frequency"]
    probes, grad, maps, parts = inputs(audit, key)
    size = audit.config["args"]["gpu_batch_size"]
    progress = out / "progress.json"
    write(progress, dict(step="restore"))
    run, model, tables, _ = restore(audit, key, MAIN, "cuda:0")
    datasets = {s: open_data(audit, freq, "validation", s) for s in SEEDS}
    original = {k: p.detach().clone() for k, p in tables.items()}
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import array_sha256

    def weights():
        return digest({k: array_sha256(p.detach().cpu().numpy()) for k, p in model.named_parameters()})

    before = weights()
    truth = np.stack([datasets[int(r["sampling_seed"])].y_raw[int(r["sample_index"]), 0] for r in probes])
    write(progress, dict(step="full_validation"))
    initial = baseline(audit, key, run, model, datasets, size, probes, out)
    reference, results, groups = {}, [], []
    complete = []
    for name in CONDITIONS:
        write(progress, dict(step=name, completed=complete))
        changes = {} if name == "baseline" else replacements(name, original, maps, parts)
        distances = {k: float((v-original[k]).norm()) for k, v in changes.items()}
        try:
            with swapped(tables, original, changes):
                pred = initial if not changes else forward_probes(run, model, datasets, size, probes)
        finally:
            check(weights() == before, f"parameter hash after {name}")
        for (variant, field), names, sums in summarize(pred, truth, probes, run.class_time_ids):
            if not changes:
                reference[variant, field] = sums
            for row in output_rows(sums, names, {"baseline": reference[variant, field]}):
                row.update(condition=name, variant=variant, grouping=field, replacement_l2=distances,
                           permutation_seed=int(name.split("_")[-1]) if name.startswith("permute_") else None)
                (results if field == "all" else groups).append(row)
        complete.append(name)
    check(len(set(complete)) == 31, "condition coverage")
    csv_table(out / "gpu_intervention_summary.csv", results)
    csv_table(out / "gpu_intervention_groups.csv", groups)
    write(progress, dict(step="restore_qc", completed=complete))
    restored = predict(run, model, datasets[42], [int(probes[0]["sample_index"])])
    check(np.allclose(restored[:, 0], initial[:, 0], atol=PROTOCOL["atol"], rtol=PROTOCOL["rtol"]), "restore QC")
    write(progress, dict(step="gradients", completed=complete))
    with torch.enable_grad():
        gradients(run, model, tables, datasets, grad, out)
    check(weights() == before, "post-gradient weight hash")
    return dict(conditions=complete, probe_windows=len(probes), gradient_windows=len(grad), weights_sha256=before,
                full_validation={str(seed): len(data) for seed, data in datasets.items()},
                raw_weight=run.config["projection_raw_loss_weight"], gpu=torch.cuda.get_device_name(0))
