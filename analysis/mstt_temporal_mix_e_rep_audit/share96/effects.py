"""Combine verified per-condition evidence. Incomplete draws have no pooled or five-draw result."""
from collections import defaultdict

import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    QUOTAS, SEEDS, STATES, check, csv_table, digest, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import SUMS, metrics, numbers, output_rows
from .parts import verify
from .runtime import checked


def units(folder, signature, seed, expected, probe_sha, complete):
    record = checked(folder/"conditions.json")
    ident = record["identity"]
    check(record["restored"] and record["signature"] == signature and ident["seed"] == seed
          and ident["manifest"] == probe_sha, folder)
    names = record["passed"]
    check(names and names[0] == "baseline" and len(names) == len(set(names))
          and set(names).isdisjoint(record["failures"]) and set(names) | set(record["failures"]) == set(expected),
          "intervention inventory")
    check(not complete or names == expected, "missing successful conditions")
    groups, sizes = record["groups"], record["sizes"]
    quota = QUOTAS[SEEDS.index(seed)]
    check(set(groups) == set(sizes) == {"all", "period", "date", "class"}, "group vocabulary")
    check(sizes["all"] == [[quota, 1406]], "seed total")
    for field in ("period", "date"):
        check(sum(w for w, _ in sizes[field]) == quota and all(n == 1406 for _, n in sizes[field]), field)
    check(sum(n for _, n in sizes["class"]) == 1406 and
          all(w == quota for w, n in sizes["class"] if n), "class coverage")
    result = {}
    for name in names:
        path = folder/name.replace("/", "-")
        rec = verify(path, digest([signature, [ident, name]]))["result"]
        check((rec["name"], rec["seed"], rec["windows"]) == (name, seed, quota), name)
        with np.load(path/"sums.npz") as payload:
            check(set(payload.files) == {v+"_"+k for v in ("final", "raw") for k in groups}, name)
            arrays = {k: payload[k] for k in payload.files}
        for key, v in arrays.items():
            axis = key.split("_")[1]
            support = np.array([w*n for w, n in sizes[axis]])
            check(v.shape == (len(groups[axis]), 4, 5) and np.isfinite(v).all()
                  and np.all(v[:, :, 4] == support[:, None]), (name, key))
        result[name] = rec, arrays
    return groups, sizes, result


def single(seed, sums, baseline, groups):
    actual, ref = metrics(sums), metrics(baseline)
    for i, label in enumerate(groups):
        for j, state in enumerate(STATES):
            yield dict(sampling_seed=str(seed), group=label, state=state,
                       **dict(zip(SUMS, sums[i, j])), **numbers(actual[i, j]),
                       **{"base_"+k: v for k, v in numbers(ref[i, j]).items()},
                       **{"delta_base_"+k: v for k, v in numbers(actual[i, j]-ref[i, j]).items()})


def export(out, settings, tasks, jobs, evidence):
    from .scheduler import DONE, signature
    batches = defaultdict(dict)
    for key, spec in tasks.items():
        if spec["stage"] == "intervene":
            batches[key.rsplit("/", 1)[0]][spec["args"][-1]] = key
    coverage = {}
    for family, keys in batches.items():
        check(set(keys) == set(SEEDS), family)
        spec = tasks[keys[42]]
        expected = ["baseline", *spec["conditions"]]
        f, split = spec["freq"], spec["args"][1]
        prep = evidence.get(f+"/data/prepare")
        groups, data, sizes = None, {}, {}
        for seed in SEEDS:
            key = keys[seed]
            job = jobs[key]
            parent, = tasks[key]["needs"]
            if parent not in evidence:
                continue
            path = evidence.get(key, out/"failed"/key)
            if job["status"] not in DONE and not (job["status"] == "failed" and (path/"conditions.json").exists()):
                continue
            original = job.get("alias", key)
            owner = jobs[original]
            sig = signature(settings, tasks[original], {p: jobs[p]["checksum"] for p in tasks[original]["needs"]})
            check(sig == owner["signature"], original)
            probe_sha = sha(prep/("windows.csv" if split == "validation" else "test_windows.csv"))
            labels, sizes[seed], data[seed] = units(path, sig, seed, expected, probe_sha, job["status"] in DONE)
            check(groups is None or labels == groups, "intervention axes differ across draws")
            groups = labels
        coverage[family] = {}
        for name in expected:
            valid = [s for s in SEEDS if s in data and name in data[s]]
            full = valid == list(SEEDS)
            quotas = [QUOTAS[SEEDS.index(s)] for s in valid]
            info = dict(seeds=valid, missing=sorted(set(SEEDS)-set(valid)), windows=sum(quotas), complete=full)
            coverage[family][name] = info
            if not valid:
                continue
            shifts = np.array([data[s][name][0]["shift"] for s in valid])
            info.update(noop_by_seed=[data[s][name][0]["noop"] for s in valid], seed_shifts=shifts)
            if full:
                check(sum(quotas) == 128, "five-draw support")
                info.update(pooled_shift=np.average(shifts, axis=0, weights=quotas),
                            mean_shift=shifts.mean(0), std_shift=shifts.std(0, ddof=1))
            rows = []
            for key in data[valid[0]][name][1]:
                output, field = key.split("_")
                names = groups[field]
                values = np.stack([data[s][name][1][key] for s in valid])
                baseline = np.stack([data[s]["baseline"][1][key] for s in valid])
                if full:
                    records = output_rows(values, names, {"base": baseline})
                else:
                    records = (r for i, s in enumerate(valid) for r in single(s, values[i], baseline[i], names))
                for row in records:
                    index = names.index(row["group"])
                    tag = row["sampling_seed"]
                    draws = [int(tag)] if tag.isdigit() else valid
                    windows = sum(sizes[s][field][index][0] for s in draws)
                    roads, = {sizes[s][field][index][1] for s in draws}
                    if "count" in row:
                        check(row["count"] == windows*roads, (family, name, field, tag))
                    rows.append(dict(row, output=output, field=field, windows=windows, roads=roads,
                                     full_five_draws=full))
            csv_table(out/"tables/interventions"/family/(name.replace("/", "-")+".csv"), rows)
    write(out/"interventions.json", coverage)
    return dict(families=len(coverage), complete=sum(all(x["complete"] for x in block.values())
                                                    for block in coverage.values()), sha=sha(out/"interventions.json"))
