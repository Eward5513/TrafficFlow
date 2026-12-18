"""Lock strata from training A before joining any validation errors or B evidence."""
from itertools import permutations

import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, SEEDS, check, digest, read, write
from . import FREQ, LOSSES, SNAPS, SPEC

MIN_PAIRS = 2
STRATA = ("moved", "kept")


def migration(x, y):
    # Numbering alone cannot create a move. Ties use lexicographic permutation order.
    shared = (x >= 422) & (y >= 422)
    variants = [np.array(labels)[y[shared]-422] for labels in permutations(range(422, 425))]
    aligned = y.copy()
    aligned[shared] = max(variants, key=lambda v: (v == x[shared]).sum())
    return np.select([(x < 422) & (y >= 422), (x >= 422) & (y < 422), shared & (x != aligned)],
                     ["lost", "gained", "moved"], default="kept")


def road_records(folder, slots=None, *, concatenated):
    with np.load(folder/"roads.npz") as file:
        values = file["records"]
        check(file["fields"].tolist() == ["norm", "cos_other", "share"], folder)
        if slots is not None:
            check(np.array_equal(file["labels"], slots), folder)
    pos = 0
    for record in read(folder/"done.json")["result"]:
        check(record["sample"]["date"] == folder.name, folder)
        start = pos
        pos += len(record["entries"])
        if concatenated:
            check(record["entries"] == list(range(12)), folder)
            start = pos
            pos += 1
        yield record, values[start:pos]
    check(pos == len(values), folder)


def lock_matches(study, out):
    train = study.training()
    flow = np.asarray(train["mean"])
    x, y = (np.asarray(study.mapping(a)) for a in ("C1", "C2"))
    status = migration(x, y)
    check(np.array_equal(x >= 422, y >= 422), "C2 changed the shared set")
    dates = sorted({r["date"] for r in train["A"]})
    owner = study.owner("C1")
    support = np.zeros((len(SNAPS), len(dates), len(x)), dtype=np.int32)
    negative = np.zeros_like(support)
    for e, epoch in enumerate(SNAPS):
        path = study.part(owner, "gradient", epoch, "A")
        meta = read(path/"done.json")["result"]
        check(meta["side"] == "A" and meta["probe"] == train["hashes"]["A"] and
              meta["epoch"] == epoch and meta["dates"] == dates, path)
        for d, day in enumerate(dates):
            seen = []
            for row, vectors in road_records(path/day, x, concatenated=True):
                if row["loss"] != "objective":
                    continue
                seen.append(row["sample"])
                cos = vectors[0, :, 1]
                support[e, d] += np.isfinite(cos)
                negative[e, d] += cos < 0
            check(seen == [r for r in train["A"] if r["date"] == day], "A window mismatch")
    total = support.sum((0, 1))
    score = np.divide(negative.sum((0, 1)), total, out=np.full(len(x), np.nan), where=total > 0)
    epochs = (support.sum(1) > 0).sum(0)
    days = (support.sum(0) > 0).sum(0)
    eligible = (x >= 422) & (epochs == len(SNAPS)) & (days >= SPEC["min_support"])
    ids = np.flatnonzero(eligible)
    order = ids[np.argsort(score[ids], kind="stable")].tolist()
    high, low = order[::-1][:len(order)//4], order[:len(order)//2]
    controls = set(low)
    pairs, unmatched = [], []
    for i in high:
        candidates = [j for j in controls if status[i] == status[j] and score[i] > score[j]]
        if not candidates:
            unmatched.append(dict(high=i, migration=status[i]))
            continue
        j = min(candidates, key=lambda j: (x[i] != x[j], abs(flow[i]-flow[j]), j))
        controls.remove(j)
        pairs.append(dict(high=i, low=j, high_conflict=score[i], low_conflict=score[j],
                          high_slot=x[i], low_slot=x[j], same_template=x[i] == x[j],
                          high_migration=status[i], low_migration=status[j], flow_gap=abs(flow[i]-flow[j]),
                          high_support=total[i], low_support=total[j], high_days=days[i], low_days=days[j]))
    meta = dict(A=train["hashes"]["A"], C1=digest(x), C2=digest(y), epochs=SNAPS, dates=dates,
                owner=owner, eligible=len(ids), minimum_pairs=MIN_PAIRS, matched=len(pairs),
                high_min=score[high[-1]] if high else None, low_max=score[low[-1]] if low else None)
    write(out/"matches.json", dict(**meta, high=high, low=low, pairs=pairs, unmatched=unmatched,
          rule="C1 A objective all384 negative cos_other, rank quartile vs lower half, strict gap, "
               "equal migration, prefer original template then nearest training flow without replacement"))
    np.savez_compressed(out/"scores.npz", score=score, negative=negative, support=support, eligible=eligible)
    return meta


def review_rows(f, evidence, tables):
    for arm in ("C2", "C3"):
        for loss in LOSSES:
            folder = evidence.get(f"{f}/{arm}/review/{loss}")
            if not folder:
                continue
            rec = read(folder/"done.json")["result"]
            for scheme, group in read(folder/"review.json").items():
                for cohort, edges in dict(full=group["actual"], **group["cohorts"]).items():
                    base = dict(frequency=f, comparison=arm, scheme=scheme, loss=loss, cohort=cohort,
                                population=rec["population"], retained=rec["retained"],
                                changed=len(group["changed"]), roads=len(group["roads"]),
                                unsupported_roads=len(group["unsupported"]),
                                changed_without_support=len(group["changed_without_support"]))
                    fields = dict(edges)
                    if cohort == "full":
                        check(fields.pop("roads", None) == base["roads"] == 984,
                              (f, arm, scheme, loss, "full road count"))
                    check(base.keys().isdisjoint(fields),
                          (f, arm, scheme, loss, cohort, "duplicate direction columns"))
                    tables["direction_cohorts"].append({**base, **fields})


def evaluate_matches(f, evidence, bindings, errors, roads, tables):
    """Positive deltas denote a benefit. Keep fixed-reference B and retrained effects separate."""
    path = evidence.get(f+"/C2/match")
    review = evidence.get(f+"/C2/review/objective")
    ref = {}
    if review:
        with np.load(review/"roads.npz") as data:
            ref = {k: data[k] for k in data.files}
        groups = read(review/"review.json")
        rates = [groups[a]["actual"]["negative_rate"] for a in ("C1", "C2")]
        if None in rates:
            rates = None
    else:
        rates = None
    delta = errors["C1"]-errors["C2"] if errors.keys() >= {"C1", "C2"} else None
    independent = bindings.get(f+"/C2", {}).get("owner") == "C2"
    lock = read(path/"matches.json") if path else None
    available = [r for r in tables["gradient_support"] if r["frequency"] == f and r["arm"] == "C1"
                 and r["side"] == "A" and r["available"]]
    epochs = [r["epoch"] for r in available]
    dates = sorted({d for r in available for d in r["dates"]})
    if lock:
        check(epochs == lock["epochs"] and dates == lock["dates"] and all(
              lock[a] == digest(bindings[f+"/"+a]["slots"]) for a in ("C1", "C2")), "matching lineage")
        with np.load(path/"scores.npz") as scores:
            for row, value, valid in zip(roads, scores["score"], scores["eligible"]):
                row.update(C1_A_conflict=value if np.isfinite(value) else None, match_eligible=valid)
    for migration_type in STRATA:
        pairs = [p for p in lock["pairs"] if p["high_migration"] == migration_type] if lock else []
        unmatched = [p for p in lock["unmatched"] if p["migration"] == migration_type] if lock else []
        gains, supported = [], 0
        for pair in pairs:
            i, j = pair["high"], pair["low"]
            check(pair["low_migration"] == migration_type, pair)
            row = dict(frequency=f, **pair, high_id=roads[i]["road_id"], low_id=roads[j]["road_id"])
            if delta is not None:
                gains.append(delta[i]-delta[j])
                row.update(high_gain=delta[i], low_gain=delta[j], relative_gain=gains[-1])
            if ref:
                both = True
                for label, node in (("high", i), ("low", j)):
                    for name in ("C1", "C2"):
                        row[label+"_B_"+name+"_pairs"] = ref[name+"_pairs"][node]
                    change = ref["C1"][node]-ref["C2"][node]
                    row[label+"_B_drop"] = change if np.isfinite(change) else None
                    both &= bool(np.isfinite(change))
                supported += both
            tables["migration_pairs"].append(row)
        relative = float(np.mean(gains)) if gains else None
        benefit = float(delta.mean()) if delta is not None else None
        drop = rates[0]-rates[1] if rates else None
        enough = len(gains) >= MIN_PAIRS and supported == len(gains) and drop is not None and independent
        tables["migration_support"].append(dict(frequency=f, migration=migration_type, role=MAIN,
            split="validation", seeds=list(SEEDS) if delta is not None else [], retrained=independent and delta is not None,
            A_epochs=epochs, A_dates=dates, strata_locked=bool(lock),
            matched=len(pairs) if lock else None, unmatched=len(unmatched) if lock else None,
            flow_gap=float(np.mean([p["flow_gap"] for p in pairs])) if pairs else None,
            valid_gains=len(gains), B_supported=supported, B_negative_rate_drop=drop, validation_gain=benefit,
            relative_gain=relative, sufficient=enough,
            consistent=bool(drop > 0 and benefit > 0 and relative > 0) if enough else None))


def synthesis(rows):
    result = {}
    for kind in STRATA:
        group = [r for r in rows if r["migration"] == kind and r["sufficient"]]
        record = dict(supported=[r["frequency"] for r in group], minimum_pairs=MIN_PAIRS,
                      conclusion="insufficient")
        if len(group) == len(FREQ):
            worst = min(group, key=lambda r: r["relative_gain"])
            record.update(worst=worst["frequency"], minimum_gain=worst["relative_gain"],
                          mean_gain=float(np.mean([r["relative_gain"] for r in group])),
                          positive=sum(r["relative_gain"] > 0 for r in group),
                          conclusion="consistent" if all(r["consistent"] for r in group) else "mixed")
        result[kind] = record
    return result
