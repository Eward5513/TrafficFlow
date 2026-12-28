"""Equal-weight draws, paired differences and reviewable evidence tables."""
import csv
import io

import numpy as np

import experiment_archive as ar
from experiment_archive import require

from . import DAYS, FREQ, PUBLISHED, SEEDS
from .score import METRICS, NATIVE, compare

ALL = "四频等权"
SHORT = "去 day 三频等权"
GROUPS = {**{f: [f] for f in FREQ}, ALL: FREQ, SHORT: FREQ[:-1]}


def stats(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))


def paired(values):
    values = np.asarray(values)
    return dict(**stats(values), wins=int((values > 0).sum()), ties=int((values == 0).sum()),
                losses=int((values < 0).sum()), values=values.tolist())


def original_checks(rows, sources):
    """Check the independent 276/265 publications, never subtract their means."""
    native, original = {}, {}
    for f in FREQ:
        if not all((f, e) in rows for e in SEEDS):
            continue
        draws = [rows[f, e] for e in SEEDS]
        for side in ("S", "B"):
            require(len({r["qc"][side]["prediction"] for r in draws}) == 5, (f, side, "duplicate forecasts"))
        for stat, field in (("mean", "mean"), ("std", "sd")):
            scores = {k: stats([r["S276"][k] for r in draws])[field] for k in NATIVE}
            native.update(compare(scores, sources[f]["S"].native[stat], NATIVE, f"{f}/S/{stat}"))
        for method, expected in zip(("S276", "B"), PUBLISHED[f][2:]):
            summary = stats([r[method]["inflow_mae"] for r in draws])
            require(f"{summary['mean']:.6f}" == expected, (f, method, summary, expected))
            original.setdefault(f, {})[method] = summary
    if len(original) == 4:
        for method, mean, sd in (("S276", "2.698295", "0.007209"), ("B", "2.626253", "0.004597")):
            result = stats([np.mean([rows[f, e][method]["inflow_mae"] for f in FREQ]) for e in SEEDS])
            require((f"{result['mean']:.6f}", f"{result['sd']:.6f}") == (mean, sd), (method, result))
            original.setdefault(ALL, {})[method] = result
    return original, native


def summarize(rows, group):
    def panel(day=None):
        def block(f, e):
            return rows[f, e]["days"][day] if day else rows[f, e]["full"]

        def draws(method, metric="inflow_mae"):
            return np.mean([[block(f, e)[method][metric] for e in SEEDS] for f in group], axis=0)

        s, b = draws("S"), draws("B")
        delta = float(s.mean()-b.mean())
        pair = paired(s-b)
        require(abs(pair["mean"]-delta) < 1e-12, group)
        return dict(delta=delta, percent=100*delta/float(s.mean()), paired=pair,
                    scores={m: {k: stats(draws(m, k)) for k in METRICS} for m in ("S", "B", "S276", "S11")},
                    crop=float(s.mean()-draws("S276").mean()))

    result = panel()
    result["days"] = {d: panel(d) for d in DAYS}
    result["dates"] = paired([result["days"][d]["paired"]["mean"] for d in DAYS])
    return result


def table(root, name, entries):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=entries[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)
    ar.atomic(root/name, stream.getvalue().encode())


def maximum(values):
    key = max(values, key=values.get)
    return dict(location=key, value=values[key])


def aggregate(root, rows, original, native):
    require(set(rows) == {(f, e) for f in FREQ for e in SEEDS} and ALL in original, "partial panel")
    points, seeds, days, residuals, archive = 0, [], [], {}, {}
    for f in FREQ:
        for e in SEEDS:
            row = rows[f, e]
            require(set(row["days"]) == set(DAYS), (f, e))
            points += row["full"]["S"]["points"]
            native.update(row["native"])
            archive.update(row["archive"])
            for day, r in [("test", row["full"]), *row["days"].items()]:
                n = 5 if day == "test" else 1
                require([r[m]["points"] for m in ("S276", "S", "B", "S11")] ==
                        [n*w*1406 for w in (276, 265, 265, 11)], (f, e, day))
                residuals[f"{f}/{e}/{day}"] = abs(r["residual"])
                scores = {f"{m}_{k}": v for m in ("S276", "S", "B", "S11") for k, v in r[m].items()}
                (seeds if n == 5 else days).append(dict(frequency=f, sampling_seed=e, date=day, **scores,
                    **{k: r[k] for k in ("delta", "percentage", "crop", "residual")}))
    require((len(seeds), len(days), points) == (20, 100, 37259000), "coverage")
    require(len({r["qc"]["B"]["truth"] for r in rows.values()}) == 1 and
            len({r["qc"]["S"]["truth"] for r in rows.values()}) == 1 and
            len({r["mapping"] for r in rows.values()}) == 1, "cross-panel axes or truth")
    mapping = [dict(date=day, target_slot=u, history_start=u-12, history_end=u-1,
                    s_sample_index=d*276+u-12, b_sample_index=d*265+u-23 if u >= 23 else "",
                    base_sample_index=d*276+u-12 if u >= 23 else "", retained=int(u >= 23))
               for d, day in enumerate(DAYS) for u in range(12, 288)]
    table(root, "row_mapping.csv", mapping)
    table(root, "seed_metrics.csv", seeds)
    table(root, "daily_metrics.csv", days)
    summary = {k: summarize(rows, group) for k, group in GROUPS.items()}
    ar.record(root/"summary.json", summary)
    qc = dict(pairs=len(seeds), dates=len(days), points=points, states=4*points, original=original,
              native=native, archive=archive, max_receipt_score_gap=maximum(archive),
              max_native={side: maximum({k: v for k, v in native.items() if f"/{side}/" in k}) for side in "SB"},
              max_residual=maximum(residuals), pairs_by_frequency={f: len(SEEDS) for f in FREQ},
              axes={f"{f}/{e}": r["qc"] for (f, e), r in rows.items()},
              seed_deltas=paired([r["delta"] for r in seeds]), daily_deltas=paired([r["delta"] for r in days]),
              frequencies=paired([summary[f]["delta"] for f in FREQ]))
    ar.record(root/"qc.json", qc)
    return summary, qc
