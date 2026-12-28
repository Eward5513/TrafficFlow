"""Compute flow events and left-limit snapshots from interval endpoints."""
import numpy as np

from .common import CORE, STATES, coverage, csvout, record, require, segments


def frequency(keys, n):
    return np.bincount(keys.astype(np.int64, copy=False), minlength=n)


def joint(columns, sizes):
    packed, count = np.unique(np.ravel_multi_index(columns, sizes), return_counts=True)
    return np.unravel_index(packed, sizes), count


def states(folder, stats, links, x, begin, finish):
    s, e, link, veh = [x[k] for k in ("s", "e", "link", "vehicle")]
    n = int(e.max()//50)+1
    m = len(links)
    require(n*m < 100_000_000 and 0 <= s.min() and (e >= s).all(), "inspect interval bounds")
    sb, eb = s//50, e//50

    def grid(slots, offsets, length=n):
        return frequency(slots*m+offsets, length*m).reshape(length, m)

    ins, outs = grid(sb, link), grid(eb, link)
    # Expand only the actual crossed boundaries. Q(k-) sees s < 50*k <= e.
    stock = np.zeros((n+1, m), np.int64)
    active = ins.copy()
    visited = [veh.astype(np.int64)*n+sb]
    for start in range(0, len(s), 250000):
        stop = min(start+250000, len(s))
        steps = eb[start:stop]-sb[start:stop]
        offsets = np.repeat(np.arange(start, stop), steps)
        if not len(offsets):
            continue
        tick = eb[offsets] + np.arange(1, len(offsets)+1) - np.repeat(steps.cumsum(), steps)
        require(((s[offsets] < tick*50) & (tick*50 <= e[offsets])).all(), "snapshot boundary")
        np.add.at(stock, (tick, link[offsets]), 1)
        keep = e[offsets] > tick*50
        np.add.at(active, (tick[keep], link[offsets[keep]]), 1)
        visited.append(veh[offsets[keep]].astype(np.int64)*n+tick[keep])
    unique = frequency(np.unique(np.concatenate(visited)) % n, n)
    cube = np.stack((ins, outs, stock[:-1], stock[1:]), -1)
    first, last = frequency(begin//50, n), frequency(finish//50, n)
    t = np.arange(n)*5
    support = (active > 0).sum(axis=1)
    mask = (support > 0) & ((t+5)*10 <= e.max()) & (t*10+1 >= s.min())
    core = mask & (t < CORE*5)
    np.savez(folder / "intervals.npz", minutes=t, channels=STATES, link_ids=links, counts=cube,
             valid=mask, recommended=core)
    csvout(folder / "five_minutes.csv",
           "minute valid recommended inflow outflow start_stock end_stock active_vehicles active_links first last".split(),
           zip(t, mask.astype(int), core.astype(int), *cube.sum(axis=1).T, unique, support, first, last))
    # One row per distinct raw weather tuple and tick with an entry, including simultaneous alternatives.
    keys = x["weather_keys"]
    (tick, vi, sn, pr), count = joint((s, *x["weather"].T), [n*50, *map(len, keys)])
    csvout(folder / "weather.csv", ["tick", "vis", "snow", "prec", "rows"],
           ((k, keys[0][i], keys[1][j], keys[2][l], c) for k, i, j, l, c in zip(tick, vi, sn, pr, count)))
    stats["weather_multivalued_ticks"] = len(tick)-len(np.unique(tick))
    stats["weather_ticks"] = len(np.unique(tick))
    stats.update(start_tick=int(s.min()), last_start_tick=int(s.max()), first_end_tick=int(e.min()),
                 end_tick=int(e.max()), raw_bins=n, full=coverage(mask), core=coverage(core),
                 unsupported=segments(support == 0), zero_in=segments(ins.sum(axis=1) == 0),
                 on_boundary_start=int((s % 50 == 0).sum()), on_boundary_end=int((e % 50 == 0).sum()),
                 cross_1080=int(((s < CORE*50) & (e >= CORE*50)).sum()),
                 first_nonzero=int(first.nonzero()[0][0]*5), last_new_vehicle=int(first.nonzero()[0][-1]*5))
    for label, region in [("before", t < CORE*5), ("tail", t >= CORE*5), ("initial", t < 30),
                          ("last30", t >= max(0, t[-1]-25))]:
        stats[label] = dict(bins=int(region.sum()), inflow=int(ins[region].sum()), outflow=int(outs[region].sum()),
            active_links=int((active[region].sum(axis=0) > 0).sum()), first=int(first[region].sum()),
            last=int(last[region].sum()), active_link_bins=int(support[region].sum()))
    require(first.sum() == last.sum() == stats["vehicles"] and count.sum() == stats["valid"], "coverage")
    check_states(folder / "intervals.npz", stats)


def check_states(file, stats):
    with np.load(file, allow_pickle=False) as data:
        cube = data["counts"]
        require(data["channels"].tolist() == STATES and len(data["link_ids"]) == cube.shape[1]
                and np.array_equal(data["minutes"], np.arange(len(cube))*5)
                and coverage(data["valid"]) == stats["full"] and coverage(data["recommended"]) == stats["core"],
                "axis or mask mismatch")
        i, o, a, b = cube.astype(np.int64, copy=False).transpose(2, 0, 1)
        residual = b-a-i+o
        qc = dict(cells=residual.size, nonzero=int(np.count_nonzero(residual)),
                  rate=float(np.mean(residual != 0)), max_abs=int(np.abs(residual).max()),
                  examples=np.argwhere(residual != 0)[:5].tolist(), minimum=int(cube.min()),
                  integer=cube.dtype.kind in "iu", discontinuities=int(np.count_nonzero(a[1:] != b[:-1])),
                  inflow=int(i.sum()), outflow=int(o.sum()), start=int(a[0].sum()), end=int(b[-1].sum()))
        record(file.with_suffix(".qc.json"), qc)
        require(qc["integer"] and qc["minimum"] >= 0 and qc["nonzero"] == qc["discontinuities"] == 0
                and qc["start"] == qc["end"] == 0 and i.sum() == o.sum() == stats["valid"], qc)
        stats["qc"] = qc
