"""Complete-date transfer. Cluster the 277 rows through their exact Euclidean Gram matrix."""

from itertools import combinations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, csv_table, read, write

from . import D, EPS, N, SIGNALS, SPEC, T
from .gradients import strata
from .sources import bind_source
from .statistics import correction, matrix, mean, regularizer, save, signal

SLOTS = np.arange(11, 288)
GRID = SPEC["K"]
FOLDS = SPEC["date_folds"]


def partition(labels):
    indicator = (labels[:, None] == np.unique(labels)).astype(np.float64)
    return (indicator/indicator.sum(0)) @ indicator.T


def periodic(k):
    """Periodic Fourier smoother on real slots. Match trace to k, sharing the last pair for even k."""
    angle = 2*np.pi*SLOTS / 288
    columns = [np.ones(T)]
    for i in range(1, k//2+1):
        columns.extend([np.cos(i*angle), np.sin(i*angle)])
    q = np.linalg.qr(np.stack(columns, axis=1))[0]
    weights = np.ones(len(columns))
    if k % 2 == 0:
        weights[-2:] = .5
    return (q*weights) @ q.T


def cluster(gram, k, seed):
    """K-means++ and Lloyd updates in the original space, without expanding centroids."""
    if k == 1:
        return np.zeros(T, dtype=int), float(gram.trace() - gram.sum()/T)
    diag = gram.diagonal()
    dist = np.maximum(diag[:, None]+diag-2*gram, 0)
    rng = np.random.default_rng(seed)
    centers = [int(rng.integers(T))]
    nearest = dist[centers[0]].copy()
    for _ in range(1, k):
        nearest[centers] = 0
        if nearest.sum() <= EPS**2:
            return None, None
        centers.append(int(rng.choice(T, p=nearest/nearest.sum())))
        nearest = np.minimum(nearest, dist[centers[-1]])
    labels = dist[:, centers].argmin(1)
    for _ in range(200):
        counts = np.bincount(labels, minlength=k)
        if not counts.all():
            return None, None
        w = (labels[:, None] == np.arange(k))/counts
        dots = gram @ w
        distance = diag[:, None] - 2*dots + (w*dots).sum(0)
        new = distance.argmin(1)
        if np.array_equal(labels, new):
            return labels, float(distance[np.arange(T), labels].sum())
        labels = new
    return None, None


def segments(labels):
    cuts = np.flatnonzero(np.diff(labels))+1
    spans = np.split(np.arange(T), cuts)
    return dict(boundaries=SLOTS[cuts].tolist(),
                runs=[[int(SLOTS[idx[0]]), int(SLOTS[idx[-1]]), int(labels[idx[0]])] for idx in spans])


def fitted(gram, k):
    attempts = []
    for seed in SPEC["initializations"]:
        labels, inertia = cluster(gram, k, seed)
        attempts.append(dict(seed=seed, inertia=inertia, labels=None if labels is None else labels.tolist()))
    valid = [row for row in attempts if row["labels"] is not None]
    if not valid:
        return dict(status="unsupported", attempts=attempts)
    winner = min(valid, key=lambda r: (r["inertia"], r["seed"]))
    labels = np.asarray(winner["labels"])
    stability = [adjusted_rand_score(a["labels"], b["labels"]) for a, b in combinations(valid, 2)]
    return dict(status="ok", labels=winner["labels"], winner=winner["seed"], attempts=attempts,
                sizes=np.bincount(labels, minlength=k).tolist(), init_ari=mean(np.asarray(stability)), **segments(labels))


def candidates(gram):
    for k in GRID:
        info = fitted(gram, k)
        yield "learned", k, info
        labels = SLOTS*k//288
        yield "equal", k, dict(status="ok", labels=labels.tolist(), **segments(labels))
        yield "smooth", k, dict(status="ok")
    hours = SLOTS // 12
    peaks = np.select([(hours >= 7) & (hours < 9), (hours >= 17) & (hours < 19)], [1, 2], default=0)
    for name, labels in (("hour", hours), ("peaks", peaks), ("tod", np.arange(T))):
        yield name, len(np.unique(labels)), dict(status="ok", labels=labels.tolist(), **segments(labels))


def metrics(den, power, dot):
    return dict(cosine=float(np.clip(dot/np.sqrt(den*power), -1, 1))
                if min(den, power) > EPS**2 else None,
                relative=float(np.sqrt(max(0., den+power-2*dot)/den)) if den > EPS**2 else None)


def evaluate(hat, gram, held, labels):
    # P maps the training TOD rows to the fitted templates. Only inner products with held rows are needed.
    power = float(np.sum((hat @ gram)*hat))
    rows = []
    if labels is not None:
        same = np.equal.outer(labels, labels)
        inside = same & ~np.eye(T, dtype=bool)
    for date, den, cross, sim, shift in held:
        row = metrics(den, power, np.sum(cross*hat))
        null = metrics(den, power, np.sum(np.roll(cross, shift, axis=0)*hat))
        row.update(date=date, shift=shift, null_cosine=null["cosine"], null_relative=null["relative"])
        if labels is not None:
            row.update(within=mean(sim[inside]), between=mean(sim[~same]),
                       within_pairs=int(np.isfinite(sim[inside]).sum()), between_pairs=int(np.isfinite(sim[~same]).sum()))
        rows.append(row)
    return rows


def geometry(x, train, test, dates):
    baseline = x[train].mean((0, 1), dtype=np.float64)
    ref = (x[train].mean(0, dtype=np.float64)-baseline).reshape(T, -1)
    held = []
    for i in test:
        observed = (x[i]-baseline).reshape(T, -1)
        # Shift the whole held day, identically for all roads and channels. No midnight padding.
        shift = 24 + (53*int(i)+17) % (T-47)
        held.append((dates[i]["date"], float(np.sum(observed**2)), observed @ ref.T, matrix(observed), shift))
    return ref @ ref.T, held, baseline


def calendar_controls(x, baseline, train, test, dates, context):
    result = []
    for name in ("dow", "arranged_rest"):
        active = {dates[i][name] for i in train}
        for i in test:
            members = [j for j in train if dates[j][name] == dates[i][name]]
            row = dict(**context, date=dates[i]["date"], method=name, k=len(active), df=len(active),
                       train_dates=len(members), status="ok" if members else "unsupported")
            if members:
                static = x[members].mean((0, 1), dtype=np.float64)-baseline
                actual = x[i]-baseline
                row.update(metrics(np.sum(actual**2), T*np.sum(static**2), np.sum(actual*static)))
                row.update(null_relative=row["relative"], null_cosine=row["cosine"])
            result.append(row)
    return result


def fit_fold(path, data, train, test, days, groups, lam):
    scores, assignments, common = [], [], {}
    for group, mask in groups.items():
        context = dict(group=group, roads=int(mask.sum()))
        if not mask.any():
            scores.append(dict(**context, method="all", status="unsupported"))
            continue
        x = data if group == "all" else data[:, :, mask]
        gram, held, baseline = geometry(x, train, test, days)
        if held:
            scores.extend(calendar_controls(x, baseline, train, test, days, context))
        for method, k, info in candidates(gram):
            meta = dict(**context, method=method, k=k, status=info["status"])
            if method == "learned" and group == "all":
                common[k] = info
            labels = info.get("labels")
            if labels is not None:
                info.update(sizes=np.bincount(labels).tolist(), date_support=len(train),
                            window_support=(np.bincount(labels)*len(train)).tolist())
            assignments.append({**meta, **info})
            if info["status"] != "ok":
                scores.append(meta)
                continue
            if not held:
                continue
            hat = periodic(k) if labels is None else partition(np.asarray(labels))
            for row in evaluate(hat, gram, held, labels):
                scores.append(dict(**meta, df=float(hat.trace()), **row))
            if group != "all" and method == "learned" and common[k]["status"] == "ok":
                labels = common[k]["labels"]
                for row in evaluate(partition(np.asarray(labels)), gram, held, labels):
                    scores.append({**meta, "method": "unified", "df": k, **row})
    write(path / "partitions.json", assignments)
    write(path / "fold.json", dict(train=[days[i]["date"] for i in train], held=[days[i]["date"] for i in test],
                                    regularizer=lam, road_groups={k: np.flatnonzero(v) for k, v in groups.items()}))
    csv_table(path / "curve.csv", scores)


def sensitivity(path, j, r, lam, train, test, days):
    """Refit the global partition at each alternative scale. No influence on the shortlist."""
    records = []
    original = {r["k"]: r for r in read(path / "partitions.json")
                if r["group"] == "all" and r["method"] == "learned"}
    for scale in SPEC["sensitivity"]:
        if scale == 1:
            continue
        x = correction(j, r, lam*scale)
        gram, held, _ = geometry(x, train, test, days)
        for k in GRID:
            alt = fitted(gram, k)
            entry = dict(k=k, multiple=scale, regularizer=lam*scale, **alt)
            if "labels" in alt:
                labels = np.asarray(alt["labels"])
                if "labels" in original[k]:
                    entry["ari_vs_primary"] = adjusted_rand_score(labels, original[k]["labels"])
                entry["transfer"] = evaluate(partition(labels), gram, held, labels)
            records.append(entry)
    write(path / "sensitivity.json", records)


def partitions(base, name, fold):
    return {(r["group"], r["method"], r["k"]): r for r in read(
        base / f"{name}_{fold}" / "partitions.json")}


def stability(path, root, name):
    fits = [partitions(root, name, fold) for fold in range(FOLDS)]
    records = []
    for key in sorted(set.union(*(set(f) for f in fits))):
        group, method, k = key
        if method != "learned":
            continue
        for a, b in combinations(range(FOLDS), 2):
            left, right = fits[a].get(key, {}), fits[b].get(key, {})
            ok = "labels" in left and "labels" in right
            record = dict(group=group, k=k, fold_a=a, fold_b=b, supported=ok)
            if ok:
                u, v = set(left["boundaries"]), set(right["boundaries"])
                record.update(ari=adjusted_rand_score(left["labels"], right["labels"]),
                              boundary_jaccard=len(u & v)/max(1, len(u | v)) if u or v else 1.)
            records.append(record)
    csv_table(path / "ari.csv", records)


def fit(stage, src, name, flow):
    dates = [d["date"] for d in src["days"]]
    if name == "delta":
        j = signal(stage.base, dates, "j")
        r = signal(stage.base, dates, "residual")
        sq = np.einsum("...f,...f->...", j, j)
    else:
        x = signal(stage.base, dates, name)

    for fold in [*range(FOLDS), "all"]:
        def produce(path):
            held = np.arange(D) % FOLDS == fold if fold != "all" else np.zeros(D, bool)
            train, test = np.flatnonzero(~held), np.flatnonzero(held)
            groups = {"all": np.ones(N, bool)}
            if name in ("delta", "I_unit", "I_self"):
                labels = strata(flow[train].mean(0))
                groups.update({f"flow{i}": labels == i for i in range(5)})
            if name == "delta":
                lam = regularizer(sq[train])
                data = correction(j, r, lam)
            else:
                lam, data = None, x
            fit_fold(path, data, train, test, src["days"], groups, lam)
            if name == "delta":
                sensitivity(path, j, r, lam, train, test, src["days"])
        stage.block(f"{name}_{fold}", produce)
    stage.block(name+"_stability", lambda p: stability(p, stage.path, name))


def shortlist(root, name, method):
    from analysis.mstt_temporal_mix_e_stage2_audit.common import rows

    curves = [r for f in range(FOLDS) for r in rows(root / f"{name}_{f}/curve.csv")
              if r["group"] == "all" and r["method"] == method and r["status"] == "ok"]
    full = partitions(root, name, "all")
    eligible = []
    for k in GRID[1:]:
        valid = [r for r in curves if int(r["k"]) == k and r["relative"]]
        if len({r["date"] for r in valid}) == D and full["all", method, k]["status"] == "ok":
            eligible.append((np.mean([float(r["relative"]) for r in valid]), k))
    return [k for _, k in sorted(eligible)[:SPEC["shortlist"]]]


def make_templates(path, stage, src):
    # Cluster features determine only the partition. Every replay table averages raw, uncentered train deltas.
    dates = [d["date"] for d in src["days"]]
    table = signal(stage.base, dates, "delta").mean(0, dtype=np.float64).reshape(T, -1)
    plans = {}
    families = {"delta": ("delta", "learned"), "direction": ("I_unit", "learned"),
                "equal": ("delta", "equal"), "smooth": ("delta", "smooth")}
    selected = {family: shortlist(stage.path, *args) for family, args in families.items()}
    budget = min(map(len, selected.values()))
    for family, (signal_name, method) in families.items():
        fitted_all = partitions(stage.path, signal_name, "all")
        for k in selected[family][:budget]:
            labels = fitted_all["all", method, k].get("labels")
            hat = periodic(k) if labels is None else partition(np.asarray(labels))
            name = f"{family}_{k}"
            save(path, name, (hat @ table).reshape(T, N, -1).astype("f4"))
            plans[name] = dict(family=family, k=k, df=float(hat.trace()), labels=labels, signal=signal_name)
    for name, hat in (("static", np.full((T, T), 1/T)), ("tod", np.eye(T))):
        save(path, name, (hat @ table).reshape(T, N, -1).astype("f4"))
        plans[name] = dict(family=name, k=round(hat.trace()), df=float(hat.trace()))
    write(path / "plans.json", dict(candidates=plans, shortlist=selected, per_family=budget, dates=dates,
                                     unsupported=[k for k, v in selected.items() if not v]))


def classify(stage, src):
    scale = read(stage.base / "describe/scale/scale.json")
    for name in SIGNALS:
        fit(stage, src, name, np.asarray(scale["mean_flow"]))
    stage.block("templates", lambda p: make_templates(p, stage, src))
    bind_source(stage, "validation")
