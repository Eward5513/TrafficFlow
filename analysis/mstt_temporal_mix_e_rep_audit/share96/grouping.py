"""A-only decisions. All indices are node indices, never integer conversions of road IDs."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score

from MSTT.model.representation import slot_check
from MSTT.run_contract import _torch_load
from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, check, digest, read, sha, write
from . import SPEC

M, K, SIZE = SPEC["independent"], SPEC["templates"], SPEC["capacity"]
SEEDS = range(SPEC["seed"], SPEC["seed"] + SPEC["starts"])
EPS = SPEC["gain"]


def canonical(labels):
    groups = sorted(tuple(np.flatnonzero(labels == k)) for k in np.unique(labels))
    check(len(groups) == K and all(len(g) == SIZE for g in groups), "unbalanced assignment")
    result = np.empty(len(labels), dtype=int)
    for i, group in enumerate(groups):
        result[list(group)] = i
    return result


def slots(shared, labels):
    result = np.zeros(1406, dtype=int)
    own = np.setdiff1d(np.arange(1406), shared)
    result[own] = np.arange(M)
    result[shared] = canonical(labels) + M
    slot_check(result.tolist())
    return result.tolist()


def assignment(cost):
    cost = np.asarray(cost, dtype=np.float64)
    check(cost.shape == (K*SIZE, K) and np.isfinite(cost).all(), "assignment costs")
    rows, cols = linear_sum_assignment(np.repeat(cost, SIZE, axis=1))
    check(np.array_equal(rows, np.arange(len(cost))), "incomplete assignment")
    return cols // SIZE


def balanced(features, dest):
    x = np.ascontiguousarray(features, dtype=np.float64)
    check(np.isfinite(x).all() and len(x) == K*SIZE, "feature matrix")
    records, solutions = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        centers = [int(rng.integers(len(x)))]
        trace = []
        try:
            while len(centers) < K:
                d = cdist(x, x[centers], "sqeuclidean").min(1)
                if d.sum() == 0:
                    raise ValueError("fewer than three distinct initial centers")
                centers.append(int(rng.choice(len(x), p=d/d.sum())))
            centroids, last = x[centers], None
            for _ in range(SPEC["iterations"]):
                labels = assignment(cdist(x, centroids, "sqeuclidean"))
                centroids = np.stack([x[labels == i].mean(0) for i in range(K)])
                sse = float(np.square(x-centroids[labels]).sum())
                check(np.isfinite(sse), "non-finite SSE")
                trace.append(sse)
                if np.array_equal(labels, last):
                    break
                last = labels
            else:
                raise ValueError("iteration limit")
            labels = canonical(labels)
            solutions.append((sse, tuple(labels), seed))
            records.append(dict(seed=seed, starts=centers, sse=trace, labels=labels, converged=True))
        except (ValueError, FloatingPointError) as exc:
            records.append(dict(seed=seed, starts=centers, sse=trace, converged=False, error=str(exc)))
    write(dest, dict(attempts=records, best=min(solutions)[2] if solutions else None,
                     stability=[adjusted_rand_score(a[1], b[1]) for i, a in enumerate(solutions)
                                for b in solutions[:i]]))
    check(solutions, "no converged capacity-constrained solution")
    return np.array(min(solutions)[1])


def reference(study, arm="e"):
    key, job = study.source_job(arm)
    name = "last_checkpoint.pt" if job.get("feature") == "last" else "best_checkpoint.pt"
    path = study.run(key)/name
    check(sha(path) == read(study.part(arm, "history")/"inventory.json")[name], "reference weight SHA")
    state = _torch_load(path)["model_state_dict"]
    if arm == "e":
        x = state["adaptive.adaptive_embedding"].numpy()
        check(x.shape == (12, 1406, 32), "E table")
        return x.transpose(1, 0, 2).reshape(1406, -1).astype(float)
    return state["embedding.node_embedding.weight"].numpy().astype(float)


def permute(labels, flow, seed):
    """Deciles by rank within the eligible population. Marginal class counts stay fixed in every bin."""
    rng = np.random.default_rng(seed)
    result = labels.copy()
    movable = np.zeros(len(flow), dtype=bool)
    for ids in np.array_split(np.argsort(flow, kind="stable"), 10):
        result[ids] = rng.permutation(labels[ids])
        movable[ids] = np.unique(labels[ids]).size > 1
    return result, [int(movable[labels == k].sum()) for k in np.unique(labels)]


def improve(w, mask, labels, ids, out):
    w = np.asarray(w, dtype=np.float64)
    check(np.isfinite(w).all() and np.array_equal(w, w.T) and not np.any(np.diag(w)), "invalid weights")
    movable = mask.any(axis=1)
    check(movable.any(), "no signed evidence")
    labels = labels.copy()

    def recompute():
        h = np.stack([w[:, labels == i].sum(1) for i in range(K)], 1)
        return h, h[np.arange(len(w)), labels].sum()/2

    h, score = recompute()
    start = score
    trace, visited = [], set()
    a, b = np.triu_indices(len(w), 1)
    allowed = movable[a] & movable[b]
    a, b = a[allowed], b[allowed]
    for _ in range(SPEC["swap_limit"]):
        key = labels.tobytes()
        check(key not in visited, "exchange cycle")
        visited.add(key)
        ca, cb = labels[a], labels[b]
        gain = h[a, cb] - h[a, ca] + h[b, ca] - h[b, cb] - 2*w[a, b]
        gain[ca == cb] = -np.inf
        best = float(gain.max(initial=-np.inf))
        if best <= EPS:
            actual_h, actual = recompute()
            check(abs(actual-score) < 1e-7 and np.allclose(h, actual_h, atol=1e-9, rtol=0), "score drift")
            write(out/"swaps.json", dict(initial=start, final=actual, swaps=trace, locked=ids[~movable],
                  maximum_remaining=best if np.isfinite(best) else None, threshold=EPS, converged=True))
            return labels
        # a,b enumerate unordered pairs in ascending node order.
        index = int(np.flatnonzero((gain >= best-1e-12) & (gain > EPS))[0])
        i, j = a[index], b[index]
        u, v = labels[i], labels[j]
        h[:, u] += w[:, j]-w[:, i]
        h[:, v] += w[:, i]-w[:, j]
        labels[i], labels[j] = v, u
        score += gain[index]
        trace.append(dict(nodes=[ids[i], ids[j]], old=[u, v], gain=gain[index], objective=score))
        if len(trace) % SPEC["verify_every"] == 0:
            actual_h, actual = recompute()
            check(abs(score-actual) < 1e-7 and np.allclose(h, actual_h, atol=1e-9, rtol=0), "score drift")
            h, score = actual_h, actual
    raise ValueError("exchange limit without convergence")


def decide(study, arm, out):
    train = study.training()
    flow = np.array(train["mean"])
    order = np.argsort(-flow, kind="stable")
    shared = np.sort(order[M:])
    origin = dict(train=sha(study.prep(study.freq)/"training.json"), A=train["hashes"]["A"])
    if arm == "C0":
        label = np.empty(len(flow), dtype=int)
        label[order[M:]] = np.repeat(np.arange(K), SIZE)
        mapping = slots(shared, label[shared])
    elif arm == "C1":
        x = reference(study)[shared]
        origin.update(E=study.source_job("e")[1]["feature"], features=digest(x))
        mapping = slots(shared, balanced(x, out/"starts.json"))
    elif arm == "C2":
        old = np.array(study.mapping("C1"))
        graph = study.part("C1", "graph", "A", "objective")/"objective.npz"
        with np.load(graph) as src:
            check(np.array_equal(shared, src["nodes"]) and src["mask"].any(), "C2 graph")
            label = improve(src["weight"], src["mask"], old[shared]-M, shared, out)
        mapping = slots(shared, label)
        origin.update(graph=sha(graph), old=digest(old))
    else:
        path = study.part("C3", "cost")/"choice.json"
        choice = read(path)
        check(choice["A"] == origin["A"] and choice["base"] == digest(study.mapping("C2")), "cost lineage")
        mapping = choice["mapping"]
        slot_check(mapping)
        origin.update(choice=sha(path))
    write(out/"locked.json", dict(inputs=origin, mapping=mapping, sha256=digest(mapping)))
    return mapping
