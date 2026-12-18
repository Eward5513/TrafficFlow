"""Counterfactuals in one frozen E coordinate system. Never copy a learned table into a new training."""
import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, write
from analysis.mstt_temporal_mix_e_stage2_audit.replay import batch, output
from . import SPEC
from .grouping import EPS, K, M, SIZE, SEEDS, assignment, balanced, permute, reference, slots
from .parts import block


class Counterfactual:
    def __init__(self, study):
        self.run, self.model, _, _ = study.restore("e", snapshot="features")
        self.table = self.model.adaptive.adaptive_embedding.detach()
        self.study = study
        self.data = study.data()
        self.cpu = self.table.cpu().numpy()
        self.top = SPEC["probe_batch"]

    def templates(self, mapping):
        return np.stack([self.cpu[:, mapping == k].mean(1, dtype=np.float64) for k in range(M, M+K)])

    @torch.no_grad()
    def predict(self, rows, *, table=None, singles=None, gate=False):
        """Use a real forward including all spatial interactions for every intervention."""
        moved = batch(self.run, self.data, [r["sample_index"] for r in rows])
        count = len(rows)
        repeats = len(singles) if singles else 1
        if repeats > 1:
            moved = {k: torch.cat([v]*repeats) for k, v in moved.items()}

        def substitute(module, inputs, hidden):
            base = hidden[..., :64]
            if singles is None:
                changed = table.unsqueeze(0).expand(count, -1, -1, -1)
            else:
                changed = hidden[..., 64:].clone()
                for j, (i, template) in enumerate(singles):
                    changed[j*count:(j+1)*count, :, i] = template
            return torch.cat((base, changed), -1)

        handle = None
        try:
            if table is not None or singles:
                handle = self.model.adaptive.register_forward_hook(substitute)
            elif gate:
                handle = self.model.embedding.auxiliary_gate.register_forward_hook(
                    lambda module, args, y: torch.ones_like(y))
            result = output(self.run, self.model, moved)
            err = self.run.criterion.denormalize(result["final_pred"])[:, 0, :, 0] - moved["y_raw"][:, 0, :, 0]
            check(torch.isfinite(err).all(), "E intervention")
            return err.cpu().numpy().reshape(repeats, count, 1406).astype(float)
        finally:
            if handle is not None:
                handle.remove()

    def windows(self, probe, **kwargs):
        check(len(probe), "empty training probe")
        return np.concatenate([self.predict(probe[j:j+self.top], **kwargs)
                               for j in range(0, len(probe), self.top)], axis=1)

    def joint(self, probe, mapping, dest):
        mapping = np.asarray(mapping)
        changed = self.cpu.copy()
        for k, template in enumerate(self.templates(mapping)):
            changed[:, mapping == M+k] = template[:, None]
        err = self.windows(probe, table=torch.as_tensor(changed, device=self.table.device))[0]
        np.savez_compressed(dest/"joint.npz", signed=err, mapping=mapping,
                            windows=[r["sample_index"] for r in probe])
        return dict(mae=float(abs(err).mean()), count=int(err.size), mapping=digest(mapping))

    def measure(self, out, probe, mapping, pairs):
        templates = self.templates(mapping)
        baseline = abs(self.windows(probe)[0])
        means = baseline.mean(0)
        np.savez_compressed(out/"baseline.npz", absolute=baseline, mean=means, templates=templates,
                            windows=[r["sample_index"] for r in probe])
        values = np.full((1406, K), np.nan)
        size = SPEC["block"]
        for start in range(0, len(pairs), size):
            group = pairs[start:start+size]

            def calculate(folder):
                rows, entries = [], []
                for i, k in group:
                    t = templates[k]
                    if mapping[i] == M+k:
                        t = (t*SIZE-self.cpu[:, i])/(SIZE-1)
                    entries.append((i, torch.as_tensor(t, dtype=self.table.dtype, device=self.table.device)))
                outputs = []
                # Drop only the number of simultaneous independent interventions on OOM.
                i, width = 0, min(SPEC["condition_block"], max(1, self.top//min(self.top, len(probe))))
                while i < len(entries):
                    try:
                        outputs.append(abs(self.windows(probe, singles=entries[i:i+width])))
                        i += width
                    except torch.cuda.OutOfMemoryError:
                        if width == 1:
                            raise
                        width = max(1, width//2)
                errors = np.concatenate(outputs)
                curves = []
                for (road, k), actual in zip(group, errors):
                    same = mapping == M+k
                    same[road] = False
                    other = ~same
                    other[road] = False
                    by_window = np.stack([actual[:, road], actual[:, same].mean(1), actual[:, other].mean(1),
                                          actual.mean(1)], 1)
                    curves.append(by_window)
                    d = actual.mean(0)-means
                    rows.append(dict(road=road, k=k, support=len(probe), d=float(d[road]), mae=float(actual[:, road].mean()),
                                     baseline=means[road], peers=float(d[same].mean()), other=float(d[other].mean()),
                                     network=float(d.mean()), group_size=int(same.sum()), exclude=mapping[road] == M+k))
                np.savez_compressed(folder/"absolute.npz", curves=curves, fields=["road", "peers", "other", "all"])
                return rows

            for row in block(self.study, out/f"roads_{start}", [out.name, start, digest(group), digest(probe)], calculate):
                values[row["road"], row["k"]] = row["d"]
        check(all(np.isfinite(values[i, k]) for i, k in pairs), "missing condition")
        return values


def cost(study, out):
    cf = Counterfactual(study)
    train = study.training()
    flow = np.array(train["mean"])
    base = np.array(study.mapping("C2"))
    for name in ("screen", "full"):
        (out/name).mkdir(exist_ok=True)
    d = cf.measure(out/"screen", train["screen"], base, [(i, k) for i in range(1406) for k in range(K)])
    write(out/"screen.json", dict(d=d, minimum=d.min(1), support=len(train["screen"])))
    nominated, controls, pairs = [], [], set()
    for k in range(K):
        groups = []
        for candidates, sign in ((np.flatnonzero(base == M+k), -1), (np.flatnonzero(base < M), 1)):
            order = sorted(candidates.tolist(), key=lambda i: (sign*d[i, k], i))
            top = order[:SPEC["shortlist"]]
            groups.append(top)
            pool = set(order)-set(top)
            for i in top:
                j = min(pool, key=lambda j: (abs(flow[i]-flow[j]), j))
                controls.append(dict(k=k, selected=i, control=j))
                pairs.update(((i, k), (j, k)))
                pool.remove(j)
        nominated += [(i, j, k) for i in groups[0] for j in groups[1]]
    full = cf.measure(out/"full", train["A"], base, sorted(pairs))
    gains = sorted(((float(full[i, k]-full[j, k]), i, j, k) for i, j, k in nominated),
                   key=lambda x: (-x[0], *x[1:]))
    chosen, used = [], set()
    for gain, i, j, k in gains:
        if gain > 0 and i not in used and j not in used:
            chosen.append((gain, i, j, k))
            used.update((i, j))
    scores, candidates = {}, {}
    for n in sorted({*SPEC["prefix"], len(chosen)}):
        if n > len(chosen):
            continue
        mapping = base.copy()
        for _, i, j, _ in chosen[:n]:
            mapping[i], mapping[j] = mapping[j], mapping[i]
        shared = np.flatnonzero(mapping >= M)
        candidate = slots(shared, mapping[shared])
        candidates[n] = candidate
        scores[n] = block(study, out/f"prefix_{n}", ["joint", n, digest(candidate)],
                          lambda folder: cf.joint(train["A"], candidate, folder))["mae"]
    best = min(n for n, v in scores.items() if v <= min(scores.values())+EPS)
    choice = dict(A=train["hashes"]["A"], base=digest(base), controls=controls, gains=gains, chosen=chosen,
                  prefix_scores=scores, rechecked=sorted(pairs), exchanged=best, mapping=candidates[best])
    write(out/"choice.json", choice)
    return dict(conditions=d.size, candidates=len(gains), reviewed=len(pairs), swaps=best)


def group_score(graph, shared, labels):
    inside = labels[:, None] == labels[None, :]
    # C3 can change membership. Graph evidence exists only on the original C1 set.
    pos = {int(i): j for j, i in enumerate(graph["nodes"])}
    keep = [i for i, road in enumerate(shared) if int(road) in pos]
    aligned = np.array([pos[int(shared[i])] for i in keep], int)
    ij = np.ix_(aligned, aligned)
    mask = np.triu(graph["mask"][ij] & inside[np.ix_(keep, keep)], 1)
    w = graph["weight"][ij][mask]
    return dict(roads=len(keep), pairs=len(w), similarity=float(w.mean()) if len(w) else None,
                negative=float((w < 0).mean()) if len(w) else None,
                negative_rate=float(graph["negative_rate"][ij][mask].mean()) if len(w) else None)


def review(study, arm, out):
    cf = Counterfactual(study)
    train = study.training()
    flow = np.array(train["mean"])
    result = {}
    for key in ("C1", "C2") if arm == "C2" else ("C2", "C3"):
        mapping = np.array(study.mapping(key))
        shared = np.flatnonzero(mapping >= M)
        labels = mapping[shared]-M
        joint = block(study, out/key, [key, digest(mapping)], lambda folder: cf.joint(train["B"], mapping, folder))
        result[key] = dict(joint=joint)
        for name in ("objective", "inflow"):
            with np.load(study.part("C1", "graph", "B")/f"{name}.npz") as src:
                graph = {k: src[k] for k in ("nodes", "weight", "mask", "negative_rate")}
            scores = []
            for seed in SEEDS:
                random, movable = permute(labels, flow[shared], seed)
                scores.append(dict(seed=seed, movable=movable, **group_score(graph, shared, random)))
            result[key][name] = dict(actual=group_score(graph, shared, labels), reference=scores)
    write(out/"review.json", result)
    return dict(B=train["hashes"]["B"], scores={k: v["joint"]["mae"] for k, v in result.items()})


def response(study, out):
    cf = Counterfactual(study)
    rows = study.training()["A"]
    normal, off = cf.windows(rows)[0], cf.windows(rows, gate=True)[0]
    counts = cf.data.x_raw[[r["sample_index"] for r in rows], -1, :, 5]
    values = np.stack([normal, abs(normal), off-normal, abs(off)-abs(normal)], -1)
    features = []
    for day in (0, 1):
        for p in range(4):
            for category in range(3):
                hit = np.array([r["day_type"] == day and r["period"] == p for r in rows])[:, None]
                mask = hit & (np.searchsorted([0, 1], counts) == category)
                n = mask.sum(0)
                x = np.divide((values*mask[..., None]).sum(0), np.maximum(1, n[:, None]))
                center = x[n > 0].mean(0) if np.any(n) else np.zeros(4)
                x[n == 0] = center
                features.extend([(x-center)/np.maximum(x.std(0), 1e-12), (n == 0)[:, None]])
    values = np.concatenate(features, 1)
    np.savez_compressed(out/"response.npz", features=values, signed=normal, gate_off=off,
                        samples=[r["sample_index"] for r in rows])
    return dict(A=digest(rows), conditions=["unaltered", "gate=1"], columns=values.shape[1])


def offline(study, out):
    train = study.training()
    shared = np.flatnonzero(np.array(study.mapping("C1")) >= M)
    with np.load(study.part("C1", "response")/"response.npz") as src:
        values = src["features"]
    x = reference(study).reshape(1406, 12, 32)
    residual = (x-x.mean(0)-x.mean(1, keepdims=True)+x.mean((0, 1))).reshape(1406, -1)
    cost = np.array(read(study.part("C3", "cost")/"screen.json")["d"])
    features = dict(nid=reference(study, "adaptive0"), residual=residual, response=values,
                    unit=residual/np.maximum(np.linalg.norm(residual, axis=1, keepdims=True), 1e-12))
    schemes = {k: balanced(v[shared], out/(k+".json")) for k, v in features.items()}
    schemes["cost"] = assignment(cost[shared])
    write(out/"cost.json", dict(source="A screen", total=cost[shared, schemes["cost"]].sum(),
                                template_labels=schemes["cost"]))
    labels = np.array(study.mapping("C1"))[shared]-M
    flow = np.array(train["mean"])[shared]
    for seed in SEEDS:
        schemes[f"random_{seed}"] = permute(labels, flow, seed)[0]
    old = np.load(study.packages/SPEC["sources"][study.freq][3]/"road_class_ids.npy")[shared]
    schemes["original_ST"] = old
    result = {}
    bins = np.searchsorted(np.quantile(flow, np.arange(1, 10)/10), flow)
    for name, group in schemes.items():
        result[name] = dict(shared=shared, labels=group, flow_ari=adjusted_rand_score(group, bins),
                            st_ari=adjusted_rand_score(group, old), c1_ari=adjusted_rand_score(group, labels),
                            sizes=np.bincount(group), flow=[float(flow[group == i].mean()) for i in np.unique(group)])
    write(out/"schemes.json", result)
    return dict(comparisons=len(result))


def joint(study, out):
    cf = Counterfactual(study)
    train = study.training()
    result = {}
    with np.load(study.part("C1", "graph", "B")/"objective.npz") as src:
        graph = {k: src[k] for k in ("nodes", "weight", "mask", "negative_rate")}
    for name, row in read(study.part("C1", "offline")/"schemes.json").items():
        ids, labels = map(np.asarray, (row["shared"], row["labels"]))
        scores = group_score(graph, ids, labels)
        if name != "original_ST":
            mapping = slots(ids, labels)
            scores.update(block(study, out/name, [name, digest(mapping)], lambda folder: cf.joint(train["B"], mapping, folder)))
        else:
            table = cf.cpu.copy()
            for label in np.unique(labels):
                group = ids[labels == label]
                table[:, group] = cf.cpu[:, group].mean(1, keepdims=True)
            err = cf.windows(train["B"], table=torch.as_tensor(table, device=cf.table.device))[0]
            scores.update(mae=float(abs(err).mean()), count=err.size)
            np.savez_compressed(out/"original_ST.npz", signed=err)
        result[name] = scores
    write(out/"scores.json", result)
    return dict(B=train["hashes"]["B"], schemes=len(result))
