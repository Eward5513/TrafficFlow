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
    def predict(self, rows, *, table=None, singles=None, gate=False, copies=1):
        """Use a real forward including all spatial interactions for every intervention."""
        moved = batch(self.run, self.data, [r["sample_index"] for r in rows])
        count = len(rows)
        repeats = len(singles) if singles else copies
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

    def bounded(self, compute):
        """Retry the entire paired comparison with the same smaller window boundaries."""
        while True:
            try:
                return compute()
            except torch.cuda.OutOfMemoryError:
                if self.top == 1:
                    raise
                self.top = max(1, self.top//2)

    def joint(self, probe, mapping, dest):
        mapping = np.asarray(mapping)
        changed = self.cpu.copy()
        for k in np.unique(mapping[mapping >= M]):
            subset = mapping == k
            changed[:, subset] = self.cpu[:, subset].mean(1, keepdims=True, dtype=np.float64)
        err = self.windows(probe, table=torch.as_tensor(changed, device=self.table.device))[0]
        np.savez_compressed(dest/"joint.npz", signed=err, mapping=mapping,
                            windows=[r["sample_index"] for r in probe])
        return dict(mae=float(abs(err).mean()), count=int(err.size), mapping=digest(mapping), probe_batch=self.top)

    def compare_joint(self, probe, mappings, out):
        def compare():
            results = {}
            for name, mapping in mappings.items():
                folder = out/f"batch_{self.top}"/str(name)
                identity = ["joint", self.top, name, digest(mapping), digest(probe)]
                results[name] = block(self.study, folder, identity, lambda p: self.joint(probe, mapping, p))
            return results
        return self.bounded(compare)

    def measure(self, out, probe, mapping, pairs):
        templates = self.templates(mapping)
        bases = {}

        def reference(copies):
            key = self.top, copies
            if key not in bases:
                bases[key] = abs(self.windows(probe, copies=copies))
            return bases[key]

        baseline = self.bounded(lambda: reference(1))[0]
        means = baseline.mean(0)
        np.savez_compressed(out/"baseline.npz", absolute=baseline, mean=means, templates=templates, probe_batch=self.top,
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
                def paired():
                    outputs = []
                    i = 0
                    width = min(SPEC["condition_block"], max(1, self.top//min(self.top, len(probe))))
                    while i < len(entries):
                        chunk = entries[i:i+width]
                        try:
                            base = reference(len(chunk))
                            actual = abs(self.windows(probe, singles=chunk))
                            outputs.extend((a, b, len(chunk)) for a, b in zip(actual, base, strict=True))
                            i += len(chunk)
                        except torch.cuda.OutOfMemoryError:
                            if len(chunk) == 1:
                                raise
                            width = len(chunk)//2
                    return outputs

                curves, paired_base = [], []
                for (road, k), (actual, base, width) in zip(group, self.bounded(paired), strict=True):
                    same = mapping == M+k
                    same[road] = False
                    other = ~same
                    other[road] = False
                    for errors, dest in ((actual, curves), (base, paired_base)):
                        dest.append(np.stack([errors[:, road], errors[:, same].mean(1), errors[:, other].mean(1),
                                              errors.mean(1)], 1))
                    d = (actual-base).mean(0)
                    rows.append(dict(road=road, k=k, support=len(probe), d=float(d[road]), mae=float(actual[:, road].mean()),
                                     baseline=float(base[:, road].mean()), probe_batch=self.top, copies=width,
                                     peers=float(d[same].mean()), other=float(d[other].mean()),
                                     network=float(d.mean()), group_size=int(same.sum()), exclude=mapping[road] == M+k))
                np.savez_compressed(folder/"absolute.npz", curves=curves, baseline=paired_base,
                                    fields=["road", "peers", "other", "all"],
                                    boundaries=[*range(0, len(probe), self.top), len(probe)])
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
    candidates = {}
    for n in sorted({*SPEC["prefix"], len(chosen)}):
        if n > len(chosen):
            continue
        mapping = base.copy()
        for _, i, j, _ in chosen[:n]:
            mapping[i], mapping[j] = mapping[j], mapping[i]
        shared = np.flatnonzero(mapping >= M)
        candidate = slots(shared, mapping[shared])
        candidates[n] = candidate
    joint = cf.compare_joint(train["A"], candidates, out)
    scores = {n: record["mae"] for n, record in joint.items()}
    best = min(n for n, v in scores.items() if v <= min(scores.values())+EPS)
    choice = dict(A=train["hashes"]["A"], base=digest(base), controls=controls, gains=gains, chosen=chosen,
                  prefix_scores=scores, probe_batch=cf.top, rechecked=sorted(pairs), exchanged=best, mapping=candidates[best])
    write(out/"choice.json", choice)
    return dict(conditions=d.size, candidates=len(gains), reviewed=len(pairs), swaps=best)


def graph_data(study, side, loss):
    with np.load(study.part("C1", "graph", side, loss)/f"{loss}.npz") as src:
        return {k: src[k] for k in ("nodes", "weight", "mask", "negative_rate", "days", "epochs", "refs", "count")}


def edge_stats(graph, i, j):
    valid = graph["mask"][i, j]
    ix = i[valid], j[valid]
    w = graph["weight"][ix]
    support = {k: int(graph[k][ix].min()) if len(w) else None for k in ("days", "epochs", "refs", "count")}
    return dict(possible=len(i), pairs=len(w), missing=len(i)-len(w), minimum_support=support,
                similarity=float(w.mean()) if len(w) else None, negative=float((w < 0).mean()) if len(w) else None,
                negative_rate=float(graph["negative_rate"][ix].mean()) if len(w) else None)


def within(graph, shared, labels):
    indices = np.searchsorted(graph["nodes"], shared)
    check(np.array_equal(graph["nodes"][indices], shared), "incomplete reference population")
    i, j = np.triu_indices(len(shared), 1)
    keep = labels[i] == labels[j]
    return indices[i[keep]], indices[j[keep]]


def group_score(graph, shared, labels):
    return dict(roads=len(shared), **edge_stats(graph, *within(graph, shared, labels)))


def replacement(study, arm, out):
    cf = Counterfactual(study)
    train = study.training()
    keys = ("C1", "C2") if arm == "C2" else ("C2", "C3")
    result = cf.compare_joint(train["B"], {k: study.mapping(k) for k in keys}, out)
    write(out/"replacement.json", result)
    return dict(B=train["hashes"]["B"], scores={k: v["mae"] for k, v in result.items()})


def review(study, arm, loss, out):
    """Use the same C1 forward graph for both full memberships, including new C3 roads."""
    train = study.training()
    flow = np.asarray(train["mean"])
    old = "C1" if arm == "C2" else "C2"
    graph = graph_data(study, "B" if arm == "C2" else "B_union", loss)
    nodes = graph["nodes"]
    before, after = [np.asarray(study.mapping(x)) for x in (old, arm)]
    check(np.array_equal(nodes, np.flatnonzero((before >= M) | (after >= M))), "B population")
    retained = (before[nodes] >= M) & (after[nodes] >= M)
    members = {}
    rate = {}
    retained_pairs = None
    for key, mapping, change in ((old, before, "exit"), (arm, after, "entry")):
        shared = np.flatnonzero(mapping >= M)
        labels = mapping[shared]-M
        check(len(shared) == SIZE*K, "full shared population")
        i, j = within(graph, shared, labels)
        in_both = retained[i] & retained[j]
        if arm == "C3":
            pairs = np.stack([i[in_both], j[in_both]])
            if retained_pairs is not None:
                check(np.array_equal(retained_pairs, pairs), "C3 changed groups among retained members")
            retained_pairs = pairs
        cohorts = {}
        for name, mask in (("retained", in_both), (change+"_retained", retained[i] ^ retained[j]),
                           (change+"_both", ~(retained[i] | retained[j])), (change+"_all", ~in_both)):
            cohorts[name] = edge_stats(graph, i[mask], j[mask])
        # Keep the graph index of each edge so support, signs and weights can be traced to the NPZ.
        np.savez_compressed(out/(key+"_edges.npz"), nodes=nodes, left=i, right=j, retained=retained,
                            supported=graph["mask"][i, j])
        valid = graph["mask"][i, j]
        endpoints = np.r_[nodes[i[valid]], nodes[j[valid]]]
        count = np.bincount(endpoints, minlength=1406)
        weights = np.tile(graph["negative_rate"][i[valid], j[valid]], 2)
        total = np.bincount(endpoints, weights=weights, minlength=1406)
        rate[key] = np.divide(total, count, out=np.full(1406, np.nan), where=count > 0)
        rate[key+"_pairs"] = count
        controls = []
        for seed in SEEDS:
            random, movable = permute(labels, flow[shared], seed)
            controls.append(dict(seed=seed, movable=movable, **group_score(graph, shared, random)))
        changed = shared[~retained[np.searchsorted(nodes, shared)]]
        members[key] = dict(roads=shared, changed=changed, unsupported=shared[count[shared] == 0],
                            changed_without_support=changed[count[changed] == 0],
                            actual=group_score(graph, shared, labels), cohorts=cohorts, reference=controls)
    np.savez_compressed(out/"roads.npz", **rate)
    write(out/"review.json", members)
    return dict(B=train["hashes"]["B"], loss=loss, population=len(nodes), retained=int(retained.sum()),
                reference="same C1 snapshots, windows and three common templates",
                groups={k: v["actual"] for k, v in members.items()})


def response(study, out):
    cf = Counterfactual(study)
    rows = study.training()["A"]
    normal, off = cf.bounded(lambda: (cf.windows(rows)[0], cf.windows(rows, gate=True)[0]))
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
    return dict(A=digest(rows), conditions=["unaltered", "gate=1"], columns=values.shape[1], probe_batch=cf.top)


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


def offline_graph(study, loss, out):
    graph = graph_data(study, "B", loss)
    result = {name: group_score(graph, np.asarray(row["shared"]), np.asarray(row["labels"]))
              for name, row in read(study.part("C1", "offline")/"schemes.json").items()}
    write(out/"scores.json", result)
    return dict(loss=loss, B=study.training()["hashes"]["B"], schemes=len(result))


def joint(study, out):
    cf = Counterfactual(study)
    train = study.training()
    mappings = {}
    for name, row in read(study.part("C1", "offline")/"schemes.json").items():
        ids, labels = map(np.asarray, (row["shared"], row["labels"]))
        if name == "original_ST":
            # This reference can have four or five groups instead of the three balanced slots.
            mapping = np.full(1406, -1, dtype=int)
            mapping[ids] = M+labels
            mappings[name] = mapping
        else:
            mappings[name] = slots(ids, labels)
    result = cf.compare_joint(train["B"], mappings, out)
    write(out/"scores.json", result)
    return dict(B=train["hashes"]["B"], schemes=len(result), probe_batch=cf.top)
