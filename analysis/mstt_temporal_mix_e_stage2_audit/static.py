"""Two product-measure ANOVAs, position geometry and same-index representation comparisons."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist, pdist
import sklearn
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from MSTT.class_time_data import AUDITED_SKLEARN, CLUSTER_SEEDS, require
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.clustering import _fit_draw, prepare_matrix
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import renumber_by_min_index
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.consensus import (
    _average_linkage, _coassociation, _validate_coassociation,
)

from .common import MAIN, LOSS, WEIGHTS, check, csv_table, package_key, read, roles, sha
from .dynamics import evidence
from .model import restore


def ratio(a, b):
    return float(a / b) if b > 0 else None


def cka(x, y):
    x, y = (a - a.mean(0) for a in (x, y))
    return ratio(np.linalg.norm(x.T @ y)**2, np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y))


def spectrum(x, cap=None):
    s = np.linalg.svd(x, compute_uv=False)
    energy = s[s > 0] ** 2
    p = energy / energy.sum() if len(energy) else energy
    return dict(singular_values=s.tolist(), norm=np.linalg.norm(x), rms=np.sqrt(np.mean(x*x)),
                rank_cap=min(*x.shape, cap if cap is not None else x.shape[1]),
                effective_rank=np.exp(-np.dot(p, np.log(p))) if len(p) else None)


def temporal(x):
    # [..., 48, D] has two separate rings. TOD has a single 288-slot ring.
    if x.shape[-2] == 288:
        return dict(adjacent=np.linalg.norm(x - np.roll(x, 1, axis=-2), axis=-1).mean())
    rings = x.reshape(-1, 2, 24, x.shape[-1])
    return dict(adjacent=np.linalg.norm(rings - np.roll(rings, 1, axis=2), axis=-1).mean(),
                day_type_distance=np.linalg.norm(rings[:, 0] - rings[:, 1], axis=-1).mean())


def decompose(w, pc, pq):
    mu = np.einsum("i,j,ijd->d", pc, pq, w)
    s = np.einsum("j,ijd->id", pq, w)[:, None] - mu
    t = np.einsum("i,ijd->jd", pc, w)[None] - mu
    interaction = w - mu - s - t
    parts = dict(space=s, time=t, interaction=interaction)
    weight = pc[:, None, None] * pq[None, :, None]

    def inner(x, y):
        return float(np.sum(weight * x * y))

    energy = {k: inner(v, v) for k, v in parts.items()}
    centered = inner(w - mu, w - mu)
    residual = dict(
        reconstruction=np.max(np.abs(mu + sum(parts.values()) - w)),
        marginal=max(np.max(np.abs(np.einsum("i,ijd->jd", pc, v))) for v in (s, interaction)),
        time_marginal=max(np.max(np.abs(np.einsum("j,ijd->id", pq, v))) for v in (t, interaction)),
        cross=max(abs(inner(a, b)) for a, b in combinations(parts.values(), 2)),
        energy_residual=abs(centered - sum(energy.values())))
    check(abs(inner(w, w) - inner(mu, mu) - centered) < 1e-10, "ST mean energy closure")
    check(max(residual.values()) < 1e-10, residual)
    metrics = dict(**energy, centered=centered, mean_energy=inner(mu, mu), total=inner(w, w), **residual,
                   **{k + "_share": ratio(v, centered) for k, v in energy.items()})
    return dict(mu=mu, **parts), metrics


def st_analysis(out, result, name, w, train, width):
    size = len(w)
    require(w.shape, (len(train["pc"]), 48, width), "ST")
    for mode in WEIGHTS:
        pc, pq = ((np.full(size, 1/size), np.full(48, 1/48)) if mode == "uniform"
                  else (train["pc"], train["pq"]))
        parts, stats = decompose(w, pc, pq)
        tag = dict(snapshot=name, weight=mode)
        if name in (MAIN, LOSS):
            file = out / f"{name}_{mode}.npz"
            np.savez(file, **parts, pc=pc, pq=pq)
            stats["file_sha256"] = sha(file)
        result["st_decomposition"].append(dict(**tag, **stats, pc=pc.tolist(), pq=pq.tolist()))
        for key, x in dict(full=w, **parts).items():
            if key == "mu":
                continue
            extra = temporal(x) if x.shape[1] == 48 else {}
            if len(x) > 1:
                flat = x.reshape(len(x), -1)
                extra["class_distances"] = pdist(flat).tolist()
                extra["class_cosines"] = cosine_pairs(flat)
            cap = {"space": size-1, "time": 47, "interaction": (size-1)*47}.get(key)
            result["st_spectrum"].append(dict(**tag, component=key,
                                              **spectrum(x.reshape(-1, width), cap), **extra))


def cosine_pairs(x):
    norm = np.linalg.norm(x, axis=1)
    return [ratio(x[i] @ x[j], norm[i] * norm[j]) for i, j in combinations(range(len(x)), 2)]


def pe_analysis(result, name, x, init):
    require(x.shape, (12, 8), "PE")
    dist = cdist(x, x)
    norms = np.linalg.norm(x, axis=1)
    center = x - x.mean(0)
    result["pe_structure"].append(dict(
        snapshot=name, **spectrum(center), row_norms=norms.tolist(),
        displacement=None if init is None else np.linalg.norm(x-init, axis=1).tolist(),
        adjacent=dist.diagonal(1).tolist(), adjacent_mean=dist.diagonal(1).mean(),
        last_to_previous=dist[-1, :-1].mean(), all_pairs_mean=pdist(x).mean()))
    for i in range(12):
        for j in range(12):
            result["pe_pairs"].append(dict(snapshot=name, i=i, j=j, distance=dist[i, j],
                                           cosine=ratio(x[i] @ x[j], norms[i]*norms[j])))


def separation(x, labels):
    check(len(x) == len(labels) and np.isfinite(x).all(), "invalid separation inputs")
    if not len(x):
        return dict(within=None, between=None, total=None, within_share=None, explained_share=None,
                    reason="no_eligible_roads")

    def dispersion(group):
        # Averaging repeated floating-point rows can otherwise introduce spurious variance.
        if np.all(group == group[0]):
            return 0.0
        return np.square(group - group.mean(0)).sum()

    total = dispersion(x)
    within = sum(dispersion(x[labels == c]) for c in np.unique(labels))
    check(np.isfinite(total) and np.isfinite(within), "nonfinite dispersion")
    if within > total:
        check(np.isclose(within, total, rtol=1e-12, atol=0), "negative between-class dispersion")
        within = total
    reason = None
    if total == 0:
        reason = "single_road" if len(x) == 1 else "zero_total_dispersion"
    return dict(within=within, between=total-within, total=total, within_share=ratio(within, total),
                explained_share=ratio(total-within, total), reason=reason)


def recluster(x, job, labels, out):
    require(sklearn.__version__, AUDITED_SKLEARN, "consensus sklearn")
    matrix, info = prepare_matrix(x, job["preprocess"])
    draws = []
    for seed in CLUSTER_SEEDS:
        row = _fit_draw(matrix, job["k"], seed)
        check(row["status"] == "ok", row.get("reason"))
        draws.append(row["labels"])
    co = _coassociation(np.stack(draws))
    _validate_coassociation(co)
    distance = np.maximum(1-co, 0)
    np.fill_diagonal(distance, 0)
    new = renumber_by_min_index(_average_linkage(np.ascontiguousarray((distance + distance.T)*.5), job["k"]))
    np.save(out / "diagnostic_consensus.npy", new)
    return dict(ari=adjusted_rand_score(labels, new), nmi=normalized_mutual_info_score(labels, new),
                draws=len(draws), **info, **separation(x, new))


def compare(tables, labels, job, out, result, curves, mean, days, references):
    check(np.isfinite(curves).all() and (curves >= 0).all(), "invalid training inflow curves")
    norm = curves.mean(1, keepdims=True)
    shape = np.divide(curves, norm, out=np.zeros_like(curves), where=norm > 0)
    check(np.isfinite(norm).all() and np.isfinite(shape).all(), "nonfinite normalized inflow curves")
    for c in range(job["k"]):
        members = labels == c
        for kind in np.flatnonzero(days):
            active = members & (norm[kind, 0] > 0)
            raw = curves[kind][:, members].mean(1)
            profile = shape[kind][:, active].mean(1) if active.any() else [None]*288
            for slot in range(288):
                result["class_curves"].append(dict(class_id=c, day_type=kind, slot=slot,
                    roads=members.sum(), zero_roads=(members & ~active).sum(), raw=raw[slot], normalized=profile[slot]))
    refs = {}
    for ref, directory in references.items():
        path = directory / f"{MAIN}.npz"
        if path.exists() and (path.parent / "done.json").exists():
            with np.load(path) as data:
                refs[ref] = dict(data)
    records = result["representation_comparison"]
    for name, arr in {**refs, **tables}.items():
        records.append(dict(snapshot=name, table="nid", reference="fixed_classes",
                            **separation(arr["nid"], labels)))
    for name, arr in tables.items():
        for ref, base in refs.items():
            if name != MAIN and job.get("fixed_labels_only"):
                with np.load(references[ref] / f"{name}.npz") as src:
                    base = dict(src)
            for key in base:
                if key not in arr:
                    continue
                x, y = arr[key], base[key]
                records.append(dict(snapshot=name, table=key, reference=ref,
                                    cka=cka(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]))))
        for mode in WEIGHTS:
            with np.load(out / f"{name}_{mode}.npz") as comp:
                t = comp["time"][0]
                for key, aligned in (("jointhour", arr.get("jointhour")),
                                     ("tod_hour", np.tile(arr["tod"].reshape(24, 12, 8).mean(1), (2, 1))),
                                     ("nid", arr["nid"])):
                    if aligned is None:
                        continue
                    shared = comp["space"][labels, 0] if key == "nid" else t
                    records.append(dict(snapshot=name, table=key, reference="st_" + mode, cka=cka(aligned, shared)))
    if not job.get("fixed_labels_only"):
        records.append(dict(snapshot=MAIN, table="nid", reference="diagnostic_consensus",
                            **recluster(tables[MAIN]["nid"], job, labels, out)))
    records.append(dict(snapshot="train", table="inflow_scale", reference="fixed_classes",
                        **separation(mean[:, None], labels)))
    for kind in np.flatnonzero(days):
        active = norm[kind, 0] > 0
        active_labels = labels[active]
        eligible = int(active.sum())
        excluded = int((~active).sum())
        counts = np.bincount(active_labels, minlength=job["k"])
        zeros = np.bincount(labels[~active], minlength=job["k"])
        check(eligible + excluded == len(labels) == 1406 and len(counts) == len(zeros) == job["k"]
              and counts.sum() == eligible and zeros.sum() == excluded, "inflow shape support mismatch")
        records.append(dict(snapshot="train", table="inflow_shape", reference="fixed_classes",
                            day_type=("work", "rest")[kind], eligible_roads=eligible,
                            excluded_zero_roads=excluded, total_roads=len(labels),
                            class_eligible_counts=counts.tolist(), class_zero_counts=zeros.tolist(),
                            nonempty_eligible_classes=int(np.count_nonzero(counts)),
                            **separation(shape[kind][:, active].T, active_labels)))


def analyze(audit, key, out, references):
    job = audit.sources[key]
    data = read(audit.prep(job["frequency"]) / "data.json")
    result = defaultdict(list)
    tables = {}
    state_hashes = {}
    with np.load(audit.cache / "traffic.npz") as traffic:
        mean, curves, days = (traffic[k] for k in ("mean", "curves", "days"))
    for role in roles(job):
        run, model, parameters, counts = restore(audit, key, role, "cpu")
        if getattr(audit, "dual", False):
            from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import array_sha256
            from .common import digest
            state_hashes[role] = digest({n: array_sha256(t.detach().cpu().numpy())
                                         for n, t in model.state_dict().items()})
            counts["state_sha256"] = state_hashes[role]
            if role == LOSS and read(audit.run(key)/"checkpoint_comparison.json")["same_epoch"]:
                require(state_hashes[role], state_hashes[MAIN], "same-epoch state equality")
        result["parameter_counts"].append(counts)
        arrays = {k: v.detach().numpy().astype(float) for k, v in parameters.items()}
        np.savez(out / f"{role}.npz", **arrays)
        tables[role] = arrays
        for name, x in arrays.items():
            flat = x.reshape(-1, x.shape[-1])
            extra = {}
            if name == "nid":
                norms = np.linalg.norm(x, axis=1)
                extra = dict(scale_cka=cka(x, mean[:, None]), curve_cka=cka(x, curves.reshape(-1, 1406).T),
                             norm_scale_corr=np.corrcoef(norms, mean)[0, 1] if norms.std()*mean.std() else None)
                for i, value in enumerate(norms):
                    result["nid_roads"].append(dict(role=role, node_index=i, road_id=run.graph_info["node_ids"][i],
                                                    norm=value, train_inflow=mean[i], zero=mean[i] == 0))
            if name in ("tod", "jointhour"):
                extra = temporal(x)
                extra["lag_distances"] = [np.linalg.norm(x - np.roll(x, k, axis=0), axis=1).mean()
                                          for k in range(1, 145)] if name == "tod" else pdist(x).tolist()
            stats = spectrum(flat)
            if job.get("source_id"):
                stats = spectrum(flat-flat.mean(0))
                rank = stats["effective_rank"]
                stats.update(shape=list(x.shape), parameters=x.size, norm=np.linalg.norm(x),
                             rms=np.sqrt(np.mean(x*x)), effective_rank_fraction=rank/x.shape[-1] if rank else None)
            result["representation_spectrum"].append(dict(role=role, table=name, **stats, **extra))
    summary = dict(parameters=result["parameter_counts"])
    initial = {}
    if job.get("time_init_sha256"):
        path = audit.run(key) / "time_tables_init.npz"
        require(sha(path), job["time_init_sha256"], "time table initialization")
        with np.load(path) as src:
            initial.update({k: src[k].astype(float) for k in tables[MAIN] if k in ("tod", "jointhour")})
    if package_key(job):
        summary["train_days"] = dict(work=int(days[0]), rest=int(days[1]))
        labels = run.class_time_ids
        snapshots, train, logs = evidence(audit.run(key), out, labels, data, job, tables)
        summary.update(logs)
        for name, arr in {**snapshots, **tables}.items():
            st_analysis(out, result, name, arr["st"], train, run.config["class_time_dim"])
            pe_analysis(result, name, arr["pe"], snapshots.get("init", {}).get("pe"))
        if "init" in snapshots:
            init = snapshots["init"]["nid"]
            for role, arr in tables.items():
                result["representation_comparison"].append(dict(snapshot=role, table="nid", reference="init",
                    cka=cka(arr["nid"], init), displacement=np.linalg.norm(arr["nid"]-init)))
        initial.update(snapshots.get("init", {}))
        compare(tables, labels, job, out, result, curves, mean, days, references)
    if getattr(audit, "d80", False) and job["kind"] == "stage2_96":
        from analysis.mstt_temporal_mix_e_stage2_w112_audit.compare import original_rows

        leaf = job["package_key"]
        historical = read(audit.prior.report/"manifest.json")
        require(historical["sources"][leaf]["checkpoints"], job["checkpoints"], "D96 roles")
        verified = historical["verified"]["static/"+leaf]
        require(verified["status"], "done", "historical static shard")
        prior = original_rows(audit.prior.report, leaf, "st_decomposition.csv", verified["files"])
        by_snapshot = {(r["snapshot"], r["weight"]): r for r in prior}
        for row in result["st_decomposition"]:
            if row["snapshot"] not in (MAIN, LOSS):
                continue
            original = by_snapshot[row["snapshot"], row["weight"]]
            for field in ("space", "time", "interaction", "mean_energy", "total"):
                check(np.isclose(row[field], float(original[field]), atol=1e-10, rtol=1e-8), field)
            result["historical_st"].append(original)
        summary["prior_st_sha256"] = verified["files"]["st_decomposition.csv"]
    if job.get("source_id"):
        for row in result["representation_spectrum"]:
            name = row["table"]
            init = initial.get(name)
            if init is not None:
                final = tables[row["role"]][name]
                require(init.shape, final.shape, name)
                delta = final - init
                row.update(displacement=np.linalg.norm(delta), displacement_rms=np.sqrt(np.mean(delta**2)))
    if getattr(audit, "dual", False):
        from analysis.mstt_temporal_mix_e_rep_audit.geometry import extend
        selected = dict(tables)
        if getattr(audit, "d80", False) and package_key(job) and "epoch_099" in snapshots:
            selected["epoch_099"] = snapshots["epoch_099"]
        extend(audit, key, out, result, initial, selected, run.class_time_ids)
    for name, records in result.items():
        csv_table(out / f"{name}.csv", records)
    return summary
