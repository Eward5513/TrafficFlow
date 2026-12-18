"""Descriptive geometry on aligned roads and all history slots, with explicit support."""
import json
import numpy as np
from scipy.spatial.distance import pdist

from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, check, read, rows
from analysis.mstt_temporal_mix_e_stage2_audit.static import cka, decompose, ratio, spectrum


def describe(result, snapshot, name, table, initial):
    x = table.reshape(-1, table.shape[-1])
    norm = np.linalg.norm(x, axis=1)
    nonzero = x[norm > 0]
    cosine = 1-pdist(nonzero, "cosine") if len(nonzero) > 1 else np.array([])
    s = spectrum(x)
    energy = np.square(s["singular_values"])
    before = initial.get(name)
    result["table_geometry"].append(dict(
        snapshot=snapshot, table=name, shape=list(table.shape), element_mean=x.mean(), std=x.std(),
        minimum=x.min(), maximum=x.max(), row_norms=norm, column_norms=np.linalg.norm(x, axis=0),
        zero_rows=int((norm == 0).sum()), cosine_mean=cosine.mean() if len(cosine) else None,
        cosine_std=cosine.std() if len(cosine) else None,
        cumulative_energy=np.cumsum(energy)/energy.sum() if energy.sum() else None,
        delta_l2=np.linalg.norm(before-table) if before is not None else None, **s))


def cumulative(spec):
    energy = np.square(spec["singular_values"])
    return np.cumsum(energy) / energy.sum() if energy.sum() else None


def static_energy(result, snapshot, arrays, train, slots):
    # All roads occur at every step. PE therefore also has uniform training support.
    for mode in ("uniform", "train_product"):
        stats = []
        for name, table in arrays.items():
            x = table.reshape(-1, table.shape[-1])
            p = np.full(len(x), 1 / len(x))
            if mode == "train_product":
                if name == "st":
                    p = np.outer(train["pc"], train["pq"]).ravel()
                elif name == "tod":
                    p = slots / slots.sum()
                elif name == "jointhour":
                    p = np.array(train["pq"])
            check(len(p) == len(x) and np.isclose(p.sum(), 1), name)
            mean = p @ x
            energy = p @ np.square(x).sum(axis=1)
            centered = (x - mean) * np.sqrt(p[:, None])
            if mode == "uniform":
                centered *= np.sqrt(len(x))  # ordinary centered singular values
            spec = spectrum(centered, int(np.count_nonzero(p))-1)
            stats.append(dict(snapshot=snapshot, weight=mode, table=name, width=x.shape[1],
                              vector_mean=mean, element_mean=mean.mean(), mean_squared_norm=energy,
                              table_rms=np.sqrt(energy / x.shape[1]), support=p,
                              cumulative_energy=cumulative(spec), **spec))
        denominator = sum(row["mean_squared_norm"] for row in stats)
        for row in stats:
            result["static_energy"].append(dict(row, denominator=denominator,
                share=ratio(row["mean_squared_norm"], denominator)))


def extend(study, key, out, result, initial, tables, labels):
    freq = study.sources[key]["frequency"]
    counts = np.zeros(48, dtype=np.int64)
    slots = np.zeros(288, dtype=np.int64)
    for record in rows(study.prep(freq)/"index.csv"):
        if record["split"] == "train":
            slots += np.bincount(json.loads(record["slots"]), minlength=288)
        if record["split"] == "validation":
            counts += np.bincount(json.loads(record["q"]), minlength=48)
    if labels is not None:
        train = read(out/"weights.json")
        sizes = np.bincount(labels)
        check(np.array_equal(sizes, train["class_sizes"]), "class support")
    for snapshot, arrays in {"init": initial, **tables}.items():
        for name, table in arrays.items():
            describe(result, snapshot, name, table, initial)
        if "st" not in arrays:
            continue
        st = arrays["st"]
        if study.d80 and set(arrays) == set(tables[MAIN]):
            static_energy(result, snapshot, arrays, train, slots)
        for mode, pc, pq in (
            ("uniform", np.full(len(st), 1/len(st)), np.full(48, 1/48)),
            ("train_product", np.array(train["pc"]), np.array(train["pq"])),
            ("validation_product", sizes/sizes.sum(), counts/counts.sum()),
        ):
            parts, stats = decompose(st, pc, pq)
            weights = pc[:, None] * pq[None, :]
            if mode == "validation_product":
                result["st_decomposition"].append(dict(snapshot=snapshot, weight=mode, **stats,
                                                        pc=pc, pq=pq, q_hits=counts))
            for component, v in parts.items():
                full = np.broadcast_to(v, st.shape)
                grid = np.square(full).sum(-1)
                energy = np.sum(weights*grid)
                weighted = (full*np.sqrt(weights[..., None])).reshape(-1, st.shape[-1])
                spec = spectrum(weighted)
                if study.d80:
                    spec["cumulative_energy"] = cumulative(spec)
                result["component_energy"].append(dict(
                    snapshot=snapshot, weight=mode, component=component, energy=energy,
                    total_share=ratio(energy, stats["total"]), cell_squared_norm=grid,
                    support_weights=weights, unsupported_q=np.flatnonzero(pq == 0),
                    **spec))
            # Every road is present at every history step. Repetition is exact here.
            if "nid" in arrays:
                result["alignment"].append(dict(snapshot=snapshot, weight=mode,
                    space_nid_road_cka=cka(parts["space"][labels, 0], arrays["nid"])))
            for name in ("tod", "jointhour"):
                if name not in arrays:
                    continue
                x = arrays[name]
                if name == "tod":
                    x = np.tile(x.reshape(24, 12, 8).mean(1), (2, 1))
                y = parts["time"][0]
                a, b = [(z - pq @ z)*np.sqrt(pq[:, None]) for z in (x, y)]
                result["alignment"].append(dict(snapshot=snapshot, weight=mode, table=name,
                    time_cka=ratio(np.linalg.norm(a.T@b)**2, np.linalg.norm(a.T@a)*np.linalg.norm(b.T@b))))
        for c, curve in enumerate(st):
            for q, x in enumerate(curve):
                result["st_trajectory"].append(dict(
                    snapshot=snapshot, class_id=c, day_type=q//24, hour=q%24, value=x,
                    class_mean=curve.mean(0), distance_next=np.linalg.norm(curve[(q+1)%48]-x),
                    switches_type=q in (23, 47), work_rest=np.linalg.norm(curve[q%24]-curve[q%24+24]),
                    train_hits=train["q_hits"][q]*int(sizes[c]), validation_hits=counts[q]*sizes[c]))
