"""All contrasts share the complete aligned point set, including zero-flow roads."""
import numpy as np

from analysis.mstt_temporal_mix_e_stage2_audit.metrics import metrics, numbers
from . import ARMS, GROUPS, ROLES, SPLITS, check, csv_table, digest, read, write

STEPS = (("C750","C0"), ("C1078","C750"), ("E","C1078"))
PAIRS = tuple((a,"E") for a in ARMS) + (("NTR","NR"), ("NR","B"), ("NTR","B"), ("NR","D"),
        ("NTR","D"), *STEPS, ("C1078","C0"), ("E","C0"))
AXES = ("all", "band", "observed", "cross", "peak", "date", "day_type", "road")


def segments(values, groups, folder):
    bands, flow, ids = (np.asarray(groups[k]) for k in ("band", "means", "roads"))
    errors = {a:v["final_road"][:, :, 0] for a,v in values.items()}
    count = values["E"]["final_road"][:, :, 4]
    network = count.sum(1)
    check(np.all(count == count[:, :1]), "uniform road exposure")
    rows, coverage, marginal, hybrid = [], [], [], []
    for a, v in values.items():
        for b in range(4):
            sums = v["final_band"][:, b]
            rows.append(dict(model=a, band=b, roads=int((bands == b).sum()), points=int(sums[:,4].sum()),
                             train_flow=flow[bands == b].sum()/flow.sum(), **numbers(metrics(sums).mean(0))))
        for b, n in ((1,750), (2,1078)):
            mask = bands <= b
            coverage.append(dict(model=a, roads=n, train_flow=flow[mask].sum()/flow.sum(),
                                 error=(errors[a][:,mask].sum(1)/errors[a].sum(1)).mean()))
    for j,(a,b) in enumerate(STEPS, 1):
        delta = errors[a]-errors[b]
        for label, mask in (("new",bands==j), ("prior",bands<j), ("remaining",bands>j)):
            n = int(mask.sum())
            marginal.append(dict(pair=a+b, group=label, roads=n, points=int(count[:,mask].sum()),
                contribution=(delta[:,mask].sum(1)/network).mean() if n else None,
                delta=(delta[:,mask].sum(1)/count[:,mask].sum(1)).mean() if n else None))
    for a, boundary in (("C750",1), ("C1078",2)):
        mix = np.where(bands <= boundary, errors["E"], errors["C0"])
        for b in (-1, 0, 1, 2, 3):
            mask = bands == b if b >= 0 else bands >= 0
            support = count[:,mask].sum(1)
            actual = errors[a][:,mask].sum(1)
            proxy = mix[:,mask].sum(1)
            hybrid.append(dict(model=a, band=b, estimate=(proxy/support).mean(), actual=(actual/support).mean(),
                gap=((actual-proxy)/support).mean(), contribution=((actual-proxy)/network).mean()))
    roads = []
    for a,b in PAIRS:
        d = ((errors[a]-errors[b])/network[:,None]).mean(0)
        for j in range(4):
            selected = np.flatnonzero(bands == j)
            order = selected[np.argsort(d[selected], kind="stable")]
            roads.append(dict(pair=a+b, band=j, improved=(d[selected]<0).mean(), worse=(d[selected]>0).mean(),
                best=ids[order[0]], best_contribution=d[order[0]], worst=ids[order[-1]], worst_contribution=d[order[-1]]))
    result = dict(bands=rows, coverage=coverage, restoration=marginal, hybrid=hybrid, roads=roads)
    for name, table in result.items():
        csv_table(folder/(name+".csv"), table)
    return result


def compare_results(study, root, summaries):
    groups = read(study.prep(study.freq)/"groups.json")
    records = {}
    for role in ROLES:
        for split in SPLITS:
            name = role+"/"+split
            aligned = {a: summaries[a][name] for a in GROUPS}
            check(len({digest(v["identity"]) for v in aligned.values()}) == 1, "unpaired keys, observations or truth")
            paths = {a: study.part("score", a)/name for a in GROUPS}
            axes = read(paths["E"]/"axes.json")
            check(all(read(p/"axes.json") == axes for p in paths.values()), name)
            values = {}
            for a, path in paths.items():
                with np.load(path/"moments.npz") as src:
                    values[a] = {key: src[key][:,:,0] for key in src.files}
            effects, slices, strata = {}, [], []
            seeds = {a: np.asarray(aligned[a]["final"]["seeds"]) for a in GROUPS}
            for axis in AXES:
                key = "final_"+axis
                for a in GROUPS:
                    for i, label in enumerate(axes[axis]):
                        totals = values[a][key][:,i]
                        strata.append(dict(model=a, axis=axis, group=label, points=int(totals[:,4].sum()),
                            support=int((totals[:,4]>0).sum()), **numbers(metrics(totals).mean(0))))
            for a,b in PAIRS:
                pair = a+b
                dif = seeds[a]-seeds[b]
                effects[pair] = dict(delta=dif.mean(), sd=dif.std(ddof=1), seeds=dif,
                                     relative=(dif/seeds[b]).mean() if seeds[b].min() > 0 else None)
                for kind in ("final", "raw"):
                    for axis in AXES:
                        key = kind+"_"+axis
                        count = values[b][key][...,4]
                        check(np.array_equal(count, values[a][key][...,4]), key)
                        delta = values[a][key][...,0]-values[b][key][...,0]
                        sizes = count.sum(1, keepdims=True)
                        contribution = delta/sizes
                        per_point = np.divide(delta, count, out=np.full_like(delta, np.nan), where=count > 0)
                        if axis == "all":
                            total = contribution[:,0]
                            if kind == "final":
                                check(np.allclose(total, dif, atol=1e-9, rtol=0), pair)
                        check(np.allclose(contribution.sum(1), total, atol=1e-9, rtol=0), (pair, axis))
                        part = []
                        for i,group in enumerate(axes[axis]):
                            part.append(dict(output=kind, pair=a+"−"+b, axis=axis, group=group,
                                count=int(count[:,i].sum()), share=float((count/sizes)[:,i].mean()),
                                delta=float(per_point[:,i].mean()) if count[:,i].min() else None,
                                contribution=float(contribution[:,i].mean())))
                        slices.extend(part)
                        if kind == "final" and axis != "road":
                            effects[pair][axis] = part
            check(np.allclose(sum(effects[a+b]["seeds"] for a,b in STEPS), effects["EC0"]["seeds"],
                              atol=1e-10, rtol=0), "three-step additivity")
            effects["segments"] = segments(values, groups, root/name)
            records[name] = effects
            csv_table(root/name/"contributions.csv", slices)
            csv_table(root/name/"strata.csv", strata)
    write(root/"effects.json", records)
