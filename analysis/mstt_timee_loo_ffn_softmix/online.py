"""Read the epoch files in order. Use sums over eligible decisions, including the final short batch."""
from collections import Counter

import numpy as np

from MSTT.softmix_evidence import GROUPS, COUNTS
from .common import arrays, read, require, rows, table, write


def ratio(a, b):
    return a/b if b else None


def online(directory, out):
    root = directory / "monitoring/softmix_v2"
    meta = read(root / "manifest.json")
    windows = list(rows(out / "train_windows.csv"))
    slots = np.array([int(r["target_slot"]) for r in windows])
    usage, learning, streak, qc = [], [], Counter(), []
    for epoch in range(1, 101):
        d = arrays(root / f"online/epoch_{epoch:03d}.npz")
        n = d["n"].sum(0)
        require(np.array_equal(slots[d["sample_index"]], d["target_slot"]) and
                np.array_equal(n.sum(0), (1406-COUNTS)*len(slots)) and not d["qc"][..., :5].any(),
                f"training coverage {epoch}")
        qc.append(dict(epoch=epoch, batches=len(d["step_index"]), decisions=int(n.sum()//3),
                       eligible=int(n.sum()), tokens=int(n.sum()*12), max_error=float(d["qc"][..., 5].max())))
        for cls in range(-1, 4):
            selected = slice(None) if cls < 0 else [cls]
            cells = d["cell"][:, selected].sum((0, 1))
            hist = d["hist"][:, selected].sum((0, 1))
            decisions, peak, ties, effective = d["decision"][:, selected].sum((0, 1))
            for e, count in enumerate(n[selected].sum(0)):
                mass, square, entropy, votes, zero, gt95, gt99 = cells[e]
                row = dict(epoch=epoch, cls=cls, expert=e, allowed=bool(count), N=count, M=mass, decisions=decisions,
                           effective=effective/decisions, max_mean=peak/decisions, ties=ties,
                           undefined="masked" if not count else "zero_mass" if not square else "")
                if count:
                    rel = 3*mass/count
                    streak[cls, e] = streak[cls, e]+1 if rel < .15 else 0
                    row.update(mean=mass/count, R=rel, share=mass/cells[:, 0].sum(), ESS=ratio(mass**2, square),
                               ESS_fraction=ratio(mass**2, square*count), entropy=entropy/count, top1=votes/count,
                               zeros=zero/count, gt95=gt95/count, gt99=gt99/count, low_streak=streak[cls, e],
                               **{f"lt{bound}": hist[e, :i].sum()/count for i, bound in enumerate(("001","01","05"), 1)})
                usage.append(row)
        steps, updates = [], []
        for j, name in enumerate(GROUPS):
            flags = d["status"][:, j]
            sampled = d["sampled"]
            grad = d["gradient"][:, j]
            delta = d["change"][:, j, 1]
            before = d["change"][:, j, 0]
            for i in d["step_index"]:
                common = {k: d[k][i] for k in ("step_index", "global_step", "batch_size", "lr", "skipped", "sampled")}
                common.update(epoch=epoch, group=name)
                steps.append(dict(**common, status=meta["status"][flags[i]], missing=int(d["missing"][i, j]),
                                  gradient=grad[i] if np.isfinite(grad[i]) else None,
                                  global_norm=d["global_norm"][i], clip=d["clip_scale"][i]))
                if sampled[i]:
                    updates.append(dict(**common, before=before[i], delta=delta[i], relative=ratio(delta[i], before[i])))
            good = np.isfinite(grad)
            learning.append(dict(epoch=epoch, group=name, steps=len(grad), sampled=sampled.sum(),
                                 lr=d["lr"].mean(), grad_mean=grad[good].mean() if good.any() else None,
                                 clip_rate=(d["clip_scale"] < 1).mean(), skipped=d["skipped"].sum(),
                                 update_mean=delta[sampled].mean() if sampled.any() else None,
                                 relative=ratio(delta[sampled].sum(), before[sampled].sum()),
                                 **{key+"_rate": (flags == k).mean() for k, key in enumerate(meta["status"])}))
        table(out / f"online/steps_{epoch:03d}.csv", steps)
        table(out / f"online/updates_{epoch:03d}.csv", updates)
    table(out / "usage.csv", usage)
    table(out / "learning.csv", learning)
    cross = list(rows(directory / "monitoring/cross_class_expert_gradient_matrix.csv"))
    table(out / "structural.csv", cross)
    write(out / "training_qc.json", dict(epochs=qc, snapshots=sum(k.endswith(".pt") for k in meta["files"]),
          structural_cells=len(cross), allowed_zero=sum(r["allowed"] == r["numeric_zero"] == "True" for r in cross),
          forbidden_nonzero=sum(r["allowed"] == "False" and float(r["grad_l2"] or 0) != 0 for r in cross)))
