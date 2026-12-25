"""One paired day in physical FP64. Arrays use state × (slot, road) in original order."""
import hashlib

import numpy as np

from experiment_archive import require
from . import ARMS, BASES, BOUNDS, N, STATES

PAIRS = 276 * 1406
TOL = 1e-9
LEVELS = (.95, .99)
STRATA = {"delta": ("+", "-", "0"), "sign": ("++", "--", "opposite", "zero"),
          "x": ("0", ">0"), "truth": ("0", "1–4", "5–19", "≥20")}
DIRECTION = ("toward", "hit", "cross+", "cross=", "cross-", "reverse", "correct", "still")
FIELDS = (*STATES, "M", "four", "I2", "O2", "N02", "N12", "M2", "mse")
MAIN = ("I", "O", "four", "mse", "M", "O2", "M2", "N0", "N1", "r")
CELLS = tuple(a+b for a in "+=-" for b in "+=-")


def residual(p):
    return p[3]-p[2]-p[0]+p[1]


def gap(p):
    return (p[3].reshape(277, 1406)[:-1]-p[2].reshape(277, 1406)[1:]).ravel()


def digest(*arrays):
    h = hashlib.sha256()
    for v in arrays:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()


def fingerprints(p, u, y):
    # Every state's paired absolute and squared error differences vs U. Any other
    # contrast can be replayed from the same exact endpoints, without summing deltas.
    e, ref = p-y, u-y
    return dict(output=digest(p), abs_gain=digest(abs(ref)-abs(e)), square_gain=digest(ref*ref-e*e))


def bases(u, calibrated, delta):
    ki = u.copy()
    ki[0] = calibrated
    kio = ki.copy()
    kio[1] += delta
    return dict(U=u, KI=ki, KIO=kio)


def limits(x):
    one = np.zeros_like(x)
    one[0] = x[0]
    return {"-Z": np.zeros_like(x), "-X1": one, "-X4": x}


def lift(p, lower):
    b = np.maximum(p, lower)
    d = b-p
    rho = residual(d)
    final = b.copy()
    final[2] += np.maximum(rho, 0.)
    final[3] += np.maximum(-rho, 0.)
    return b, d, rho, final


def readback(path, hashes):
    """Independent decoder. Check saved sparse displacements, compensation and every reconstructed bit."""
    with np.load(path/"points.npz", allow_pickle=False) as data:
        u, h, x, y, ik, delta = (data[k] for k in ("U", "H", "X", "y", "F", "delta"))
        require(digest(u, h, x, y, ik, delta) == hashes["inputs"] and np.array_equal(ik-u[0], delta), path)
        for a in BASES:
            p = u.copy()
            if a != "U":
                p[0] = ik
            if a == "KIO":
                p[1] = u[1]+delta
            require(fingerprints(p, u, y) == hashes[a], (path, a))
            for b, l in limits(x).items():
                name = a+b
                d = np.zeros_like(u)
                d.ravel()[data[name+"_at"]] = data[name+"_d"]
                raised = np.maximum(l, p)
                require(np.array_equal(d, raised-p) and fingerprints(raised, u, y) == hashes[name+".b"], name)
                r = np.zeros(N)
                r[data[name+"_where"]] = data[name+"_rho"]
                require(np.array_equal(r, d[3]-d[2]-d[0]+d[1]), name)
                raised[2, r > 0] += r[r > 0]
                raised[3, r < 0] -= r[r < 0]
                require(fingerprints(raised, u, y) == hashes[name], (path, name))


def errors(e):
    abs_e = abs(e)
    sq = e*e
    m = (e[0]+e[1])/2
    return dict(zip(FIELDS, (*abs_e, abs(m), abs_e.mean(0), *sq, m*m, sq.mean(0))))


def partition(delta, e, x, y):
    i, o = e[:2]
    return dict(delta=np.select([delta > 0, delta < 0], [0, 1], 2),
                sign=np.select([(i > 0) & (o > 0), (i < 0) & (o < 0),
                                (i == 0) | (o == 0)], [0, 1, 3], 2),
                x=(x[0] > 0).astype(int), truth=np.searchsorted([0, 4, 19], y[0]))


class Day:
    def __init__(self, key, info, arrays):
        self.key, self.edges = key, info["edges"]
        self.sums, self.tails, self.qc, self.cases, self.hashes = {}, {}, {}, {}, {}
        self.arrays = arrays
        self.u, self.h, self.x, self.y, self.ik = (arrays[k] for k in ("U", "H", "X", "y", "F"))
        require(all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values()), key)
        for k in ("X", "y"):
            a = arrays[k]
            require(a.shape == (4, N) and (a >= 0).all() and np.array_equal(a, np.rint(a)), (key, k))
            self.sums[k+".residual"] = int(np.count_nonzero(residual(a)))
            for j, st in enumerate(STATES):
                self.sums[k+".total."+st] = float(a[j].sum())
        self.check("truth", residual(self.y), 0)
        self.check("F_V", self.ik-arrays.pop("V"), 0)
        t, h, cell = self.u[0], self.h[0], info["cell"]
        replay = t+cell["alpha"]*(h-t)+cell["beta"]*(self.x[0]-(1-info["c"])*h)
        self.check("replay", replay-self.ik)
        self.delta = arrays["delta"] = self.ik-t
        self.hashes["inputs"] = digest(self.u, self.h, self.x, self.y, self.ik, self.delta)
        self.base = bases(self.u, self.ik, self.delta)
        self.lower = limits(self.x)
        self.truth_gap = gap(self.y)
        self.groups = partition(self.delta, self.u-self.y, self.x, self.y)

    def point(self, i):
        return dict(key=self.key, slot=11+i//1406, road=self.edges[i % 1406], index=i)

    def check(self, name, v, atol=TOL, scale=None):
        a = np.abs(v)
        if a.ndim == 2:
            a = a.max(0)
        i = int(a.argmax())
        tolerance = atol if scale is None else atol+2e-13*scale
        bad = int(np.count_nonzero(~(a <= tolerance)))
        entry = dict(max=float(a[i]), over=bad, atol=atol, **self.point(i))
        self.qc[name] = entry
        require(not bad, (name, entry))

    def sample(self, name, values, mask=None):
        if mask is not None and not mask.any():
            return
        i = int((values if mask is None else np.where(mask, values, -np.inf)).argmax())
        row = dict(**self.point(i), value=float(values[i]), delta=float(self.delta[i]),
                   y=self.y[:, i].tolist(), X=self.x[:, i].tolist(), H=self.h[:, i].tolist(), outputs={})
        for a, p in self.base.items():
            row["outputs"][a] = dict(p=p[:, i].tolist(), r=float(residual(p[:, i])))
            for col, lower in self.lower.items():
                b, d, rho, q = lift(p[:, i], lower[:, i])
                row["outputs"][a+col] = dict(p=q.tolist(), r=float(residual(q)), b=b.tolist(),
                                             d=d.tolist(), rho=float(rho))
        self.cases[name] = row

    def distribution(self, name, v):
        v = v.ravel()
        require(np.isfinite(v).all(), (self.key, name))
        self.tails[name] = v
        self.sums[name+".n"] = v.size
        self.sums[name+".sum"] = float(v.sum())
        self.sums[name+".over"] = int((v > 1e-4).sum())
        self.sums[name+".tiny_over"] = int((v > TOL).sum())

    def continuity(self, name, p, mask=None):
        v = gap(p)
        require(v.size == PAIRS, self.key)
        for suffix, differences in ((".raw", v), (".error", v-self.truth_gap)):
            self.distribution(name+suffix, abs(differences if mask is None else differences[mask]))

    def measure(self, name, p):
        losses = errors(p-self.y)
        self.hashes[name] = fingerprints(p, self.u, self.y)
        for k, arr in losses.items():
            self.sums[name+"."+k] = float(arr.sum())
        for j, st in enumerate(STATES):
            self.sums[name+".bias."+st] = float((p[j]-self.y[j]).sum())
        self.distribution(name+".r", abs(residual(p)))
        self.sums[name+".r"] = self.sums[name+".r.sum"]
        if name.endswith(".b"):
            return
        self.continuity(name+".adj", p)
        if not name.startswith("KI-") and name != "KI":
            self.check(name+".native", residual(p), 1e-4)
        for j, st in enumerate(STATES):
            for test, v in (("negative", p[j]), ("below", p[j]-self.x[j])):
                self.sums[f"{name}.{test}.{st}"] = int((v < 0).sum())
                self.sums[f"{name}.{test}_tol.{st}"] = int((v < -TOL).sum())
            if j >= 2:
                self.distribution(name+".abs."+st, losses[st])
        for group, code in self.groups.items():
            labels = STRATA[group]
            for metric, arr in losses.items():
                totals = np.bincount(code, weights=arr, minlength=len(labels))
                require(abs(totals.sum()/N-arr.mean()) <= TOL, (name, group, metric))
                for label, v in zip(labels, totals):
                    self.sums[f"{group}.{label}.{name}.{metric}"] = float(v)

    def bounded(self, a, col, p, lower):
        name = a+col
        b, d, rho, q = lift(p, lower)
        self.arrays[name+"_at"] = np.flatnonzero(d).astype("i4")
        self.arrays[name+"_d"] = d.ravel()[self.arrays[name+"_at"]]
        self.arrays[name+"_where"] = np.flatnonzero(rho).astype("i4")
        self.arrays[name+"_rho"] = rho[self.arrays[name+"_where"]]
        valid = (self.y >= lower).all(0)
        self.sums[name+".valid"] = int(valid.sum())
        total, cost = d.sum(0), abs(rho)
        diff = abs(p-self.y)-abs(q-self.y)
        gain = diff.sum(0)
        self.check(name+".floor", np.minimum(q-lower, 0), 0)
        self.check(name+".flow", q[:2]-np.maximum(p[:2], lower[:2]), 0)
        self.check(name+".balance", residual(q)-residual(p))
        self.check(name+".movement", abs(q[2:]-b[2:]).sum(0)-cost)
        self.check(name+".triangle", np.maximum(cost-total, 0))
        self.check(name+".flow_gain", np.where(valid, diff[:2]-d[:2], 0))
        self.check(name+".l1", np.where(valid, np.maximum(abs(gain-total)-cost, 0), 0))
        self.sums[name+".worse"] = int((gain < -TOL).sum())
        self.sums[name+".worse_strict"] = int((gain < 0).sum())
        for st, v in zip((*STATES, "rho", "start", "end"), (*d, cost, rho, -rho)):
            self.distribution(name+".lift."+st, v[v > 0])
        self.sums[name+".active"] = int((total > 0).sum())
        self.sums[name+".abs_spent"] = float((total-gain).sum()/4)
        self.sums[name+".squared_spent"] = float((((q-self.y)**2-(b-self.y)**2).sum())/4)
        for st, j in (("N0", 2), ("N1", 3)):
            change = abs(q[j]-self.y[j])-abs(b[j]-self.y[j])
            self.distribution(name+".harm."+st, change[change > 0])
        self.measure(name+".b", b)
        self.measure(name, q)
        self.continuity(name+".b.adj", b)
        r = rho.reshape(277, 1406)
        hit = ((r[:-1] < 0) | (r[1:] > 0)).ravel()
        for suffix, v in (("p", p), ("b", b), ("final", q), ("truth", self.y)):
            self.continuity(name+".hit."+suffix, v, hit)
        self.sample(name+".extreme", cost)
        self.sample(name+".square_cost", ((q-self.y)**2-(b-self.y)**2).mean(0))
        return q

    def ledger(self, title, codes, labels, gains):
        for i, label in enumerate(labels):
            mask = codes == i
            key = title+"."+label
            self.sums[key+".n"] = int(mask.sum())
            for k, v in gains.items():
                arr = v[mask]
                self.sums[key+"."+k+".benefit"] = float(arr[arr > 0].sum())
                self.sums[key+"."+k+".damage"] = float(-arr[arr < 0].sum())
                self.sums[key+"."+k+".net"] = float(arr.sum())
        require(sum(self.sums[f"{title}.{l}.n"] for l in labels) == N, title)

    def paired(self):
        d, u = self.delta, self.u
        e, v = u-self.y, self.base["KIO"]-self.y
        ga = abs(e)-abs(v)
        m, m2 = (e[0]+e[1])/2, (v[0]+v[1])/2
        gains = dict(I=ga[0], O=ga[1], four=ga.mean(0), M=abs(m)-abs(m2))
        self.sums["delta"] = float(d.sum())
        self.distribution("move", abs(d))
        self.sums["tiny"] = int(((abs(d) > 0) & (abs(d) <= 1e-4)).sum())
        for k, a, z in (("O", e[1], v[1]), ("M", m, m2)):
            align, penalty = -2*a*d, d*d
            self.check(k+".squares", a*a-z*z-(align-penalty), scale=a*a+z*z)
            self.sums[k+".alignment"] = float(align.sum())
            self.sums[k+".penalty"] = float(penalty.sum())
        self.check("joint_mse", (e*e-v*v).mean(0)-(m*m-m2*m2)/2, scale=(e*e+v*v).sum(0))
        self.check("fourth", (abs(self.base["KI"]-self.y)-abs(v)).mean(0)-ga[1]/4)
        codes = []
        for j, st in enumerate(("I", "O")):
            error, gain = e[j], ga[j]
            codes.append(np.select([gain > 0, gain == 0], [0, 1], 2))
            code = np.select([d == 0, error == 0, error*d > 0, abs(d) < abs(error), abs(d) == abs(error),
                              gain > 0, gain == 0], [7, 6, 5, 0, 1, 2, 3], 4)
            self.ledger("direction."+st, code, DIRECTION, {st: gain})
            for k, bound in (("negative", 0.), ("below", self.x[j])):
                hit = (u[j] >= bound) & (self.base["KIO"][j] < bound)
                require((d[hit] < 0).all(), k)
                self.sums["new."+k+"."+st] = int(hit.sum())
                self.sums["new_tol."+k+"."+st] = int(((u[j] >= bound-TOL) &
                                                      (self.base["KIO"][j] < bound-TOL)).sum())
        self.ledger("joint", 3*codes[0]+codes[1], CELLS, gains)
        for group, code in self.groups.items():
            labels = STRATA[group]
            self.ledger(group, code, labels, gains)
            for j, label in enumerate(labels):
                mask = code == j
                for k, g in gains.items():
                    self.sums[f"{group}.{label}.positive.{k}"] = int((g[mask] > 0).sum())
                for k, c in zip(CELLS, range(9)):
                    self.sums[f"{group}.{label}.joint.{k}"] = int(((3*codes[0]+codes[1] == c) & mask).sum())
        self.sample("best", gains["four"])
        self.sample("damage", -gains["four"])
        self.sample("conflict", -ga[1], (ga[0] > 0) & (ga[1] < 0))
        self.sample("high", -gains["four"], self.y[0] >= 20)
        self.sample("negative", -self.base["KIO"][1], (u[1] >= 0) & (self.base["KIO"][1] < 0))

    def compute(self):
        u, ki, kio = (self.base[a] for a in BASES)
        for j, st in enumerate(STATES):
            mask = self.x[j] > self.y[j]
            self.sums["invalid."+st] = int(mask.sum())
            self.sample("invalid."+st, self.x[j]-self.y[j], mask)
        self.check("KI", residual(ki)-residual(u)+self.delta)
        self.check("KIO", residual(kio)-residual(u))
        self.check("net", (kio[0]-kio[1])-(u[0]-u[1]))
        self.check("mean", (kio[0]+kio[1])/2-(u[0]+u[1])/2-self.delta)
        self.check("stocks", np.maximum(abs(ki[2:]-u[2:]), abs(kio[2:]-u[2:])), 0)
        self.check("inflow", ki[0]-kio[0], 0)
        self.paired()
        self.continuity("truth.adj", self.y)
        for a, p in self.base.items():
            self.measure(a, p)
        previous = {}
        for col, lower in self.lower.items():
            out = {a: self.bounded(a, col, p, lower) for a, p in self.base.items()}
            self.check(col+".inflow", out["KI"][0]-out["KIO"][0], 0)
            if col == "-X1":
                previous = {a: q[0].copy() for a, q in out.items()}
            if col == "-X4":
                for a, q in out.items():
                    self.check(a+".same_I", q[0]-previous[a], 0)
            move = out["KIO"]-out["U"]
            spread = move[0]-move[1]
            self.check(col+".spread", spread-(move[3]-move[2]))
            self.distribution("spread"+col, abs(spread))
            self.sums["unequal"+col] = int((spread != 0).sum())
            for j, st in enumerate(STATES):
                self.sums["move"+col+"."+st] = float(move[j].sum())
        require(all(a in self.hashes for a in ARMS), self.key)
        return dict(key=self.key, n=N, pairs=PAIRS, sums=self.sums, qc=self.qc, cases=self.cases, hashes=self.hashes)

    def save(self, path, row):
        np.savez(path/"points.npz", **self.arrays)
        # Empty and repeated distributions get no additional payload. Quantile
        # reduction reads exactly the relevant contiguous spans from each day.
        offsets, seen = {}, {}
        pos = 0
        with (path/"tails.f64").open("wb") as stream:
            for name, values in self.tails.items():
                key = digest(values)
                if key not in seen:
                    seen[key] = [pos, values.size]
                    values.astype("<f8", copy=False).tofile(stream)
                    pos += values.size
                offsets[name] = seen[key]
        row["offsets"] = offsets
