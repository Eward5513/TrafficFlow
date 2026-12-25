"""One keyed day. All additive ledgers store sums, including signed MAE allocations."""
import numpy as np

from experiment_archive import require
from . import DIRECTIONS, N, STATES

A = np.array([-1., 1., -1., 1.])
B = np.array([A/2, np.array([1, 1, 0, 0])/np.sqrt(2),
              np.array([0, 0, 1, 1])/np.sqrt(2), [0.5, -0.5, -0.5, 0.5]])
BINS = (0., 1e-4, 1e-3, .01, .1, 1.)
QC = dict(weight=1e-6, replay=1e-4, native=1e-4, algebra=1e-9, geometry=1e-9,
          relative=2e-13, aggregate=1e-9, score=1e-9, published=1e-5)
LABELS = ("positive", "negative", "opposite", "zero")
MOVES = ("still", "zero_still", "zero_moved", "away", "toward", "hit", "cross")
RESULT = ("worse", "tie", "better")
METRICS = ("I", "four", "I2", "mse", "O", "N0", "N1", "O2", "N02", "N12")


def residual(z):
    return z[:, 3]-z[:, 2]-z[:, 0]+z[:, 1]


def coordinates(e):
    # Sum before normalizing. A BLAS dot can fuse one multiply-add and leave
    # a nonzero low bit when the two input vehicles cancel exactly.
    i, o, start, end = e.T
    return np.column_stack((residual(e)/2, (i+o)/np.sqrt(2), (start+end)/np.sqrt(2),
                            ((i-o)+(end-start))/2))


def square(x):
    return np.einsum("ij,ij->i", x, x)


def masked(x, m):
    return float(np.sum(x, where=m))


def bucket(x, k, size):
    return np.bincount(k, weights=x, minlength=size)


def masks(z, y):
    return {"r": np.searchsorted(BINS, abs(residual(z.astype("f8")))).astype("i1"),
            "y": np.searchsorted([0, 4, 19], y[:, 0]).astype("i1")}


class Day:
    def __init__(self, key, edges, pred, y, x):
        self.key, self.edges, self.y, self.x = key, edges, y, x
        self.pred = pred
        self.sums, self.qc, self.examples, self.points = {"n": N}, {}, {}, {}

    def point(self, i):
        return dict(**self.key, slot=11+i//1406, road=self.edges[i%1406],
                    **{k: v[i].tolist() for k,v in self.pred.items()},
                    y=self.y[i].tolist(), x=float(self.x[i]))

    def check(self, name, delta, atol=0., scale=None):
        err = abs(delta)
        if err.ndim > 1:
            err = err.max(1)
        i = int(err.argmax())
        tol = atol if scale is None else atol+QC["relative"]*abs(scale)
        self.qc[name] = dict(max=float(err[i]), atol=atol, index=i, slot=11+i//1406, road=self.edges[i%1406])
        if not (err <= tol).all():
            j = int(np.flatnonzero(~(err <= tol))[0])
            raise ValueError((name, self.qc[name], self.point(j), err[j]))

    def partition(self, prefix, code, labels, fields):
        n = len(labels)
        require(code.min() >= 0 and code.max() < n, prefix)
        for field, values in fields.items():
            totals = bucket(values, code, n)
            require(np.isclose(totals.sum(), values.sum(), rtol=1e-11, atol=1e-7), (prefix, field))
            for label, value in zip(labels, totals):
                self.sums[f"{prefix}.{label}.{field}"] = float(value)

    def decompose(self, stage, e, h, energy):
        sums = self.sums
        c = coordinates(e)
        self.check(stage+".basis", c-e@B.T, QC["geometry"])
        self.points[stage] = c.T.copy()
        self.check(stage+".normal", 2*c[:, 0]-h, QC["geometry"])
        self.check(stage+".reconstruct", c@B-e, QC["geometry"])
        self.check(stage+".energy", square(c)-energy, QC["geometry"], energy)
        self.check(stage+".plane", square(c[:, 1:])+h*h/4-energy, QC["geometry"], energy)
        self.check(stage+".I", c[:, 1]/np.sqrt(2)+c[:, 3]/2-c[:, 0]/2-e[:, 0], QC["geometry"])
        moments = e.T@e
        require(np.isclose(A@moments@A, h@h, rtol=1e-10, atol=1e-6), self.key)
        for i, state in enumerate(STATES):
            sums[f"{stage}.bias.{state}"] = float(e[:, i].sum())
            for j, other in enumerate(STATES):
                sums[f"{stage}.moment.{state}.{other}"] = float(moments[i, j])
        sign = np.sign(e)
        allocated = np.zeros_like(e)
        for j, direction in enumerate(DIRECTIONS):
            v = c[:, j, None]*B[j]
            signed = sign*v
            allocated += signed
            pre = f"{stage}.{direction}."
            sums[pre+"c"] = float(c[:, j].sum())
            sums[pre+"abs"] = float(abs(c[:, j]).sum())
            sums[pre+"energy"] = float(c[:, j]@c[:, j])
            sums[pre+"mse"] = sums[pre+"energy"]/4
            sums[pre+"four"] = float(signed.sum()/4)
            for k, state in enumerate(STATES):
                sums[pre+state] = float(signed[:, k].sum())
            sums[pre+"remove"] = float((abs(e[:, 0])-abs(e[:, 0]-v[:, 0])).sum())
        self.check(stage+".sign", allocated-abs(e), QC["geometry"])
        for j, pair in ((0, "IO"), (2, "stock")):
            a, b = sign[:, j], sign[:, j+1]
            code = np.select([(a>0)&(b>0), (a<0)&(b<0), a*b<0], [0,1,2], 3)
            self.partition(stage+".sign."+pair, code, LABELS,
                           dict(n=np.ones(N), I=abs(e[:, 0]), first=abs(e[:, j]),
                                both=(abs(e[:, j])+abs(e[:, j+1]))/2))
        return c

    def bounds(self, stage, p, err, r):
        for j, state in enumerate(STATES):
            gap = np.maximum(-p[:, j], 0.)
            self.bound(stage+".negative."+state, gap, err[:, j])
        gap = np.maximum(self.x-p[:, 0], 0.)
        self.bound(stage+".below_x", gap, err[:, 0])
        self.bound(stage+".below_x_negative", np.where(p[:, 0]<0, gap, 0.), err[:, 0])
        self.bound(stage+".below_x_nonnegative", np.where(p[:, 0]>=0, gap, 0.), err[:, 0])
        self.check(stage+".lift", err[:, 0]-abs(p[:, 0]+gap-self.y[:, 0])-gap, QC["geometry"])
        self.sums[stage+".lift_residual"] = float(abs(r-gap).sum())
        self.sums[stage+".lift_over"] = int((abs(r-gap)>1e-4).sum())

    def bound(self, name, gap, err):
        hit = gap>0
        self.sums[name+".n"] = int(hit.sum())
        self.sums[name+".gap"] = float(gap.sum())
        self.sums[name+".error"] = masked(err, hit)

    def readout(self, stage, p):
        e = p-self.y
        err, r = abs(e), residual(p)
        pre = stage+"."
        losses = dict(I=err[:, 0], four=err.mean(1), I2=e[:, 0]**2, mse=square(e)/4)
        for j, state in enumerate(STATES):
            losses[state] = err[:, j]
            losses[state+"2"] = e[:, j]**2
        for name, v in losses.items():
            self.sums[pre+name] = float(v.sum())
        self.sums[pre+"r"] = float(abs(r).sum())
        self.sums[pre+"r2"] = float(r@r)
        self.sums[pre+"over"] = int((abs(r)>1e-4).sum())
        if self.key["group"] == "E0":
            self.bounds(stage, p, err, r)
        if stage != "Q":
            self.decompose(stage, e, r, losses["mse"]*4)
        return losses

    def gain(self, name, before, after):
        gain = {k: before[k]-after[k] for k in METRICS}
        for k, x in gain.items():
            pre = name+"."+k+"."
            good, bad = x>0, x<0
            for suffix, value in (("net", x.sum()), ("benefit", masked(x, good)), ("damage", -masked(x, bad)),
                                  ("better", good.sum()), ("worse", bad.sum()), ("tie", (x==0).sum())):
                self.sums[pre+suffix] = float(value)
            require(abs(self.sums[pre+"benefit"]-self.sums[pre+"damage"]-x.sum()) < 1e-7, name)
        for k in ("four", "mse"):
            code = (np.sign(gain["I"])*3+np.sign(gain[k])+4).astype("i1")
            self.partition(name+".trade."+k, code, [a+"_"+b for a in RESULT for b in RESULT],
                           dict(n=np.ones(N), I=gain["I"], joint=gain[k]))
        self.points[name] = np.stack([gain[k] for k in METRICS])
        return gain

    def geometry(self, z, p, r, raw, native):
        q = z-r[:, None]*A/4
        epar = q-self.y
        initial = raw["mse"]*4
        self.check("Qstar", initial-square(epar)-r*r/4, QC["geometry"], initial)
        d = p-q
        t = d-residual(d)[:, None]*A/4
        self.check("t.normal", residual(t), QC["geometry"])
        normal = (r*r-residual(p)**2)/16
        alignment = -np.einsum("ij,ij->i", epar, t)/2
        cost = square(t)/4
        self.check("gain_identity", raw["mse"]-native["mse"]-normal-alignment+cost, QC["geometry"], initial)
        for k,v in dict(normal=normal, alignment=alignment, cost=cost, plane=alignment-cost,
                        net=normal+alignment-cost, qstar=r*r/16).items():
            self.sums["geometry."+k] = float(v.sum())
        # b·t = b·(p-z) for all three tangent directions. Direct differences
        # keep exact zeros even when the equal split is not representable.
        steps = coordinates(p-z)[:, 1:]
        self.check("t.coordinates", steps-t@B[1:].T, QC["geometry"])
        self.check("t.reconstruct", steps@B[1:]-t, QC["geometry"])
        self.points["t"] = steps.T.copy()
        plane = np.zeros(N)
        for j, direction in enumerate(DIRECTIONS[1:]):
            pre = "move."+direction
            c, step = self.points["R"][j+1], steps[:, j]
            # Keep exact zero and classify crossing separately from improvement.
            gain = -step*(2*c+step)
            self.check(pre, gain-(c*c-(c+step)**2), QC["geometry"], initial)
            self.check(pre+".actual", gain-(c*c-self.points["U"][j+1]**2), QC["geometry"], initial)
            expected = np.where(step==0, 0, np.where(c*step>=0, -1, np.sign(2*abs(c)-abs(step))))
            self.check(pre+".crossing", np.sign(gain)-expected)
            plane += gain/4
            code = np.select([(step==0)&(c!=0), (step==0)&(c==0), c==0, c*step>0,
                              abs(step)<abs(c), abs(step)==abs(c)], list(range(6)), 6)
            outcome = np.sign(gain).astype("i1")+1
            self.partition(pre, 3*code+outcome, [a+"_"+b for a in MOVES for b in RESULT],
                           dict(n=np.ones(N), gain=gain/4))
            for k,v in dict(t=step, abs=abs(step), gain=gain, mse=gain/4,
                            alignment=-c*step/2, cost=step*step/4).items():
                self.sums[pre+"."+k] = float(v.sum())
        self.check("plane_gain", plane-alignment+cost, QC["geometry"], initial)

    def simplex(self, z, r, raw, native):
        e = z-self.y
        need = -e[:, 0]
        code = np.select([r==0, need*r<0, abs(need)>abs(r)], [3,0,1], 2).astype("i1")
        best = abs(need-np.clip(need, np.minimum(0, r), np.maximum(0, r)))
        self.check("interval", best-np.maximum.reduce([z[:, 0]+np.minimum(0,r)-self.y[:, 0],
                    self.y[:, 0]-z[:, 0]-np.maximum(0,r), np.zeros(N)]), QC["geometry"])
        cap = np.maximum(np.sign(r[:, None])*A*e, 0.)
        budget = abs(r)
        self.check("capacity", np.maximum(budget-cap.sum(1), 0.), QC["geometry"])
        left = budget.copy()
        allocation = np.empty_like(cap)
        for j in range(4):
            allocation[:, j] = np.minimum(cap[:, j], left)
            left -= allocation[:, j]
        optimal = e-np.sign(r[:, None])*A*allocation
        joint = raw["four"]-budget/4
        self.check("allocation", left, QC["geometry"])
        self.check("joint", abs(optimal).mean(1)-joint, QC["geometry"])
        self.check("feasible", residual(optimal), QC["geometry"])
        self.points.update(reach=code, oracle_I=best, oracle_four=joint)
        self.partition("reach", code, ("reverse", "beyond", "hit", "zero"),
                       dict(n=np.ones(N), best=best, I=native["I"], gain=raw["I"]-native["I"], joint=joint))
        for k, limit in (("I", best), ("four", joint)):
            for suffix, v in (("limit",limit), ("R_gap",raw[k]-limit), ("U_gap",native[k]-limit),
                              ("actual",raw[k]-native[k])):
                self.sums["oracle."+k+"."+suffix] = float(v.sum())

    def strata(self, bins, raw, native, gain):
        for k, size in (("r",7), ("y",4)):
            labels = list(map(str, range(size)))
            self.partition("strata."+k, bins[k], labels, dict(n=np.ones(N), R=raw["I"], U=native["I"],
                mse=raw["mse"], I_gain=gain["I"], four_gain=gain["four"], mse_gain=gain["mse"],
                **{name:self.points["R"][j]**2/4 for j,name in enumerate(DIRECTIONS)}))
            self.points["bin_"+k] = bins[k]

    def compute(self, scales, bins):
        pred = self.pred
        group = self.key["group"]
        require(all(np.isfinite(v).all() for v in [*pred.values(),self.y,self.x]), self.key)
        self.check("truth", residual(self.y))
        self.check("integer", self.y-np.rint(self.y))
        self.check("nonnegative", np.minimum(self.y, 0))
        self.check("observation", self.x-np.clip(self.x, 0, self.y[:, 0]))
        z32 = pred["z"]
        z, p = z32.astype("f8"), pred["native"].astype("f8")
        r = residual(z)
        if "r" in pred:
            self.check("stored", r-pred["r"])
        mean, std = np.asarray(scales, dtype="f4")
        def replay(w):
            q = z32-residual(z32)[:, None]*(A.astype("f4")*w)
            return ((q-mean)/std)*std+mean
        uniform = replay(np.float32(.25))
        self.points["Q32"] = uniform
        if group == "P0":
            self.check("identity", z-p)
        else:
            w = pred["w"].astype("f8")
            if group not in ("A", "B", "C", "D"):
                self.check("probability", w-np.clip(w,0,1))
            if group == "P1":
                self.check("uniform", w-.25)
            if group == "P2":
                self.check("global", w-w[0])
            self.check("weight", w.sum(1)-1, QC["weight"])
            self.check("native", residual(p), QC["native"])
            self.check("replay", replay(pred["w"]).astype("f8")-p, QC["replay"])
            theory = z-r[:, None]*(A*w)
            self.check("algebra", residual(theory)-r*(1-w.sum(1)), QC["algebra"])
            self.check("L1", abs(theory-z).sum(1)-abs(r)*abs(w).sum(1), QC["algebra"])
            self.qc["range"] = [float(w.min()), float(w.max())]
        raw, equal, native = [self.readout(k, v) for k,v in (("R",z), ("Q",uniform.astype("f8")), ("U",p))]
        self.gain("RQ", raw, equal)
        self.gain("QU", equal, native)
        gain = self.gain("RU", raw, native)
        self.geometry(z, p, r, raw, native)
        if bins is not None:
            self.strata(bins, raw, native, gain)
        if group == "E0":
            self.simplex(z, r, raw, native)
            e = z-self.y
            for name, same in (("same", True), ("opposite", False)):
                sign = np.sign(e[:, 0]*e[:, 1])
                mask = (abs(r)<=.01) & ((sign>0) if same else (sign<0))
                rank = np.where(mask, np.minimum(abs(e[:, 0]), abs(e[:, 1])), -1.)
                i = int(rank.argmax())
                if rank[i] >= 0:
                    self.examples[name] = dict(rank=float(rank[i]), point=self.point(i))
        return dict(key=self.key, sums=self.sums, qc=self.qc, examples=self.examples)
