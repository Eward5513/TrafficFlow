"""Cross-check sources once, then share checked per-block mmap files."""
import csv
import io
import json
import os
from itertools import product

import numpy as np

import data_root as dr
import experiment_archive as ar
from ..compact_io import CONS, DAYS, FREQ, MASS, N, PRED, encoded, need, seeds, sha
from ..kalman_sources import BATCH, Inputs, SHAPE, SLOTS, checked
from ..kalman_effects import PARAMETERS, PARAMETERS_SHA256, baseline

PRIOR = ar.RESULTS / "audits/timee_kalman_loo" / BATCH / "20261222T154404Z_c6202b0d37"
RECEIPT = dict(path=str(PRIOR), receipt=str(ar.REGISTRY/"objects"/ar.identifier(str(PRIOR))/"verified.json"),
               sha256="172620269ec0f11de722c4053bfc2b970c9aea77eac6b0844b708881b4df0659")
EL = np.where(~np.eye(4, dtype=bool))[1].reshape(4, 3)
KEYS = ("sample", "slot", "rest", "dow", "y", "obs", "E", "S1_candidates", "S1", "S2", "S2_w",
        "S2_class", "S2_road", "S2_schedule")
FIELDS = "Y X V E A H B cls slot rest f0 f1 f2 w0 w1 w2 t0 t1 t2 r0 r1 r2 R0 R1 R2 R3 R4 M span peak gap old0 old1 old4".split()
VALID = "validation"


def blocks(split):
    return list(product(FREQ, DAYS[split], seeds(split)))


def tag(f, day, seed):
    return f"{f}_{day}_{seed}"


def measure(delta, limit):
    a = np.abs(delta)
    n = np.count_nonzero(a > limit)
    need(np.isfinite(a).all() and n == 0, (a.max(), limit, n))
    return dict(n=a.size, max=a.max(), mean=a.mean(), count=n, limit=limit)


class Readers(Inputs):
    def __init__(self):
        super().__init__()
        rec = json.loads(checked(self.root, RECEIPT["receipt"], RECEIPT["sha256"]))
        need(rec["path"] == str(PRIOR), PRIOR)

        def prior(name):
            r = rec["files"][name]
            return json.loads(checked(self.root/PRIOR, name, r["sha256"], r["bytes"]))

        self.old = prior("freeze.json")
        # SQLite locations are tuples in memory and JSON arrays in the sealed identity.
        identity = encoded(self.identity)
        need(encoded(prior("identity.json")) == identity and self.old["sources"] == sha(identity)
             and self.old["supplied_parameters_sha256"] == PARAMETERS_SHA256
             and self.old["coef"] == {k: list(v) for k, v in PARAMETERS.items()}, "joint identity")
        frozen = json.loads(self.read("frozen.json"))
        need(frozen["revision"] == self.m["code"] == "23a457739ff7bc35d3d5e55ac36e3b0c3abebe63"
             and self.m["frozen"] == self.files["frozen.json"]["sha256"]
             and self.m["inputs"] == frozen["sources"] and self.m["policy"] == frozen["policy"], "expert freeze")
        cal = (dr.code_root()/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv").read_bytes()
        self.cal = {r["date"]: r for r in csv.DictReader(io.StringIO(cal.decode()))}
        train = np.bincount(np.concatenate([24*int(self.cal[d]["arranged_rest"])+SLOTS//12
                                            for d in DAYS["train"]]), minlength=48)
        self.ref, self.fixed, self.static = {}, {}, {}
        for f in FREQ:
            s = self.proofs[f]["sources"]
            need(sha(cal) == s["calendar"], f)
            for role in ("S1", "S2"):
                win = frozen["winners"][f][role]
                r = self.runs[f][role]
                need(json.loads(self.read(f"{f}/panel/{role}/winners.json")) == win and
                     win["main"] == dict(epoch=r["epoch_zero_based"]+1, sha256=r["checkpoint"]), f)
            ids, cls = self.network[f]
            net = dict(self.members(f+"/network.npz", ("eligible", "decile")))
            need(np.array_equal(EL[cls], net["eligible"])
                 and np.array_equal(cls, np.searchsorted([3, 5, 7], net["decile"])), f)
            path = f+"/main/train/42/"
            fixed, name = path+"fixed.json", path+"S2_reference.npz"
            self.fixed[f] = q = json.loads(self.read(fixed))["S1"]
            need(np.argmin(q["sums"], axis=1).tolist() == q["slots"], fixed)
            self.ref[f] = ref = dict(self.members(name, ("counts", "classes", "road", "schedule")))
            need(np.array_equal(ref["counts"], train) and ref["schedule"].shape == (48, 1406, 3), name)
            checks = {}
            for k in ("classes", "road", "schedule"):
                x = ref[k].astype(float)
                need(x.min() >= 0, name)
                checks[k] = measure(x.sum(-1)-1, MASS)
                ref[k] = x/x.sum(-1, keepdims=True)
            for i in np.flatnonzero(train == 0):
                need(np.array_equal(ref["schedule"][i], ref["road"]), "schedule fallback")
            self.static[f] = dict(reference=self.files[name], fixed=self.files[fixed], slots=q, qc=checks,
                                  R2=ref["classes"].tolist(), counts=train.tolist())
        self.identity.update(prior=RECEIPT, prior_freeze=rec["files"]["freeze.json"], static=self.static,
                             frozen=self.m["frozen"], calendar=sha(cal), eligible=EL.tolist(),
                             road=ids.tolist(), cls=cls.tolist(), days=DAYS)

    def points(self, f, split, date, seed):
        base = f"{f}/main/{split}/{seed}/{date}/points.npz"
        start = 277*DAYS[split].index(date)
        d, count, proof = {}, 0, []
        for offset, name in sorted(self.parts[base]):
            v = self.files[name]
            end = offset + v["windows"]
            need(offset == count < end <= 277 and v["axis"] == 0 and v["first"] == start+offset
                 and v["last"] == start+end-1 and name == base[:-4]+f"_{offset:03}.npz", name)
            for k, x in self.members(name, KEYS):
                if not count:
                    d[k] = np.empty((277, *x.shape[1:]), dtype=x.dtype)
                need(x.shape == (end-offset, *d[k].shape[1:]) and np.isfinite(x).all(), name)
                d[k][offset:end] = x
            proof.append(dict(file=name, **v))
            count = end
        cal = self.cal[date]
        need(count == 277 and len(proof) == 10 and cal["split"] == split
             and np.array_equal(d["sample"], np.arange(start, start+277)) and np.array_equal(d["slot"], SLOTS)
             and np.all(d["rest"] == int(cal["arranged_rest"])) and np.all(d["dow"] == int(cal["dow"])), base)
        for k in KEYS[4:]:
            shape = dict(y=(4,), obs=(2,), S1_candidates=(3, 2, 4), S2_w=(3,)).get(k, (2, 4))
            need(d[k].shape == (*SHAPE, *shape), k)
        self.raw = d
        return {k: (d[k][..., 0] if k in ("obs", "y") else d[k][..., 0, 0]).astype(float)
                for k in ("obs", "y", "E", "S1", "S2", "S2_schedule")}, proof

    def extract(self, folder, split, f, day, seed):
        a, proof = self.pair(f, split, day, seed)
        need(proof["diffs"]["T"]["max"] == 0, "E/T")
        baseline(f, a)
        d, ref = self.raw, self.ref[f]
        cls = self.network[f][1]
        qc = {}
        w = d["S2_w"].astype(float)
        need(w.min() >= 0, "negative mass")
        qc["mass"] = measure(w.sum(-1)-1, MASS)
        w /= w.sum(-1, keepdims=True)
        cand = d["S1_candidates"].astype(float)
        codes = d["rest"].astype(int)*24+SLOTS//12
        sw = ref["schedule"][codes]
        road = np.broadcast_to(ref["road"], w.shape)
        mixes = []
        for k, weight in zip(("S1", "S2", "S2_class", "S2_road", "S2_schedule"),
                             (np.full_like(w, 1/3), w, ref["classes"][cls][None], road, sw)):
            p = (cand*weight[..., None, None]).sum(2)
            qc["rebuild_"+k] = measure(p-d[k], PRED)
            qc["range_"+k] = measure(np.maximum(0, np.maximum(cand.min(2)-d[k], d[k]-cand.max(2))), PRED)
            mixes.append(p[..., 0, 0])
        for k in ("S1_candidates", "E", "S1", "S2", "S2_schedule"):
            z = d[k][..., 0, :].astype(float)
            qc["mass_"+k] = measure(z[..., 3]-z[..., 2]-z[..., 0]+z[..., 1], CONS)
        def spread(x):
            return np.broadcast_to(x, SHAPE)

        ff = cand[..., 0, 0]
        small = np.stack([a["Y"], a["X"], d["obs"][..., 1], a["T"], a["A"], a["H"], a["B"],
                          spread(cls), spread(SLOTS[:, None]), spread(d["rest"][:, None]),
                          *(u[..., j] for u in (ff, w, sw, road) for j in range(3)), *mixes,
                          np.median(ff, axis=2), np.ptp(ff, axis=2), w.max(2), abs(mixes[0]-a["T"]),
                          a["S1"], a["S2"], a["schedule"]]).reshape(len(FIELDS), N)
        vec = np.concatenate([d[k].reshape(N, -1) for k in ("y", "E", "S1_candidates")], axis=1)
        need(vec.dtype == np.float32 and small.dtype == float and np.isfinite(small).all(), "cache dtype")
        proof.update(qc=qc, cache={}, fallback_slots=int((ref["counts"][codes] == 0).sum()))
        for suffix, x in (("", small), ("_vec", vec)):
            path = folder/(tag(f, day, seed)+suffix+".npy")
            with path.with_suffix(".part").open("wb") as h:
                np.save(h, np.ascontiguousarray(x), allow_pickle=False)
                h.flush()
                os.fsync(h.fileno())
            path.with_suffix(".part").replace(path)
            proof["cache"][path.name] = ar.sha(path)
        del self.raw
        return proof


def matrix(folder, f, day, seed, vector=False):
    return np.load(folder/(tag(f, day, seed)+("_vec" if vector else "")+".npy"), mmap_mode="r")


def fields(a):
    return dict(zip(FIELDS, a, strict=True))
