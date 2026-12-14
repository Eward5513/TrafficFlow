"""One split, one shared row order. No label-derived fields in the deployment matrix."""
import numpy as np

from ..protocol import N, SIZE, STATES, require
from ..samples import errors
from .design import OBS
from .source import load


def grouped(ids, values=None, width=0):
    return np.bincount(ids, weights=values, minlength=width)


def mean_by(ids, values):
    n = grouped(ids)
    return grouped(ids, values)/np.maximum(1, n)


def ratio(num, den):
    return float(num/den) if den > 1e-10 else None


def close(a, b, label):
    if not np.allclose(a, b, rtol=1e-9, atol=1e-9):
        raise ValueError(f"{label}: {a} versus {b}")


def cuts(x, q=(.25, .5, .75)):
    return np.unique(np.quantile(x, q)).tolist() if len(x) else []


def band(x, edges):
    return np.searchsorted(edges, x, side="left").astype(np.int32)


def combine(columns, names, widths):
    idx = np.zeros(len(columns[names[0]]), np.int32)
    width = 1
    for name in names:
        col = columns[name]
        require(col.min() >= 0 and col.max() < widths[name], name)
        idx *= widths[name]
        idx += col
        width *= widths[name]
    return idx, width


class Cost:
    def __init__(self, losses, winner):
        self.a, self.b = losses.astype(float, copy=False).T
        self.d = self.a-self.b
        self.gap = np.abs(self.d)
        self.winner = winner.astype(bool)
        self.oracle = np.minimum(self.a, self.b)
        require(np.array_equal(self.select(self.winner), self.oracle), "winner")

    def select(self, route):
        return np.where(route, self.b, self.a)

    def evaluate(self, route):
        loss = self.select(route)
        regret = self.gap*(self.winner != route)
        close(loss, self.oracle+regret, "hard oracle")
        return loss, regret


class Panel:
    def __init__(self, key, split, source, folder, tick):
        self.key, self.split, self.source = key, split, source
        self.blocks, x = load(key, split, folder, tick)
        self.x, self.n = x, len(x["y"])
        self.nodes = np.asarray(source["nodes"])
        self.cost = dict(inflow=Cost(errors(x), x["inflow"]), task=Cost(x["loss"], x["exact"]))
        self.scores = {k[6:]: v for k, v in x.items() if k.startswith("score_")}
        self.dates, self.day = np.unique([b["date"] for b in self.blocks], return_inverse=True)
        road = np.tile(np.arange(N, dtype=np.int32), self.n//N)
        tod = np.tile(np.repeat(np.arange(11, 288, dtype=np.int32), N), len(self.blocks))
        hour = tod//12
        rest = np.repeat(np.array([b["daytype"] for b in self.blocks], np.int32), SIZE)
        period = np.select([(hour >= 7) & (hour < 9), (hour >= 17) & (hour < 19),
                            (hour < 6) | (hour >= 22)], [1, 2, 3], 0).astype(np.int32)
        f = self.features = dict(zip(OBS, x["obs"].T, strict=True))
        a, b = x["final"][:, :, 0].T
        f.update(sin_tod=np.sin(tod*np.pi/144), cos_tod=np.cos(tod*np.pi/144), rest=rest,
                 morning=period == 1, evening=period == 2, prediction0=a, prediction1=b,
                 difference=b-a, disagreement=np.abs(b-a), projection0=np.abs(a-x["raw"][:, 0, 0]),
                 projection1=np.abs(b-x["raw"][:, 1, 0]))
        self.index = dict(road=road, hour=hour, tod=tod, rest=rest, period=period,
                          observed=band(f["inflow"], [0, 2]), zero=(f["inflow"] == 0).astype(np.int32),
                          order=(b > a).astype(np.int32))
        for name in ("indegree", "outdegree"):
            self.index[name] = np.asarray(source[name], np.int32)[road]
        self.blend = {}
        self.weight = source["constants"]["blend"]
        for name in ("raw", "final"):
            pred = (1-self.weight)*x[name][:, 0].astype(float)+self.weight*x[name][:, 1].astype(float)
            self.blend[name] = np.abs(pred-x["y"])
        self.soft = dict(inflow=self.blend["final"][:, 0],
                         task=self.blend["final"].mean(1)+.5*self.blend["raw"].mean(1))

    def schedule(self):
        values = []
        for b in self.blocks:
            daily = np.full(288, np.nan)
            for segment in self.source["schedule"]:
                if segment["date"] == b["date"]:
                    daily[segment["start_s"]//300:segment["end_s"]//300] = segment["p"]
            values.append(daily[11:])
        require(np.isfinite(values).all(), "schedule coverage")
        return np.repeat(np.concatenate(values), N)

    def exposures(self):
        yield from ((name, value) for name, value in self.features.items() if name not in
                    ("sin_tod", "cos_tod", "morning", "evening", "rest"))
        for j, state in enumerate(STATES):
            yield "true_"+state, self.x["y"][:, j]
        yield "schedule_p", self.schedule()
        # Realized local flow ratio is undefined at zero true inflow.
        true = self.x["y"][:, 0]
        yield "realized_flow_share", np.divide(self.features["inflow"], true,
                                                out=np.full(self.n, -1.), where=true > 0)

    def boundaries(self):
        result = {}
        for name, value in self.exposures():
            if name == "speed":
                value = value[self.features["available"] > 0]
            elif name.startswith("true_"):
                value = value[value > 0]
            elif name == "realized_flow_share":
                value = value[value >= 0]
            result[name] = cuts(value)
        road = self.index["road"]
        history = dict(mean_flow=mean_by(road, self.x["y"][:, 0]),
                       sparsity=mean_by(road, self.features["inflow"] == 0))
        result.update({k: cuts(v) for k, v in history.items()})
        return dict(cuts=result, history={k: v.tolist() for k, v in history.items()})

    def condition(self, name, value, spec):
        ids = band(value, spec["cuts"][name])
        if name == "speed":
            return (ids+1)*(self.features["available"] > 0)
        if name.startswith("true_"):
            return (ids+1)*(value > 0)
        if name == "realized_flow_share":
            return (ids+1)*(value >= 0)
        return ids

    def encode(self, spec):
        for name, field in (("count_bin", "count"), ("density", "valid_fraction"), ("trend", "flow_trend")):
            self.index[name] = self.condition(field, self.features[field], spec)
        return {k: int(v.max())+1 for k, v in self.index.items()} | {
            "hour": 24, "tod": 288, "period": 4, "rest": 2, "order": 2, "observed": 3,
            "count_bin": len(spec["cuts"]["count"])+1, "density": len(spec["cuts"]["valid_fraction"])+1,
            "trend": len(spec["cuts"]["flow_trend"])+1}

    def routers(self):
        for m, score in self.scores.items():
            yield m, score > .5

    def scopes(self):
        for i, b in enumerate(self.blocks):
            yield ("daily", b["date"], str(b["seed"])), [i]
        for field in ("date", "seed"):
            for v in sorted({b[field] for b in self.blocks}):
                yield (field, str(v) if field == "date" else "", str(v) if field == "seed" else ""), [
                    i for i, b in enumerate(self.blocks) if b[field] == v]
        yield ("pooled", "", ""), list(range(len(self.blocks)))


def day_sums(values):
    return np.asarray(values).reshape(-1, SIZE).sum(axis=1, dtype=float)


def defaults(p, target, spec):
    return {"GLOBAL": np.full(p.n, p.source["constants"]["fixed"], bool),
            "ROAD-COST": np.asarray(spec["road_d"][target])[p.index["road"]] > 0}


def ranks(p, regret):
    return {name: np.argsort(-grouped(p.index[name], regret)[start:], kind="stable").tolist()
            for name, start in (("road", 0), ("tod", 11))}
