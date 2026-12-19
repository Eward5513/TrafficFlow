"""Weight interventions on one directional T→S pass, with a fresh projection for each mixture."""
import torch

from MSTT.model.road_softmix import softmix_forward
from MSTT.trainer import time_features, _day_type
from .common import PROTOCOL, require


def embed(model, batch):
    tod, dow = time_features(batch, 12, steps_per_day=288)
    return model._embed_shared(batch["x"], tod, dow, day_type=_day_type(model, batch))


def reference_weights(model, batch, order):
    # Dedicated train-only reference pass. No FFN/head activation cache.
    block = model.blocks[0]
    z = block.ffn_norm(block.spatial_residual(embed(model, batch)))
    logits = block.ffn.router(z.transpose(1, 2).flatten(2))
    return logits.float().masked_fill(~block.ffn.allowed, -torch.inf).softmax(-1).gather(
        2, order.expand(len(z), -1, -1))


class Reassembly:
    """Audit the reordered path before using a batch for attribution."""
    def __init__(self, name):
        self.name = name
        self.points = 0
        self.maxima = {}
        self.location = {}
        self.sums = {"I": 0., "J": 0.}

    @torch.no_grad()
    def observe(self, c, samples):
        rebuilt = c.mix(c.w)
        for stage, x, y in zip(("final", "raw"), rebuilt, c.original):
            errors = (x-y).abs().flatten(0, 1)
            worst, positions = errors.max(0)
            for channel, (value, pos) in enumerate(zip(worst.tolist(), positions.tolist())):
                field = f"{stage}_{channel}"
                sample, node = divmod(pos, 1406)
                where = dict(sample_index=int(samples[sample]), road_index=node)
                require(value <= PROTOCOL["prediction_atol"], (self.name, field, where, value))
                if value > self.maxima.get(field, -1):
                    self.maxima[field], self.location[field] = value, where
        self.points += len(samples)*1406
        for key, loss in (("I", lambda p: (p[0]-c.truth).abs()[..., 0]), ("J", c.objective)):
            self.sums[key] += float((loss(rebuilt)-loss(c.original)).double().sum())

    def result(self, windows):
        require(self.points == windows*1406 and windows > 0, (self.name, self.points))
        delta = {k: abs(v/self.points) for k,v in self.sums.items()}
        require(max(delta.values()) <= PROTOCOL["metric_atol"], (self.name, delta, self.location))
        return dict(source=self.name, windows=windows, points=self.points, unique_slots=3*self.points,
                    max_abs=self.maxima, location=self.location, metric_abs=delta)


class Candidates:
    def __init__(self, run, model, batch, order, extrapolate=False, *, context=None):
        self.model = model
        self.truth = batch["y_raw"][:, -1].float()
        self.observed = batch["x_raw"]
        self.physical = run.criterion.denormalize
        trace = {}
        out = softmix_forward(model, embed(model, batch), self.observed, probe=trace)
        self.original = self.decode(out)
        ffn = model.blocks[0].ffn
        n = len(self.truth)
        expected = torch.where(ffn.class_ids[:, None] != torch.arange(4, device=order.device))[1]
        require(not model.training and torch.equal(order, expected.view(1406, 3)),
                (context, "wrong eligible order"))
        writes = []
        index = order.expand(n, -1, -1)
        self.w = trace["weights"].gather(-1, index)
        self.logits = trace["logits"].gather(-1, index)
        self.error = (self.w.sum(-1)-1).abs().max()
        require(self.error <= 1e-6 and self.w.min() >= 0 and self.w.max() <= 1
                and trace["logits"].isfinite().all() and not trace["weights"][:, ~ffn.allowed].count_nonzero(),
                "invalid replay routing")
        self.p = self.w.new_empty((*self.w.shape, 4))
        self.h = self.w.new_empty((*self.w.shape, 96))
        if extrapolate:
            outside_p, outside_h = torch.empty_like(self.truth), self.h.new_empty((n, 1406, 96))
        for e, (roads, _, hidden, pred) in enumerate(trace["branches"]):
            slot = e - (ffn.class_ids[roads] < e).long()
            require(torch.equal(roads, torch.where(ffn.class_ids != e)[0])
                    and bool((order[roads, slot] == e).all()), (context, "branch mapping", e))
            writes.append(3*roads+slot)
            self.p[:, roads, slot] = pred
            self.h[:, roads, slot] = hidden[:, -1]
            if extrapolate:
                mask = ffn.class_ids == e
                other = trace["spatial"][:, :, mask] + ffn.experts[e](trace["z"][:, :, mask])
                outside_p[:, mask] = model.head(other)
                outside_h[:, mask] = other[:, -1]
        require(torch.equal(torch.cat(writes).sort().values, torch.arange(order.numel(), device=order.device)),
                (context, "each road/slot must be written once"))
        if extrapolate:
            self.outside = self.project(outside_h, outside_p)

    def decode(self, output):
        return self.physical(output["final_pred"]), self.physical(output["raw_pred"])

    def project(self, h, p):
        return self.decode(self.model.projection.project_aligned(h, p, observed_raw=self.observed))

    def mix(self, weights):
        a = weights.unsqueeze(-1)
        return self.project((a*self.h).sum(2), (a*self.p).sum(2))

    def objective(self, pair):
        final, raw = pair
        return (final-self.truth).abs().mean(-1) + .5*(raw-self.truth).abs().mean(-1)

    @torch.enable_grad()
    def sensitivity(self):
        w = self.w.detach().clone().requires_grad_(True)
        pair = self.mix(w)
        result = {}
        for name, loss in (("J", self.objective(pair)), ("I", (pair[0]-self.truth).abs()[..., 0])):
            g, = torch.autograd.grad(loss.sum(), w, retain_graph=name == "J")
            d = g - (w.detach()*g).sum(-1, keepdim=True)
            result.update({"g"+name: g, "D"+name: d, "S"+name: w.detach()*d})
        return result

    def schemes(self, references=None, panel=False):
        yield "learned", self.original
        yield "equal", self.mix(torch.full_like(self.w, 1/3))
        if references:
            for name, ref in references.items():
                yield name, self.mix(ref)
        if hasattr(self, "outside"):
            yield "outside", self.outside
        eye = torch.eye(3, device=self.w.device)
        for slot, unit in enumerate(eye):
            yield f"single{slot}", self.project(self.h[:, :, slot], self.p[:, :, slot])
            if not panel:
                yield f"remove{slot}", self.mix(self.logits.masked_fill(unit.bool(), -torch.inf).softmax(-1))
            for percent in (10, 25):
                delta = percent/100
                yield f"boost{percent}_{slot}", self.mix((1-delta)*self.w + delta*unit)
