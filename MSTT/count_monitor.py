"""Online statistics and sparse VJPs on the actual stochastic training graph."""
import hashlib
import json
import math
import torch

from MSTT.model.conservation import conservation_residual
from MSTT.model.count_projection import WEIGHT_FLOOR
from MSTT.model.functional_routing import digest
from reimplementation.common.utils.atomic_io import atomic_write_json

PROBES = (0, 9, 49, 89, 99)
NEAR = 1e-3


def save_checked(path, record):
    atomic_write_json(path, record)
    if json.loads(path.read_text()) != record:
        raise IOError(f"projection evidence readback failed {path}")


def initialize(run, model):
    path = run.run_dir / "count_evidence"
    path.mkdir(exist_ok=True)
    record = dict(mode=model.config.count_projection, parameters=model.parameter_count(),
                  initialization=digest(model.named_parameters()), probes=list(PROBES),
                  near=NEAR, sampling_seed=42, rule="zero-based step 0, all roads, fixed batch denominator")
    if (path / "init.json").exists() and json.loads((path / "init.json").read_text()) != record:
        raise ValueError("initial state changed on resume")
    save_checked(path / "init.json", record)
    return path


class Epoch:
    def __init__(self):
        self.sums = {}
        self.maxima = {}
        self.weights = []
        self.samples = []
        self.steps = []
        self.n = 0

    @torch.no_grad()
    def observe(self, run, batch, outputs, details):
        y = batch["y_raw"][:, 0].float()
        x = outputs["final_physical"][:, 0]
        raw = run.criterion.denormalize(outputs["raw_pred"][:, 0])
        rt = run.criterion.denormalize(outputs["final_pred"][:, 0])
        w = outputs["correction_weights"][:, 0]
        self.weights.append(w.detach().reshape(-1, 4))
        self.samples.append(batch["sample_index"].detach().reshape(-1))
        self.n += x.numel() // 4

        def add(key, value):
            self.sums[key] = self.sums.get(key, 0) + value.double().sum((0, 1))

        def peak(key, value):
            v = value.abs().amax()
            self.maxima[key] = torch.maximum(self.maxima.get(key, v), v)

        for name, a in (("raw", raw), ("final", x)):
            add(name + "_mae", (a-y).abs())
            add(name + "_negative", a < 0)
            add(name + "_zero", a == 0)
            res = conservation_residual(a)
            add(name + "_residual_mae", res.abs())
            peak(name + "_residual", res)
        add("weight_floor", w < WEIGHT_FLOOR)
        add("roundtrip_abs", (rt-x).abs())
        peak("roundtrip", rt-x)
        add("hits", x == y)
        add("hit_gradient_changed", (x == y) & (rt != y))
        add("face", details["face"].unsqueeze(-1) == torch.arange(16, device=x.device))
        if "valid" in details:
            valid = details["valid"]
            count = valid.sum(-1)
            add("candidate_count", count.unsqueeze(-1) == torch.arange(1, 5, device=x.device))
            add("multiple", count > 1)
            add("tie", details["ties"] > 1)
            p = details["probability"]
            add("entropy", -(p * p.clamp_min(1e-300).log()).sum(-1))
            costs = details["cost"].sort(-1).values
            add("gap", torch.where(count > 1, costs[..., 1]-costs[..., 0], 0.))
            hard = details["choice"].unsqueeze(-1) == torch.arange(4, device=x.device)
            add("hard", hard)
            add("invalid", (~valid & hard).any(-1) | ~details["nearest"].any(-1))
            add("changed", (x[..., :2] != details["continuous"][..., :2].round()))
            add("pair_changed", ~(hard & details["nearest"]).any(-1))

    def finish(self, expected):
        values = {k: v.cpu().tolist() for k, v in self.sums.items()}
        peaks = {k: float(v) for k, v in self.maxima.items()}
        samples = torch.cat(self.samples).cpu().numpy()
        if (self.n != expected*1406 or values.get("invalid") or any(values["final_negative"])
                or peaks["final_residual"] > 1e-4 or len(samples) != expected):
            raise ValueError((self.n, expected, peaks, values))
        weights = torch.cat(self.weights)
        q = torch.stack([torch.quantile(column, weights.new_tensor([.05, .5, .95]))
                         for column in weights.unbind(1)],1)
        result = dict(n=self.n, sums=values, maxima=peaks, gap_conditional=(
            values["gap"]/values["multiple"] if values.get("multiple") else None),
            weights_mean=weights.double().mean(0).tolist(), weights_p05_p50_p95=q.tolist(),
            order_sha256=hashlib.sha256(samples.tobytes()).hexdigest(), preclip=self.steps,
            nonfinite=0, skipped=0)
        json.dumps(result, allow_nan=False)
        return result


def probe(run, model, epoch, batch, outputs, details, parts):
    """Differentiate without accumulating, then verify against the actual backward before clipping."""
    groups = {"mlp": model.projection.mlp, "head": model.head, "tsf": model.blocks}
    params = [p for module in groups.values() for p in module.parameters() if p.requires_grad]
    sizes = [sum(p.numel() for p in module.parameters() if p.requires_grad) for module in groups.values()]
    x = outputs["final_physical"][:, 0]
    y = batch["y_raw"][:, 0]
    slope = (x.detach() - y).sign() / x.numel()
    near = outputs["raw_conservation_residual"][:, 0].detach().abs() <= NEAR
    masks = dict(all=torch.ones_like(near), near=near, away=~near)
    paths = dict(final=x)
    if "valid" in details:
        many = details["valid"].sum(-1) > 1
        masks.update(single=~many, multi=many, near_multi=near & many, near_single=near & ~many)
        paths.update(selection=details["selection"], fixed=details["fixed"])
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    results = {}

    def flatten(grads):
        return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(grads, params)])

    def summarize(g):
        return {name: dict(norm=float(v.double().norm()), zero=float((v == 0).double().mean()), elements=v.numel())
                for name, v in zip(groups, g.split(sizes))}

    def get(loss):
        return flatten(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True))

    def check(ref, other):
        delta = float((ref-other).double().norm())
        if delta > 5e-5 * max(1., float(ref.norm())):
            raise ValueError(("gradient reconstruction", delta, float(ref.norm())))
        return delta

    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for name, mask in masks.items():
            n = int(mask.sum())
            record = results[name] = dict(roads=n)
            if not n:
                continue
            adjoint = slope * mask.unsqueeze(-1)
            vectors = {k: get((v * adjoint).sum()) for k, v in paths.items()}
            vectors["raw_half"] = get(0.5 * ((run.criterion.denormalize(outputs["raw_pred"][:, 0])-y)
                                             .abs()*mask.unsqueeze(-1)).mean())
            total = vectors["final"] + vectors["raw_half"]
            if name == "all":
                expected = get(parts["total_loss"])
                record["total_delta"] = check(expected, total)
            if "fixed" in vectors:
                record["path_delta"] = check(vectors["final"], vectors["selection"] + vectors["fixed"])
                if name in ("single", "near_single") and vectors["selection"].count_nonzero():
                    raise ValueError("nonzero selection gradient with one candidate")
            record.update({k: summarize(v) for k, v in dict(**vectors, total=total).items()})
    if (any(p.grad is not None for p in params) or not torch.equal(rng[0], torch.get_rng_state())
            or not torch.equal(rng[1], torch.cuda.get_rng_state())):
        raise RuntimeError("probe changed gradient or random stream")
    ids = batch["sample_index"].reshape(-1).tolist()
    keys = [[i, run.package["days"]["train"][i//277], i%277+11] for i in ids]
    rt = run.criterion.denormalize(outputs["final_pred"][:, 0]).detach()
    hit = ((x == y) & (rt != y)).nonzero()[:12].tolist()
    examples = [dict(index=[i, j, k], physical=float(x[i,j,k].detach()), restored=float(rt[i,j,k]))
                for i,j,k in hit]

    def verify():
        delta = check(expected, flatten([p.grad for p in params]))
        data = dict(epoch=epoch, step=0, samples=keys, denominator=x.numel(), near=NEAR,
                    actual_delta=delta, groups=results, roundtrip_examples=examples)
        json.dumps(data, allow_nan=False)
        save_checked(run.count_folder / f"probe_{epoch:03d}.json", data)
        print("count probe verified", epoch, delta, flush=True)
    return verify
