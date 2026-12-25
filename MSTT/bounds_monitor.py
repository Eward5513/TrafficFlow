"""Live observations from the existing optimizer step. No forward or optimizer replay."""
from collections import Counter
import math
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from MSTT.model.conservation import project_conservation, JOINT_FEASIBILITY_ATOL
from MSTT.run_observation_correction import write, require
from reimplementation.common.experiment_protocol import peak_memory_mb
from reimplementation.common.utils.atomic_io import atomic_write_npz

PROBES = (1, 5, 10, 25, 50, 75, 100)
COUNTS = ("weight_floor_candidate_hits", "weight_floor_roads", "recomputed_roads")


def vector(v):
    x = v.detach().double().flatten()
    return dict(n=x.numel(), norm=float(x.norm()) if x.numel() else None,
                nonzero=float((x != 0).double().mean()) if x.numel() else None)


def compare(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    nx, ny = float(x.norm()), float(y.norm())
    return dict(left=vector(x), right=vector(y), delta=vector(y-x),
                cosine=float(x.dot(y))/(nx*ny) if nx and ny else None)


def additivity(a, b, c):
    error = float((a+b-c).abs().max()) if c.numel() else None
    if error is not None:
        require(torch.allclose(a+b, c, atol=2e-5, rtol=5e-4)
                or error <= 2e-5 * max(1., float(c.abs().max())), ("gradient addition", error))
    ab = compare(a, b)
    return dict(final=ab["left"], raw_half=ab["right"], total=vector(c),
                cosine=ab["cosine"], sum_max_error=error)


def rng(loader):
    from MSTT.trainer import _rng_state
    states = _rng_state(loader)
    return (pickle.dumps((states["python"], states["numpy"])),
            *(s.numpy().tobytes() for s in (states["torch"], states["loader"], *states["cuda"]) if s is not None))


def step_number(optimizer, p):
    return int(optimizer.state.get(p, {}).get("step", 0))


class BoundsMonitor:
    def __init__(self, run, model):
        self.run, self.model = run, model
        self.root = run.run_dir/"monitoring"/"bounds"
        self.root.mkdir(parents=True, exist_ok=True)
        self.capture = False
        self.calls = Counter()
        self.params = list(model.head.parameters()) + list(model.projection.mlp.parameters())
        self.nhead = len(list(model.head.parameters()))
        model.projection.joint_observer = self
        self.stop = Path(os.environ["MSTT_BOUNDS_STOP"])
        self.phase = "setup"

    def record(self, info, raw, z, logits, w, x, j, trace):
        self.calls.update({k: info[k] for k in COUNTS})
        self.calls.update(calls=1, points=z.numel()//4)
        if self.capture:
            self.trace = dict(trace, raw=raw, z=z, logits=logits, w=w, x=x, j=j, info=info)

    def begin_epoch(self, epoch):
        from MSTT.afr_runtime import check_mount
        check_mount(self.root)
        if self.stop.exists():
            raise RuntimeError("shared card memory pressure, resume from committed last")
        self.phase, self.epoch = "train", epoch+1
        torch.cuda.reset_peak_memory_stats(self.run.device)
        self.ledger = dict(epoch=self.epoch, previous_calls=dict(self.calls))
        self.calls.clear()
        self.order, self.norms = [], []
        self.updates = self.clips = self.skips = 0
        self.sums = torch.zeros((3, 4), dtype=torch.double, device=self.run.device)

    def begin_step(self, epoch, step):
        require(self.epoch == epoch+1 and self.phase == "train", epoch)
        self.step = step
        self.capture = step == 0 and self.epoch in PROBES
        if self.stop.exists():
            raise RuntimeError("shared card pressure before next batch, keep last checkpoint")

    def observe(self, batch, outputs, parts, optimizer):
        y = batch["y_raw"]
        x = batch["x_raw"][:, -1:, :, :4]
        criterion = self.run.criterion
        final = criterion.denormalize(outputs["final_pred"].detach())
        z = criterion.denormalize(outputs["raw_pred"].detach())
        require(x.shape == y.shape == final.shape == z.shape == (len(y), 1, 1406, 4), y.shape)
        self.order.extend(batch["sample_index"].cpu().reshape(-1).tolist())
        err = (final - y).double().view(-1, 4)
        self.sums += torch.stack([err.abs().sum(0), err.square().sum(0),
                                  (z-y).double().reshape(-1, 4).square().sum(0)])
        if not self.capture:
            return
        self.capture = False
        t = self.trace
        self.trace = None
        loader = self.run.loaders["train"]
        before = rng(loader)
        values = [p.detach().clone() for p in self.model.parameters()]
        require(all(p.grad is None for p in self.model.parameters()), "not cleared")
        self.before_step = [step_number(optimizer, p) for p in self.params]
        require(torch.equal(z[:, 0], t["z"]) and torch.equal(x[:, 0], t["x"]), "batch alignment")
        require(torch.equal(parts["supervised_mse"], (final-y).square().mean())
                and torch.equal(parts["raw_mse"], (z-y).square().mean()), "objective units")
        terms = [parts["supervised_mse"], .5*parts["raw_mse"], parts["total_loss"]]
        require(torch.equal(terms[0]+terms[1], terms[2]), "objective mismatch")
        e = project_conservation(t["z"], t["w"])
        eq = criterion((e-criterion.mean)/criterion.std, y[:, 0])
        targets = [t["raw"], t["z"], t["logits"], t["w"], *self.params]
        grads, arrays = [], {}
        for label, term in zip(("final", "raw_half", "total", "E"), [*terms, eq]):
            g = torch.autograd.grad(term, targets, retain_graph=True, allow_unused=True)
            # The raw term uses an independent denormalization node, bypassing the projection.
            if label == "raw_half":
                require(g[1] is None and g[2] is None and g[3] is None
                        and all(v is None for v in g[4+self.nhead:]), "raw reached projection")
            group = [torch.zeros_like(p) if v is None else v.detach() for v, p in zip(g, targets)]
            if label == "total":
                self.expected = group[4:]
            dz = group[0] / criterion.std
            direct = dz if label == "raw_half" else group[1]
            if label == "total":
                direct = direct + grads[1]["direct"]
            grad = dict(z=dz, direct=direct, via_w=dz-direct, logits=group[2], w=group[3],
                        head=torch.cat([v.flatten() for v in group[4:4+self.nhead]]),
                        mlp=torch.cat([v.flatten() for v in group[4+self.nhead:]]))
            grads.append(grad)
            arrays.update({label+"_"+k: v.cpu().numpy() for k, v in grad.items()})
        require(before == rng(loader) and all(p.grad is None and torch.equal(p, val)
                for p, val in zip(self.model.parameters(), values)), "probe changed state")
        require(self.before_step == [step_number(optimizer, p) for p in self.params], "optimizer mutated")
        choice = t["choice"]
        active = ((choice[..., None] >> torch.arange(4, device=x.device)) & 1).bool()
        hit = (t["j"]-t["x"].clamp_min(0)).abs() <= JOINT_FEASIBILITY_ATOL
        positive = t["x"] > 0
        require(not bool(grads[0]["direct"][active].any()), "pinned direct derivative")
        def masks(mask):
            def counts(v):
                return v.sum((0, 1)).tolist()
            return dict(count=counts(mask), rate=mask.float().mean((0, 1)).tolist(),
                        zero=counts(mask & ~positive), positive=counts(mask & positive),
                        by_number=torch.bincount(mask.sum(-1).flatten(), minlength=5).tolist())
        def triple(key, mask=None):
            return additivity(*(g[key] if mask is None else g[key][mask] for g in grads[:3]))
        self.probe = dict(epoch=self.epoch, samples=len(y), points=choice.numel(), solver=t["info"],
                          mask16=torch.bincount(choice.flatten(), minlength=16).tolist(),
                          active=masks(active), hit=masks(hit), zero_positive_cut=0., hit_tol=JOINT_FEASIBILITY_ATOL,
                          min_w=float(t["w"].detach().min()), max_w=float(t["w"].detach().max()),
                          w_below_1e_6=float((t["w"] < 1e-6).float().mean()),
                          w_below_floor=int((t["w"] < 1e-12).sum()),
                          terms=[float(v.detach()) for v in terms], equality_mse=float(eq.detach()),
                          gradients={k: triple(k) for k in grads[0]},
                          structural_zero=["raw_half.logits", "raw_half.w", "raw_half.mlp", "raw_half.via_w"],
                          split={name: {k: triple(k, mask) for k in ("z", "direct", "via_w", "logits", "w")}
                                 for name, mask in (("active", active), ("free", ~active))},
                          equality_to_joint={str(i): {k: compare(grads[3][k][active.sum(-1)==i],
                                                                 grads[0][k][active.sum(-1)==i])
                                                      for k in ("z", "direct", "via_w", "logits", "w")}
                                             for i in range(5)},
                          rng_unchanged=True, grad_buffers_clear=True, parameters_unchanged=True)
        arrays.update({k: v.detach().cpu().numpy() for k, v in t.items() if torch.is_tensor(v)})
        arrays.update({k: batch[k].cpu().numpy() for k in ("sample_index", "target_slot", "day_type", "day_index")})
        arrays.update(y=y[:, 0].cpu().numpy(), E=e.detach().cpu().numpy(), native=final[:, 0].cpu().numpy(),
                      dates=np.array([self.run.package["days"]["train"][i//277] for i in self.order]),
                      edges=np.array(self.run.graph_info["node_ids"], dtype=str))
        atomic_write_npz(self.root/f"probe_{self.epoch:03}.npz", **arrays)

    def check_backward(self):
        if self.step or self.epoch not in PROBES:
            return
        error = max(float((p.grad-v).abs().max()) for p, v in zip(self.params, self.expected))
        require(all(torch.allclose(p.grad, v, atol=2e-5, rtol=5e-4)
                    for p, v in zip(self.params, self.expected)), "preclip gradient disagreement")
        self.probe.update(preclip_max_difference=error)
        del self.expected

    def step_done(self, optimizer, norm, skipped, scale):
        require(math.isfinite(norm) and not skipped, ("nonfinite or skipped", self.epoch, self.step, norm))
        self.norms.append(norm)
        self.clips += int(scale < 1)
        self.updates += int(not skipped)
        self.skips += int(skipped)
        if not self.step and self.epoch in PROBES:
            increments = [step_number(optimizer, p)-n for p, n in zip(self.params, self.before_step)]
            require(set(increments) == {1}, increments)
            self.probe.update(adam_step_increments=increments, global_preclip=norm, clip_scale=scale)
            write(self.root/f"probe_{self.epoch:03}.json", self.probe)
            print("live probe", self.epoch, self.probe["terms"], self.probe["mask16"],
                  "preclip error", self.probe["preclip_max_difference"], flush=True)
        if (self.step+1) % 100 == 0 or self.updates == 347:
            print("training", self.epoch, self.updates, len(self.order), "norm", norm, flush=True)
        if self.updates == 347:
            self.ledger["train_calls"] = dict(self.calls)
            self.calls.clear()
            self.phase = "validation"

    def validation(self, per_seed):
        require({int(k) for k in per_seed} == set(range(42, 47))
                and all(int(v["sample_count"]) == 1108 for v in per_seed.values()), "validation coverage")
        self.ledger.update(validation_calls=dict(self.calls), validation=per_seed)
        self.calls.clear()
        self.phase = "monitor"

    def end_epoch(self, row, start, anomalies):
        require(self.updates == 347 and sorted(self.order) == list(range(5540)), "training coverage")
        require(self.ledger["train_calls"]["points"] == self.ledger["validation_calls"]["points"] == 7789240,
                "joint projection coverage")
        means = (self.sums.cpu().numpy() / 7789240)
        for key, expected in (("train_supervised_mse", means[1].mean()), ("train_raw_mse", means[2].mean()),
                              ("train_total_loss", means[1].mean()+.5*means[2].mean()),
                              ("val_objective_loss", row["val_objective_final"]+.5*row["val_objective_raw"])):
            require(np.isclose(row[key], expected, rtol=2e-6), (key, row[key], expected))
        for key, field in (("selection_value", "inflow_mae"), ("val_objective_loss", "objective_loss")):
            expected = np.mean([v[field] for v in self.ledger["validation"].values()])
            require(np.isclose(row[key], expected, rtol=1e-10), (key, expected))
        self.ledger.update(updates=self.updates, samples=len(self.order), skipped=self.skips, nonfinite=0,
                           clips=self.clips, clip_fraction=self.clips/self.updates, train_order=self.order,
                           norms=np.quantile(self.norms, [0,.5,.9,.95,.99,1]).tolist(),
                           train_mae=means[0].tolist(), train_mse=means[1].tolist(), train_raw_mse=means[2].tolist(),
                           monitor_calls=dict(self.calls), history=row, anomalies=anomalies,
                           seconds=time.perf_counter()-start, **peak_memory_mb(self.run.device))
        write(self.root/f"epoch_{self.epoch:03}.json", self.ledger)
        self.calls.clear()
        require(not any("joint_projection" in a or "switch epoch" in a for a in anomalies), anomalies)

    def final_pass(self):
        self.calls.clear()
        self.phase = "selected"
        torch.cuda.reset_peak_memory_stats(self.run.device)

    def finish(self, anomalies):
        write(self.root/"final.json", dict(calls=dict(self.calls), anomalies=anomalies, **peak_memory_mb(self.run.device)))
        require(not any("best_intervention" in a or "joint_projection" in a for a in anomalies), anomalies)
