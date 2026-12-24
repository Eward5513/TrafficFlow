"""Training-only VJP, post-clip addition and evidence for the continuous projection."""
import hashlib
import json
import math
import pickle
import random

import numpy as np
import torch

from MSTT.count_monitor import PROBES, save_checked
from MSTT.model.functional_routing import digest
from MSTT.model.projection_teacher import allocation, geometry
from MSTT.projection_aux_truth import MANIFEST, training_reference


def check(ok, name):
    if not ok:
        raise RuntimeError(f"projection supervision: {name}")


def flat(values):
    return torch.cat([v.detach().reshape(-1) for v in values if v is not None])


def compare(actual, reference):
    check([g is None for g in actual] == [g is None for g in reference], "gradient presence")
    ref = flat(reference).double()
    diff = flat(actual).double() - ref
    l2, scale = float(diff.norm()), float(ref.norm())
    check(l2 <= 5e-5 * max(1., scale), (l2, scale))
    return dict(l2=l2, maximum=float(diff.abs().max()), reference=scale)


def rng(loader):
    return (digest([("torch", torch.get_rng_state()), ("cuda", torch.cuda.get_rng_state()),
                    ("loader", loader.generator.get_state())]),
            hashlib.sha256(pickle.dumps((random.getstate(), np.random.get_state()))).hexdigest())


def steps(optimizer):
    return [int(optimizer.state.get(p, {}).get("step", 0)) for g in optimizer.param_groups for p in g["params"]]


class Supervision:
    setting = "projection_aux"

    def __init__(self, run, model, optimizer):
        self.run, self.optimizer = run, optimizer
        self.path = run.run_dir / self.setting
        self.path.mkdir(exist_ok=True)
        self.cfg = run.config[self.setting]
        values, weekdays = training_reference(run.package["days"]["train"])
        self.truth = torch.from_numpy(values).to(run.device)
        self.weekdays = torch.from_numpy(weekdays).to(run.device)
        self.named = dict(model.named_parameters())
        self.params = tuple(self.named.values())
        self.phi = tuple(model.projection.mlp.parameters())
        self.ids = {id(p) for p in self.phi}
        self.names = {k: p.numel() for k, p in self.named.items() if id(p) in self.ids}
        check(len(self.ids) == len(self.phi) == 4 and sum(self.names.values()) == 3364, self.names)
        check(model.parameter_count() == 699464 and all(p.requires_grad for p in self.params), "parameter count")
        opt = [id(p) for group in optimizer.param_groups for p in group["params"]]
        check(sorted(opt) == sorted(map(id, self.params)) and not optimizer.state, "AdamW membership")
        init = dict(initialization=digest(self.named.items()), mlp=self.names, parameters=model.parameter_count(),
                    signature=self.cfg, probes=list(PROBES), train_sha256=run.data_file_sha256,
                    optimizer_fresh=True, unique=True, physical_manifest=MANIFEST)
        file = self.path / "init.json"
        if file.exists():
            check(json.loads(file.read_text()) == init, "resume initialization")
        else:
            save_checked(file, init)

    def begin(self, epoch):
        check(set(steps(self.optimizer)) == {347 * epoch}, "restored step count")
        self.epoch, self.stats, self.sums = epoch, [], []
        self.residuals = []
        self.indices = []

    def prepare(self, step, batch, outputs, main):
        self.step = step
        self.probe = step == 0 and self.epoch in PROBES
        w = outputs["correction_weights"]
        with torch.no_grad():
            z = self.run.criterion.denormalize(outputs["raw_pred"]).detach()
            idx = batch["sample_index"].reshape(-1)
            check(((batch["target_slot"].reshape(-1) == idx % 277 + 11)
                   & (batch["window_start_slot"].reshape(-1) == idx % 277)
                   & (batch["day_index"].reshape(-1) == self.weekdays.index_select(0,idx))).all(), "target key")
            self.indices.append(idx)
            r, m, d, _ = geometry(z, batch["y_raw"], train_reference=self.truth.index_select(0,idx).double())
            mask = m > self.cfg["epsilon"]
            x = allocation(d, m, self.cfg["teacher"])
            check(((x.sum(-1, keepdim=True)-m).abs() < 1e-8).all() & (x >= 0).all(), "simplex")
            # Invalid positions contribute neither a label nor a derivative.
            target = (x / torch.where(mask, m, 1.)).to(w.dtype)
            n = mask.sum()
            self.residuals.append(r.flatten())
            self.sums.append(torch.cat((n.view(1).double(),
                                        (w * mask).reshape(-1, 4).sum(0, dtype=torch.float64),
                                        (target * mask).reshape(-1, 4).sum(0, dtype=torch.float64))))
        aux = ((w - target).square() * mask).sum() / (4 * n.clamp_min(1))
        check(torch.isfinite(aux), "nonfinite auxiliary loss")
        self.aux_loss = aux.detach()
        if self.probe:
            loader = self.run.loaders["train"]
            before = rng(loader), digest(self.named.items()), steps(self.optimizer)
            self.reference = torch.autograd.grad(main, self.params, retain_graph=True, allow_unused=True)
            indices = batch["sample_index"].reshape(-1).tolist()
            days = self.run.package["days"]["train"]
            samples = [[i, days[i // 277], i % 277 + 11] for i in indices]
            self.record = dict(epoch=self.epoch, step=step, samples=samples, main=float(main.detach()),
                               aux=float(self.aux_loss), valid=int(n), rng=list(before[0]), parameters=before[1],
                               optimizer_step=before[2][0], mlp=self.names)
            if self.epoch == 0:
                check((w == .25).all(), "initial softmax")
                first = dict(samples=samples, loss=float(main.detach()), raw=digest([("z", z)]),
                             weights=digest([("w", w)]), initial=before[1])
                save_checked(self.path/"first.json", first)
                np.savez(self.path/"first.npz", raw=z.cpu().numpy(), weights=w.detach().cpu().numpy(),
                         indices=np.array(indices), main=first["loss"])
        self.extra = torch.autograd.grad(aux, self.phi, retain_graph=True, create_graph=False, allow_unused=False)
        check(all(p.grad is None for p in self.params), "VJP wrote .grad")
        if self.probe:
            check(before == (rng(loader), digest(self.named.items()), steps(self.optimizer)), "probe mutated state")
            self.record.update(no_grad_writes=True, rng_parameters_steps_unchanged=True)

    @torch.no_grad()
    def before_clip(self):
        self.raw = flat(p.grad for p in self.phi)
        if self.probe:
            self.record["backward"] = compare([p.grad for p in self.params], self.reference)

    @torch.no_grad()
    def compose(self, norm, scale, skipped):
        check(not skipped and math.isfinite(norm), "skipped/nonfinite main update")
        if self.probe:
            before = [None if p.grad is None else p.grad.clone() for p in self.params]
            ref_norm = torch.stack([v.norm() for v in self.reference if v is not None]).norm()
            factor = (5. / (ref_norm + 1e-6)).clamp(max=1.)
            clipped = [None if v is None else v * factor for v in self.reference]
            self.record.update(preclip=norm, scale=scale, reference_norm=float(ref_norm),
                               reference_scale=float(factor), clipped=compare(before, clipped))
            check(abs(float(factor)-scale) <= 5e-5, "clip coefficient")
        self.old = flat(self.phi)
        main = flat(p.grad for p in self.phi)
        for p, g in zip(self.phi, self.extra):
            check(p.grad is not None, "missing main MLP gradient")
            p.grad.add_(g, alpha=self.cfg["lambda_aux"])
        actual = flat(p.grad for p in self.phi)
        extra = flat(self.extra) * self.cfg["lambda_aux"] if self.extra else torch.zeros_like(main)
        check(torch.isfinite(actual).all() & torch.isfinite(extra).all(), "nonfinite MLP update")
        if self.probe:
            self.verify(before, clipped)
        a, b = main.double(), extra.double()
        na, nb = a.norm(), b.norm()
        self.metrics = torch.stack((self.raw.double().norm(), na, nb, actual.double().norm(),
                                    flat(p.grad for p in self.params).double().norm(),
                                    a.dot(b), self.aux_loss.double()))
        self.control = [norm, scale]
        self.extra = None

    def verify(self, before, clipped):
        additions = {id(p): g * self.cfg["lambda_aux"] for p, g in zip(self.phi, self.extra)}
        if not additions:
            # The unsupervised control must leave every clipped tensor exactly unchanged.
            check(all(torch.equal(p.grad, old) for p, old in zip(self.params, before)
                      if id(p) in self.ids), "unexpected projection gradient injection")
            additions = {id(p): torch.zeros_like(p) for p in self.phi}
        groups = {k: dict(elements=0, tensors=0, maximum=0., absent=0) for k in ("head", "tsf", "embedding", "other")}
        expected, deltas, checks = [], [], {}
        for (name, p), old, ref in zip(self.named.items(), before, clipped):
            if id(p) in additions:
                expected.append(ref + additions[id(p)])
                delta = p.grad - old
                deltas.append(delta)
                checks[name] = compare([delta], [additions[id(p)]])
                continue
            expected.append(ref)
            group = ("head" if name.startswith("head.") else "tsf" if name.startswith("blocks.")
                     else "embedding" if name.startswith(("embedding.", "adaptive.")) else "other")
            g = groups[group]
            g["tensors"] += 1
            g["elements"] += p.numel()
            check((old is None) == (p.grad is None), name)
            if old is None:
                g["absent"] += 1
            else:
                g["maximum"] = max(g["maximum"], float((p.grad-old).abs().max()))
                check(torch.equal(old, p.grad), name)
        self.record.update(isolation=groups, increments=checks,
                           delta=compare(deltas, list(additions.values())),
                           combined=compare([p.grad for p in self.params], expected))
        self.reference = None

    @torch.no_grad()
    def after_step(self):
        check(set(steps(self.optimizer)) == {347*self.epoch+self.step+1}, "AdamW missed or extra update")
        update = (flat(self.phi) - self.old).double().norm()
        row = torch.cat((self.metrics, update.view(1), self.metrics.new_tensor(self.control)))
        check(torch.isfinite(row).all(), "nonfinite gradient or optimizer step")
        self.stats.append(row)
        if self.probe:
            self.record.update(update=float(update), combined_global=float(self.metrics[4]))
            save_checked(self.path/f"probe_{self.epoch:03d}.json", self.record)
            print("gradient isolation verified", self.epoch+1, self.record["combined"], flush=True)
        if self.step % 100 == 0:
            value = "off" if self.cfg.get("direction") == "off" else float(self.aux_loss)
            print("aux update", self.epoch+1, self.step+1, value, flush=True)

    def finish(self, history_row):
        rows, sums = torch.stack(self.stats).cpu().numpy(), torch.stack(self.sums).cpu().numpy()
        r = torch.cat(self.residuals)
        m = r.abs()
        check(len(rows) == 347 and r.numel() == 5540*1406 and np.isfinite(rows).all(), "epoch coverage")
        check(torch.equal(torch.cat(self.indices).sort().values, torch.arange(5540,device=r.device)), "unique keys")
        valid = sums[:, 0]
        count = int(valid.sum())
        main, aux = rows[:, 1], rows[:, 2]
        both = (main > 0) & (aux > 0)
        cosine = rows[both, 5] / (main[both] * aux[both])
        ratios = aux[main > 0] / main[main > 0]

        def summary(x):
            return dict(n=len(x), mean=float(x.mean()) if len(x) else None,
                        quantiles=np.quantile(x, [0,.05,.5,.95,1]).tolist() if len(x) else [])

        names = ["mlp_pre", "mlp_main", "mlp_aux", "mlp_combined", "global_combined",
                 "dot", "aux_mse", "update", "global_pre", "clip"]
        stats = {name:summary(col) for name, col in zip(names, rows.T)}
        stats.update(ratio=summary(ratios), cosine=summary(cosine))
        mse = float(np.dot(valid, rows[:, 6])/count) if count else None
        record = dict(epoch=self.epoch, updates=len(rows), cumulative=347*(self.epoch+1), points=r.numel(),
                      valid=count, valid_rate=count/r.numel(), empty=int((valid == 0).sum()), mse=mse,
                      predicted=sums[:, 1:5].sum(0).tolist(), target=sums[:, 5:].sum(0).tolist(),
                      positive=int((r > 0).sum()), zero=int((m == 0).sum()), near=int((m <= 1e-3).sum()),
                      protected=r.numel()-count, residual_mean=float(m.mean()),
                      residual_quantiles=torch.quantile(m, m.new_tensor([0,.05,.5,.95,.99,1])).tolist(),
                      clipped=int((rows[:, 9] < 1).sum()), above_five=int((rows[:, 4] > 5).sum()),
                      zero_main=int((main == 0).sum()), zero_aux=int((aux == 0).sum()),
                      conflicts=int((cosine < 0).sum()), defined=len(cosine), gradients=stats,
                      skipped=0, nonfinite=0, original_targets_checked=r.numel(), true_residual_nonzero=14)
        for name in ("predicted", "target"):
            record[name] = [v/count for v in record[name]] if count else None
        history_row.update(aux_valid=count, aux_weight_mse=mse, optimizer_steps=record["cumulative"])
        save_checked(self.path/f"epoch_{self.epoch:03d}.json", record)
        np.savez(self.path/f"steps_{self.epoch:03d}.npz", valid=valid, **dict(zip(names, rows.T)))
