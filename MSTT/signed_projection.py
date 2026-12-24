"""One-sided direction supervision and online evidence on the real training graph."""
import numpy as np
import torch

from MSTT.count_monitor import PROBES, save_checked
from MSTT.model.conservation import conservation_residual, project_conservation
from MSTT.model.functional_routing import digest
from MSTT.projection_aux import Supervision, check, compare, rng, steps


def direction_loss(w, m, t, mode):
    e = torch.relu(-t * w)
    if mode == "linear":
        return (m * e).mean()
    if mode == "square":
        return (m * e).square().mean()
    if mode == "weight_square":
        return (m * e.square()).mean()
    raise ValueError(mode)


def check_derivatives(aux, w, u, m, t, mode):
    gw, gu = torch.autograd.grad(aux, (w, u), retain_graph=True)
    with torch.no_grad():
        direct = -m*t if mode == "linear" else 2*w*(m.square() if mode == "square" else m)
        expected = torch.where(t*w < 0, direct, 0.) / w.numel()
        centered = expected - expected.mean(-1, keepdim=True)
        return dict(weight=compare([gw], [expected]), logits=compare([gu], [centered[:, 0]]),
                    direct_norm=float(gw.norm()), centered_norm=float(gu.norm()))


GRADIENTS = ("mlp_pre", "mlp_main", "mlp_aux", "mlp_combined", "global_combined",
             "dot", "aux_loss", "update", "global_pre", "clip")
OBSERVED = ("batch", "valid", "main", "projected_mae", "raw_mae", "wrong", "residual_mean",
            "residual_max", "weight_sd", "negative", "above_one", "allocation", "truth_errors",
            "sum_max", "replay_max", "post_max", "post_mean", "sum_mean", "replay_mean",
            "sum_p99", "replay_p99", "post_p99", "sum_over", "replay_over", "post_over",
            "algebra_max", "lr", "skipped", "nonfinite")


class DirectionMonitor(Supervision):
    setting = "signed_projection"

    def __init__(self, run, model, optimizer):
        super().__init__(run, model, optimizer)
        self.mode = self.cfg["direction"]
        check(model.projection.weight_mode == "signed" and self.cfg["alpha_proj"] == 1., self.cfg)
        check(all(not p.count_nonzero() for p in model.projection.mlp[-1].parameters()), "last linear")

    @torch.no_grad()
    def observe(self, batch, outputs, main):
        idx = batch["sample_index"].reshape(-1)
        y = batch["y_raw"]
        check(((batch["target_slot"].reshape(-1) == idx % 277 + 11)
               & (batch["window_start_slot"].reshape(-1) == idx % 277)
               & (batch["day_index"].reshape(-1) == self.weekdays.index_select(0,idx))).all()
              & (self.truth.index_select(0,idx) == y).all(), "original training keys or targets")
        self.indices.append(idx)
        criterion = self.run.criterion
        z, p = (criterion.denormalize(outputs[k]) for k in ("raw_pred", "final_pred"))
        w = outputs["correction_weights"].detach()
        r = conservation_residual(z).unsqueeze(-1)
        m = r.abs()
        s = z.new_tensor([1.,-1.,1.,-1.])
        t = (r*s*(y-z)).sign()
        final = (p-y).abs().mean()
        raw = (z-y).abs().mean()
        check(torch.equal(main, final+.5*raw) and torch.equal(r[...,0],outputs["raw_conservation_residual"]),
              "main loss or raw residual")
        replay = criterion.denormalize((project_conservation(z,w)-criterion.mean)/criterion.std)
        r64 = conservation_residual(z.double())
        ideal = z.double()+r64.unsqueeze(-1)*s*w.double()
        algebra = (conservation_residual(ideal)-r64*(1-w.double().sum(-1))).abs().max()
        errors = [(w.double().sum(-1)-1).abs(), (replay-p).abs().amax(-1), conservation_residual(p.double()).abs()]
        maxima = torch.stack([v.max() for v in errors])
        limits = maxima.new_tensor([1e-6,1e-4,1e-4])
        if not ((maxima <= limits).all() & (algebra <= 1e-9)):
            np.savez(self.path/f"violation_{self.epoch}_{self.step}.npz", index=idx.cpu().numpy(),
                     z=z.cpu().numpy(), w=w.cpu().numpy(), p=p.cpu().numpy(), y=y.cpu().numpy())
            raise ValueError(("projection QC", self.epoch, self.step, maxima.tolist(), float(algebra)))
        n = r.numel()
        self.sums.append(torch.stack([
            r.new_tensor(len(idx)), r.new_tensor(n), main.detach(), final, raw, (t*w < 0).sum(),
            m.mean(), m.max(), w.std(unbiased=False), (w < 0).sum(), (w > 1).sum(),
            (p-z).abs().sum(-1).mean(), conservation_residual(y).count_nonzero(),
            *maxima, errors[2].mean(), errors[0].mean(), errors[1].mean(),
            *(v.flatten().kthvalue((99*n+99)//100).values for v in errors),
            *((v > threshold).sum() for v,threshold in zip(errors,limits)),
            algebra, r.new_tensor(self.optimizer.param_groups[0]["lr"]), r.new_zeros(()), r.new_zeros(())]))
        self.residuals.append(m.flatten())
        return z, m, t

    def prepare(self, step, batch, outputs, main):
        self.step = step
        self.probe = step == 0 and self.epoch in PROBES
        w, u = outputs["correction_weights"], outputs["signed_logits"]
        z, m, t = self.observe(batch, outputs, main)
        if self.probe:
            loader = self.run.loaders["train"]
            before = rng(loader), digest(self.named.items()), steps(self.optimizer)
            self.reference = torch.autograd.grad(main, self.params, retain_graph=True, allow_unused=True)
            indices = batch["sample_index"].reshape(-1).tolist()
            days = self.run.package["days"]["train"]
            samples = [[i, days[i//277], i%277+11] for i in indices]
            expected = .25 + (u.detach()-u.detach().mean(-1, keepdim=True))
            check(torch.equal(w[:,0],expected), "centered MLP weights")
            self.record = dict(epoch=self.epoch, step=step, samples=samples, main=float(main.detach()),
                               mode=self.mode, valid=m.numel(), denominator=w.numel(), rng=list(before[0]),
                               parameters=before[1], optimizer_step=before[2][0], mlp=self.names,
                               observed=dict(zip(OBSERVED,self.sums[-1].tolist())))
            if not self.epoch:
                check((w == .25).all(), "initial weights")
                first = dict(samples=samples, loss=float(main.detach()), raw=digest([("z",z)]),
                             weights=digest([("w",w)]), initial=before[1])
                save_checked(self.path/"first.json",first)
                np.savez(self.path/"first.npz", raw=z.cpu().numpy(), weights=w.detach().cpu().numpy(),
                         indices=np.asarray(indices), main=first["loss"])
        if self.mode == "off":
            self.extra = ()
            self.aux_loss = w.new_zeros(())  # Internal row layout only. No auxiliary loss or VJP.
        else:
            aux = direction_loss(w,m,t,self.mode)
            self.aux_loss = aux.detach()
            if self.probe:
                self.record["derivatives"] = check_derivatives(aux,w,u,m,t,self.mode)
            self.extra = torch.autograd.grad(aux, self.phi, retain_graph=True)
        check(all(p.grad is None for p in self.params), "VJP wrote .grad")
        if self.probe:
            check(before == (rng(loader),digest(self.named.items()),steps(self.optimizer)), "probe mutated state")
            self.record.update(no_grad_writes=True, rng_parameters_steps_unchanged=True,
                               aux=None if self.mode=="off" else float(self.aux_loss))

    def finish(self, history_row):
        rows = torch.stack(self.stats).cpu().numpy()
        observed = torch.stack(self.sums).cpu().numpy()
        check(rows.shape == (347,len(GRADIENTS)) and observed.shape == (347,len(OBSERVED))
              and np.isfinite(rows).all() and np.isfinite(observed).all(), "step shape or nonfinite")
        data = {**dict(zip(GRADIENTS,rows.T)), **dict(zip(OBSERVED,observed.T))}
        data["step"] = np.arange(347)+347*self.epoch+1
        check(np.array_equal(data["batch"], [16]*346+[4]) and np.array_equal(data["valid"],data["batch"]*1406)
              and data["truth_errors"].sum()==14 and data["valid"].sum()==5540*1406,"tail and coverage")
        order = torch.cat(self.indices)
        check(torch.equal(order.sort().values, torch.arange(5540,device=order.device)), "unique keys")
        if self.mode == "off":
            check(np.array_equal(data["mlp_main"],data["mlp_combined"]), "control gradient")
            for key in ("mlp_aux","dot","aux_loss"):
                del data[key]
        np.savez(self.path/f"steps_{self.epoch:03d}.npz", **data)
        q = torch.quantile(torch.cat(self.residuals), order.new_tensor([.05,.5,.95,.99,1.],dtype=torch.float32))
        record = dict(epoch=self.epoch, updates=len(rows), cumulative=int(data["step"][-1]), mode=self.mode,
                      points=int(data["valid"].sum()), true_residual_nonzero=int(data["truth_errors"].sum()),
                      residual_quantiles=q.tolist(), skipped=0, nonfinite=0,
                      zero_main=int((data["mlp_main"]==0).sum()), zero_pre=int((data["mlp_pre"]==0).sum()),
                      zero_aux=int((data["mlp_aux"]==0).sum()) if self.mode!="off" else None)
        save_checked(self.path/f"epoch_{self.epoch:03d}.json",record)
        history_row.update(optimizer_steps=record["cumulative"])
