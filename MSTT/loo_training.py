"""Role-specific initialization, objective and epoch evidence for the three LOO fits."""

import numpy as np
import torch

from data_root import output_root
from MSTT.loo_contract import expect, training_manifest
from MSTT.model.conservation import conservation_residual
from MSTT.model.functional_routing import digest
from MSTT.model.road_independent import attach_router
from MSTT.run_contract import BEST, read_object, sha256_file
from MSTT.softmix_evidence import (ALLOW, COUNTS, EARLY, EDGES, Evidence, check, flatten,
                                   atomic_write_json, atomic_write_npz)
from MSTT.utils.losses import conservation_objective

ROUTER = "blocks.0.ffn.router."


def frozen_digest(state):
    return digest((k, state[k]) for k in sorted(state) if not k.startswith(ROUTER))


def check_frozen(cfg, state):
    parent = cfg["loo_identity"]["parent"]
    if parent:
        check(frozen_digest(state) == parent["frozen"], f"changed frozen tensors in {cfg['run_id']}")


def freeze(model, role):
    model.router_only = role != "S1"
    if model.router_only:
        model.requires_grad_(False)
        model.blocks[0].ffn.router.requires_grad_(True)
        model.eval()


def initialize(run, model, resume):
    cfg = run.config
    role, identity = cfg["loo_role"], cfg["loo_identity"]
    check(run.data_file_sha256 == identity["train_sha256"] and
          run.graph_info["graph_sha256"] == identity["sources"]["graph"], identity)
    if resume:
        path = run.run_dir / "expert_initialization.json"
        model.road_expert_init = read_object(path)
        expect(path, "identity", model.road_expert_init.get("identity"), identity)
        expect(path, "parameter_counts", model.road_expert_init.get("parameter_counts"), model.parameter_counts())
        return
    parent = identity["parent"]
    report = model.road_expert_init
    if role in ("R","S2"):
        from MSTT.afr_runtime import TARGET
        path = (TARGET if parent["cpu2"] else output_root()) / parent["result_rel"] / BEST
        check(path.parent.name == parent["run_id"] and sha256_file(path) == parent["sha256"], path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        saved = payload["config"]
        check(saved["run_id"] == parent["run_id"] and payload["epoch"]+1 == parent["epoch"]
              and saved["dataset_id"] == cfg["dataset_id"] and payload["data_file_sha256"] == run.data_file_sha256
              and saved["experiment_id"] == parent["experiment_id"], path)
        ffn = model.blocks[0].ffn
        check((role=="R")==hasattr(ffn,"router"),"wrong parent architecture")
        model.load_state_dict(payload["model_state_dict"], strict=True)
        report["parent_state"] = digest(model.state_dict().items())
        if role == "S2":
            check(saved["loo_role"]=="S1" and saved["loo_identity"]["code"]==identity["code"],path)
            model.config = run.model_config
            attach_router(model)
        else:
            report["old_router"] = digest(ffn.router.state_dict().items())
            with torch.no_grad():
                ffn.router.weight.zero_()
                ffn.router.bias.zero_()
        freeze(model, role)
        check_frozen(cfg, model.state_dict())
        report["router_start"] = digest(ffn.router.state_dict().items())
        report["experts"] = {"source": parent, "construction_before_load": report["experts"]}
    report.update(identity=identity, state=digest(model.state_dict().items()), parameter_counts=model.parameter_counts(),
                  trainable={k: p.numel() for k, p in model.named_parameters() if p.requires_grad},
                  parameters={k: p.numel() for k, p in model.named_parameters()})


def check_optimizer(model, optimizer, cfg):
    from MSTT.model.road_experts import assert_expert_training_ready
    if not model.router_only:
        check(not hasattr(model.blocks[0].ffn, "router") and len(model.head) == 4, "S1 structure")
        assert_expert_training_ready(model, optimizer)
        return
    names = {k for k, p in model.named_parameters() if p.requires_grad}
    expected = set(model.blocks[0].ffn.router.parameters())
    actual = [p for g in optimizer.param_groups for p in g["params"]]
    check(names == {ROUTER+"weight", ROUTER+"bias"} and len(actual) == 2 and set(actual) == expected
          and sum(p.numel() for p in actual) == 4612 and set(optimizer.state) <= expected, names)
    for group in optimizer.param_groups:
        for p in group["params"]:
            check(group["weight_decay"] == (cfg["weight_decay"] if p.ndim == 2 else 0), "wrong router decay")
    check_frozen(cfg, model.state_dict())


def projection_report(run, ffn, outputs):
    diff = run.criterion.denormalize(outputs["candidate_final"]) - run.criterion.denormalize(outputs["candidate_raw"])
    return [dict(expert=e, coefficient=outputs["candidate_coefficients"][:, ffn.eligible == e].mean((0, 1)).tolist(),
                 correction=diff[:, ffn.eligible == e].mean((0, 1)).tolist()) for e in range(4)]


def errors(criterion, out, y):
    target = y.unsqueeze(-2).expand_as(out["candidate_final"])
    return tuple(criterion.elementwise(out["candidate_"+k], target) for k in ("final", "raw"))


def cells(ffn, final, raw):
    """[class, compact slot, I / final MAE4 / raw MAE4], sums across windows and roads."""
    values = torch.stack((final[..., 0], final.mean(-1), raw.mean(-1)), -1).flatten(0, 1)
    return torch.stack([values[:, ffn.class_ids == c].double().sum((0, 1)) for c in range(4)])


def route_summary(weights, ids):
    rows = []
    for c in range(4):
        x = weights[:, ids == c].reshape(-1, 4)
        p = x.mean(0, dtype=np.float64)
        peak = x.max(1, keepdims=True)
        ties = x == peak
        votes = ties.sum(1)
        top = (ties/votes[:, None]).mean(0)
        entropy = -(x*np.log(x.clip(min=1e-38))).sum(1)
        for e in range(4):
            if c == e:
                continue
            w = x[:, e]
            rows.append([c, e, len(w), p[e], top[e], peak.mean(), ((votes > 1) & ties[:,e]).mean(),
                         entropy.mean(), np.exp(entropy).mean(), -np.dot(p, np.log(p.clip(min=1e-38))),
                         (w < .01).mean(), (w > .95).mean(), (w > .99).mean(), *np.quantile(w, [.05,.5,.95]),
                         (votes > 1).mean()])
    return np.asarray(rows)


ROUTE_COLUMNS = ("cls expert n weight top1 max_weight tie entropy effective group_entropy "
                 "lt01 gt95 gt99 p05 p50 p95 group_tie").split()


class Recorder(Evidence):
    """Reuse the v2 snapshot cadence and batch reductions, keep a separate versioned inventory."""
    def __init__(self, run, model, start):
        self.run, self.model = run, model
        self.root = run.run_dir / "monitoring/loo_v3"
        self.manifest = self.root / "manifest.json"
        self.source = run.config["loo_identity"]["code"]
        self.rows, self.routes = [], []
        self.current = {}
        self.offset = self.updates = 0
        block = model.blocks[0]
        self.ffn = block.ffn
        ids = self.ffn.class_ids
        self.indices = [torch.where(ids == i)[0] for i in range(4)]
        self.edges = torch.tensor(EDGES[1:-1], device=ids.device)
        modules = {"router": self.ffn.router} if model.router_only else {
            **{f"F{i}": m for i, m in enumerate(self.ffn.experts)},
            **{f"head{i}": m for i, m in enumerate(model.head)},
            "T": block.temporal, "S": block.spatial, "projection": model.projection}
        self.groups = [list(m.parameters()) for m in modules.values()]
        if start:
            self.meta = verify(self.root, run.config, start)
            self.offset = start*((len(run.datasets["train"])+15)//16)
            self.meta["files"] = {k:v for k,v in self.meta["files"].items() if v["epoch_no"] <= start}
        else:
            self.meta = dict(schema=3, identity=run.config["loo_identity"], groups=list(modules),
                             samples=len(run.datasets["train"]), files={}, edges=EDGES,
                             cell="weight weight_squared entropy top1 zeros gt95 gt99",
                             decision="n max_weight ties inverse_squared_sum", route_columns=ROUTE_COLUMNS,
                             candidate_sums="class x eligible_slot x [I,final_MAE4,raw_MAE4]",
                             dropout_active=not model.router_only,
                             dropout={k: m.p for k, m in model.named_modules() if isinstance(m, torch.nn.Dropout)})
            self.snapshot(model, "init", 0, -1, -1)
            atomic_write_json(self.manifest, self.meta)

    def weights(self, weights):
        super().weights(weights)
        self.routes.append(weights.cpu())
        if not self.rows and not self.offset:
            check((weights[:, self.ffn.allowed]-1/3).abs().max() <= 1e-6, "first batch is not uniform")

    def objective(self, out, batch, epoch, step):
        y = batch["y_raw"]
        where = (self.run.config["run_id"], epoch, step)
        if self.model.router_only:
            check(not any(m.training for m in self.model.modules() if m is not self.ffn.router)
                  and self.ffn.router.training, (where, "frozen mode"))
            check(self.current["qc"][:, :5].sum() == 0, (where, "routing"))
            prediction = self.run.criterion.denormalize(out["final_pred"])
            post = (prediction.detach()-y).abs()
            pre = (self.run.criterion.denormalize(out["raw_pred"].detach())-y).abs()
            self.current["I"] = post[...,0].mean()
            self.current["class_sums"] = cells(self.ffn,post.unsqueeze(-2),pre.unsqueeze(-2)).squeeze(1)
            loss, parts = conservation_objective(self.run.criterion, out, y, self.run.config)
        else:
            final, raw = errors(self.run.criterion, out, y)
            check(final.shape == (len(y), 1, 1406, 3, 4), where)
            self.current = dict(candidate_sums=cells(self.ffn, final.detach(), raw.detach()),
                                I=final.detach()[..., 0].mean())
            supervised, pre = final.mean(), raw.mean()
            loss = supervised + .5*pre
            parts = dict(supervised_mae=supervised, raw_mae=pre, total_loss=loss)
        with torch.no_grad():
            for k, x in out.items():
                if not x.isfinite().all():
                    raise ValueError((where, k, (~x.isfinite()).nonzero()[0].tolist()))
                if k in ("candidate_final", "final_pred"):
                    residual = conservation_residual(self.run.criterion.denormalize(x)).abs()
                    check(residual.max() <= .001, (where, k, residual.argmax(), residual.max()))
            p = self.run.criterion.denormalize(out["candidate_raw"])
            self.current.update(J=loss.detach(), spread=(p.amax(-2)-p.amin(-2)).abs().mean())
        return loss, parts

    def norms(self):
        return torch.stack([flatten([p.grad for p in group]).norm() for group in self.groups])

    @torch.no_grad()
    def before(self, model, sampled):
        for name, p in model.named_parameters():
            check(p.requires_grad == (p.grad is not None), ("gradient connection", name, self.offset+len(self.rows)))
        self.current.update(gradient=self.norms())
        self.previous = [flatten(g) for g in self.groups]

    def postclip(self):
        self.current["postclip"] = self.norms()

    @torch.no_grad()
    def after(self, model, batch, epoch, step, skipped, norm, scale, lr):
        check(not skipped, "unexpected skipped update")
        delta = torch.stack([(flatten(g)-prev).norm() for g,prev in zip(self.groups, self.previous)])
        self.current.update(change=delta, lr=lr, global_norm=norm, clip_scale=scale, batch_size=len(batch["x"]),
                            step_index=step,global_step=self.offset+step,
                            sample_index=batch["sample_index"].reshape(-1), target_slot=batch["target_slot"].reshape(-1))
        self.rows.append(self.current)
        self.current = {}
        if epoch == 0 and step+1 in EARLY:
            self.snapshot(model, "step", 1, step, step+1)

    def end(self, model, epoch):
        check_frozen(self.run.config, model.state_dict())
        data = {}
        for key, first in self.rows[0].items():
            values = [row[key] for row in self.rows]
            if torch.is_tensor(first):
                join = torch.cat if key in ("sample_index", "target_slot") else torch.stack
                data[key] = join(values).cpu().numpy()
            else:
                data[key] = np.asarray(values)
        if self.routes:
            data["routing"] = route_summary(torch.cat(self.routes).numpy(), self.ffn.class_ids.cpu().numpy())
            self.routes.clear()
        data.update(n=data["batch_size"][:,None,None]*COUNTS[:,None]*ALLOW,
                    offsets=np.r_[0, data["batch_size"].cumsum()], epoch=epoch+1)
        name = f"online/epoch_{epoch+1:03d}.npz"
        atomic_write_npz(self.root / name, **data)
        check(all(np.isfinite(x).all() for x in data.values()), name)
        step = len(self.rows)-1
        self.register(name, "online", epoch+1, step, self.offset+step)
        self.snapshot(model, "epoch", epoch+1, step, epoch+1)
        atomic_write_json(self.manifest, self.meta)
        self.offset += len(self.rows)
        self.rows.clear()


def verify(root, cfg, epochs):
    meta = training_manifest(root/"manifest.json", cfg["loo_identity"])
    expect(root/"manifest.json", "route_columns", meta.get("route_columns"), ROUTE_COLUMNS)
    names = {"snapshots/init.pt", *(f"snapshots/step_{k:03d}.pt" for k in EARLY)}
    for epoch in range(1, epochs+1):
        online = f"online/epoch_{epoch:03d}.npz"
        names.update([online, f"snapshots/epoch_{epoch:03d}.pt"])
        with np.load(root/online) as z:
            sizes, n = z["batch_size"], z["n"]
            check(np.array_equal(np.sort(z["sample_index"]), np.arange(5540)) and int(z["epoch"]) == epoch
                  and np.array_equal(z["target_slot"],z["sample_index"]%277+11)
                  and np.array_equal(z["step_index"],np.arange(347))
                  and np.array_equal(z["global_step"],(epoch-1)*347+np.arange(347))
                  and np.array_equal(sizes, [16]*346+[4]) and np.array_equal(z["offsets"], np.r_[0,sizes.cumsum()])
                  and np.array_equal(n, sizes[:,None,None]*COUNTS[:,None]*ALLOW)
                  and all(np.isfinite(z[k]).all() for k in z.files)
                  and z["gradient"].shape == z["postclip"].shape == z["change"].shape == (347,len(meta["groups"])), online)
            if cfg["loo_role"] == "S1":
                check("routing" not in z and z["candidate_sums"].shape == (347,4,3,3), online)
            else:
                check(z["routing"].shape == (12,len(ROUTE_COLUMNS)) and z["class_sums"].shape==(347,4,3)
                      and not z["qc"][..., :5].any()
                      and np.array_equal(z["decision"][...,0],sizes[:,None]*COUNTS)
                      and z["qc"][...,5].max()<=1e-6
                      and np.array_equal(z["hist"].sum(-1), n)
                      and np.allclose(z["cell"][..., [0,3]].sum(2), n.max(2)[...,None], rtol=1e-6), online)
    for name in names:
        record = meta["files"][name]
        stem = (root/name).stem
        epoch = int(stem[-3:]) if stem.startswith("epoch") else int(stem.startswith("step"))
        step = int(stem[-3:])-1 if stem.startswith("step") else 346 if epoch else -1
        check(record["epoch_no"]==epoch and record["epoch_index"]==epoch-1 and record["step_index"]==step
              and record["global_step"]==347*max(epoch-1,0)+step and record["bytes"]==(root/name).stat().st_size
              and record["sha256"] == sha256_file(root/name) and record["source"] == cfg["loo_identity"]["code"], name)
    if epochs == 100:
        check(set(meta["files"]) == names, root)
    return meta
