"""Detached observations of real updates. Only last_checkpoint commits an epoch."""
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from MSTT.run_contract import sha256_file
from reimplementation.common.utils.atomic_io import atomic_write_bytes, atomic_write_json, atomic_write_npz

EDGES = [0, .001, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]
EARLY = [2**i for i in range(9)]
GROUPS = [f"F{i}" for i in range(4)] + ["router"] + [f"router{i}" for i in range(4)]
COUNTS = np.array([421, 282, 281, 422])
ALLOW = ~np.eye(4, dtype=bool)


def identity(cfg):
    return {k: cfg[k] for k in ("run_id", "dataset_id", "experiment_id", "schedule_sha256",
                                "road_class_sha256", "calendar_sha256", "normalization_sha256",
                                "model_seed", "train_sampling_seed", "epochs", "batch_size",
                                "softmix_record_version", "physical_definition_version")}


def groups(model, gradients=False):
    ffn = model.blocks[0].ffn
    def values(module):
        return [p.grad if gradients else p.detach() for p in module.parameters()]
    router = values(ffn.router)
    return ([values(m) for m in ffn.experts] + [router] +
            [[None if p is None else p[i] for p in router] for i in range(4)])


def flatten(group):
    return torch.cat([p.reshape(-1) for p in group if p is not None])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, cfg, epochs):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    check(meta["schema"] == 2 and meta["identity"] == identity(cfg) and meta["tensors"], "snapshot identity")
    expected = {"snapshots/init.pt"} | {f"snapshots/step_{i:03d}.pt" for i in EARLY}
    offset = 0
    for i in range(1, epochs + 1):
        name = f"online/epoch_{i:03d}.npz"
        expected.update((name, f"snapshots/epoch_{i:03d}.pt"))
        with np.load(root / name, allow_pickle=False) as data:
            sizes = data["batch_size"]
            samples = data["sample_index"]
            decisions = sizes[:, None]*COUNTS
            check(np.array_equal(data["decision"][..., 0], decisions)
                  and np.array_equal(data["n"], decisions[:, :, None]*ALLOW)
                  and np.array_equal(data["hist"].sum(-1), data["n"])
                  and np.allclose(data["cell"][..., [0, 3]].sum(2), decisions[..., None], rtol=1e-6)
                  and not data["qc"][..., :5].any() and data["qc"][..., 5].max() <= 1e-6
                  and data["gradient"].shape == data["status"].shape == (len(sizes), len(GROUPS))
                  and np.isfinite(data["change"][data["sampled"]]).all(), name)
            check(str(data["run_id"]) == cfg["run_id"] and int(data["epoch_no"]) == i
                  and int(data["epoch_index"]) == i-1 and str(data["frequency"]) == meta["frequency"]
                  and (sizes[:-1] == cfg["batch_size"]).all() and 0 < sizes[-1] <= cfg["batch_size"]
                  and np.array_equal(np.sort(samples), np.arange(meta["samples"]))
                  and np.array_equal(data["step_index"], np.arange(len(sizes)))
                  and np.array_equal(data["global_step"], offset + np.arange(len(sizes)))
                  and np.array_equal(data["offsets"], np.r_[0, sizes.cumsum()])
                  and sizes.sum() == samples.size == data["target_slot"].size
                  and np.array_equal(data["allowed"], ALLOW), name)
            offset += len(sizes)
            for entry in (name, f"snapshots/epoch_{i:03d}.pt"):
                check(meta["files"][entry]["global_step"] == offset-1
                      and meta["files"][entry]["step_index"] == len(sizes)-1, entry)
            if i == 1:
                steps = np.flatnonzero(~data["skipped"])
                check(len(steps) >= max(EARLY), "missing successful updates")
                for k in EARLY:
                    check(meta["files"][f"snapshots/step_{k:03d}.pt"]["step_index"] == steps[k-1],
                          f"wrong batch for update {k}")
    for name in expected:
        row = meta["files"][name]
        file = root / name
        kind = file.stem.split("_")[0]
        epoch = int(file.stem[-3:]) if kind == "epoch" else int(kind == "step")
        check(row["epoch_no"] == epoch and row["epoch_index"] == epoch-1 and row["source"]
              and row["kind"] == ("online" if name.startswith("online") else kind)
              and row["bytes"] == file.stat().st_size and row["sha256"] == sha256_file(file),
              f"invalid v2 evidence {file}")
    if epochs == cfg["epochs"]:
        check(set(meta["files"]) == expected, "unexpected snapshot inventory")
    return meta, expected


class Evidence:
    def __init__(self, run, model, start):
        self.root = Path(run.run_dir) / "monitoring/softmix_v2"
        self.manifest = self.root / "manifest.json"
        self.rows = []
        self.updates = self.offset = 0
        ids = model.blocks[0].ffn.class_ids
        self.indices = [torch.where(ids == i)[0] for i in range(4)]
        self.edges = torch.tensor(EDGES[1:-1], device=ids.device)
        self.source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if start:
            self.meta, keep = verify(self.root, run.config, start)
            for name in set(self.meta["files"]) - keep:
                check(name in {f"{d}/epoch_{i:03d}.{ext}" for i in range(start+1, run.config["epochs"]+1)
                               for d, ext in (("online", "npz"), ("snapshots", "pt"))}, name)
                (self.root / name).unlink(missing_ok=True)
                del self.meta["files"][name]
            self.offset = self.meta["files"][f"online/epoch_{start:03d}.npz"]["global_step"] + 1
        else:
            self.meta = dict(schema=2, identity=identity(run.config), files={}, samples=len(run.datasets["train"]),
                             frequency=run.config["dataset_id"].split("_")[1], groups=GROUPS,
                             tensors={k: [list(v.shape), str(v.dtype)] for k, v in model.state_dict().items()},
                             mode="actual train batch with dropout, no per-example gradients",
                             histogram="[left,right), last includes 1, zeros included", edges=EDGES,
                             status=["ok", "none", "partial", "zero", "nonfinite"],
                             cell=["sum_w", "sum_w2", "entropy_sum", "top1", "zeros", "gt95", "gt99"],
                             decision=["n", "sum_max", "ties", "sum_effective"],
                             qc=["nonfinite", "negative", "above_one", "leak", "bad_sum", "max_error"])
            self.snapshot(model, "init", 0, -1, -1)
        atomic_write_json(self.manifest, self.meta)

    def register(self, name, kind, epoch, step, global_step):
        path = self.root / name
        self.meta["files"][name] = dict(kind=kind, source=self.source, epoch_no=epoch, epoch_index=epoch-1,
                                        step_index=step, global_step=global_step, bytes=path.stat().st_size,
                                        sha256=sha256_file(path))

    def snapshot(self, model, kind, epoch, step, number):
        suffix = "" if kind == "init" else f"_{number:03d}"
        name = f"snapshots/{kind}{suffix}.pt"
        buffer = BytesIO()
        torch.save({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}, buffer)
        atomic_write_bytes(self.root / name, buffer.getvalue())
        self.register(name, kind, epoch, step, self.offset + step)

    @torch.no_grad()
    def weights(self, weights):
        stats, hist, decisions, qc = [], [], [], []
        for c, index in enumerate(self.indices):
            w = weights.index_select(1, index).reshape(-1, 4)
            error = (w.sum(-1)-1).abs()
            qc.append(torch.stack([(~w.isfinite()).sum(), (w < 0).sum(), (w > 1).sum(),
                                   w[:, c].count_nonzero(), (error > 1e-6).sum(), error.max()]))
            peak = w.amax(-1, keepdim=True)
            top = w == peak
            votes = top.sum(-1, keepdim=True)
            d = w.double()
            decisions.append(torch.stack([d.new_tensor(len(w)), peak.double().sum(), (votes > 1).sum(),
                                          d.square().sum(-1).reciprocal().sum()]))
            cells = torch.stack([d.sum(0), d.square().sum(0), -torch.xlogy(d, d).sum(0),
                                 (top.double()/votes).sum(0), (w == 0).sum(0),
                                 (w > .95).sum(0), (w > .99).sum(0)], -1)
            cells[c] = 0
            stats.append(cells)
            counts = (w[..., None] < self.edges).sum(0)
            bins = torch.diff(counts, dim=1, prepend=counts.new_zeros((4, 1)),
                              append=counts.new_full((4, 1), len(w)))
            bins[c] = 0
            hist.append(bins)
        self.current = dict(cell=torch.stack(stats), hist=torch.stack(hist),
                            decision=torch.stack(decisions), qc=torch.stack(qc))

    @torch.no_grad()
    def before(self, model, sampled):
        grads = groups(model, True)
        missing = [sum(p is None for p in g) for g in grads]
        norms = torch.stack([flatten(g).norm() if m < len(g) else self.edges.new_tensor(float("nan"))
                             for g, m in zip(grads, missing)])
        self.current.update(gradient=norms, missing=missing, sampled=bool(sampled))
        self.previous = [flatten(g) for g in groups(model)] if sampled else None

    @torch.no_grad()
    def after(self, model, batch, epoch, step, skipped, norm, scale, lr):
        row = self.current
        changes = row["gradient"].new_full((len(GROUPS), 2), float("nan"))
        if self.previous:
            changes = torch.stack([torch.stack([p.norm(), (flatten(g)-p).norm()])
                                   for g, p in zip(groups(model), self.previous)])
            self.previous = None
        row.update(change=changes, step_index=step, global_step=self.offset+step, batch_size=len(batch["x"]),
                   skipped=bool(skipped), global_norm=norm, clip_scale=scale, lr=lr,
                   sample_index=batch["sample_index"].reshape(-1), target_slot=batch["target_slot"].reshape(-1))
        self.rows.append(row)
        if epoch == 0 and not skipped:
            self.updates += 1
            if self.updates in EARLY:
                self.snapshot(model, "step", 1, step, self.updates)

    def end(self, model, epoch):
        data = {}
        for key in self.rows[0]:
            values = [row[key] for row in self.rows]
            if torch.is_tensor(values[0]):
                join = torch.cat if key in ("sample_index", "target_slot") else torch.stack
                data[key] = join(values).cpu().numpy()
            else:
                data[key] = np.asarray(values)
        n = data["batch_size"][:, None] * COUNTS
        data.update(n=n[:, :, None]*ALLOW, allowed=ALLOW, offsets=np.r_[0, data["batch_size"].cumsum()],
                    epoch_no=epoch+1, epoch_index=epoch, run_id=self.meta["identity"]["run_id"],
                    frequency=self.meta["frequency"])
        g, missing = data["gradient"], data["missing"]
        total = np.array([len(group) for group in groups(model)])
        data["status"] = np.select([missing == total, ~np.isfinite(g), missing > 0, g == 0], [1, 4, 2, 3], 0)
        data["gradient"][missing > 0] = np.nan
        name = f"online/epoch_{epoch+1:03d}.npz"
        atomic_write_npz(self.root / name, **data)
        step = len(self.rows)-1
        self.register(name, "online", epoch+1, step, self.offset+step)
        self.snapshot(model, "epoch", epoch+1, step, epoch+1)
        atomic_write_json(self.manifest, self.meta)
        check(not data["qc"][..., :5].any() and np.array_equal(data["hist"].sum(-1), data["n"])
              and np.array_equal(data["decision"][..., 0], n)
              and np.allclose(data["cell"][..., [0, 3]].sum(2), n[..., None], rtol=1e-6),
              f"invalid online routing, inspect {self.root/name}")
        self.offset += len(self.rows)
        self.rows.clear()
