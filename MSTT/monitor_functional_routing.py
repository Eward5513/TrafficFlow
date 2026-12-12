"""Online full-stream counts and a separate frozen train probe. Epochs in history are zero-based."""
from collections import defaultdict
import json
import resource
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from MSTT import afr_runtime
from MSTT.functional_routing import dual, losses, panel, winners
from MSTT.model.functional_routing import choose, group
from reimplementation.common.utils.atomic_io import atomic_write_json, atomic_write_npz


def norms(model, field, snapshot=None):
    buckets = defaultdict(list)
    for name, p in model.named_parameters():
        value = p.grad if snapshot is None else p.detach() - snapshot[name]
        if value is not None:
            buckets[group(name)].append(value.detach().norm())
    return {f"{key}_{field}": torch.stack(values).norm() for key, values in buckets.items()}


class RoutingMonitor:
    def __init__(self, run, model, history, resume):
        self.run = run
        self.history = history
        self.sums = defaultdict(float)
        self.steps = 0
        self.folder = run.run_dir / "monitoring" / "functional_routing"
        self.folder.mkdir(parents=True, exist_ok=True)
        path = run.run_dir / "routing_init.json"
        if resume:
            if json.loads(path.read_text()) != model.routing_init:
                raise ValueError("resume initialization identity changed")
        else:
            atomic_write_json(path, model.routing_init)
        self.indices = panel(run.datasets["train"])

    @torch.no_grad()
    def observe(self, pair, winner, tie, assigned, epoch):
        for name, ids in (("winner", winner), ("route", pair.route), ("task", assigned)):
            for k in range(2):
                self.sums[f"{name}_{k}"] += (ids == k).sum() if epoch >= 5 or name != "task" else ids.numel()
        self.sums["support"] += winner.numel()
        self.sums["ties"] += tie.sum()
        self.sums["agreement"] += (pair.route == winner).sum()
        if pair.logits is not None:
            p = pair.logits.softmax(-1)
            self.sums["entropy"] -= (p * pair.logits.log_softmax(-1)).sum()
            self.sums["confidence"] += p.amax(-1).sum()

    def before(self, model):
        self.steps += 1
        self.snapshot = {n: p.detach().clone() for n, p in model.named_parameters()}
        grads = norms(model, "preclip_l2")
        for key, val in grads.items():
            self.sums[key] += val
        self.sums["main_preclip_l2"] += torch.stack([v for k, v in grads.items() if not k.startswith("router")]).norm()

    def after(self, model):
        for key, val in norms(model, "adamw_update_l2", self.snapshot).items():
            self.sums[key] += val
        self.snapshot = None

    @torch.no_grad()
    def probe(self, model, epoch):
        from MSTT.trainer import move_batch

        start = time.monotonic()
        ds = self.run.datasets["train"]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            batch = move_batch(default_collate([ds[i] for i in self.indices]), self.run.device)
            pair = dual(model, batch)
            loss = losses(self.run, pair, batch)[0]
            winner, _ = winners(loss, batch["fixed_route_ids"])
            arrays = dict(route=pair.route.cpu().numpy(), winner=winner.cpu().numpy())
            row = dict(probe_windows=len(self.indices), probe_gap=float((loss[..., 0]-loss[..., 1]).abs().mean()),
                       probe_regret=float((choose(loss.unbind(-1), pair.route)-loss.amin(-1)).mean()))
            if epoch:
                with np.load(self.folder / f"probe_{epoch-1}.npz") as previous:
                    for key, ids in arrays.items():
                        row[f"probe_{key}_switch"] = float(np.mean(ids != previous[key]))
            atomic_write_npz(self.folder / f"probe_{epoch}.npz", **arrays,
                             indices=np.asarray(self.indices), loss=loss.cpu().numpy())
        row["probe_seconds"] = time.monotonic() - start
        return row

    def finish(self, model, row):
        epoch = row["epoch"]
        stats = {k: float(v) for k, v in self.sums.items()}
        for key in stats:
            if key.endswith("_l2"):
                stats[key] /= self.steps
        if model.routed:
            n = stats["support"]
            if n != len(self.run.datasets["train"]) * self.run.num_nodes:
                raise ValueError("road-window count mismatch")
            for key in ("ties", "agreement", "entropy", "confidence"):
                if key in stats:
                    stats[key + "_mean"] = stats[key] / n
            for k in range(2):
                stats[f"validation_route_{k}"] = sum(row[f"validation_seed_{s}_route_{k}"] for s in range(42, 47))
            val_count = 5 * self.run.num_nodes * len(self.run.datasets["validation"])
            if stats["validation_route_0"] + stats["validation_route_1"] != val_count:
                raise ValueError("validation route coverage")
            for name in ("route", "winner", "task", "validation_route"):
                for i in range(2):
                    key = f"{name}_{i}_share"
                    stats[key] = stats[f"{name}_{i}"] / (val_count if name == "validation_route" else n)
                    if name != "task":
                        last = [r[key] for r in self.history[-9:]] + [stats[key]]
                        stats[key + "_collapse"] = len(last) == 10 and max(last) < .01
            if model.training:
                raise RuntimeError("the probe must follow validation in eval mode")
            stats.update(self.probe(model, epoch), online_scope="all_train_batches_changing_weights",
                         phase="both" if epoch < 5 else "assigned")
        else:
            stats.update(phase="shared", routing="not_applicable: single FFN", train_task_loss=row["train_total_loss"],
                         train_total_backward_loss=row["train_total_loss"])
        cache = self.run.validation_cache
        row.update(stats, **cache.stats, cache_bytes=cache.size, peak_rss_kib=resource.getrusage(0).ru_maxrss,
                   **afr_runtime.STATS)
        self.steps = 0
        self.sums.clear()

    def release_train_probes(self, monitor):
        monitor.retained_train = {p["sample_index"]: monitor._probe_batch(p) for p in monitor.probes["train"]}
        self.run.loaders.pop("train")
        self.run.validation_cache.size -= self.run.validation_cache.bytes(self.run.datasets.pop("train"))
