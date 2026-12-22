"""Exact FP32 training/validation features. Owned by one worker, never persisted."""
from pathlib import Path

import numpy as np
import torch

import data_root as dr
from MSTT.config import task_spec
from MSTT.data.dataset import open_task_datasets, time_features, target_scaler
from MSTT.data.graph import load_r_graph
from MSTT.data.road_flow_classes import resolve_softmix_classes
from MSTT.model.frozen_specialists import FrozenSpecialists
from MSTT.time_calendar import attach, day_type_from_batch, digest_of_labels
from .protocol import (COUNTS, DAYS, RATE, SEEDS, TASK, configuration, digest, heartbeat,
                       require, teacher)


def build(job, identity):
    cfg = configuration(job)
    task = task_spec(TASK)
    base = Path(cfg["data_root"])
    graph, info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                               window_node_mapping=base/"node_mapping.csv", expected_nodes=1406,
                               direction=cfg["spatial_direction"])
    grouping = cfg.copy()
    table = resolve_softmix_classes(grouping)
    require(info["node_ids"] == table["road_ids"] and info["graph_sha256"] == identity["sources"]["graph"]
            and grouping["road_class_identity"] == identity["sources"]["classes"]
            and digest(table["flow_decile"]) == identity["deciles_sha"]
            and cfg["schedule_sha256"] == identity["sources"]["schedule"], job["key"])
    e = teacher(cfg, graph, *target_scaler(base, task), identity)
    model = FrozenSpecialists(e, table["road_class_id"], job["experts"]).cuda().eval()
    return model, cfg, table


def windows(cfg, identity, split, seed):
    require(seed in ([42] if split == "train" else SEEDS), seed)
    root = dr.sampling_window_root(Path(cfg["sampling_root"]), seed)
    d = open_task_datasets(root, RATE, task_spec(TASK), n_his=12, num_nodes=1406,
                           sample_counts=COUNTS, splits=(split,), storage="mapped")[split]
    expected = {str(root/RATE/split/day/(k+".npz")) for day in DAYS[split] for k in ("all_sp_c", "all")}
    m = d.manifest
    require(m["days"] == DAYS[split] and len(d) == COUNTS[split] and len(m["sources"]) == len(expected)
            and {r["path"]: r["sha256"] for r in m["sources"]} == {p: identity["windows"][p] for p in expected}
            and np.array_equal(d.target_slot, np.tile(np.arange(11, 288), len(DAYS[split])))
            and np.array_equal(d.target_slot, d.window_start_slot+11), (split, seed))
    return attach(d, split)


def inputs(d, sl):
    x = torch.from_numpy(d.x[sl].copy()).cuda()
    time = {k: torch.from_numpy(getattr(d, k)[sl].copy()) for k in
            ("window_start_slot", "target_slot", "day_index", "day_type")}
    tod, dow = time_features(time, 12)
    return x, tod.cuda(), dow.cuda(), day_type_from_batch(time, 12).cuda()


def slices(n, size):
    for start in range(0, n, size):
        yield slice(start, min(start+size, n))


class Features:
    """Keep one representation at a time. Avoid a second host gather of shuffled 100 MB batches."""
    def __init__(self, model, cfg, identity, split, seed, key):
        self.seed, self.split = seed, split
        d = windows(cfg, identity, split, seed)
        self.n = len(d)
        self.size = 16 if split == "train" else 32
        self.cache_id = dict(parent=identity["checkpoint"], dataset=cfg["dataset_id"], days=DAYS[split],
                             slots=[11, 287], calendar=digest_of_labels(d), seed=seed, split=split,
                             road=identity["sources"]["classes"]["road_id_order_sha256"], dtype="float32",
                             source=ar_hash(d.manifest["sources"]), split_sha=identity["sources"]["split_manifest.json"],
                             features="spatial residual [T,N,D], then ffn_norm [N,T,D]")
        self.y = torch.from_numpy(d.y_raw[:, 0].copy()).cuda()
        self.e = torch.empty(self.n, 1406, 2, 4, device="cuda")
        self.f = None
        self.parts = []
        self.probe = inputs(d, slice(0, self.size))
        # Bounded blocks avoid rounding large pinned allocations up to another power of two.
        for part in slices(self.n, 128):
            resident = split == "validation" and part.start < 256
            data = torch.empty(part.stop-part.start, 12, 1406, 96, device="cuda" if resident else "cpu",
                               pin_memory=not resident)
            for section in slices(len(data), self.size):
                sl = slice(part.start+section.start, part.start+section.stop)
                s, z = model.prefix(*inputs(d, sl))
                self.e[sl] = model.original(s, z)[0]
                data[section].copy_(s, non_blocking=True)
            self.parts.append(data)
            if part.start % 1024 == 0:
                heartbeat(key, stage="cache", split=split, seed=seed, windows=part.stop)
        torch.cuda.synchronize()
        require(torch.isfinite(self.e).all().item() and torch.isfinite(self.y).all().item(), split)

    def read(self, ids):
        if isinstance(ids, slice):
            part, start = divmod(ids.start, 128)
            return self.parts[part][start:start+ids.stop-ids.start].to("cuda", non_blocking=True)
        block = torch.empty(len(ids), *self.parts[0].shape[1:], device="cuda")
        for row, sample in zip(block.unbind(), ids):
            row.copy_(self.parts[sample//128][sample % 128], non_blocking=True)
        return block

    def batches(self, order=None):
        require(order is None or self.split == "train", self.split)
        stream = torch.cuda.Stream()
        main = torch.cuda.current_stream()
        ahead = None
        for sl in slices(self.n, self.size):
            ids = sl if order is None else order[sl]
            with torch.cuda.stream(stream):
                block = self.read(ids)
                ready = stream.record_event()
            block.record_stream(main)
            if ahead is not None:
                old, value, event = ahead
                main.wait_event(event)
                yield old, value
            ahead = ids, block, ready
        ids, value, ready = ahead
        main.wait_event(ready)
        yield ids, value

    @torch.no_grad()
    def freeze(self, model, dependency):
        require(self.f is None, "already frozen")
        self.f = torch.empty_like(self.e)
        for j, part in enumerate(self.parts):
            for sl in slices(len(part), self.size):
                s = part[sl].to("cuda", non_blocking=True)
                z = model.teacher.blocks[0].ffn_norm(s)
                self.f[128*j+sl.start:128*j+sl.stop] = model.assigned(s, z)[0]
                part[sl].view(len(s), 1406, 12, 96).copy_(z.transpose(1, 2).contiguous(), non_blocking=True)
            self.parts[j] = part.view(len(part), 1406, 12, 96)
        torch.cuda.synchronize()
        self.cache_id["expert"] = dependency
        self.cache_id["E"] = digest(self.e.cpu().numpy())
        self.cache_id["F"] = digest(self.f.cpu().numpy())
        z = model.prefix(*self.probe)[1]
        require(torch.equal(self.read(slice(0, self.size)), z.transpose(1, 2)), "gate cache order")


def ar_hash(sources):
    from experiment_archive import identifier
    return identifier(sorted((x["path"], x["sha256"]) for x in sources))
