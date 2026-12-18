"""Transactional epoch witnesses for version 1. There is no second training forward."""
from dataclasses import replace
import hashlib
import os
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from MSTT.class_time_data import require
from MSTT.model.adaptive_spectrum import summarize_adaptive_table
from MSTT.rep_config import SPEC
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write

ROOT = "monitoring/representation_v1"
SNAPS = SPEC["snapshots"]
TOTAL = dict(slots=322760, absorb_node=946920, position_node_hour=45488616)


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def spectrum(module):
    table = module.adaptive_embedding.detach()
    if table.ndim == 4:
        # Feature spectrum over the full product, one position at a time.
        gram = np.zeros((56, 56))
        for block in table:
            x = block.cpu().numpy().reshape(-1, 56).astype(float)
            gram += x.T @ x
        return dict(shape=list(table.shape), parameter_count=table.numel(), axes=["r", "i", "q", "d"],
                    feature_singular_values=np.sqrt(np.maximum(np.linalg.eigvalsh(gram)[::-1], 0)).tolist(),
                    rms=float(np.sqrt(gram.trace()/table.numel())))
    array = table.cpu().numpy()
    result = summarize_adaptive_table(array)
    if hasattr(module, "slot_ids"):
        result["expanded"] = summarize_adaptive_table(array[:, module.slot_ids.cpu().numpy()])
    return result


def save(path, payload):
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return sha(path)


def verify(directory, config, count):
    root = directory / ROOT
    identity = read(root / "identity.json")
    require(identity["representation"], config["representation"], "snapshot layout")
    require(identity["run_id"], config["run_id"], "snapshot owner")
    require(sha(root / "initial.pt"), identity["initial_sha"], "initial weights")
    if count:
        first = read(directory/"time_first_step.json")
        require(first["time_slice"], [48, 56 if config["time_layout"] == "tod_only" else 64], "first step")
        require(first["run_id"], config["run_id"], "first step run")
        check(first["optimizer_step_completed"], "no first update")
    for n in [1, *SNAPS]:
        if n > count:
            continue
        rec = read(root / f"epoch_{n}.json")
        require((rec["epoch"], rec["identity"]), (n, digest(identity)), "epoch receipt")
        require(set(rec["files"]), {"step"} | ({"weights"} if n in SNAPS else set()), "epoch evidence")
        for name, expected in rec["files"].items():
            require(sha(root / f"{name}_{n}.pt"), expected, f"epoch {n} {name}")


class Evidence:
    def __init__(self, run):
        self.root = run.run_dir / ROOT
        self.root.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.pending = None
        self.before_init = torch.get_rng_state()
        self.seen = []
        self.rep = run.config["representation"]
        self.joint = self.rep["layout"] == "position_node_hour"
        self.sampled = []

    @torch.no_grad()
    def initialize(self, model):
        from MSTT.model import MSTT
        from MSTT.trainer import _day_type, move_batch, time_features
        self.model = model
        self.module = model.class_time if model.class_time is not None else model.adaptive
        self.shared = self.rep["layout"] not in ("absorb_node", "position_node_hour")
        total = sum(p.numel() for p in model.parameters())
        require(sum(p.numel() for p in model.parameters() if p.requires_grad), total, "trainable parameters")
        require(total, TOTAL.get(self.rep["layout"], {4: 164264, 5: 165416}.get(model.config.class_time_class_count)),
                "model parameter count")
        ids = self.run.datasets["train"]
        picked = next((j for j, s in enumerate(ids.window_start_slot) if s % 12), 0)
        batch = move_batch(default_collate([ids[picked]]), self.run.device)
        times = time_features(batch, 12, steps_per_day=288)
        day = _day_type(model, batch)
        model.eval()
        hidden = model._embed_shared(batch["x"], *times, day)
        require(tuple(hidden.shape), (1, 12, 1406, 96), "initial channels")
        tables = model.embedding.time_tables(times[0], day)
        check(torch.equal(hidden[..., 48:48+tables.shape[-1]], tables[:, :, None].expand(-1, -1, 1406, -1)),
              "physical time channels")
        compared = False
        if not self.shared:
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self.before_init)
                cfg = replace(model.config, representation=None, use_node_embedding=True, node_embedding_dim=16,
                              adaptive_embedding_dim=32, adaptive_embedding_index_mode="relative_position",
                              base_embedding_dim=64, time_layout="tod_jointhour")
                ref = MSTT(cfg, self.run.graph, target_mean=self.run.mean_y,
                           target_std=self.run.std_y).to(self.run.device).eval()
                check(torch.equal(hidden, ref._embed_shared(batch["x"], *times, day)), "E input mismatch")
                for name, param in model.named_parameters():
                    if not name.startswith("adaptive."):
                        check(torch.equal(param, ref.get_parameter(name)), name)
                compared = True
        model.train()
        path = self.root / "identity.json"
        record = dict(run_id=self.run.config["run_id"], data=self.run.data_file_sha256, representation=self.rep,
                      parameters=total, first_batch=SPEC["first_batch"], checkpoints=SNAPS, sample=picked,
                      matched_fresh_E=compared, embedding=model.embedding_summary(),
                      initial_hashes={k: fingerprint(v) for k, v in model.named_parameters()})
        if path.exists():
            record["initial_sha"] = sha(self.root / "initial.pt")
            require(digest(record), digest(read(path)), "initialization changed")
        else:
            record["initial_sha"] = save(self.root / "initial.pt", model.state_dict())
            write(path, record)
        self.identity = digest(record)

    def resume(self, start):
        verify(self.run.run_dir, self.run.config, start)
        if start:
            write(self.root / f"resume_{start}.json", dict(next_epoch=start+1, identity=self.identity,
                  last_sha=sha(self.run.run_dir / "last_checkpoint.pt"), restored=["rng", "model", "adamw", "scheduler"]))

    def start(self, batch, epoch, index):
        if self.joint:
            self.started = time.perf_counter()
            self.previous_peak = torch.cuda.max_memory_allocated(self.run.device)
        n = epoch+1
        if n not in [1, *SNAPS]:
            return
        self.seen.extend(batch["sample_index"].tolist())
        if index != SPEC["first_batch"]:
            return
        self.pending = dict(epoch=n, identity=self.identity, samples=batch["sample_index"].clone(),
                            cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(self.run.device))
        if self.shared:
            self.pending["before"] = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        def capture(z, table):
            z.retain_grad()
            if not table.is_leaf:
                table.retain_grad()
            self.z, self.table = z, table

        self.module.observe_use = capture

    def backward(self, outputs, loss):
        z = self.z.grad.detach()
        check(torch.isfinite(z).all(), "invalid usage gradient")
        self.pending.update(loss=float(loss.detach()), usage=z.cpu(),
                            prediction={k: outputs[k].detach().cpu() for k in ("raw_pred", "final_pred")})
        if self.shared:
            self.name = "class_time.st_table" if self.model.class_time is not None else "adaptive.adaptive_embedding"
            param = self.model.get_parameter(self.name)
            self.pending.update(parameter=self.name, raw_grad=param.grad.detach().cpu().clone(),
                                effective_grad=self.table.grad.detach().cpu().clone())
        del self.z, self.table, self.module.observe_use

    def updated(self, norm, scale, skipped):
        check(not skipped and np.isfinite(norm), "skipped real update")
        if self.shared:
            after = self.model.get_parameter(self.name).detach().cpu()
            self.pending.update(delta=after - self.pending["before"][self.name], after=after)
        self.pending.update(norm=norm, clip=scale)
        self.step = save(self.root / f"step_{self.pending['epoch']}.pt", self.pending)
        self.pending = None

    def observed_step(self, index, samples, before_update):
        # Preserve the trainer's process-wide allocator counters and avoid an extra device sync.
        device = self.run.device
        elapsed = time.perf_counter()-self.started
        self.sampled.append(dict(step=index, samples=samples, host_seconds=elapsed,
            windows_per_second=samples/elapsed if elapsed > 0 else None,
            allocated_before_step=before_update, allocated_after_step=torch.cuda.memory_allocated(device),
            process_peak_before=self.previous_peak, process_peak_after=torch.cuda.max_memory_allocated(device),
            process_reserved_peak=torch.cuda.max_memory_reserved(device)))

    def end(self, epoch, samples):
        n = epoch+1
        if self.joint:
            write(self.root/f"observed_{n}.json", dict(epoch=n, identity=self.identity, steps=self.sampled))
            self.sampled.clear()
        if n not in [1, *SNAPS]:
            return
        data = self.run.datasets["train"]
        require(sorted(self.seen), list(range(len(data))), "training coverage")
        require(samples, len(data), "sample count")
        self.seen.clear()
        files = {"step": self.step}
        if n in SNAPS:
            files["weights"] = save(self.root / f"weights_{n}.pt", self.model.state_dict())
        q = (data.window_start_slot[:, None] + np.arange(12)) // 12 + data.day_type[:, None]*24
        hits = np.stack([np.bincount(x, minlength=48) for x in q.T])
        # day_index encodes weekday, which repeats within the official training split.
        dates = np.r_[0, np.cumsum(np.diff(data.window_start_slot) <= 0)]
        require(int(dates.max()+1), len(data.manifest["days"]), "distinct training dates")
        days = np.stack([[len(np.unique(dates[x == k])) for k in range(48)] for x in q.T])
        info = dict(epoch=n, identity=self.identity, files=files, hits=hits, distinct_dates=days,
                    target_hits=hits[-1], uncovered=float((hits == 0).mean()),
                    peak_bytes=torch.cuda.max_memory_allocated(self.run.device))
        if self.model.adaptive is not None:
            info["spectrum"] = spectrum(self.model.adaptive)
        write(self.root / f"epoch_{n}.json", info)
        verify(self.run.run_dir, self.run.config, n)
