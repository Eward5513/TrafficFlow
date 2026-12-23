"""Per-position and rank-slot evidence from the actual first update of each sampled epoch."""
from dataclasses import replace

import torch
from torch.utils.data import default_collate

from MSTT.class_time_data import require
from MSTT.rep_config import POS
from MSTT.rep_evidence import Evidence, GeneratorEvidence, SNAPS, fingerprint, save, verify
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, write

NID = "embedding.node_embedding.weight"
TOD = "embedding.time_tables.tod"
WEIGHT = "adaptive.adaptive_embedding"


def scale(x):
    v = x.detach().double()
    return dict(mean=float(v.mean()), rms=float(v.square().mean().sqrt()), std=float(v.std(unbiased=False)))


class PositionEvidence(GeneratorEvidence):
    @torch.no_grad()
    def initialize(self, model):
        from MSTT.model import MSTT
        from MSTT.trainer import move_batch, time_features, _day_type

        self.model, self.module, self.shared = model, model.adaptive, True
        self.generator = self.rep["layout"] == "position_generated"
        require([1, *SNAPS], POS["snapshots"], "snapshot protocol")
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
        require(total, self.rep["parameters"], "trainable parameters")
        require(sum(p.numel() for p in model.parameters()), total, "all parameters trainable")
        require(sum(p.numel() for p in self.module.parameters()), total-159560, "tail parameters")
        path = self.root/"identity.json"
        if path.exists():
            verify(self.run.run_dir, self.run.config, 0)
            record = read(path)
            require(record["data"], self.run.data_file_sha256, "training input")
            self.identity = digest(record)
            return
        check(not (self.run.run_dir/"last_checkpoint.pt").exists(), "resume lacks initialization")
        after = torch.get_rng_state()
        batch = move_batch(default_collate([self.run.datasets["train"][i] for i in (0, 1, 12)]), self.run.device)
        args = batch["x"], *time_features(batch, 12, steps_per_day=288), _day_type(model, batch)
        model.eval()
        embedded = model._embed_shared(*args)
        check(tuple(embedded.shape) == (3, 12, 1406, 96), "channels")
        if not self.rep.get("condition_tod"):
            check(torch.equal(embedded[..., 64:], embedded[:1, ..., 64:].expand_as(embedded[..., 64:])),
                  "static tail varies across windows")
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self.before_init)
            cfg = replace(model.config, representation=None, adaptive_embedding_index_mode="relative_position")
            ref = MSTT(cfg, self.run.graph, target_mean=self.run.mean_y, target_std=self.run.std_y)
            check(torch.equal(after, torch.get_rng_state()), "fresh E RNG stream")
            for name, param in ref.named_parameters():
                if not name.startswith("adaptive."):
                    check(torch.equal(param, model.get_parameter(name).cpu()), name)
            original = ref.to(self.run.device).eval()._embed_shared(*args)
            check(torch.equal(original[..., :64], embedded[..., :64]), "base64 changed")
            if not self.generator:
                slots = self.module.slot_ids
                check(torch.equal(original[..., 64:].index_select(2, slots), embedded[..., 64:]), "Xavier slots")
                check(self.module.adaptive_embedding.untyped_storage().nbytes() ==
                      self.module.adaptive_embedding.numel()*4, "excess table storage")
        model.train()
        record = dict(run_id=self.run.config["run_id"], data=self.run.data_file_sha256, representation=self.rep,
                      parameters=total, first_batch=0, checkpoints=POS["snapshots"], sample=[0, 1, 12],
                      input_hashes={k: fingerprint(t) for k, t in batch.items() if torch.is_tensor(t)},
                      matched_fresh_E=True, embedding=model.embedding_summary(), rng=fingerprint(after),
                      activation=scale(embedded[..., 64:]), common=fingerprint(embedded[..., :64]),
                      changed_roads=int((original[0, ..., 64:] != embedded[0, ..., 64:]).any(-1).any(0).sum()),
                      initial_hashes={k: fingerprint(v) for k, v in model.named_parameters()},
                      initial_sha=save(self.root/"initial.pt", model.state_dict()))
        write(path, record)
        self.identity = digest(record)

    def start(self, batch, epoch, index):
        if not self.generator:
            return Evidence.start(self, batch, epoch, index)
        super().start(batch, epoch, index)
        if self.pending and self.module.condition_tod:
            self.hits = {}

            def capture(name):
                def record(values, slots):
                    values.retain_grad()
                    self.hits[name] = values, slots
                return record
            self.model.embedding.time_tables.observe_tod = capture("direct")
            self.module.observe_tod = capture("generated")

    def backward(self, outputs, loss):
        gradients = {k: p.grad.detach().cpu().clone() for k, p in self.model.named_parameters() if p.grad is not None}
        check(all(torch.isfinite(v).all() for v in gradients.values()), "nonfinite gradient")
        tail = self.table if self.generator else self.z
        self.pending.update(loss=float(loss.detach()), gradients=gradients, activation=scale(tail),
                            prediction={k: outputs[k].detach().cpu() for k in ("raw_pred", "final_pred")})
        if self.generator:
            paths = {NID: (self.direct.grad.cpu(), self.z.grad.cpu())}
            if self.module.condition_tod:
                direct, generated = (self.hits[k] for k in ("direct", "generated"))
                check(torch.equal(direct[1], generated[1]), "time hits")
                self.pending["slots"] = direct[1].cpu()
                paths[TOD] = tuple(torch.zeros_like(gradients[TOD]).index_add_(
                    0, index.cpu().long().flatten(), hits.grad.cpu().reshape(-1, 8)) for hits, index in (direct, generated))
                del self.module.observe_tod, self.model.embedding.time_tables.observe_tod, self.hits
            for k, (a, b) in paths.items():
                check(torch.allclose(a+b, gradients[k], atol=1e-6, rtol=1e-4), k+" gradient closure")
                check(a.norm() > 0 and b.norm() > 0, k+" inactive path")
            self.pending["paths"] = paths
            del self.direct, self.model.embedding.observe_direct
        else:
            used = tail.grad.detach().cpu()
            slots = self.module.slot_ids.cpu()
            reduced = torch.zeros_like(gradients[WEIGHT], dtype=torch.double)
            reduced.index_add_(1, slots, used.double().sum(0))
            check(torch.allclose(reduced, gradients[WEIGHT].double(), atol=1e-6, rtol=1e-4), "slot gradients")
            self.pending.update(usage=used, closure=float((reduced-gradients[WEIGHT]).abs().max()))
        del self.z, self.table, self.module.observe_use
