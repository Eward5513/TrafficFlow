"""Original-road equality at step zero and witnesses from the actual shuffled batches."""
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

import data_root as dr
from MSTT.class_time_data import require
from MSTT.model import MSTT
from MSTT.position_evidence import PositionEvidence, WEIGHT, scale
from MSTT.rep_config import ALIGNED, check_profile
from MSTT.rep_evidence import ROOT, SNAPS, fingerprint, save, verify
from MSTT.run_contract import _torch_load
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, csv_table, digest, read, rows, sha, write

SLOTS = "adaptive.slot_ids"
DIAGNOSTIC = ALIGNED["diagnostic"]
ORDER = "training_order"


def rng_hashes(state):
    return dict(python=digest(state["python"]), numpy=digest(state["numpy"]),
                torch=fingerprint(state["torch"]), cuda=[fingerprint(x) for x in state["cuda"]],
                loader=fingerprint(state["loader"]))


def verify_alignment(root, record, config, count):
    require(record["independent_equal"], 1078, "independent roads")
    require(record["shared_equal"], 328, "shared roads")
    require(record["mapping"], config["representation"]["mapping_sha256"], "mapping")
    require(record["differences_sha"], sha(root/"roads.csv"), "initial comparisons")
    require(record["after"], record["reference_after"], "construction RNG")
    require(record["full_sha256"], record["reference_sha256"], "full Xavier tensor")
    for n in range(1, count+1):
        order = read(root/ORDER/f"{n}.json")
        check(order["epoch"] == n and order["identity"] == digest(record)
              and order["samples"] == 5540 and order["batches"] == 347, "training order")
    if config["dataset_id"] == "variable_2h_p5_p15" and count >= DIAGNOSTIC["epoch_no"]:
        info = read(root/"diagnostic.json")
        check(info["identity"] == digest(record) and info["epoch_index"]+1 == DIAGNOSTIC["epoch_no"]
              and info["sha256"] == sha(root/"diagnostic.pt"), "diagnostic epoch or weights")


def differences(root, roads, new, old, original):
    bands = np.array([int(r["band"]) for r in roads])
    groups = {str(i): bands == i for i in range(4)}
    groups.update(independent=bands < 3, all=np.ones(1406, dtype=bool))
    summary = {}
    for label, a, b in (("aligned_TimeE", new, original), ("aligned_C1078", new, old), ("C1078_TimeE", old, original)):
        delta = (a-b).abs().amax((0, 2)).cpu().numpy()
        summary[label] = {}
        for key, mask in groups.items():
            summary[label][key] = dict(roads=int(mask.sum()), changed=int(np.count_nonzero(delta[mask])),
                                       maximum=float(delta[mask].max()))
        for i, row in enumerate(roads):
            row[label+"_max_abs"] = float(delta[i])
            row[label+"_changed"] = int(delta[i] != 0)
    csv_table(root/"roads.csv", roads)
    return summary


class AlignedEvidence(PositionEvidence):
    def __init__(self, run):
        super().__init__(run)
        self.loader = run.loaders["train"]
        self.before = self.state()
        self.order = []
        self.reference = read(Path(os.environ["MSTT_ALIGNMENT_REFERENCE"]))
        self.old_root = dr.output_root()/self.reference["relative"]/ROOT
        self.lookup = dr.output_root()/self.reference["previous"]["path"]/"lookup"
        f = self.reference["frequency"]
        require(self.reference["run_id"], ALIGNED["sources"][f]["C1078"], "historical owner")
        require(self.reference["dataset_id"], run.config["dataset_id"], "historical frequency")
        require(self.rep["slots"], self.reference["representation"]["slots"], "historic map")
        require([1, *SNAPS], ALIGNED["snapshots"], "training snapshots")

    def state(self):
        from MSTT.trainer import _rng_state
        return _rng_state(self.loader)

    @torch.no_grad()
    def initialize(self, model):
        from MSTT.trainer import _day_type, _restore_rng, move_batch, time_features

        self.model, self.module, self.shared, self.generator = model, model.adaptive, True, False
        check_profile(self.run.config)
        path = self.root/"identity.json"
        after = self.state()
        mode = model.training
        try:
            _restore_rng(self.before, self.loader)
            cfg = replace(model.config, representation=None, adaptive_embedding_index_mode="relative_position")
            ref = MSTT(cfg, self.run.graph, target_mean=self.run.mean_y, target_std=self.run.std_y)
            reference_after = rng_hashes(self.state())
            require(reference_after, rng_hashes(after), "fresh E RNG")
            ref.to(self.run.device).eval()
            model.eval()
            batch = move_batch(default_collate([self.run.datasets["train"][i] for i in (0, 1, 12)]), self.run.device)
            args = batch["x"], *time_features(batch, 12, steps_per_day=288), _day_type(model, batch)
            embedded = model._embed_shared(*args)
            original = ref._embed_shared(*args)
            check(embedded.shape == original.shape == (3, 12, 1406, 96)
                  and torch.equal(embedded[..., :64], original[..., :64]), "base embedding")
            u = ref.get_parameter(WEIGHT)
            require(fingerprint(u), self.module.init_info["full_sha256"], "full Xavier draw")
            check(torch.equal(original[..., 64:], u.expand_as(original[..., 64:])), "reference expansion")
            record = self.compare(ref, embedded, u, batch)
            record.update(before=rng_hashes(self.before), after=rng_hashes(after), reference_after=reference_after,
                          rng=fingerprint(after["torch"]), full_sha256=self.module.init_info["full_sha256"],
                          reference_sha256=fingerprint(u))
        finally:
            model.train(mode)
            _restore_rng(after, self.loader)
        require(rng_hashes(self.state()), rng_hashes(after), "evidence changed RNG")
        if path.exists():
            verify(self.run.run_dir, self.run.config, 0)
            record["initial_sha"] = sha(self.root/"initial.pt")
            require(digest(record), digest(read(path)), "resume initial identity changed")
        else:
            check(not (self.run.run_dir/"last_checkpoint.pt").exists(), "missing initial evidence")
            record["initial_sha"] = save(self.root/"initial.pt", model.state_dict())
            write(path, record)
        self.identity = digest(record)
        self.record = record

    def compare(self, ref, embedded, u, batch):
        old = read(self.old_root/"identity.json")
        require(old["run_id"], self.reference["run_id"], "old initialization")
        require(old["representation"], self.reference["representation"], "old protocol")
        require(sha(self.old_root/"initial.pt"), old["initial_sha"], "old weights")
        initial = _torch_load(self.old_root/"initial.pt")
        params = dict(self.model.named_parameters())
        require(set(params), set(dict(ref.named_parameters())), "parameter keys")
        check(all(p.requires_grad for p in params.values()), "frozen parameter")
        total = sum(p.numel() for p in params.values())
        weight = params[WEIGHT]
        check(total == self.rep["parameters"] == 573896 and weight.shape == (12, 1079, 32)
              and weight.is_contiguous() and weight.dtype == torch.float32
              and weight.untyped_storage().nbytes() == 414336*4, "compact trainable table")
        for name, p in params.items():
            require(fingerprint(initial[name]), old["initial_hashes"][name], name)
            if name != WEIGHT:
                check(torch.equal(ref.get_parameter(name), p) and torch.equal(initial[name], p.cpu()), name)

        # Independently numbered rows from the verified old audit. Never gather the
        # expected singleton values through either compact table.
        road_rows = list(rows(self.lookup/"slots.csv"))
        check([int(r["node"]) for r in road_rows] == list(range(1406)), "original node ordering")
        slots = torch.tensor([int(r["C1078"]) for r in road_rows], device=u.device)
        single = torch.tensor([int(r["rank"]) <= 1078 for r in road_rows], device=u.device)
        check(torch.equal(slots, self.module.slot_ids) and torch.equal(initial[SLOTS], slots.cpu())
              and torch.equal(slots[single], torch.arange(1078, device=u.device))
              and slots[~single].tolist() == [1078]*328, "historical singleton/shared partition")
        old_table = initial[WEIGHT].to(u.device)
        check(torch.equal(old_table, u[:, :1079]), "old Xavier prefix")
        previous = old_table.index_select(1, slots)
        check(torch.equal(previous, u.index_select(1, slots)), "old road expansion")
        actual = embedded[..., 64:]
        check(torch.equal(actual, weight.index_select(1, slots).expand_as(actual)), "actual lookup")
        records = [dict(node=i, road_id=r["road_id"], rank=int(r["rank"]), band=int(r["band"]),
                        slot=int(r["C1078"]), source_column=i if int(r["rank"]) <= 1078 else 1078,
                        old_source_column=int(r["C1078"])) for i,r in enumerate(road_rows)]
        diff = differences(self.root, records, actual[0], previous, u)
        check(torch.equal(actual[0, :, single], u[:, single]), "independent road mismatch")
        check(torch.equal(actual[0, :, ~single], previous[:, ~single]), "shared mismatch")
        require(diff["C1078_TimeE"]["all"]["changed"], old["changed_roads"], "old change count")
        same_source = bool(single[1078])
        if same_source:
            s = int(slots[1078])
            check(s != 1078 and torch.equal(weight[:, s], weight[:, 1078])
                  and weight[:, s].data_ptr() != weight[:, 1078].data_ptr(), "overlapping storage")
        record = dict(run_id=self.run.config["run_id"], representation=self.rep, parameters=total,
                      adaptive=weight.numel(), storage_bytes=weight.untyped_storage().nbytes(),
                      common_parameters=total-weight.numel(), initial_hashes={k:fingerprint(v) for k,v in params.items()},
                      embedding=self.model.embedding_summary(), matched_fresh_E=True, sample=[0,1,12],
                      input_hashes={k:fingerprint(v) for k,v in batch.items() if torch.is_tensor(v)},
                      common=fingerprint(embedded[..., :64]), data=self.run.data_file_sha256,
                      activation=scale(actual), mapping=digest(slots.tolist()), differences=diff,
                      independent_equal=1078, shared_equal=328, shared_source_independent=same_source,
                      differences_sha=sha(self.root/"roads.csv"), checkpoints=ALIGNED["snapshots"],
                      first_batch=0, previous_run=old["run_id"], previous_sha=old["initial_sha"])
        for k in ("data", "input_hashes", "common", "sample"):
            require(record[k], old[k], "old "+k)
        require(fingerprint(torch.get_rng_state()), old["rng"], "old post-init CPU RNG")
        return record

    def resume(self, start):
        super().resume(start)
        if start:
            last = _torch_load(self.run.run_dir/"last_checkpoint.pt")
            require(last["config"]["run_id"], self.run.config["run_id"], "resume owner")
            require(last["alignment"], self.binding(start), "resume witness")
            require(rng_hashes(last["rng_state"]), rng_hashes(self.state()), "restored streams")

    def start(self, batch, epoch, index):
        super().start(batch, epoch, index)
        ids = batch["sample_index"].tolist()
        check(len(ids) == (4 if index == 346 else 16) and index*16 == len(self.order), "batch boundaries")
        self.order.extend(ids)
        if index == 0:
            self.first = rng_hashes(self.state())
            self.reference_step = None
            if self.pending:
                prior = _torch_load(self.old_root/f"step_{epoch+1}.pt")
                for key in ("samples", "cpu", "cuda"):
                    check(torch.equal(prior[key], self.pending[key]), f"old first batch {epoch+1} {key}")
                self.reference_step = dict(samples=ids, cpu=fingerprint(prior["cpu"]), cuda=fingerprint(prior["cuda"]))

    def backward(self, outputs, loss):
        super().backward(outputs, loss)
        grad = self.pending["gradients"][WEIGHT]
        if self.record["shared_source_independent"]:
            s = self.rep["slots"][1078]
            check(grad[:, s].data_ptr() != grad[:, 1078].data_ptr() and not torch.equal(grad[:, s], grad[:, 1078]),
                  "coincident values must have distinct gradients")
        self.pending["gradient_rng"] = rng_hashes(self.state())

    def end(self, epoch, samples):
        check(samples == 5540 and sorted(self.order) == list(range(5540)), "shuffled coverage")
        write(self.root/ORDER/f"{epoch+1}.json", dict(epoch=epoch+1, identity=self.identity,
              samples=samples, batches=347, first=self.order[:16], tail=self.order[-4:], order_sha=digest(self.order),
              first_rng=self.first, end_rng=rng_hashes(self.state()), previous=self.reference_step))
        self.order.clear()
        super().end(epoch, samples)

    def binding(self, n):
        return dict(identity=self.identity, epoch=n, order=sha(self.root/ORDER/f"{n}.json"))

    def checkpoint(self, payload):
        n = payload["epoch"]+1
        order_path = self.root/ORDER/f"{n}.json"
        write(order_path, dict(read(order_path), checkpoint_rng=rng_hashes(payload["rng_state"])))
        payload["alignment"] = self.binding(n)
        if n == DIAGNOSTIC["epoch_no"] and self.run.config["dataset_id"] == "variable_2h_p5_p15":
            state = payload["model_state_dict"]
            write(self.root/"diagnostic.json", dict(identity=self.identity, epoch_index=n-1,
                  owner=self.run.config["run_id"], sha256=save(self.root/"diagnostic.pt", state),
                  weights={k:fingerprint(v) for k,v in state.items()}, rng=rng_hashes(payload["rng_state"])))
