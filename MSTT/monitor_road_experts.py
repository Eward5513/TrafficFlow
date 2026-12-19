"""Road-class expert diagnostics. Active only when ``monitor_enabled`` is on.

Routing failures raise ``RoadClassRoutingError`` and stop the run. Parameter,
gradient, and intervention statistics are analysis records; they do not change
the optimizer, the loss, or the checkpoint selection.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from MSTT.data.dataset import time_features
from MSTT.model.road_experts import NUM_CLASSES, RoadClassRoutingError, iter_expert_tensors

STATE_CHANNELS = ("inflow", "outflow", "accumulation_start", "accumulation_end")
PAIRS = [(left, right) for left in range(NUM_CLASSES) for right in range(left + 1, NUM_CLASSES)]


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(type(value).__name__)


def _write_csv(path: Path, rows: list[dict[str, Any]], *, append=False) -> None:
    if append and not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    existing = append and path.is_file() and path.stat().st_size > 0
    if existing:
        with path.open(encoding="utf-8", newline="") as handle:
            fields = next(csv.reader(handle))
    with path.open("a" if existing else "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["status"])
        if not existing:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _rms(values: torch.Tensor) -> float:
    finite = values.detach().float()
    if finite.numel() == 0:
        return 0.0
    return float(finite.square().mean().sqrt())


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    if left.numel() == 0 or right.numel() == 0:
        return None
    denom = float(left.norm() * right.norm())
    if denom == 0.0:
        return None
    return float(torch.dot(left, right) / denom)


def _flat_expert(model: nn.Module, kind: str, class_id: int) -> torch.Tensor:
    pieces = [
        parameter.detach().float().cpu().reshape(-1)
        for item_kind, item_class, _name, parameter in iter_expert_tensors(model)
        if item_kind == kind and item_class == class_id
    ]
    if not pieces:
        return torch.empty(0)
    return torch.cat(pieces)


@torch.no_grad()
def softmix_summary(ffn, trace, criterion, outputs):
    """One fixed eval-mode probe. Excluded slots are null, including in top-1 shares."""
    weights = trace["weights"]
    if (not torch.isfinite(trace["logits"]).all() or not torch.isfinite(weights).all()
            or any(not torch.isfinite(x).all() for x in outputs.values())
            or weights[:, ~ffn.allowed].ne(0).any() or (weights < 0).any()
            or (weights.sum(-1) - 1).abs().max() > 1e-6):
        raise RoadClassRoutingError("nonfinite output, forbidden weight or invalid softmax normalization")
    inflow = torch.zeros_like(weights)
    for e, (index, delta, hidden, pred) in enumerate(trace["branches"]):
        if any(not torch.isfinite(x).all() for x in (delta, hidden, pred)):
            raise RoadClassRoutingError(f"nonfinite candidate {e}")
        inflow[:, index, e] = criterion.denormalize(pred)[..., 0]
    rows = []
    for c in range(NUM_CLASSES):
        roads = ffn.class_ids == c
        valid = [e for e in range(NUM_CLASSES) if e != c]
        p = weights[:, roads][:, :, valid].reshape(-1, 3)
        values = inflow[:, roads][:, :, valid].reshape(-1, 3)
        maximum = p.amax(-1, keepdim=True)
        ties = (p == maximum).float()
        count = ties.sum(-1, keepdim=True)
        spread = (values.amax(-1) - values.amin(-1)).mean()
        mean_weight = p.mean(0).tolist()
        top_share = (ties / count).mean(0).tolist()
        mean_weight.insert(c, None)
        top_share.insert(c, None)
        warnings = []
        if maximum.mean() > 0.99:
            warnings.append("mean max weight above 0.99")
        if spread < 1e-5:
            warnings.append("near-identical inflow candidates")
        rows.append(dict(class_id=c, window_roads=len(p), mean_weight=mean_weight, top1_share=top_share,
                         tied_max_fraction=float((count > 1).float().mean()), mean_max_weight=float(maximum.mean()),
                         mean_entropy_nats=float(-torch.special.xlogy(p, p).sum(-1).mean()),
                         mean_raw_inflow_range_vehicles=float(spread), warnings=warnings))
    return dict(source="fixed probe, dropout off", top1="ties split equally", classes=rows,
                router_decisions=weights.shape[0] * weights.shape[1], ffn_tokens=sum(ffn.last_token_counts))


class RoadExpertMonitor:
    def __init__(self, run: Any, model: nn.Module, directory: Path) -> None:
        self.run = run
        self.model = model
        self.directory = Path(directory)
        init = getattr(model, "road_expert_init", {})
        self.softmix = getattr(model, "softmix", False)
        self.enabled = bool(init.get("enabled")) and bool(run.config.get("monitor_enabled", False))
        self.initial: dict[tuple[str, int], torch.Tensor] = {}
        self.previous: dict[tuple[str, int], torch.Tensor] = {}
        self.preclip: dict[tuple[str, int | None], dict[str, float]] | None = None
        self.pre_step: dict[tuple[str, int], torch.Tensor] | None = None
        self.pending_grad: dict[str, Any] | None = None
        self.gradient_rows: list[dict[str, Any]] = []
        self.clip_rows: list[dict[str, Any]] = []
        self.update_rows: list[dict[str, Any]] = []
        self.parameter_rows: list[dict[str, Any]] = []
        self.similarity_rows: list[dict[str, Any]] = []
        self.spectrum_rows: list[dict[str, Any]] = []
        self.conflict_rows: list[dict[str, Any]] = []
        self.state_conflict_rows: list[dict[str, Any]] = []
        self.cross_rows: list[dict[str, Any]] = []
        self.activation_rows: list[dict[str, Any]] = []
        self.head_rows: list[dict[str, Any]] = []
        self.value_rows: list[dict[str, Any]] = []
        self.anomalies: list[str] = []

    def prepare(self, *, snapshot_init=True) -> None:
        if not self.enabled:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self._check_buffers()
        kinds = sorted({kind for kind, _class_id, _name, _parameter in iter_expert_tensors(self.model)})
        for kind in kinds:
            for class_id in range(NUM_CLASSES):
                vector = _flat_expert(self.model, kind, class_id)
                self.initial[(kind, class_id)] = vector.clone()
                self.previous[(kind, class_id)] = vector.clone()
        if self.softmix and not snapshot_init:
            if hasattr(self.run, "softmix_initial"):
                for key in self.initial:
                    self.initial[key] = self.run.softmix_initial
            return
        _append_jsonl(self.directory / "expert_routing.jsonl", self._routing_record(phase="init", epoch_index=None))
        self._flush()

    def hold_preclip(self, model: nn.Module) -> None:
        if not self.enabled:
            return
        self.preclip = _grad_groups(model)
        self.pre_step = {
            key: _flat_expert(model, key[0], key[1]).clone()
            for key in self.initial
        }

    def record_gradients(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        epoch: int,
        step_index: int,
        batch_size: int,
        clip_scale: float,
        preclip_norm: float,
        skipped: bool,
    ) -> None:
        if not self.enabled:
            return
        post = _grad_groups(model)
        pre = self.preclip or {}
        total_pre = sum(float(row.get("square_sum") or 0.0) for row in pre.values())
        total_post = sum(float(row.get("square_sum") or 0.0) for row in post.values())
        base = {
            "epoch_index": int(epoch),
            "epoch_no": int(epoch) + 1,
            "step_index": int(step_index),
            "batch_size": int(batch_size),
            "skipped": bool(skipped),
            "clip_scale": float(clip_scale),
            "global_preclip_norm": float(preclip_norm),
        }
        for key, row in post.items():
            kind, class_id = key
            before = pre.get(key, {})
            if self.softmix and (before.get("nonfinite") or row["nonfinite"]):
                raise RoadClassRoutingError(f"nonfinite gradient in {key}")
            pre_sq = float(before.get("square_sum") or 0.0)
            post_sq = float(row.get("square_sum") or 0.0)
            numel = int(row.get("numel") or 0)
            self.gradient_rows.append(
                {
                    **base,
                    "kind": kind,
                    "class_id": class_id,
                    "parameter_count": int(row.get("parameter_count") or 0),
                    "numel": numel,
                    "preclip_l2": pre_sq ** 0.5,
                    "postclip_l2": post_sq ** 0.5,
                    "preclip_rms": (pre_sq / numel) ** 0.5 if numel else "",
                    "postclip_rms": (post_sq / numel) ** 0.5 if numel else "",
                    "max_abs_post": row.get("max_abs", ""),
                    "nonzero_fraction": row.get("nonzero_fraction", ""),
                    "none_gradient_fraction": row.get("none_fraction", ""),
                    "nonfinite_count": row.get("nonfinite", ""),
                    "preclip_square_share": pre_sq / total_pre if total_pre > 0 else "",
                    "postclip_square_share": post_sq / total_post if total_post > 0 else "",
                }
            )
            self.clip_rows.append(
                {
                    **base,
                    "kind": kind,
                    "class_id": class_id,
                    "preclip_square": pre_sq,
                    "postclip_square": post_sq,
                    "square_share_of_expert_grads": pre_sq / total_pre if total_pre > 0 else "",
                    "uniform_clip_scale": float(clip_scale),
                }
            )
        self.pending_grad = {"base": base, "optimizer_id": id(optimizer)}
        self._check_buffers()

    def record_updates(self, model: nn.Module, optimizer: torch.optim.Optimizer, *, skipped: bool) -> None:
        if not self.enabled or self.pre_step is None or self.pending_grad is None:
            return
        base = dict(self.pending_grad["base"])
        base["skipped"] = bool(skipped)
        for key, before in self.pre_step.items():
            after = _flat_expert(model, key[0], key[1])
            delta = after - before
            grad_before = None
            # AdamW moments are read after the step. They are not a second clip.
            moment = _moment_stats(model, optimizer, key[0], key[1])
            self.update_rows.append(
                {
                    **base,
                    "kind": key[0],
                    "class_id": key[1],
                    "update_l2": float(delta.norm()),
                    "update_rms": float(delta.square().mean().sqrt()) if delta.numel() else "",
                    "relative_update": float(delta.norm() / before.norm()) if float(before.norm()) > 0 else "",
                    "parameter_l2": float(after.norm()),
                    **moment,
                }
            )
            del grad_before
        self.pre_step = None
        self.preclip = None
        self.pending_grad = None

    def on_epoch(self, epoch_index: int, *, mechanism: bool, probe_batch: Mapping[str, torch.Tensor] | None) -> None:
        if not self.enabled:
            return
        self._check_buffers()
        _append_jsonl(
            self.directory / "expert_routing.jsonl",
            self._routing_record(phase="epoch", epoch_index=epoch_index),
        )
        self._parameter_epoch(epoch_index)
        if mechanism and self.softmix and probe_batch is None:
            raise RoadClassRoutingError("missing softmix training probe")
        if mechanism and probe_batch is not None:
            try:
                self._mechanism(epoch_index, probe_batch)
            except RoadClassRoutingError:
                raise
            except Exception as exc:
                if self.softmix:
                    raise
                self.anomalies.append(f"expert mechanism epoch {epoch_index}: {exc!r}")
                _append_jsonl(
                    self.directory / "expert_routing.jsonl",
                    {"phase": "mechanism_error", "epoch_index": int(epoch_index), "error": repr(exc)},
                )
        self._flush()

    def finish(self) -> None:
        if not self.enabled:
            return
        self._flush()
        if self.anomalies:
            _append_jsonl(self.directory / "expert_routing.jsonl", {"phase": "anomalies", "anomalies": self.anomalies})

    def _parameter_epoch(self, epoch_index: int) -> None:
        current = {key: _flat_expert(self.model, key[0], key[1]) for key in self.initial}
        deltas = {}
        for key, vector in current.items():
            initial = self.initial[key]
            previous = self.previous[key]
            displacement = vector - initial
            step = vector - previous
            denom = float(initial.norm())
            self.parameter_rows.append(
                {
                    "epoch_index": int(epoch_index),
                    "epoch_no": int(epoch_index) + 1,
                    "kind": key[0],
                    "class_id": key[1],
                    "numel": int(vector.numel()),
                    "l1": float(vector.abs().sum()),
                    "l2": float(vector.norm()),
                    "rms": float(vector.square().mean().sqrt()) if vector.numel() else "",
                    "max_abs": float(vector.abs().max()) if vector.numel() else "",
                    "mean": float(vector.mean()) if vector.numel() else "",
                    "std": float(vector.std(unbiased=False)) if vector.numel() else "",
                    "displacement_l2": float(displacement.norm()),
                    "relative_displacement": float(displacement.norm() / denom) if denom > 0 else "",
                    "step_l2": float(step.norm()),
                    "step_cosine_with_previous": _cosine(step, previous - initial),
                }
            )
            deltas[key] = displacement
            self._spectrum(epoch_index, key[0], key[1])
        for kind in sorted({key[0] for key in current}):
            for left, right in PAIRS:
                a = current[(kind, left)]
                b = current[(kind, right)]
                da = deltas[(kind, left)]
                db = deltas[(kind, right)]
                distance = float((a - b).norm())
                scale = max(float(a.norm()), float(b.norm()), 1e-12)
                self.similarity_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "epoch_no": int(epoch_index) + 1,
                        "kind": kind,
                        "left_class": left,
                        "right_class": right,
                        "parameter_cosine": _cosine(a, b),
                        "parameter_l2": distance,
                        "relative_parameter_l2": distance / scale,
                        "delta_cosine": _cosine(da, db),
                        "delta_l2": float((da - db).norm()),
                        "adjacent_flow_class": abs(left - right) == 1,
                    }
                )
        self.previous = current

    def _spectrum(self, epoch_index: int, kind: str, class_id: int) -> None:
        for item_kind, item_class, name, parameter in iter_expert_tensors(self.model):
            if item_kind != kind or item_class != class_id or parameter.ndim != 2:
                continue
            values = parameter.detach().float().cpu()
            singular = torch.linalg.svdvals(values)
            energy = singular.square()
            denom = float(energy.sum())
            effective = float(energy.sum().square() / energy.square().sum()) if denom > 0 else 0.0
            top = [float(item) for item in singular[:8].tolist()]
            self.spectrum_rows.append(
                {
                    "epoch_index": int(epoch_index),
                    "epoch_no": int(epoch_index) + 1,
                    "kind": kind,
                    "class_id": class_id,
                    "parameter": name,
                    "rows": int(values.shape[0]),
                    "cols": int(values.shape[1]),
                    "effective_rank": effective,
                    "singular_top": " ".join(f"{item:.6g}" for item in top),
                    "spectral_norm": top[0] if top else "",
                    "frobenius": float(values.norm()),
                }
            )

    def _mechanism(self, epoch_index: int, batch: Mapping[str, torch.Tensor]) -> None:
        device = next(self.model.parameters()).device
        moved = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        was_training = self.model.training
        witness_name, witness = next(iter(self.model.named_parameters()))
        before = None if witness.grad is None else witness.grad.detach().flatten()[:8].cpu().clone()
        try:
            self.model.eval()
            tod, dow = time_features(moved, self.model.config.input_window, steps_per_day=self.model.config.steps_per_day)
            with torch.no_grad():
                hidden = self._collect_representation(epoch_index, moved, tod, dow)
            self._class_gradients(epoch_index, moved, tod, dow)
            if hidden is not None:
                self._head_and_value(epoch_index, hidden)
        finally:
            self.model.train(was_training)
        after = None if witness.grad is None else witness.grad.detach().flatten()[:8].cpu()
        if before is None:
            unchanged = after is None
        else:
            unchanged = after is not None and torch.equal(before, after)
        if not unchanged:
            raise RoadClassRoutingError(f"expert diagnostics wrote into {witness_name}.grad")

    def _collect_representation(self, epoch_index: int, batch: Mapping[str, torch.Tensor], tod: torch.Tensor, dow: torch.Tensor) -> torch.Tensor | None:
        model = self.model
        from MSTT.trainer import _day_type

        embedded = model._embed_shared(batch["x"], tod, dow, day_type=_day_type(model, batch))
        block = model.blocks[0]
        if self.softmix:
            from MSTT.model.road_softmix import softmix_forward

            trace = {}
            softmix_forward(model, embedded, batch.get("x_raw"), probe=trace)
            spatial, ffn_in = trace["spatial"], trace["z"]
            stages = {"h0": embedded, "ht": trace["temporal"], "hs": spatial}
            for e, (index, delta, hidden, _) in enumerate(trace["branches"]):
                for stage, values in (("ffn_delta", delta), ("hf", hidden)):
                    self.activation_rows.append(dict(
                        epoch_index=epoch_index, stage=stage, excluded_class=e, road_count=index.numel(),
                        rms=_rms(values), mean=float(values.mean()), std=float(values.std(unbiased=False)),
                    ))
            fused = None
        else:
            temporal = embedded + block.dropout(block.temporal(block.temporal_norm(embedded)))
            spatial = temporal + block.dropout(block.spatial(block.spatial_norm(temporal)))
            ffn_in = block.ffn_norm(spatial)
            ffn_delta = block.ffn(ffn_in)
            fused = spatial + block.dropout(ffn_delta)
            stages = {"h0": embedded, "ht": temporal, "hs": spatial, "ffn_delta": ffn_delta, "hf": fused}
        class_ids = self._reference_ids().to(spatial.device)
        for stage, tensor in stages.items():
            for class_id in range(NUM_CLASSES):
                chosen = tensor[:, :, class_ids == class_id]
                self.activation_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "stage": stage,
                        "class_id": class_id,
                        "rms": _rms(chosen),
                        "mean": float(chosen.detach().float().mean()),
                        "std": float(chosen.detach().float().std(unbiased=False)),
                    }
                )
        if hasattr(block.ffn, "activation_stats"):
            for row in block.ffn.activation_stats(ffn_in):
                row = dict(row)
                row["epoch_index"] = int(epoch_index)
                self.activation_rows.append(row)
        centroids = []
        for class_id in range(NUM_CLASSES):
            chosen = spatial[:, :, class_ids == class_id].detach().float().reshape(-1, spatial.shape[-1]).mean(dim=0)
            centroids.append(chosen)
        for left, right in PAIRS:
            self.activation_rows.append(
                {
                    "epoch_index": int(epoch_index),
                    "stage": "hs_centroid",
                    "left_class": left,
                    "right_class": right,
                    "cosine": _cosine(centroids[left], centroids[right]),
                    "l2": float((centroids[left] - centroids[right]).norm()),
                }
            )
        return fused

    def _class_gradients(self, epoch_index: int, batch: Mapping[str, torch.Tensor], tod: torch.Tensor, dow: torch.Tensor) -> None:
        coefficient = float(self.run.config.get("projection_raw_loss_weight", 0.5))
        class_ids = self._reference_ids().to(batch["x"].device)
        groups = _tracked_groups(self.model)
        flat_names = [name for name, _parameter, _group in groups]
        flat_params = [parameter for _name, parameter, _group in groups]
        with torch.enable_grad():
            from MSTT.trainer import _day_type

            outputs = self.model.forward_with_aux(batch["x"], tod, dow, observed_raw=batch.get("x_raw"),
                                                  day_type=_day_type(self.model, batch))
            final = self.run.criterion.denormalize(outputs["final_pred"])
            raw = self.run.criterion.denormalize(outputs["raw_pred"])
            truth = batch["y_raw"][:, -1].float()
            error = (final - truth).abs()
            raw_error = (raw - truth).abs()
            denom = int(error.numel())
            per_class_grads = []
            for class_id in range(NUM_CLASSES):
                mask = class_ids == class_id
                internal = error[:, mask].mean() + coefficient * raw_error[:, mask].mean()
                contribution = error[:, mask].sum() / denom + coefficient * raw_error[:, mask].sum() / denom
                grads = torch.autograd.grad(contribution, flat_params, retain_graph=True, allow_unused=True)
                stored = [None if grad is None else grad.detach().float().reshape(-1).cpu() for grad in grads]
                if self.softmix and any(not torch.isfinite(g).all() for g in stored if g is not None):
                    raise RoadClassRoutingError(f"nonfinite class {class_id} probe gradient")
                per_class_grads.append(stored)
                self.conflict_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "class_id": class_id,
                        "road_count": int(mask.sum()),
                        "internal_mae": float(internal.detach()),
                        "objective_contribution": float(contribution.detach()),
                        "sample": "fixed_train_probe",
                        "mode": "eval_dropout_off",
                        "loss": "class contribution to final MAE + raw-head MAE, same weight as training",
                    }
                )
                del grads, internal, contribution
            self._pair_groups(epoch_index, groups, flat_names, per_class_grads)
            self._state_conflicts(epoch_index, error, raw_error, class_ids, coefficient, final, raw, truth)
            del outputs, final, raw, error, raw_error

    def _pair_groups(self, epoch_index: int, groups, names, per_class_grads) -> None:
        group_names = []
        for _name, _parameter, group in groups:
            if group not in group_names:
                group_names.append(group)
        name_index = {name: index for index, name in enumerate(names)}
        for group in group_names:
            members = [name for name, _parameter, item_group in groups if item_group == group]
            detailed = self.softmix and self.run.config.get("softmix_record_version") == 2
            if detailed and group.startswith("expert:ffn."):
                self._matrix(epoch_index, group, [name_index[n] for n in members], per_class_grads)
                continue
            vectors = []
            for class_id in range(NUM_CLASSES):
                pieces = []
                missing = False
                for name in members:
                    grad = per_class_grads[class_id][name_index[name]]
                    if grad is None:
                        missing = True
                        break
                    pieces.append(grad)
                vectors.append(None if missing or not pieces else torch.cat(pieces))
            for left, right in PAIRS:
                shared_parameter = ".experts." not in group
                self.conflict_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "group": group,
                        "left_class": left,
                        "right_class": right,
                        "cosine": None if vectors[left] is None or vectors[right] is None else _cosine(vectors[left], vectors[right]),
                        "negative_cosine": None if vectors[left] is None or vectors[right] is None or _cosine(vectors[left], vectors[right]) is None else float(_cosine(vectors[left], vectors[right]) < 0),
                        "interpretation": "shared-parameter conflict" if shared_parameter else "matched expert-slot direction, not one shared parameter",
                    }
                )
            if group.startswith("expert:"):
                for class_id, vector in enumerate(vectors):
                    expert_id = int(group.rsplit(".", 1)[1])
                    if self.softmix and expert_id == class_id and vector is not None and vector.count_nonzero():
                        raise RoadClassRoutingError("excluded class has a direct FFN gradient")
                    self.cross_rows.append(
                        {
                            **(dict(excluded_class=expert_id, allowed=expert_id != class_id) if self.softmix else {}),
                            "epoch_index": int(epoch_index),
                            "loss_class": class_id,
                            "expert": group,
                            "grad_l2": None if vector is None else float(vector.norm()),
                            "grad_rms": None if vector is None or vector.numel() == 0 else float(vector.square().mean().sqrt()),
                        }
                    )

    def _matrix(self, epoch, group, indices, gradients):
        expert = int(group.split(".")[-1])
        probe = {k: self.matrix_probe[k] for k in ("probe_id", "date", "target_slot", "sampling_seed", "sample_index")}
        vectors = []
        for c, grads in enumerate(gradients):
            present = [grads[i] for i in indices if grads[i] is not None]
            missing = len(indices) - len(present)
            if c == expert and any(g.count_nonzero() for g in present):
                raise RoadClassRoutingError(f"{group} forbidden gradient in {probe}")
            vector = torch.cat(present) if present else None
            vectors.append(None if missing else vector)
            norm = float(vector.double().norm()) if present else None
            self.cross_rows.append(dict(**probe, epoch_index=epoch, expert=group, excluded_class=expert,
                                        loss_class=c, allowed=c != expert, parameters=len(indices),
                                        missing=missing, nonfinite=False, grad_l2=norm,
                                        grad_rms=norm / vector.numel()**.5 if present else None,
                                        numeric_zero=bool(present and norm == 0)))
        for a, b in PAIRS:
            allowed = expert not in (a, b)
            reason = "masked" if not allowed else "missing" if vectors[a] is None or vectors[b] is None else ""
            cosine = None if reason else _cosine(vectors[a], vectors[b])
            self.conflict_rows.append(dict(**probe, epoch_index=epoch, group=group, target_expert=expert,
                                           left_class=a, right_class=b, both_allowed=allowed,
                                           cosine=cosine, reason=reason or ("zero" if cosine is None else ""),
                                           negative_cosine=None if cosine is None else int(cosine < 0),
                                           interpretation="same FFN parameters, fixed training window"))

    def _state_conflicts(self, epoch_index, error, raw_error, class_ids, coefficient, final, raw, truth) -> None:
        # Compare states on the concatenated parameters of the eligible experts.
        targets = [(name, parameter) for name, parameter in self.model.named_parameters() if ".experts." in name]
        if not targets:
            return
        params = [parameter for _name, parameter in targets]
        for class_id in range(NUM_CLASSES):
            mask = class_ids == class_id
            grads = []
            for state in range(4):
                loss = error[:, mask, state].mean() + coefficient * raw_error[:, mask, state].mean()
                differentiated = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                own = []
                for (name, _parameter), grad in zip(targets, differentiated):
                    if (f".experts.{class_id}." in name) != self.softmix and grad is not None:
                        own.append(grad.detach().float().reshape(-1).cpu())
                grads.append(torch.cat(own) if own else None)
                if self.softmix and grads[-1] is not None and not torch.isfinite(grads[-1]).all():
                    raise RoadClassRoutingError("nonfinite state gradient in eligible FFNs")
                del loss, differentiated
            for left in range(4):
                for right in range(left + 1, 4):
                    self.state_conflict_rows.append(
                        {
                            "epoch_index": int(epoch_index),
                            "class_id": class_id,
                            "left_state": STATE_CHANNELS[left],
                            "right_state": STATE_CHANNELS[right],
                            "cosine": None if grads[left] is None or grads[right] is None else _cosine(grads[left], grads[right]),
                            "scope": "three eligible FFNs" if self.softmix else "parameters of this class's own experts",
                        }
                    )

    def _head_and_value(self, epoch_index: int, hidden: torch.Tensor) -> None:
        head = self.model.head
        expert_proj = getattr(head, "expert_proj", None)
        if expert_proj is not None:
            normed = head.norm(hidden)
            ordered = normed.permute(0, 2, 1, 3)
            for class_id, expert in enumerate(expert_proj.experts):
                index = expert_proj.index_override[class_id] if expert_proj.index_override is not None else getattr(expert_proj, f"index_{class_id}")
                weight = expert.weight.detach().float().reshape(int(expert.out_features), self.model.config.input_window, self.model.config.d_model)
                time_norm = weight.norm(dim=(0, 2))
                chosen = ordered.index_select(1, index)
                contribution = torch.einsum("bntd,otd->bnot", chosen.float(), weight)
                reconstructed = contribution.sum(dim=-1) + expert.bias.detach().float()
                actual = expert(chosen.reshape(chosen.shape[0], chosen.shape[1], -1)).detach().float()
                gap = float((reconstructed - actual).abs().max())
                self.head_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "class_id": class_id,
                        "time_weight_l2": " ".join(f"{float(item):.6g}" for item in time_norm.tolist()),
                        "last_step_share": float(time_norm[-1] / time_norm.sum()) if float(time_norm.sum()) > 0 else "",
                        "reconstruction_max_abs": gap,
                        "state_weight_l2": " ".join(f"{float(item):.6g}" for item in weight.norm(dim=(1, 2)).tolist()),
                    }
                )
        value_experts = getattr(self.model.embedding, "value_experts", None)
        if value_experts is None:
            return
        grid = torch.linspace(-2.0, 2.0, 9, device=hidden.device)
        for state, state_name in enumerate(STATE_CHANNELS):
            encoded = []
            for class_id, mlps in enumerate(value_experts.experts):
                output = mlps[state](grid.reshape(-1, 1)).detach().float()
                encoded.append(output)
                self.value_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "class_id": class_id,
                        "state": state_name,
                        "grid": "normalized_-2_to_2",
                        "output_rms": " ".join(f"{float(item):.6g}" for item in output.norm(dim=-1).tolist()),
                    }
                )
            for left, right in PAIRS:
                self.value_rows.append(
                    {
                        "epoch_index": int(epoch_index),
                        "state": state_name,
                        "left_class": left,
                        "right_class": right,
                        "output_cosine": _cosine(encoded[left].reshape(-1), encoded[right].reshape(-1)),
                        "output_l2": float((encoded[left] - encoded[right]).norm()),
                    }
                )

    def _reference_ids(self) -> torch.Tensor:
        ids = getattr(self.run, "road_class_ids", None)
        if ids is None:
            raise RoadClassRoutingError("the run has no road class ids")
        return torch.as_tensor(ids, dtype=torch.long)

    def _check_buffers(self) -> None:
        expected = self._reference_ids().cpu()
        modules = _expert_modules(self.model)
        if not modules:
            raise RoadClassRoutingError("routing is enabled but no expert module is registered")
        for name, module in modules:
            ids = module.class_ids.detach().cpu().long()
            if not torch.equal(ids, expected):
                raise RoadClassRoutingError(f"{name} class buffer differs from the class file")
            if self.softmix and not torch.equal(module.allowed.cpu(), ids[:, None] != torch.arange(NUM_CLASSES)):
                raise RoadClassRoutingError("incorrect softmix mask")
            seen = []
            for class_id in range(NUM_CLASSES):
                index = getattr(module, f"index_{class_id}").detach().cpu().long()
                if self.softmix:
                    if not torch.equal(index, torch.where(ids != class_id)[0]):
                        raise RoadClassRoutingError(f"{name} index_{class_id} must exclude exactly class {class_id}")
                elif index.numel() == 0 or not torch.equal(ids.index_select(0, index), torch.full_like(index, class_id)):
                    raise RoadClassRoutingError(f"{name} index_{class_id} is not the class-{class_id} roads")
                seen.append(index)
            stacked = torch.cat(seen)
            if not (torch.bincount(stacked, minlength=expected.numel()) == (3 if self.softmix else 1)).all():
                raise RoadClassRoutingError(f"{name} class indices overlap or drop a road")
            batch = int(getattr(module, "last_batch_size", 0) or 0)
            counts = list(getattr(module, "last_token_counts", []))
            if batch > 0:
                steps = 1 if name.startswith("head.") else int(self.model.config.input_window)
                for class_id, index in enumerate(seen):
                    expected_tokens = batch * steps * int(index.numel())
                    if class_id >= len(counts) or int(counts[class_id]) != expected_tokens:
                        raise RoadClassRoutingError(
                            f"{name} class {class_id} processed {counts[class_id] if class_id < len(counts) else 'none'} tokens, expected {expected_tokens}"
                        )

    def _routing_record(self, *, phase: str, epoch_index: int | None) -> dict[str, Any]:
        rows = []
        for name, module in _expert_modules(self.model):
            counts = [int(getattr(module, f"index_{class_id}").numel()) for class_id in range(NUM_CLASSES)]
            rows.append(
                {
                    "module": name,
                    "class_counts": torch.bincount(module.class_ids.cpu()).tolist() if self.softmix else counts,
                    **(dict(allowed_counts=counts, router_decisions=module.last_batch_size * module.class_ids.numel(),
                            ffn_tokens=sum(module.last_token_counts)) if self.softmix else {}),
                    "last_batch_size": int(getattr(module, "last_batch_size", 0) or 0),
                    "last_token_counts": [int(item) for item in getattr(module, "last_token_counts", [])],
                }
            )
        return {
            "phase": phase,
            "epoch_index": epoch_index,
            "modules": rows,
            "optimizer_covers_experts": True,
            "storage_independent": True,
        }

    def _tables(self):
        return {
            "expert_parameter_statistics.csv": self.parameter_rows,
            "expert_parameter_similarity.csv": self.similarity_rows,
            "expert_parameter_spectrum.csv": self.spectrum_rows,
            "expert_gradient_statistics.csv": self.gradient_rows,
            "expert_gradient_clipping.csv": self.clip_rows,
            "expert_optimizer_updates.csv": self.update_rows,
            "road_class_gradient_conflicts.csv": self.conflict_rows,
            "road_class_state_gradient_conflicts.csv": self.state_conflict_rows,
            "cross_class_expert_gradient_matrix.csv": self.cross_rows,
            "expert_activation_summary.csv": self.activation_rows,
            "expert_head_temporal_contribution.csv": self.head_rows,
            "expert_value_response.csv": self.value_rows,
        }

    def truncate(self, committed_epoch):
        for name in self._tables():
            path = self.directory / name
            if not path.is_file():
                continue
            temporary = path.with_suffix(".csv.tmp")
            with path.open(encoding="utf-8", newline="") as source, temporary.open(
                "w", encoding="utf-8", newline=""
            ) as dest:
                reader = csv.DictReader(source)
                if not reader.fieldnames or "epoch_index" not in reader.fieldnames:
                    raise RoadClassRoutingError(f"unreadable monitor table {path}")
                writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    if int(row["epoch_index"]) <= committed_epoch:
                        if None in row.values():
                            raise RoadClassRoutingError(f"incomplete committed record in {path}")
                        writer.writerow(row)
            temporary.replace(path)

    def _flush(self) -> None:
        for name, rows in self._tables().items():
            _write_csv(self.directory / name, rows, append=self.softmix)
            if self.softmix:
                rows.clear()


def _expert_modules(model: nn.Module) -> list[tuple[str, nn.Module]]:
    found = []
    ffn = model.blocks[0].ffn
    if hasattr(ffn, "experts") and hasattr(ffn, "class_ids"):
        found.append(("blocks.0.ffn", ffn))
    head = getattr(model.head, "expert_proj", None)
    if head is not None:
        found.append(("head.expert_proj", head))
    value = getattr(model.embedding, "value_experts", None)
    if value is not None:
        found.append(("embedding.value_experts", value))
    return found


def _grad_groups(model: nn.Module) -> dict[tuple[str, int | None], dict[str, float]]:
    grouped: dict[tuple[str, int | None], dict[str, float]] = {}
    tensors = list(iter_expert_tensors(model))
    if getattr(model, "softmix", False):
        tensors.extend(("router", None, name, p) for name, p in model.blocks[0].ffn.router.named_parameters())
    for kind, class_id, _name, parameter in tensors:
        bucket = grouped.setdefault(
            (kind, class_id),
            {"square_sum": 0.0, "numel": 0, "max_abs": 0.0, "nonzero": 0.0, "none": 0.0, "nonfinite": 0.0, "parameter_count": 0.0},
        )
        bucket["parameter_count"] += 1
        bucket["numel"] += float(parameter.numel())
        gradient = parameter.grad
        if gradient is None:
            bucket["none"] += 1
            continue
        values = gradient.detach().float()
        finite = torch.isfinite(values)
        bucket["nonfinite"] += float((~finite).sum())
        if not bool(finite.all()):
            continue
        bucket["square_sum"] += float(values.square().sum())
        bucket["max_abs"] = max(float(bucket["max_abs"]), float(values.abs().max()))
        bucket["nonzero"] += float((values != 0).sum())
    for bucket in grouped.values():
        numel = float(bucket["numel"])
        bucket["nonzero_fraction"] = float(bucket["nonzero"]) / numel if numel else 0.0
        count = float(bucket["parameter_count"])
        bucket["none_fraction"] = float(bucket["none"]) / count if count else 0.0
    return grouped


def _moment_stats(model: nn.Module, optimizer: torch.optim.Optimizer, kind: str, class_id: int) -> dict[str, float | str]:
    first = []
    second = []
    for item_kind, item_class, _name, parameter in iter_expert_tensors(model):
        if item_kind != kind or item_class != class_id:
            continue
        state = optimizer.state.get(parameter)
        if not state:
            continue
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if exp_avg is not None:
            first.append(exp_avg.detach().float().cpu().reshape(-1))
        if exp_avg_sq is not None:
            second.append(exp_avg_sq.detach().float().cpu().reshape(-1))
    if not first:
        return {"adam_exp_avg_l2": "", "adam_exp_avg_sq_rms": ""}
    moment = torch.cat(first)
    second_moment = torch.cat(second) if second else None
    return {
        "adam_exp_avg_l2": float(moment.norm()),
        "adam_exp_avg_sq_rms": "" if second_moment is None else float(second_moment.sqrt().square().mean().sqrt()),
    }


def _tracked_groups(model: nn.Module) -> list[tuple[str, torch.nn.Parameter, str]]:
    rows = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("embedding.value_mlps"):
            group = "shared:value"
        elif name.startswith("embedding.value_experts.experts."):
            group = "expert:value." + name.split("embedding.value_experts.experts.", 1)[1].split(".", 1)[0]
        elif name.startswith("embedding.auxiliary_gate"):
            group = "shared:auxiliary_gate"
        elif name.startswith("embedding.node_embedding"):
            group = "shared:node"
        elif name.startswith("adaptive."):
            group = "shared:adaptive"
        elif name.startswith("blocks.0.temporal"):
            group = "shared:temporal"
        elif name.startswith("blocks.0.spatial"):
            group = "shared:spatial"
        elif name.startswith("blocks.0.ffn.experts."):
            group = "expert:ffn." + name.split("blocks.0.ffn.experts.", 1)[1].split(".", 1)[0]
        elif name.startswith("blocks.0.ffn.router."):
            group = "shared:router"
        elif name.startswith("blocks.0.ffn."):
            group = "shared:ffn"
        elif name.startswith("head.expert_proj.experts."):
            group = "expert:head." + name.split("head.expert_proj.experts.", 1)[1].split(".", 1)[0]
        elif name.startswith("head.proj"):
            group = "shared:head"
        elif name.startswith("projection."):
            group = "shared:projection"
        else:
            continue
        rows.append((name, parameter, group))
    return rows
