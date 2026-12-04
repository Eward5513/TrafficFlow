"""Frozen-checkpoint expert swaps on one validation window and one test window.

The test window is only a replay check against the saved prediction. It does
not choose a checkpoint or a road class. Parameter hashes are compared before
and after every edit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from MSTT.model.road_experts import NUM_CLASSES
from MSTT.monitor_road_experts import _expert_modules


def _sha(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not torch.is_tensor(value) or not value.dtype.is_floating_point:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _physical(run, model, batch) -> torch.Tensor:
    device = run.device
    moved = {key: value[:1].to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
    from MSTT.data.dataset import time_features

    tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
    with torch.no_grad():
        outputs = model.forward_with_aux(moved["x"], tod, dow, observed_raw=moved.get("x_raw"))
        physical = run.criterion.denormalize(outputs["final_pred"]).detach().cpu()
    truth = moved["y_raw"][:, -1].detach().cpu()
    return physical, truth, moved["sample_index"].detach().cpu()


def _metrics(pred: torch.Tensor, truth: torch.Tensor, class_ids: np.ndarray) -> dict[str, float]:
    err = (pred - truth).abs()
    row = {"mae": float(err.mean()), "inflow_mae": float(err[..., 0].mean())}
    for class_id in range(NUM_CLASSES):
        mask = torch.as_tensor(class_ids == class_id)
        chosen = err[:, mask]
        row[f"class_{class_id}_mae"] = float(chosen.mean()) if chosen.numel() else float("nan")
        row[f"class_{class_id}_inflow_mae"] = float(chosen[..., 0].mean()) if chosen.numel() else float("nan")
    return row


def _modules(model):
    return [module for _name, module in _expert_modules(model)]


def _clear(model) -> None:
    for module in _modules(model):
        module.route_override = None
        module.index_override = None


def _predict(run, model, batch, class_ids: np.ndarray) -> tuple[dict[str, float], torch.Tensor]:
    pred, truth, _index = _physical(run, model, batch)
    return _metrics(pred, truth, class_ids), pred


def run_mechanisms(run_dir: Path, destination: Path) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best_checkpoint.pt"
    marker = destination / "mechanism_status.json"
    if not checkpoint.is_file():
        payload = {"status": "missing_checkpoint", "run_dir": run_dir.as_posix()}
        marker.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    cached = destination / "mechanism_rows.json"
    if marker.is_file() and cached.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("checkpoint_sha256") == digest and previous.get("status") == "complete":
            previous["rows"] = json.loads(cached.read_text(encoding="utf-8"))
            return previous
    try:
        payload = _compute(run_dir, checkpoint, digest)
    except Exception as exc:
        payload = {"status": "failed", "checkpoint_sha256": digest, "error": repr(exc), "run_dir": run_dir.as_posix()}
    marker.write_text(json.dumps({key: value for key, value in payload.items() if key != "rows"}, indent=2) + "\n", encoding="utf-8")
    if payload.get("rows"):
        cached.write_text(json.dumps(payload["rows"], indent=2) + "\n", encoding="utf-8")
    return payload


def _compute(run_dir: Path, checkpoint: Path, digest: str) -> dict[str, Any]:
    from MSTT.trainer import TaskRun

    resolved = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    config = dict(resolved)
    config["device"] = "cpu"
    config["num_workers"] = 0
    run = TaskRun(config, task="AllSpC2All", rate=str(resolved.get("penetration") or "p5_p15"),
                  output_root=Path(resolved["output_root"]), splits=("validation", "test"))
    model = run.build_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    before = _sha(model)
    class_ids = np.asarray(run.road_class_ids)
    validation = next(iter(run.loaders["validation"]))
    test_batch = next(iter(run.loaders["test"]))
    rows: list[dict[str, Any]] = []
    base_metrics, base_pred = _predict(run, model, validation, class_ids)
    again_metrics, again_pred = _predict(run, model, validation, class_ids)
    replay_gap = float((base_pred - again_pred).abs().max())
    rows.append({"intervention": "replay_self", "split": "validation", "max_abs": replay_gap, **base_metrics})
    test_metrics, test_pred = _predict(run, model, test_batch, class_ids)
    saved_gap = _saved_gap(run_dir, test_batch, test_pred)
    rows.append({"intervention": "replay_saved_test", "split": "test", "max_abs": saved_gap, **test_metrics})
    _swaps(run, model, validation, class_ids, rows)
    _unify(run, model, validation, class_ids, rows)
    _function_rows(model, validation, rows)
    _clear(model)
    after = _sha(model)
    if before != after:
        raise RuntimeError("intervention changed parameter bytes")
    return {
        "status": "complete",
        "checkpoint_sha256": digest,
        "parameter_sha_before": before,
        "parameter_sha_after": after,
        "parameter_hash_unchanged": True,
        "replay_self_max_abs": replay_gap,
        "replay_saved_test_max_abs": saved_gap,
        "rows": rows,
        "scope": "one validation window and the first test batch item; not the full split",
    }


def _saved_gap(run_dir: Path, batch, pred: torch.Tensor) -> float | None:
    path = run_dir / "predictions" / "seed_42" / "test.npz"
    if not path.is_file():
        return None
    sample = int(batch["sample_index"].reshape(-1)[0])
    with np.load(path) as payload:
        index = np.asarray(payload["sample_index"]).reshape(-1)
        saved = np.asarray(payload["pred_raw"])
    if saved.ndim == 4 and saved.shape[1] == 1:
        saved = saved[:, 0]
    hits = np.flatnonzero(index == sample)
    if hits.size != 1:
        return None
    saved_row = torch.as_tensor(saved[int(hits[0])], dtype=pred.dtype)
    return float((pred[0] - saved_row).abs().max())


def _swaps(run, model, batch, class_ids, rows) -> None:
    modules = _modules(model)
    kinds = [type(module).__name__ for module in modules]
    for module, kind in zip(modules, kinds):
        for road_class in range(NUM_CLASSES):
            for expert_id in range(NUM_CLASSES):
                module.route_override = {class_id: class_id for class_id in range(NUM_CLASSES)}
                module.route_override[road_class] = expert_id
                metrics, pred = _predict(run, model, batch, class_ids)
                rows.append({
                    "intervention": "swap",
                    "module": kind,
                    "road_class": road_class,
                    "expert": expert_id,
                    "diagonal": road_class == expert_id,
                    **metrics,
                })
                del pred
        module.route_override = None


def _unify(run, model, batch, class_ids, rows) -> None:
    modules = _modules(model)
    for expert_id in range(NUM_CLASSES):
        for module in modules:
            module.route_override = {class_id: expert_id for class_id in range(NUM_CLASSES)}
        metrics, _pred = _predict(run, model, batch, class_ids)
        rows.append({"intervention": "unify_expert", "expert": expert_id, **metrics})
    _clear(model)
    counts = np.bincount(class_ids, minlength=4).astype(np.float64)
    for label, weights in (
        ("equal_average", np.full(4, 0.25)),
        ("token_average", counts / counts.sum()),
    ):
        saved = []
        for module in modules:
            states = [
                {key: value.detach().clone() for key, value in expert.state_dict().items()}
                for expert in module.experts
            ]
            saved.append(states)
            averaged = {}
            for key in states[0]:
                averaged[key] = sum(float(weights[index]) * states[index][key].float() for index in range(4))
            for expert in module.experts:
                expert.load_state_dict({key: value.to(dtype=states[0][key].dtype) for key, value in averaged.items()})
        metrics, _pred = _predict(run, model, batch, class_ids)
        rows.append({"intervention": label, **metrics})
        for module, states in zip(modules, saved):
            for expert, state in zip(module.experts, states):
                expert.load_state_dict(state)
    generator = np.random.default_rng(42)
    permutation = generator.permutation(NUM_CLASSES)
    for module in modules:
        module.route_override = {class_id: int(permutation[class_id]) for class_id in range(NUM_CLASSES)}
    metrics, _pred = _predict(run, model, batch, class_ids)
    rows.append({"intervention": "fixed_class_permutation", "permutation": permutation.tolist(), **metrics})
    _clear(model)
    shuffled = generator.permutation(class_ids.shape[0])
    new_ids = np.empty(class_ids.shape[0], dtype=np.int64)
    cursor = 0
    for class_id, count in enumerate(counts.astype(int)):
        new_ids[shuffled[cursor:cursor + count]] = class_id
        cursor += count
    overrides = [torch.as_tensor(np.flatnonzero(new_ids == class_id), dtype=torch.long) for class_id in range(NUM_CLASSES)]
    for module in modules:
        module.index_override = overrides
    metrics, _pred = _predict(run, model, batch, class_ids)
    rows.append({"intervention": "fixed_random_assignment_same_counts", **metrics})
    _clear(model)


def _function_rows(model, batch, rows) -> None:
    from MSTT.data.dataset import time_features

    moved = {key: value[:1] if torch.is_tensor(value) else value for key, value in batch.items()}
    tod, dow = time_features(moved, model.config.input_window, steps_per_day=model.config.steps_per_day)
    with torch.no_grad():
        hidden = model._embed_shared(moved["x"], tod, dow)
        block = model.blocks[0]
        hidden = hidden + block.dropout(block.temporal(block.temporal_norm(hidden)))
        hidden = hidden + block.dropout(block.spatial(block.spatial_norm(hidden)))
        ffn_in = block.ffn_norm(hidden)
    ffn = model.blocks[0].ffn
    if not hasattr(ffn, "experts"):
        return
    for source in range(NUM_CLASSES):
        index = getattr(ffn, f"index_{source}")[:8]
        chosen = ffn_in.index_select(2, index)
        outputs = [expert(chosen) for expert in ffn.experts]
        direction = torch.randn_like(chosen)
        for left in range(NUM_CLASSES):
            for right in range(left + 1, NUM_CLASSES):
                delta = outputs[left] - outputs[right]
                base = chosen
                scale = float(base.detach().float().square().mean().sqrt())
                rows.append({
                    "intervention": "function_similarity",
                    "module": "ffn",
                    "source_class": source,
                    "left_expert": left,
                    "right_expert": right,
                    "output_l2": float(delta.detach().float().norm()),
                    "output_cosine": _cosine(outputs[left], outputs[right]),
                    "relative_rms": float(delta.detach().float().square().mean().sqrt()) / max(scale, 1e-12),
                })
            plus = ffn.experts[left](chosen + 1e-3 * direction)
            minus = ffn.experts[left](chosen - 1e-3 * direction)
            jacobian = (plus - minus) / 2e-3
            rows.append({
                "intervention": "jacobian",
                "module": "ffn",
                "source_class": source,
                "expert": left,
                "jacobian_rms": float(jacobian.detach().float().square().mean().sqrt()),
            })


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return None
    return float(torch.dot(a, b) / denom)
