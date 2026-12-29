"""Initial parameter pairing and validation evidence for the TimeE input ablation."""
from dataclasses import replace
import json

import numpy as np
import torch

from MSTT.model.functional_routing import digest
from MSTT.model.mstt import MSTT
from MSTT.prediction_archive import capture_path, write_arrays, write_identity
from reimplementation.common.utils.atomic_io import atomic_write_json


def check(ok, detail):
    if not ok:
        raise ValueError(f"TimeE ablation: {detail}")


def record(path, body):
    if path.exists():
        check(json.loads(path.read_text(encoding="utf-8")) == body, path)
    else:
        atomic_write_json(path, body)


def initialize(run):
    """Match the original constructor up to the projection. Never read a trained tensor."""
    from MSTT.trainer import _rng_state, _restore_rng

    arm = run.config["stepwise_arm"]
    task, mode = {"A": ("I2I", "joint_linear"), "B": ("All2I", "separate_mlp"),
                  "C": ("All2All", "separate_mlp"), "D": ("AllSpC2All", "state_aux_gate")}[arm]
    cfg = run.model_config
    check((run.task.name, cfg.value_embedding_mode) == (task, mode)
          and cfg.conservation_mode == "none" and run.criterion.describe() == "mae_raw", arm)
    loader = run.loaders["train"]
    before = _rng_state(loader)
    # This CPU-only reference consumes the original draws for the gate and the
    # four-row head. Only tensors present in the actual model are paired.
    ref = MSTT(replace(cfg, in_channels=6, out_channels=4, value_embedding_mode="state_aux_gate"), run.graph)
    after = _rng_state(loader)
    _restore_rng(before, loader)
    model = run.build_model()
    _restore_rng(after, loader)
    initial = ref.state_dict()
    weights = model.state_dict()
    for name in weights:
        if name.startswith("embedding.value_projection."):
            continue
        tensor = initial[name]
        if name.startswith("head.proj."):
            tensor = tensor[:cfg.out_channels]
        weights[name] = tensor
    model.load_state_dict(weights, strict=True)
    gate = getattr(model.embedding, "auxiliary_gate", None)
    check(model.projection is None and (gate is not None) == (arm == "D"), arm)
    if gate is not None:
        check(not gate.last.weight.count_nonzero() and not gate.last.bias.count_nonzero(), "gate at init")
    params = dict(model.named_parameters())
    check(all(torch.equal(t.cpu(), weights[k].cpu()) for k, t in params.items()), "initial tensors")
    summary = dict(arm=arm, run_id=run.config["run_id"], parameters=model.parameter_count(),
                   inputs=list(run.task.input_channels), targets=list(run.task.output_channels),
                   value=mode, projection=False, gate=gate is not None, loss="mae_raw",
                   initial=digest(params.items()), reference=digest(ref.named_parameters()),
                   tensors={k: [list(t.shape), digest([(k, t)])] for k, t in params.items()},
                   inflow_head=digest((k, t[:1]) for k, t in params.items() if k.startswith("head.proj.")))
    record(run.run_dir/"stepwise_init.json", summary)
    return model


def first_batch(run, model, batch, prediction, loss):
    from MSTT.trainer import gradient_report

    spec = run.task
    check(tuple(batch["x"].shape) == (16, 12, 1406, spec.in_channels)
          and prediction.shape == batch["y_raw"].shape == (16, 1, 1406, spec.out_channels), spec)
    counts = run.criterion.denormalize(prediction.detach())
    error = (counts - batch["y_raw"]).abs()
    check(torch.equal(error.mean(), loss.detach()), "unweighted physical MAE")
    report = gradient_report(model)
    check(not report["missing"] and not report["nonfinite"], report)
    record(run.run_dir/"stepwise_first.json", dict(
        x=list(batch["x"].shape), y=list(prediction.shape), sample_index=batch["sample_index"].tolist(),
        per_channel=error.double().mean((0, 1, 2)).tolist(), loss=loss.item(), gradients=report,
        input_sha256=digest([("x", batch["x"])]), target_sha256=digest([("y", batch["y_raw"])])))


def capture(run, loader, split, packed):
    """Use the same checkpoint sidecar and installation checks as a four-output run."""
    from MSTT.trainer import _sampling_seed

    seed = _sampling_seed(loader)
    ds = loader.dataset
    check(np.array_equal(packed["sample_index"], np.arange(len(ds)))
          and np.array_equal(packed["target_slot"], ds.target_slot)
          and np.array_equal(packed["y_raw"], ds.y_raw), (split, seed))
    path = capture_path(run.capture_root or run.run_dir/"_capture", run.capture_role, run.capture_sha, split, seed)
    write_arrays(path, {k: v for k, v in packed.items() if k not in ("y_pred_raw", "y_true_raw")})
    identity = dict(run_id=run.config["run_id"], checkpoint_sha256=run.capture_sha,
                    checkpoint_role=run.capture_role, split=split, seed=seed, sample_count=len(ds))
    write_identity(path, identity)
    return dict(identity, prediction_file=str(path))


def validation_draws(packed, value):
    rows = packed["sampling_metrics"]["per_seed"]
    draws = [rows[str(s)]["inflow_mae"] for s in range(42, 47)]
    check(len(rows) == 5 and all(v["sample_count"] == 1108 for v in rows.values())
          and np.isfinite(draws).all() and abs(np.mean(draws) - value) < 1e-10, rows)
    return {f"validation_seed_{s}_inflow_mae": v for s, v in enumerate(draws, 42)}


def seal(run, history, winner, packed):
    from MSTT.trainer import _check_reloaded_metric, _file_sha256

    selected = min(history, key=lambda row: (row["selection_value"], row["epoch"]))
    check(len(history) == 100 and winner["epoch"] == selected["epoch"], "primary checkpoint")
    value = packed["sampling_metrics"]["mean"]["inflow_mae"]
    draws = validation_draws(packed, value)
    for k, v in draws.items():
        _check_reloaded_metric(k, v, selected[k])
    _check_reloaded_metric("inflow_mae", value, selected["selection_value"])
    record(run.run_dir/"stepwise_selection.json", dict(
        epoch=winner["epoch"], rule=winner["selection_rule"], primary=run.inflow_capture_sha,
        secondary=_file_sha256(run.run_dir/"best_by_loss_checkpoint.pt"),
        validation=_file_sha256(run.run_dir/"validation_sampling_metrics.json"), draws=draws, mean=value))
