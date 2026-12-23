"""Strict restoration, with no evaluation, capture, training or publication hooks."""
import numpy as np
import torch

from data_root import bind_runtime_config
from MSTT.class_time_data import RATE, TASK, require, verify_binding
from MSTT.class_time_config import channels
from MSTT.config import STATE_CHANNELS, default_config, restore_saved_model_fields, with_legacy_defaults
from MSTT.run_contract import earliest_minimum
from MSTT.trainer import (
    TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches, assert_statistics_checkpoint,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import array_sha256
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.identity import _assert_history_epoch
from reimplementation.common.utils.checkpoint import load_checkpoint

from .common import CHECKPOINTS, MAIN, STATES, TABLES, check, package_key, read, sha


def restore(audit, key, role, device):
    job = audit.sources[key]
    path = audit.run(key)
    freq = job["frequency"]
    info = read(audit.prep(freq) / "data.json")["identity"]
    raw = read(path / "resolved_config.json")
    meta = read(path / "run_metadata.json")
    for field in ("schedule_sha256", "calendar_sha256"):
        require(raw[field], info[field], field)
    for split, value in raw.get("day_type_sha256", {}).items():
        require(info["day_type_sha256"][split], value, split)
    for field in ("split_manifest_sha256", "state_normalization_sha256", "data_file_sha256"):
        require(meta[field], info[field], field)
    require(meta["graph"]["graph_sha256"], info["graph_sha256"], "graph")
    require(tuple(STATE_CHANNELS), STATES, "channel order")
    cfg = default_config()
    saved = with_legacy_defaults(raw)
    cfg.update({k: saved[k] for k in cfg if k in saved})
    restore_saved_model_fields(cfg, raw)
    cfg.update(device=device, run_id=path.name, dataset_id=job["dataset_id"], output_root=None)
    bind_runtime_config(cfg)
    run = TaskRun(cfg, task=TASK, rate=RATE, output_root=audit.root / "workers" / key, splits=())
    require(run.package["sample_counts"], info["sample_counts"], "split coverage")
    stage = package_key(job)
    require(sha(path / "resolved_config.json"), job["config_sha256"], "config SHA")
    require(raw["d_model"], job.get("d_model", 64 if job["kind"] == "adaptive0" else 96), "model width")
    if stage:
        require(run.config["eval_batch_size"], raw["eval_batch_size"], "immutable eval batch")
        manifest, labels, _ = verify_binding(raw, TASK, RATE, package_dir=path / "class_time_package")
        require(manifest, run.class_time_manifest, "external package")
        require(audit.package_index()[stage]["manifest_sha256"], job["package_sha256"], "indexed manifest")
        require(manifest["source_audit_manifest_sha256"], job["audit_anchor_sha256"], "original audit")
        parent = audit.sources[f"{freq}/adaptive0"]
        anchor = parent["anchor"]
        for field, value in dict(run_id=parent["run_id"], epoch=anchor["epoch"],
                                 checkpoint_sha256=parent["checkpoints"][MAIN], nid_sha256=anchor["nid_sha256"]).items():
            require(manifest["source"][field], value, f"Adaptive0 {field}")
        check(np.array_equal(run.class_time_ids, labels), "external labels")
    file = path / CHECKPOINTS[role]
    require(sha(file), job["checkpoints"][role], file)
    payload = load_checkpoint(file, map_location="cpu")
    history = read(path / "training_history.json")
    epoch = int(payload["epoch"])
    field = "selection_value" if role == MAIN else "val_objective_loss"
    require(earliest_minimum(history, field)["epoch"], epoch, field)
    _assert_history_epoch(path, epoch, role, payload.get("selection_metric_value"))
    require(payload.get("selection_rule", role), role, "selection role")
    require(payload["graph_sha256"], info["graph_sha256"], "checkpoint graph")
    require(payload["data_file_sha256"], info["data_file_sha256"], "checkpoint training files")
    require(payload["config"]["run_id"], path.name, "checkpoint run")
    assert_conservation_checkpoint(payload, run.config, normalization_sha256=info["state_normalization_sha256"])
    assert_model_checkpoint_matches(payload, run.model_config.to_dict())
    assert_statistics_checkpoint(payload, run)
    run.assert_class_time_checkpoint(payload, role=role)
    model = run.build_model()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    params = dict(model.named_parameters())
    shapes = dict(nid=(1406, 32 if raw["d_model"] == 112 else 16), tod=(288, 8), jointhour=(48, 8))
    if job.get("share96") and not stage:
        rep = raw["representation"]
        require(rep, job["representation"], "restored layout")
        if not raw["use_node_embedding"]:
            del shapes["nid"]
        if raw["time_layout"] == "tod_only":
            del shapes["jointhour"]
    if stage:
        if raw["time_layout"] == "tod_only":
            from MSTT.class_time_runtime import d80_parameters
            require(d80_parameters(raw, model), meta["d80_parameters"], "D80 restored structure")
            del shapes["jointhour"]
        shapes.update(st=(job["k"], 48, raw["class_time_dim"]), pe=(12, 8))
        require(model.embedding_summary()["class_time"]["slices"], channels(raw)[1], "embedding layout")
    tables = {name: params[TABLES[name]] for name in shapes}
    for name, table in tables.items():
        require(tuple(table.shape), shapes[name], name)
        check(bool(torch.isfinite(table).all()), name)
    if job.get("share96") or job["kind"] in ("nidgen", "posgen"):
        require(raw["representation"], job["representation"], "versioned identity")
    elif not stage and role == MAIN:
        require(array_sha256(tables["nid"].detach().cpu().numpy()), job["anchor"]["nid_sha256"], "NID")
        require(epoch, job["anchor"]["epoch"], "historical epoch")
    elif not stage:
        require(array_sha256(tables["nid"].detach().cpu().numpy()), job["anchor"]["loss_nid_sha256"], "loss NID")
    counts = dict(total=sum(p.numel() for p in params.values()),
                  embedding=sum(p.numel() for n, p in params.items()
                                if n.startswith(("embedding.", "adaptive.", "class_time."))),
                  adaptive=sum(p.numel() for n, p in params.items() if n.startswith("adaptive.")),
                  **{n: p.numel() for n, p in tables.items()})
    require(counts["total"], meta["parameter_count"], "parameter count")
    require(counts["total"], payload["model_parameter_count"], "checkpoint parameter count")
    if getattr(audit, "dual", False):
        counts["trainable"] = sum(p.numel() for p in params.values() if p.requires_grad)
        counts["frozen"] = counts["total"] - counts["trainable"]
        require(counts["frozen"], 25184 if job.get("policy") else 0, "restored frozen count")
    expected = 539904 if job["kind"] == "e" else 0
    if job["kind"] == "posgen":
        from MSTT.rep_config import check_profile
        check_profile(raw)
        require(counts["total"], raw["representation"]["parameters"], "restored position structure")
        expected = counts["total"] - 159560
    if job["kind"] == "nidgen":
        rep = job["representation"]
        expected = (26048 if rep["hidden"] else 6528) + (44992 if rep["independent_mean"] else 0)
        require(counts["total"], rep["parameters"], "restored generator structure")
        check("adaptive.adaptive_embedding" not in params, "free table present")
    if job.get("share96") and not stage:
        expected = {"slots": 163200, "absorb_node": 809856, "position_node_hour": 45351936}[rep["layout"]]
        tables["adaptive"] = model.adaptive.adaptive_embedding
    require(counts["adaptive"], expected, "Adaptive parameters")
    return run, model, tables, dict(role=role, epoch=epoch, selection_field=field,
                                    validation_value=history[epoch][field], **counts)
