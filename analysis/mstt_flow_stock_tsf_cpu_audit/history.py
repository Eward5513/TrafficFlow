"""Read the fixed-probe mechanisms and the sampled AdamW updates. No model replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.mstt_flow_stock_tsf_cpu_audit import common as C

ORDER = list(C.CHANNELS)


def _stage(phase: str, epoch_index) -> str:
    if phase == "init":
        return "init"
    if phase == "best":
        return "best"
    if epoch_index is None:
        return "unknown"
    epoch_no = int(epoch_index) + 1
    if epoch_no <= 5:
        return "early"
    if epoch_no <= 20:
        return "mid"
    return "late"


def _gram_from_log(task: dict):
    norms = task.get("grad_norms") or {}
    gram = np.zeros((4, 4), dtype=np.float64)
    known = np.zeros((4, 4), dtype=bool)
    for i, name in enumerate(ORDER):
        value = norms.get(name)
        if value is None:
            continue
        gram[i, i] = float(value) ** 2
        known[i, i] = True
    missing = []
    for pair in task.get("cosines") or []:
        left, right = pair["states"]
        i, j = ORDER.index(left), ORDER.index(right)
        cosine = pair.get("cosine")
        if cosine is None or not known[i, i] or not known[j, j] or gram[i, i] == 0.0 or gram[j, j] == 0.0:
            missing.append(f"{left}-{right}")
            continue
        gram[i, j] = gram[j, i] = float(cosine) * np.sqrt(gram[i, i] * gram[j, j])
        known[i, j] = known[j, i] = True
    return gram, missing


def mechanisms(freq: str, band: str) -> list[dict]:
    path = C.run_dir(freq, band) / "monitoring" / "mechanisms.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        task = record.get("task_gradient") or {}
        row = {
            "freq": freq, "band": band, "phase": record.get("phase"),
            "epoch_index": record.get("epoch_index"), "epoch_no": record.get("epoch_no"),
            "stage": _stage(str(record.get("phase")), record.get("epoch_index")),
            "applicable": bool(task.get("applicable")),
            "reason": task.get("reason", ""),
            "probe_id": task.get("probe_id", ""),
            "parameter": task.get("parameter", ""),
            "coefficient": task.get("coefficient", ""),
            "units": task.get("units", ""),
            "source": "one fixed train probe per record; epochs of one run are one trajectory, not independent samples",
        }
        if not task.get("applicable"):
            rows.append(row)
            continue
        gram, missing = _gram_from_log(task)
        geo = C.geometry(gram, np.zeros(4), 0.0)
        row.update({
            "missing_pairs": "|".join(missing),
            "norm_inflow": task["grad_norms"].get("inflow"),
            "norm_outflow": task["grad_norms"].get("outflow"),
            "norm_accumulation_start": task["grad_norms"].get("accumulation_start"),
            "norm_accumulation_end": task["grad_norms"].get("accumulation_end"),
            "cos_IO": geo["cos_IO"], "cos_N0N1": geo["cos_N0N1"],
            "flow_stock_cos": geo["flow_stock_cos"],
            "flow_stock_dot": geo["flow_stock_dot"],
            "flow_stock_norm_ratio_left_over_right": geo["flow_stock_norm_ratio_left_over_right"],
            "flow_stock_R_right": geo["flow_stock_R_right"],
            "flow_stock_from_left": geo["flow_stock_from_left"],
            "note": "logged gradient is w_out only and is not divided by 4 until this grouping",
        })
        for pair in task.get("cosines") or []:
            row["cos_" + "_".join(pair["states"])] = pair.get("cosine")
        rows.append(row)
    return rows


def updates(freq: str, band: str) -> dict:
    path = C.run_dir(freq, band) / "monitoring" / "update_samples.jsonl"
    wanted = ("blocks.0.temporal", "blocks.0.spatial", "blocks.0.ffn", "blocks", "projection", "head")
    store = {name: {"grad": [], "delta": []} for name in wanted}
    skipped = 0
    rows = 0
    epochs = set()
    clipped = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        rows += 1
        if record.get("optimizer_step_skipped"):
            skipped += 1
        if record.get("epoch_index") is not None:
            epochs.add(int(record["epoch_index"]))
        raw = record.get("grad_norm_raw")
        used = record.get("grad_norm_used")
        if raw not in (None, 0) and used is not None and abs(float(raw) - float(used)) / abs(float(raw)) > 1e-6:
            clipped += 1
        for module in record.get("modules") or []:
            name = module.get("module")
            if name not in store:
                continue
            if module.get("grad_norm_raw") is not None:
                store[name]["grad"].append(float(module["grad_norm_raw"]))
            if module.get("delta_used_norm") is not None:
                store[name]["delta"].append(float(module["delta_used_norm"]))
    out = {
        "freq": freq, "band": band, "rows": rows, "skipped_steps": skipped,
        "epochs": len(epochs),
        "fraction_global_grad_changed_by_clip_or_scale": clipped / rows if rows else None,
        "aligned_adamw_task_inner_product": "not computed",
        "reason": (
            "update_samples are total-loss AdamW steps on sampled training batches. "
            "They are not the same batch as this audit's windows, and the checkpoint does not "
            "store betas, eps, or a per-task gradient at that step. No <gA, delta theta> is reported."
        ),
    }
    for name, values in store.items():
        out[f"{name}_grad_median"] = float(np.median(values["grad"])) if values["grad"] else None
        out[f"{name}_delta_median"] = float(np.median(values["delta"])) if values["delta"] else None
    return out


def identity(freq: str, band: str) -> dict:
    run_dir = C.run_dir(freq, band)
    config = C.read_json(run_dir / "resolved_config.json")
    meta = C.read_json(run_dir / "run_metadata.json")
    comparison = C.read_json(run_dir / "checkpoint_comparison.json")
    return {
        "freq": freq, "band": band, "band_label": C.P.BAND_LABEL[band],
        "run_id": run_dir.name, "run_dir": run_dir.as_posix(),
        "model_seed": config.get("model_seed"),
        "train_sampling_seed": config.get("train_sampling_seed"),
        "evaluation_sampling_seeds": " ".join(str(s) for s in config.get("evaluation_sampling_seeds", [])),
        "best_epoch_index": comparison["best_by_inflow"]["epoch_index"],
        "loss_epoch_index": comparison["best_by_loss"]["epoch_index"],
        "same_epoch": comparison.get("same_epoch"),
        "checkpoint_sha256": C.sha256_file(run_dir / "best_checkpoint.pt"),
        "loss": config.get("loss"), "channel_balance": config.get("channel_balance"),
        "conservation_mode": config.get("conservation_mode"),
        "projection_raw_loss_weight": config.get("projection_raw_loss_weight"),
        "projection_consistency_weight": config.get("projection_consistency_weight"),
        "joint_obs_lower_bound": config.get("joint_obs_lower_bound", False),
        "amp": config.get("amp"), "clip_grad_norm": config.get("clip_grad_norm"),
        "input_channels": config.get("input_channels"),
        "input_normalization_mode": config.get("input_normalization_mode"),
        "optimizer": meta.get("optimizer"), "initial_lr": meta.get("initial_lr"),
        "weight_decay": config.get("weight_decay"),
        "parameter_count": meta.get("parameter_count"),
        "checkpoint_selection": meta.get("checkpoint_selection"),
        "monitor_level": config.get("monitor_level"),
        "primary": "best_checkpoint.pt by mean validation inflow MAE",
    }


def main() -> None:
    rows = []
    update_rows = []
    ident = []
    for band in C.P.BANDS:
        for freq in C.P.FREQS:
            rows.extend(mechanisms(freq, band))
            update_rows.append(updates(freq, band))
            ident.append(identity(freq, band))
    out = Path(C.OUT / "tables")
    out.mkdir(parents=True, exist_ok=True)
    C.write_csv(out / "history_probe.csv", rows)
    C.write_csv(out / "update_summary.csv", update_rows)
    C.write_csv(out / "runs.csv", ident)
    done = {
        "status": "complete", "code_version": C.CODE_VERSION, "ok": True,
        "mechanism_rows": len(rows), "runs": len(ident),
    }
    C.write_json(C.AUDIT_DATA / "history_done.json", done)
    print(f"[history] mechanisms={len(rows)} runs={len(ident)}", flush=True)


if __name__ == "__main__":
    main()
