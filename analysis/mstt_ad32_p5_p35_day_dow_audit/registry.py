"""Stage 1: lock the eight source runs and prove that the two bands are scored on the same targets.

Writes ``tables/source_runs.{json,csv}``, ``tables/alignment_checks.csv``, ``tables/environment.json`` and
``tables/dow_retrain_pair_search.csv``. Run directories, checkpoints and datasets are read only.
"""

from __future__ import annotations

from analysis.mstt_ad32_p5_p35_day_dow_audit import common as C

import glob  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402

TABLES = C.OUT / "tables"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=C.CODE, capture_output=True, text=True, check=False).stdout.strip()


def environment() -> dict:
    status = git("status", "--short")
    return {
        "head": git("rev-parse", "HEAD"),
        "head_subject": git("log", "-1", "--format=%s"),
        "old_publish_commit": C.OLD_PUBLISH_COMMIT,
        "old_publish_commit_exists": bool(git("cat-file", "-t", C.OLD_PUBLISH_COMMIT) == "commit"),
        "dirty_files": status.splitlines(),
        "code_root": C.CODE.as_posix(),
        "data_root": C.data_root().as_posix(),
        "results_root": C.RESULTS.as_posix(),
        "datasets_root": C.DATASETS.as_posix(),
        "audit_data": C.AUDIT_DATA.as_posix(),
        "python": __import__("sys").version,
        "numpy": np.__version__,
        "torch": __import__("torch").__version__,
        "recorded_at": C.now(),
        "note": "MSTT/{config,trainer,model/*}.py are modified in the working tree by another experiment (RoadTod32/NID32); "
                "the replayed checkpoints are legacy-compatible (adaptive_embedding_index_mode defaults to relative_position) "
                "and every shard checks the parameter hash before and after.",
    }


def run_record(freq: str, band: str) -> dict:
    d = C.run_dir(freq, band)
    cfg = C.read_json(d / "resolved_config.json")
    meta = C.read_json(d / "run_metadata.json")
    hist = C.read_json(d / "training_history.json")
    cmp_ = C.read_json(d / "checkpoint_comparison.json")
    wr = C.window_root(freq, band)
    ds_root = C.DATASETS / C.dataset_id(freq, band)
    best = min(hist, key=lambda r: float(r["val_inflow_mae"]))
    split = C.split_dates(freq, band)
    files = {
        "best_checkpoint": d / "best_checkpoint.pt",
        "best_by_loss_checkpoint": d / "best_by_loss_checkpoint.pt",
        "resolved_config": d / "resolved_config.json",
        "run_metadata": d / "run_metadata.json",
        "training_history": d / "training_history.json",
        "validation_sampling_metrics": d / "validation_sampling_metrics.json",
        "test_sampling_metrics": d / "test_sampling_metrics.json",
        "state_normalization": wr / "state_normalization.json",
        "all_sp_c_normalization": ds_root / "all_sp_c_normalization.json",
        "target_normalization": ds_root / "shared/target_normalization.json",
        "penetration_schedule": ds_root / "penetration_schedule.json",
        "dataset_manifest": ds_root / "dataset_manifest.json",
        "split_manifest": wr / "split_manifest.json",
        "node_mapping": wr / "node_mapping.csv",
        "stage_vehicles_audit": ds_root / "audit/stage_vehicles.json",
    }
    record = {
        "frequency": freq, "band": band, "band_label": C.BAND_LABEL[band], "dataset_id": C.dataset_id(freq, band),
        "run_id": C.run_id(freq, band), "run_dir": d.as_posix(), "experiment_id": cfg["experiment_id"],
        "model_seed": cfg["seed"], "train_sampling_seed": cfg["train_sampling_seed"],
        "evaluation_sampling_seeds": cfg["evaluation_sampling_seeds"],
        "checkpoint_selection": cfg["checkpoint_selection"], "d_model": cfg["d_model"],
        "adaptive_embedding_dim": cfg["adaptive_embedding_dim"], "conservation_mode": cfg["conservation_mode"],
        "input_normalization_mode": cfg.get("input_normalization_mode"),
        "parameter_count": meta.get("parameter_count"), "epochs_executed": meta.get("epochs_executed"),
        "best_epoch_zero_based": cmp_["best_by_inflow"]["epoch_index"], "best_epoch_one_based": cmp_["best_by_inflow"]["epoch_no"],
        "best_by_loss_epoch_one_based": cmp_["best_by_loss"]["epoch_no"],
        "history_argmin_epoch_zero_based": int(best["epoch"]),
        "validation_inflow_mae_selected": cmp_["best_by_inflow"]["validation_inflow_mae"],
        "physical_definition_version": cfg.get("physical_definition_version"),
        "train_dates": split["train"], "validation_dates": split["validation"], "test_dates": split["test"],
        "dates_weekday": {dt: C.WEEKDAY_NAMES[C.weekday_of(dt)] for s in split.values() for dt in s},
        "files": {}, "predictions": {},
    }
    for key, path in files.items():
        path = path.resolve() if path.exists() else path
        record["files"][key] = {"path": path.as_posix(), "exists": path.exists(),
                                "bytes": path.stat().st_size if path.exists() else None,
                                "sha256": C.sha256_file(path) if path.exists() and path.stat().st_size < 3_000_000_000 else None}
    for seed in C.SAMPLING_SEEDS:
        for sp in ("validation", "test"):
            p = d / "predictions" / f"seed_{seed}" / f"{sp}.npz"
            record["predictions"][f"{sp}_seed{seed}"] = {"path": p.as_posix(), "exists": p.exists(),
                                                          "bytes": p.stat().st_size if p.exists() else None}
    return record


def alignment() -> list[dict]:
    """Same split, node order, window indices and full labels across the two bands for each frequency/seed."""
    rows = []
    for freq in C.FREQS:
        nodes = {b: C.sha256_file(C.window_root(freq, b) / "node_mapping.csv") for b in C.BANDS}
        manifest = {b: C.sha256_file(C.window_root(freq, b) / "split_manifest.json") for b in C.BANDS}
        for split in ("validation", "test"):
            dates = C.split_dates(freq)[split]
            for seed in C.SAMPLING_SEEDS:
                equal_y = equal_idx = 0
                max_diff = 0.0
                for date in dates:
                    z = {}
                    for b in C.BANDS:
                        path = C.window_root(freq, b, seed) / b / split / date / "all.npz"
                        with np.load(path) as f:
                            z[b] = {k: np.asarray(f[k]) for k in ("y_raw", "window_start_slot", "target_slot", "day_index")}
                    a, b_ = z["p5_p15"], z["p5_p35"]
                    same_y = np.array_equal(a["y_raw"], b_["y_raw"])
                    equal_y += int(same_y)
                    if not same_y:
                        max_diff = max(max_diff, float(np.abs(a["y_raw"] - b_["y_raw"]).max()))
                    equal_idx += int(all(np.array_equal(a[k], b_[k]) for k in ("window_start_slot", "target_slot", "day_index")))
                rows.append({"frequency": freq, "split": split, "sampling_seed": seed, "dates": len(dates),
                             "y_raw_identical_dates": equal_y, "window_index_identical_dates": equal_idx,
                             "max_abs_label_diff": max_diff, "node_mapping_sha_equal": nodes["p5_p15"] == nodes["p5_p35"],
                             "split_manifest_sha_equal": manifest["p5_p15"] == manifest["p5_p35"],
                             "windows_per_date": 277})
    return rows


def pair_search() -> list[dict]:
    """Every finished MSTT run with a non-default identity/calendar layout, vs the Adaptive32 D reference."""
    base = C.RESULTS
    rows = []
    ref_cfg = C.read_json(C.run_dir("30min", "p5_p15") / "resolved_config.json")
    keys = ("d_model", "base_embedding_dim", "adaptive_embedding_dim", "adaptive_embedding_index_mode", "use_dow", "use_tod",
            "use_node_embedding", "dow_embedding_dim", "tod_embedding_dim", "node_embedding_dim", "pretrain_id_axis",
            "ffn_hidden_dim", "epochs", "batch_size", "learning_rate", "conservation_mode", "value_embedding_mode",
            "fixed_zero_tail_dim", "use_adaptive_embedding")
    from data_root import training_glob
    for p in sorted(str(leaf / "resolved_config.json") for leaf in training_glob(
            base, "*/physical_*/MSTT/*/*/*/seed_*/*") if (leaf / "resolved_config.json").is_file()):
        if "_smoke" in p:
            continue
        cfg = json.loads(open(p, encoding="utf-8").read())
        mc = cfg.get("model_config", {}) or {}
        use_dow = cfg.get("use_dow", mc.get("use_dow"))
        axis = cfg.get("pretrain_id_axis", mc.get("pretrain_id_axis"))
        interesting = (use_dow is False) or axis in ("week", "road", "staged_nid_tid", "road_week") or \
            str(cfg.get("adaptive_embedding_index_mode")) in ("road_tod", "road_dow_tod")
        if not interesting:
            continue
        run_dir = p.rsplit("/", 1)[0]
        complete = (C.Path(run_dir) / "test_sampling_metrics.json").exists()
        diffs = {k: (cfg.get(k, mc.get(k)), ref_cfg.get(k, (ref_cfg.get("model_config") or {}).get(k))) for k in keys}
        norm = lambda v: "none" if v is None else v  # noqa: E731  (None == 'none' for the axis field)
        changed = [k for k, (a, b) in diffs.items() if norm(a) != norm(b)]
        rows.append({
            "experiment_id": cfg.get("experiment_id"), "dataset_id": cfg.get("dataset_id"), "band": cfg.get("penetration"),
            "run_id": cfg.get("run_id"), "finished": complete, "use_dow": use_dow, "pretrain_id_axis": axis,
            "fields_different_from_adaptive32_D": ";".join(changed),
            "dow_only_pair": False,
            "reason": "differs in " + ", ".join(changed) if changed else "identical config fields (unexpected)",
            "path": run_dir.replace(base.as_posix() + "/", ""),
        })
    return rows


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    env = environment()
    C.write_json(TABLES / "environment.json", env)
    runs = [run_record(f, b) for f in C.FREQS for b in C.BANDS]
    C.write_json(TABLES / "source_runs.json", runs)
    flat = []
    for r in runs:
        flat.append({
            "frequency": r["frequency"], "band": r["band_label"], "dataset_id": r["dataset_id"], "run_id": r["run_id"],
            "experiment_id": r["experiment_id"], "model_seed": r["model_seed"], "train_sampling_seed": r["train_sampling_seed"],
            "best_epoch_one_based": r["best_epoch_one_based"], "best_by_loss_epoch_one_based": r["best_by_loss_epoch_one_based"],
            "epochs_executed": r["epochs_executed"], "parameter_count": r["parameter_count"],
            "selected_validation_inflow_mae": r["validation_inflow_mae_selected"],
            "checkpoint": r["files"]["best_checkpoint"]["path"], "checkpoint_sha256": r["files"]["best_checkpoint"]["sha256"],
            "state_normalization_sha256": r["files"]["state_normalization"]["sha256"],
            "all_sp_c_normalization_sha256": r["files"]["all_sp_c_normalization"]["sha256"],
            "schedule_sha256": r["files"]["penetration_schedule"]["sha256"],
            "split_manifest_sha256": r["files"]["split_manifest"]["sha256"],
            "node_mapping_sha256": r["files"]["node_mapping"]["sha256"],
            "train_dates": len(r["train_dates"]), "validation_dates": len(r["validation_dates"]), "test_dates": len(r["test_dates"]),
            "prediction_files": sum(1 for v in r["predictions"].values() if v["exists"]),
            "run_dir": r["run_dir"],
        })
    C.write_csv(TABLES / "source_runs.csv", flat)
    C.write_csv(TABLES / "alignment_checks.csv", alignment())
    C.write_csv(TABLES / "dow_retrain_pair_search.csv", pair_search())
    print("[registry] done", flush=True)


if __name__ == "__main__":
    main()
