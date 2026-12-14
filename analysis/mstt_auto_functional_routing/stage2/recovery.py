"""Authenticate the committed fit before exposing test data or resuming final scoring."""
import hashlib
import json
import math
import os

from data_root import output_root
from MSTT.data.afr_stack import FINISH_FIELDS, check_archives
from MSTT.model.functional_routing import digest as state_digest
from MSTT.run_contract import BEST, FINISHED, LAST, LOSS, PENDING, write_training_finished
from MSTT.update_monitor import detail_sample_plan, unfinished_windows
from reimplementation.common.utils.checkpoint import load_checkpoint
from ..oracle_learnability.frozen.store import checked, seal, unseal
from ..oracle_learnability.protocol import SEEDS, digest, read, require, sha, write
from .design import PROTOCOL, RATE, TASK, paths

SEAL = "training_seal.json"
COUNTS = dict(train=5320, validation=1064, test=1330)


def package_path(item, job, stage):
    path = checked(item)
    require(path == path.resolve() and path.name == "package.json"
            and path.parent.parent == paths()[1]/stage/job["key"], path)
    return path


def check_monitor(run, record, lock, *, complete=False, audit=False):
    base = run/"monitoring"
    summary = record["summary"]
    manifest = read(base/"manifest.json")
    updates = summary["update_monitor"]
    coverage = updates["coverage"]
    require(summary["run_id"] == manifest["run_id"] == lock["run_id"]
            and manifest["train_data_sha256"] == lock["package"]
            and manifest["input_scaler"]["parameter_sha256"] == lock["scaler"]
            and summary["status"] == "train_monitor_sealed" and not summary["associations_written"]
            and summary["monitor_level"] == manifest["monitor_level"] == 4
            and summary["monitor_seconds"] > 0 and summary["health_epochs"] == list(range(100))
            and summary["module_epochs"] == [i for i in range(100)
                if i == 0 or (i+1) % manifest["monitor_module_interval"] == 0]
            and summary["mechanism_epoch_indexes"] == [i-1 for i in manifest["monitor_mechanism_epochs"]]
            and manifest["update_monitor"] == updates and coverage["active_windows"] == 0
            and coverage["samples_written"] > 0 and coverage["lags_written"] > 0, "training monitor seal")
    required = {"manifest.json", "health.jsonl", "module_stats.jsonl", "mechanisms.jsonl",
                "ffn_capacity.jsonl", *updates["outputs"].values()}
    require(required <= record["files"].keys(), "training monitor files")
    for name, expected in record["files"].items():
        path = base/name
        if name != "mechanisms.jsonl":
            require(sha(path) == expected, path)
    with (base/"mechanisms.jsonl").open("rb") as stream:
        prefix = stream.read(record["mechanism_bytes"])
        require(hashlib.sha256(prefix).hexdigest() == record["files"]["mechanisms.jsonl"], "mechanism prefix")
        best = [json.loads(line) for line in stream]
    current = read(base/"summary.json")
    if complete or current.get("status") == "completed":
        require(current["status"] == "completed" and current["associations_written"] is True
                and current["training_seal_sha256"] == lock["seal"]
                and all(current[k] == summary[k] for k in ("run_id", "monitor_level", "update_monitor",
                        "health_epochs", "module_epochs", "mechanism_epoch_indexes", "monitor_seconds"))
                and len(best) == 1, "final monitor coverage")
        if complete:
            associations = read(base/"associations/summary.json")["full_predictions"]
            for split in ("validation", "test"):
                side = associations[split]
                require(not side["partial"] and side["n_seeds"] == len(SEEDS) and all(
                    side["coverage"][str(seed)]["matched_windows"] == COUNTS[split] for seed in SEEDS
                ), f"incomplete {split} associations")
    else:
        require(current == summary, "missing or conflicting sealed training summary")
    if best:
        require(len(best) == 1 and best[0]["phase"] == "best" and best[0]["run_id"] == lock["run_id"]
                and best[0]["checkpoint_sha256"] == lock["inflow"]["sha256"], "best mechanism identity")
    if audit:
        def records(name):
            with (base/name).open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    require(row["run_id"] == lock["run_id"], name)
                    yield row

        health = list(records("health.jsonl"))
        require([r["epoch_index"] for r in health] == list(range(100)) and all(
            r["train_samples"] == r["val_windows"] == 5320 and r["val_seed_count"] == 5
            and r["optimizer_updates"] == r["grad_norm_finite_count"] == r["train_step_count"] == 333
            and all(r["val_inflow_mae_per_seed"][str(s)]["sample_count"] == 1064 for s in SEEDS)
            for r in health), "training health")
        steps = ((r["epoch_index"], r["step_index"]) for r in records("steps.jsonl"))
        require(list(steps) == [divmod(i, 333) for i in range(33300)], "training steps")
        samples = [(r["epoch_index"], r["batch_no"]) for r in records("update_samples.jsonl")]
        require(len(samples) == coverage["samples_written"] and samples == [
            (i, b) for i in range(100) for b in detail_sample_plan(333, i+1, interval=updates["sample_interval"])
        ], "optimizer sample coverage")
        lags = list(records("moment_lags.jsonl"))
        closed = [r["anchor_id"] for r in lags if r["kind"] == "window_status"]
        require(not unfinished_windows(lags, 99) and len(closed) == len(set(closed))
                == coverage["anchors_opened"] + coverage["anchors_untracked"]
                and sum(r["kind"] == "moment_lag" for r in lags) == coverage["lags_written"], "lag coverage")


def training_selection(run, job, item, *, recover=False, complete=False, audit=False):
    manifest = package_path(item, job, "prepare")
    package = read(manifest)
    cfg = read(run/"resolved_config.json")
    fit_cfg = {k: v for k, v in cfg.items() if k not in FINISH_FIELDS}
    rows = read(run/"training_history.json")
    init = read(run/"initialization.json")
    scaler = manifest.parent/"scaler.json"
    require(package["job"] == job and package["protocol"] == PROTOCOL and cfg["task"] == TASK
            and cfg["penetration"] == RATE and cfg["epochs"] == 100 and cfg["early_stop_patience"] is None
            and cfg["monitor_enabled"] and cfg["chunked_eval"] and not cfg["smoke"]
            and cfg["stack_sha256"] == item["sha256"] and cfg["stack_manifest"] == str(manifest.relative_to(output_root()))
            and cfg["input_normalization_sha256"] == package["scaler_sha256"] == sha(scaler)
            and read(scaler) == package["scaler"] and read(run/"input_normalization.json") == cfg["input_normalization"]
            == dict(package["scaler"], parameter_sha256=sha(scaler), protocol=PROTOCOL)
            and init["model_seed"] == job["model_seed"] and init["total"] == sum(
                p["count"] for p in init["parameters"].values()) > 0
            and [r["epoch"] for r in rows] == list(range(100))
            and all(cfg[k] == job[k] for k in ("run_id", "experiment_id", "dataset_id", "model_seed",
                    "train_sampling_seed", "evaluation_sampling_seeds", "physical_definition_version")), run)
    for row in rows:
        scores = [row[f"validation_seed_{s}_mae"] for s in SEEDS]
        require(row["train_batches"] == 333 and row["inflow_rule"] == "applicable"
                and all(math.isfinite(row[k]) for k in ("train_loss", "grad_norm_max", "val_objective_loss",
                                                        "epoch_total_seconds", "selection_value"))
                and row["epoch_total_seconds"] > 0 and math.isclose(sum(scores)/5, row["selection_value"], rel_tol=1e-12)
                and all(row[f"validation_seed_{s}_sample_count"] == 1064 for s in SEEDS), row["epoch"])
    lock = dict(run_id=job["run_id"], package=item["sha256"], initialization=sha(run/"initialization.json"),
                scaler=package["scaler_sha256"], history=digest(rows))

    def checkpoint(path, epoch):
        payload = load_checkpoint(path, map_location="cpu")
        require(payload["epoch"] == epoch and payload["history"] == rows[:epoch+1]
                and payload["task"] == TASK and payload["penetration_rate"] == RATE
                and digest(payload["config"]) == digest(fit_cfg)
                and payload["data_file_sha256"] == lock["package"]
                and payload["model_parameter_count"] == init["total"]
                and payload["stack_initialization_sha256"] == lock["initialization"]
                and payload["stack_state_sha256"] == state_digest(payload["model_state_dict"].items()), path)
        return payload

    existing = (run/SEAL).exists()
    last = checkpoint(run/LAST, 99) if (run/LAST).exists() else None
    pending = []
    states = {}
    for role, name, staged, field, rule in (
        ("inflow", BEST, PENDING[0], "selection_value", "best_by_inflow"),
        ("by_loss", LOSS, PENDING[1], "val_objective_loss", "best_by_loss"),
    ):
        row = min(rows, key=lambda x: x[field])
        path = run/name
        if (run/staged).exists():
            require(recover and not existing and last and row["epoch"] == 99, staged)
            path = run/staged
            pending.append((path, run/name))
        winner = checkpoint(path, row["epoch"])
        states[role] = winner["stack_state_sha256"]
        require(winner["selection_rule"] == rule and winner["selection_metric_value"] == row[field]
                and (not last or row["epoch"] != 99 or states[role] == last["stack_state_sha256"]), path)
        lock[role] = dict(epoch=row["epoch"], value=row[field], sha256=sha(path))
        if last:
            require(last["stack_winners"][role] == lock[role]["sha256"], f"uncommitted {role} winner")
    if lock["inflow"]["epoch"] == lock["by_loss"]["epoch"]:
        require(states["inflow"] == states["by_loss"], "same epoch with different weights")
    if existing:
        proof = unseal(run/SEAL, dict(selection=lock, config=digest(fit_cfg)))
        lock["seal"] = sha(run/SEAL)
        if last:
            require(proof["last_sha256"] == sha(run/LAST)
                    and digest(proof["training"]) == digest(last["stack_training"]), "committed last changed")
    else:
        require(recover and last and "stack_training" in last, "missing committed training/monitor evidence")
        proof = dict(selection=dict(lock), config=digest(fit_cfg), training=last["stack_training"],
                     last_sha256=sha(run/LAST))
    training = proof["training"]
    meta = training["metadata"]
    require(training["history_sha256"] == sha(run/"training_history.json")
            and meta["run_id"] == job["run_id"] and meta["task"] == TASK
            and meta["epochs_in_history"] == meta["epochs_executed"] == 100 and not meta["early_stopped"]
            and meta["parameter_count"] == meta["trainable_parameter_count"] == init["total"]
            and meta["sample_counts"] == COUNTS and meta["input_normalization_sha256"] == lock["scaler"]
            and meta["data_file_sha256"] == lock["package"] and meta["best_epoch"] == lock["inflow"]["epoch"]
            and meta["best_metric"] == lock["inflow"]["value"]
            and meta["train_wall_time_sec"] == sum(r["epoch_total_seconds"] for r in rows)
            and meta["total_experiment_wall_time_sec"] > 0, "incomplete fit metadata")
    check_monitor(run, training["monitor"], lock, complete=complete, audit=audit or not existing)
    end = dict(status="training_finished", run_id=job["run_id"], committed_epoch=99,
               epochs_required=100, early_stopped=False, history_epochs=100)
    if (run/FINISHED).exists():
        require(read(run/FINISHED) == end, "conflicting training end")
    else:
        require(recover and not existing and last, "missing training end")
    for source, target in pending:
        os.replace(source, target)
    if not (run/FINISHED).exists():
        write_training_finished(run, run_id=job["run_id"], committed_epoch=99, epochs=100,
                                early_stopped=False, history_epochs=100)
    if not existing:
        seal(run/SEAL, proof)
        lock["seal"] = sha(run/SEAL)
    return lock


def finish_binding(run, job, done, *, bind=False, complete=False, audit=False):
    lock = training_selection(run, job, done["prepare"], complete=complete, audit=audit)
    path = package_path(done["test_data"], job, "test_data")
    test = read(path)
    package = read(checked(done["prepare"]))
    require(lock == done["fit"] == test["selection"] and test["package_sha"] == digest(package)
            and test["job"] == job and all(test[k] == package[k] for k in (
                "protocol", "view_sha", "scaler_sha256", "checkpoint_sha", "node_order_sha256",
                "units", "feature_slots", "target_slots")), "test selection barrier")
    fields = dict(stack_selection=lock, stack_test_manifest=str(path.relative_to(output_root())),
                  stack_test_sha256=done["test_data"]["sha256"])
    summary = read(run/"monitoring/summary.json")
    if summary["status"] == "completed":
        require(summary["replay"]["stack_test_sha256"] == fields["stack_test_sha256"]
                and summary["replay"]["checkpoint_sha256"] == lock["inflow"]["sha256"],
                "conflicting monitor replay")
    config, metadata = run/"resolved_config.json", run/"run_metadata.json"
    cfg = read(config)
    prior = read(metadata) if metadata.exists() else {}
    base = read(run/SEAL)["training"]["metadata"]
    expected = dict(base, **fields)
    for key, value in fields.items():
        require((bind and key not in cfg) or cfg[key] == value, f"conflicting config {key}")
    for key, value in expected.items():
        if key not in ("status", "total_experiment_wall_time_sec"):
            require((bind and key not in prior) or prior[key] == value, f"conflicting metadata {key}")
    check_archives(run, dict(cfg, **fields), complete=complete)
    measured = "scoring_process_seconds" in prior or "scoring_resources" in prior
    if complete or measured:
        require(prior["scoring_process_seconds"] > 0 and math.isfinite(prior["scoring_process_seconds"])
                and prior["scoring_resources"]["visible_cuda_devices"].startswith("GPU-")
                and prior["total_experiment_wall_time_sec"] ==
                base["total_experiment_wall_time_sec"] + prior["scoring_process_seconds"], "scoring metadata")
    if complete:
        require(prior["status"] == "completed", "incomplete run metadata")
    if bind:
        if any(k not in cfg for k in fields):
            write(config, dict(cfg, **fields))
        if not all(k in prior for k in expected) or prior["status"] != "weights_ready":
            if measured:
                for key in ("scoring_process_seconds", "scoring_resources", "total_experiment_wall_time_sec"):
                    expected[key] = prior[key]
            write(metadata, expected)
    return fields
