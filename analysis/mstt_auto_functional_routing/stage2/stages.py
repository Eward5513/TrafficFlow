"""One worker stage. Preserve the committed epoch, both winner roles and the canonical publication."""
import math
import os

from data_root import output_root, tmp_root, xuancheng26_training_results_3s_root
from task_runtime import (begin_task, official_result, publish_result, read_publish_status, working_result)
from MSTT.afr_runtime import check_mount, flush
from MSTT.run_contract import BEST, LAST, LOSS, assess_run, checkpoint_epoch
from MSTT.train import _mstt_contract, mstt_locations
from ..oracle_learnability.frozen.store import checked, ref
from ..oracle_learnability.protocol import SEEDS, digest, read, require, sha, write
from .design import RATE, TASK, config_for, scratch

STAGES = ("prepare", "fit", "test_data", "finish", "publish", "archive")
GPU = ("fit", "finish")


def training_selection(run, job, package):
    cfg = read(run/"resolved_config.json")
    rows = read(run/"training_history.json")
    end = read(run/"training_finished.json")
    require(end["run_id"] == job["run_id"] and end["committed_epoch"] == 99 and not end["early_stopped"]
            and [r["epoch"] for r in rows] == list(range(100))
            and cfg["task"] == TASK and cfg["stack_sha256"] == package["sha256"]
            and all(cfg[k] == job[k] for k in ("run_id", "experiment_id", "dataset_id", "model_seed",
                    "train_sampling_seed", "evaluation_sampling_seeds", "physical_definition_version")), run)
    for row in rows:
        scores = [row[f"validation_seed_{s}_mae"] for s in SEEDS]
        require(row["train_batches"] == 333 and row["inflow_rule"] == "applicable"
                and all(math.isfinite(row[k]) for k in ("train_loss", "grad_norm_max", "val_objective_loss"))
                and math.isclose(sum(scores)/5, row["selection_value"], rel_tol=1e-12)
                and all(row[f"validation_seed_{s}_sample_count"] == 1064 for s in SEEDS), row["epoch"])
    lock = dict(run_id=job["run_id"], package=package["sha256"], initialization=sha(run/"initialization.json"),
                history=digest(rows))
    for role, name, field in (("inflow", BEST, "selection_value"), ("by_loss", LOSS, "val_objective_loss")):
        row = min(rows, key=lambda x: x[field])
        require(checkpoint_epoch(run/name) == row["epoch"], name)
        lock[role] = dict(epoch=row["epoch"], value=row[field], sha256=sha(run/name))
    return lock


def accepted(run, job, done):
    check_mount(run)
    _mstt_contract(run)
    cfg = read(run/"resolved_config.json")
    require(training_selection(run, job, done["prepare"]) == done["fit"] == cfg["stack_selection"]
            and cfg["stack_test_sha256"] == done["test_data"]["sha256"]
            and cfg["input_normalization_sha256"] == read(checked(done["prepare"]))["scaler_sha256"]
            and read(run/"run_metadata.json")["run_id"] == job["run_id"], run)
    return dict(result_rel=job["result_rel"], checkpoint_sha=sha(run/BEST), config_sha=sha(run/"resolved_config.json"))


def execute(stage, job, done, folder, tick):
    require(tmp_root() == scratch(), "CPU2 scratch")
    rid, rel = job["run_id"], job["result_rel"]
    final = official_result(rel)
    temp = working_result(rid, rel)
    check_mount(temp)
    check_mount(final)
    if stage == "archive":
        require(accepted(final, job, done) == done["finish"] and done["publish"]["official"] == str(final), final)
        files = {str(p.relative_to(final)): dict(bytes=p.stat().st_size, sha256=sha(p))
                 for p in sorted(final.rglob("*")) if p.is_file()}
        write(folder/"cpu2.json", dict(mount=check_mount(final), official=str(final), files=files))
        return ref(folder/"cpu2.json")
    if stage == "publish":
        def contract(path):
            require(accepted(path, job, done) == done["finish"], path)
        if final.exists():
            contract(final)
        require(temp.exists() or final.exists(), "completed run missing")
        require(publish_result(rid, rel, contract=contract) == final, final)
        status = read_publish_status(rid)
        require(status["phase"] == "published" and status["result_rel"] == rel, status)
        return status
    require(not final.exists(), f"occupied official result {final}")
    if stage == "prepare":
        from .prepare import prepare
        require(not temp.exists(), f"unclaimed staged run {temp}")
        return prepare(job, folder, tick)
    manifest = checked(done["prepare"])
    package = read(manifest)
    if stage == "test_data":
        from .prepare import prepare
        require(training_selection(temp, job, done["prepare"]) == done["fit"], "selection lock changed")
        return prepare(job, folder, tick, selection=done["fit"], package=package)
    from MSTT.trainer import finalize_run, train_task

    cfg = config_for(job, package, manifest)
    begin_task(rid)
    os.environ["MSTT_STACK_MONITOR_ROOT"] = str(temp/"monitoring")
    base = xuancheng26_training_results_3s_root()/"MSTT"
    places = mstt_locations(cfg, TASK, RATE, base)
    require(places["temp_run"] == temp and places["official_run"] == final, "canonical run")
    cfg["official_output_root"] = str(base.relative_to(output_root()))
    verdict = assess_run(temp, run_id=rid, epochs=100)
    phase = verdict["phase"]
    tick(phase)
    if stage == "fit":
        require(phase in ("fresh", "absent", "resume"), verdict)
    else:
        test = checked(done["test_data"])
        require(training_selection(temp, job, done["prepare"]) == done["fit"]
                and read(test)["selection"] == done["fit"], "test barrier")
        cfg.update(stack_selection=done["fit"], stack_test_manifest=str(test.relative_to(output_root())),
                   stack_test_sha256=done["test_data"]["sha256"])
        require(phase in ("complete", "finish") or (phase == "resume" and verdict["next_epoch"] == 100), verdict)
    if phase == "finish":
        try:
            finalize_run(temp, device="cuda:0")
        finally:
            flush()
    elif phase != "complete":
        result = train_task(cfg, task=TASK, rate=RATE, output_root=places["write_base"],
                            stack_resident=lambda: tick("resident"),
                            resume=temp/LAST if phase == "resume" else None)
        if stage == "fit":
            require(result["status"] == "selection_ready", result)
            return training_selection(temp, job, done["prepare"])
    return accepted(temp, job, done)
