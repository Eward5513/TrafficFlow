"""One worker stage. Preserve the committed epoch, both winner roles and the canonical publication."""
import os

from data_root import output_root, tmp_root, xuancheng26_training_results_3s_root
from task_runtime import (begin_task, official_result, publish_result, read_publish_status, working_result)
from MSTT.afr_runtime import check_mount, flush
from MSTT.run_contract import BEST, FINISHED, LAST, assess_run
from MSTT.train import _mstt_contract, mstt_locations
from ..oracle_learnability.frozen.store import ref
from ..oracle_learnability.protocol import read, require, sha, write
from .design import RATE, TASK, config_for, scratch

STAGES = ("prepare", "fit", "test_data", "finish", "publish", "archive")
GPU = ("fit", "finish")


def accepted(run, job, done, *, audit=False):
    from .recovery import finish_binding

    check_mount(run)
    flush()
    _mstt_contract(run)
    finish_binding(run, job, done, complete=True, audit=audit)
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
    from MSTT.data.afr_stack import FINISH_FIELDS
    from .recovery import SEAL, finish_binding, package_path, training_selection

    manifest = package_path(done["prepare"], job, "prepare")
    package = read(manifest)
    require(package["job"] == job, "prepare job")
    if stage == "test_data":
        from .prepare import prepare
        require(training_selection(temp, job, done["prepare"]) == done["fit"], "selection lock changed")
        return prepare(job, folder, tick, selection=done["fit"], package=package)
    from MSTT.trainer import TaskRun, finalize_run, release_resume_files, train_task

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
        stored = temp/"resolved_config.json"
        if stored.exists():
            previous = read(stored)
            require(not any(k in previous for k in FINISH_FIELDS)
                    and previous["run_id"] == rid and previous["stack_sha256"] == cfg["stack_sha256"]
                    and previous["stack_manifest"] == cfg["stack_manifest"], "conflicting fit directory")
        if (temp/SEAL).exists() or (temp/FINISHED).exists() or verdict.get("last_epoch") == 99:
            return training_selection(temp, job, done["prepare"], recover=True)
        require(phase in ("fresh", "absent", "resume"), verdict)
        if phase == "resume":
            require(stored.exists() and (temp/"initialization.json").is_file(), "missing resume identity")
        result = train_task(cfg, task=TASK, rate=RATE, output_root=places["write_base"],
                            stack_resident=lambda: tick("resident"),
                            resume=temp/LAST if phase == "resume" else None)
        require(result["status"] == "selection_ready", result)
        flush()
        return training_selection(temp, job, done["prepare"], recover=True)
    require(stage == "finish" and (phase in ("complete", "finish")
            or (phase == "resume" and verdict["last_epoch"] == 99)), verdict)
    if phase != "complete":
        from reimplementation.common.utils.reproducibility import seed_everything

        cfg.update(finish_binding(temp, job, done, bind=True))
        seed_everything(cfg["seed"])
        run = TaskRun(cfg, task=TASK, rate=RATE, output_root=places["write_base"], splits=("validation",))
        try:
            finalize_run(temp, device="cuda:0", stack_run=run)
        finally:
            flush()
    result = accepted(temp, job, done)
    if (temp/LAST).exists():
        release_resume_files(temp)
        require(accepted(temp, job, done) == result, "post-cleanup acceptance")
    return result
