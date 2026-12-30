"""Fixed matrix and read-only parent bindings. No generic historical-run fallback."""
import hashlib
import os
from pathlib import Path
import socket
import sys

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from .protocol import (ARMS, BATCH, BRANCH, CONFIG, MODULE, DEPENDENCIES, FREQ, NEW, OLD, PANEL,
                       PARENT, PREFIX, VERSION, check_fields, control, immutable, relative, source_files)


def environment():
    require(socket.gethostname() == "gpu4" and idx.ref() == BRANCH and Path.cwd() == dr.code_root(), "wrong checkout")
    require(os.environ["TRAFFICFLOW_BATCH_ID"] == BATCH and "TRAFFICFLOW_RESULT_REL" not in os.environ
            and not os.getenv("MSTT_AFR_DIRECT"), "wrong batch or inherited overrides")
    cpu = ar.cpu_root()
    require(cpu == dr.data_root() == dr.output_root() == Path(os.environ["TRAFFICFLOW_CPU2_OUTPUT_ROOT"])
            and os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"] and os.access(cpu, os.W_OK), "CPU2")
    tasks = rt.tasks_root()
    require(tasks == cpu/".trafficflow-scratch/gpu4/tasks" and os.access(tasks, os.W_OK), tasks)
    for path in (tasks, dr.xuancheng26_training_3s_root(), dr.xuancheng26_training_results_3s_root()):
        require(path.resolve() == path and path.stat().st_dev == cpu.stat().st_dev, path)
    locks = rt.gpu_lock_dir()
    require(locks == dr.tmp_root()/"trafficflow/control/gpu_uuid_locks" and locks == locks.resolve()
            and locks.stat().st_dev != cpu.stat().st_dev, locks)
    return dict(host=socket.gethostname(), root=str(dr.code_root()), python=sys.executable,
                output=str(cpu), tasks=str(tasks), input=str(dr.data_root()), locks=str(locks),
                export=os.environ["TRAFFICFLOW_CPU2_MOUNT_SOURCE"], device=cpu.stat().st_dev)


def parent_stage(plan, stage):
    ref = plan["config"]["parent"]
    return ar.cpu_root()/ar.RESULTS/"audits/mstt_reconstruction"/ref["batch"]/"products/report/all"/(
        ref["generation"]+"_"+stage)


def archive_pin(folder):
    root = ar.cpu_root()
    rel = str(folder.relative_to(root))
    path = ar.REGISTRY/"objects"/identifier(rel)/"verified.json"
    meta = read(root/path)
    require(meta["path"] == rel and meta["files"], path)
    return dict(path=rel, receipt=str(path), sha256=sha(root/path))


def parent_file(plan, stage, member):
    if stage == "test":
        from .bundle import verify_opening
        verify_opening(plan)
    root = ar.cpu_root()
    pin = plan["parent_stages"][stage]
    marker = root/pin["receipt"]
    require(sha(marker) == pin["sha256"], marker)
    file = ar.safe(root/pin["path"], member)
    require(read(marker)["files"][str(member)] == dict(bytes=file.stat().st_size, sha256=sha(file)), file)
    return file


def inputs():
    cfg = read(CONFIG/"split_prior.json")
    check_fields(cfg, dict(batch=BATCH, frequencies=list(FREQ), observation_key="p5_p15",
                 train_sampling_seed=42, model_seed=42, schedule_seed=42, train=list(NEW), reuse=list(OLD),
                 validation_sampling_seeds=PANEL, test_sampling_seeds=PANEL, limit=4, variants=list(ARMS)), BATCH)
    ref = cfg["parent"]
    old = ar.cpu_root()/".trafficflow-snapshots"/ref["batch"]/ref["generation"]
    saved = read(old/"plan.json")
    require(identifier(saved) == ref["plan_id"] and identifier(saved["files"]) == saved["source"], old)
    check_fields(saved, dict(branch="main", code=ref["code"], generation=ref["generation"],
                 version=VERSION, batch=ref["batch"]), old)
    revision = ref["ref"]
    require(idx.git("rev-parse", "--verify", revision+"^{commit}").decode().strip() == revision, revision)
    idx.git("merge-base","--is-ancestor",ref["code"],revision)
    require(saved["config_sha256"] == hashlib.sha256(idx.git(
        "show", revision+":MSTT/configs/reconstruction_train5.json")).hexdigest()
        and saved["files"][str(PARENT.relative_to(dr.code_root()))] == sha(PARENT), "parent config")
    repairs = {}
    for path in sorted((old/"repairs").glob("*.json")):
        fix = read(path)
        check_fields(fix, dict(parent=ref["code"], plan=ref["plan_id"], scope="infrastructure only"), path)
        idx.git("merge-base","--is-ancestor",fix["code"],revision)
        require(fix["source"] == path.stem == identifier(fix["files"]) and
                set(fix["changed"]) <= {"MSTT/reconstruction/"+k+".py" for k in ("delivery","report","transfer")}
                and sorted(fix["changed"]) == sorted(idx.git("diff","--name-only",ref["code"],fix["code"],
                      "--","MSTT/reconstruction").decode().splitlines()), "parent repairs")
        repairs[fix["code"]] = dict(path=str(path.relative_to(ar.cpu_root())), sha256=sha(path), changed=fix["changed"])
    require(len(repairs) == 2, repairs)
    rows = [r for r in idx.git("show", revision+":"+idx.INDEX).decode().splitlines()
            if r.startswith("| "+ref["batch"]+" · ") and "_test" not in r]
    plan = dict(config=cfg, parent_repairs=repairs, parent_plan=sha(old/"plan.json"),
                batch=BATCH, dependencies=DEPENDENCIES, cases={})
    plan["parent_stages"] = {s:archive_pin(parent_stage(plan,s)) for s in ("validation","seal","test")}
    require(read(parent_file(plan,"validation","plan.json")) == saved, "archived plan")
    for freq in FREQ:
        key = f"p5_p15_{freq}_m42_s42"
        parent = saved["cases"][key]
        case = dict(key=key, dataset_id=f"variable_{freq}_p5_p15", frequency=freq, jobs={},
                    **{k:cfg[k] for k in ("observation_key","train_sampling_seed","model_seed","schedule_seed",
                                          "validation_sampling_seeds","test_sampling_seeds","variants")})
        require(parent == dict(case, jobs=parent["jobs"], variants=["four"]) and set(parent["jobs"]) == set(OLD), key)
        for role in OLD + NEW:
            train = role in NEW
            run = f"{BATCH if train else ref['batch']}_{key}_{role}"
            rel = relative(case, PREFIX+role, run, "training")
            job = dict(role=role, train=train, run_id=run, experiment_id=PREFIX+role, result_rel=rel,
                       checkpoint_pin=None, receipt_pin=None)
            case["jobs"][role] = job
            if train:
                continue
            original = parent["jobs"][role]
            require(dict(job,train=True) == original, run)
            folder = ar.safe(ar.cpu_root(),rel)
            pin = archive_pin(folder)
            match = [r for r in rows if rel in r and pin["receipt"] in r and ref["code"] in r]
            require(len(match) == 1, (run,len(match)))
            selected = read(parent_file(plan,"seal",Path(key)/(role+".json")))
            check_fields(selected, dict(job=original,role=role),run)
            accepted = old/"receipts"/run/"accepted.json"
            evidence = read(accepted)
            check_fields(evidence["identity"], dict(plan=ref["plan_id"], job=original, code=ref["code"],
                         model_seed=42, sampling_seed=42, case=key, stage="weights_ready"), run)
            released = accepted.with_name("released.json")
            check_fields(read(released), dict(accepted=sha(accepted),run_id=run), run)
            frozen = ar.verify(evidence["receipt"])
            require(frozen == old/"training"/rel and sha(frozen/"selection.json") == evidence["selection"]
                    and read(frozen/"selection.json") == read(folder/"selection.json") == selected["selection"]
                    and read(folder/"owner.json") == dict(job=original,plan=ref["plan_id"])
                    and selected["selection"]["winners"]["I"]["number"] ==
                    ref["primary_THLR"][freq][OLD.index(role)], run)
            job.update(checkpoint_pin=selected["checkpoint"], receipt_pin=pin["sha256"],
                       origin=dict(archive=pin, snapshot=evidence["receipt"], accepted=sha(accepted),
                                   released=sha(released), index=identifier(match[0]), selection=evidence["selection"],
                                   initialization=selected["initialization"], code=ref["code"]))
        plan["cases"][key] = case
    return plan


def matrix(plan):
    require(plan["batch"] == BATCH and plan["config"]["limit"] == 4 and len(plan["cases"]) == 4
            and plan["dependencies"] == DEPENDENCIES, "plan identity")
    ids = set()
    for freq in FREQ:
        case = plan["cases"][f"p5_p15_{freq}_m42_s42"]
        require(set(case["jobs"]) == set(OLD+NEW) and case["frequency"] == freq
                and case["dataset_id"] == f"variable_{freq}_p5_p15", freq)
        for role, job in case["jobs"].items():
            train = role in NEW
            run = f"{BATCH if train else plan['config']['parent']['batch']}_{case['key']}_{role}"
            require(job["role"] == role and job["train"] is train and job["run_id"] == run
                    and job["result_rel"] == relative(case,PREFIX+role,run,"training")
                    and (train or (job["checkpoint_pin"] and job["receipt_pin"])), job)
            ids.add(run)
    require(len(ids) == 24 and sum(s.startswith(BATCH+"_") for s in ids)==8, "run count")


def load():
    state = control()
    plan = read(state/"plan.json")
    require(identifier(plan) == read(state/"plan_id.json") and plan["environment"] == environment()
            and plan["branch"] == idx.ref() and plan["config"] == read(CONFIG/"split_prior.json"), "plan changed")
    matrix(plan)
    return plan


def freeze(mode, devices):
    env = environment()
    path = control()/"plan.json"
    changed = idx.git("status","--porcelain","--untracked-files=all").decode().splitlines()
    require(all(line[3:] == idx.INDEX or line[3:].startswith(f"analysis/{MODULE}/report/{BATCH}/")
                for line in changed), ("uncommitted source",changed[:10]))
    files = source_files()
    if not path.exists():
        require(mode == "run", "no plan to resume")
        plan = inputs()
        plan.update(environment=env, branch=idx.ref(), code=idx.head(), source=identifier(files), files=files,
                    devices=devices, version=VERSION, started=idx.timestamp(), resume="python -B -u -m MSTT.split_prior resume")
        plan["generation"] = "v1_"+identifier(plan)[:16]
        matrix(plan)
        for case in plan["cases"].values():
            for role in NEW:
                job = case["jobs"][role]
                require(not any(p.exists() for p in dr.training_candidates(dr.output_root()/job["result_rel"]))
                        and not rt.task_dir(job["run_id"]).exists(), job)
        immutable(path,plan)
    plan = read(path)
    immutable(control()/"plan_id.json", identifier(plan))
    plan = load()
    require(plan["devices"] == devices, "authorized UUIDs or lock inodes changed")
    idx.git("merge-base","--is-ancestor",plan["code"],"HEAD")
    if files != plan["files"]:
        changes = sorted(k for k in files.keys() | plan["files"] if files.get(k)!=plan["files"].get(k))
        fix = control()/"repairs"/(idx.head()+".json")
        require(mode == "resume" and (fix.exists() or os.environ.get("MSTT_REVIEWED_REPAIR") == idx.head()),
                ("review changed sources before resuming",changes))
        immutable(fix, dict(changed=changes, code=idx.head(), source=identifier(files), plan=identifier(plan)))
    return plan
