"""Verify the old transfer inventory in place. Never use a GPU3 data/cache path."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil

from data_root import new_run_id, output_root
from task_runtime import read_publish_status
from MSTT import run_temporal_mix_e_stage2 as queue
from MSTT.class_time_data import (
    D80_ARM, INPUT_REL, SNAPSHOT, canonical_parent, install_package, load_package, representation_jobs, require, wide_jobs,
)
from MSTT.time_calendar import CALENDAR
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CHECKPOINTS, DATA, MAIN, LOSS, check, digest, read, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.sources import input_files, inspect_run
from analysis.mstt_temporal_mix_e_stage2_single_frequency import archive
from analysis.mstt_temporal_mix_e_stage2_w112_audit.sources import pinned
from .resources import capacity, mount


def immutable(path, value):
    if path.exists():
        require(read(path), value, f"immutable {path}")
    else:
        write(path, value)


def archive_one(control, job):
    key, run = job["key"], job["run_id"]
    status = control / "archive.json"
    try:
        from data_root import resolve_training
        path = resolve_training(canonical_parent(output_root(), job) / run, job["official_run"])
        require(path.resolve(), path, "canonical run path")
        require(str(path), job["official_run"], "published run")
        mount(output_root(), canonical=True)
        device = mount(path)
        require(device["device"], mount(output_root())["device"], "archive device")
        queue.require_run(job, path)
        receipt = control / "receipts" / (key + ".json")
        rel = str(path.relative_to(output_root()))
        publication = read_publish_status(run)
        if job.get("d_model") == 80 and (not publication or publication.get("phase") != "published"
                                         or publication.get("cleanup") != "done"):
            # Recover a rename followed by a failed receipt/cleanup without retraining.
            from MSTT.train import _mstt_contract
            from task_runtime import publish_result
            publish_result(run, rel, contract=_mstt_contract)
            publication = read_publish_status(run)
            check(publication, "missing publication receipt")
        if publication:
            require((publication["phase"], publication["result_rel"]), ("published", rel), "publication")
        files = archive.inventory(path)
        immutable(receipt, dict(relative_path=rel, key=key, run_id=run, files_sha256=files,
                                identity=archive.identity(path, job, run), mount_source=device["source"]))
        require(archive.inventory(path), read(receipt)["files_sha256"], "archive verification")
        from experiment_delivery import register_training
        register_training(path, batch=job.get("batch_id") or os.environ.get("TRAFFICFLOW_BATCH_ID"))
        job["inventory_sha256"] = sha(receipt)
        archive.update_status(status, key, dict(status="archived_on_cpu2", publication=publication,
                              run_id=run, receipt_sha256=sha(receipt), files=len(files), relative_path=rel))
    except Exception as exc:
        archive.update_status(status, key, dict(status="archive_failed", run_id=run, reason=str(exc)))


def verify_files(study, transfer, sources):
    inventory, errors = {}, defaultdict(list)
    originals = {Path("source/TrafficFlow") / j["relative"]: key for key, j in sources.items() if not j["gpu_audit"]}
    inputs = Path("input/TrafficFlow")
    calendar = study.root / "input/calendar.csv"
    calendar.parent.mkdir(parents=True, exist_ok=True)
    check(not calendar.is_symlink(), calendar)
    for row in transfer["files"].values():
        for name in row["destinations"]:
            rel = Path(name)
            if name == "input/calendar.csv":
                require(sha(CALENDAR), row["sha256"], "calendar")
                shutil.copyfile(CALENDAR, calendar)
                continue
            if rel.is_relative_to(inputs/DATA) and not rel.is_relative_to(inputs/INPUT_REL):
                root, owners, suffix = study.input, row["owners"], rel.relative_to(inputs)
            else:
                parent = next((p for p in rel.parents if p in originals), None)
                if parent is None:
                    continue
                root, owners, suffix = study.source, [originals[parent]], rel.relative_to("source/TrafficFlow")
            path = root / suffix
            entry = inventory.setdefault(str(path), dict(size=row["size"], sha256=row["sha256"], owners=[]))
            require(entry["sha256"], row["sha256"], name)
            entry["owners"] = sorted(set(entry["owners"]) | set(owners))

    def verify(pair):
        name, item = pair
        try:
            check(not study.stop.exists(), "STOP")
            path = Path(name)
            real = path.resolve(strict=True)
            check(any(real.is_relative_to(r) and real.stat().st_dev == r.stat().st_dev
                      for r in (study.input, study.source)), f"external link {name}")
            require(real.stat().st_size, item["size"], name)
            require(sha(real), item["sha256"], name)
        except Exception as exc:
            item["error"] = str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(verify, inventory.items()))
    for item in inventory.values():
        if "error" in item:
            for owner in item["owners"]:
                errors[owner].append(item["error"])
    for spec in wide_jobs():
        freq = spec["frequency"]
        try:
            for rel in input_files(study.input, freq):
                entry = inventory[str(study.input / rel)]
                check("error" not in entry, entry.get("error"))
        except Exception as exc:
            errors[freq].append(str(exc))
    require(sha(calendar), sha(CALENDAR), "calendar snapshot")
    write(study.control / "transfer_manifest.json", dict(files=inventory, errors=errors))
    return errors


def history(study, sources, errors):
    for key, job in sources.items():
        if job["gpu_audit"]:
            continue
        job["roles"] = [MAIN, LOSS]
        try:
            check(not errors.get(key), errors.get(key))
            path = study.run(key)
            require(path.resolve(), path, key)
            require(mount(path)["device"], mount(study.source)["device"], key)
            require(sha(path/"resolved_config.json"), job["config_sha256"], key)
            if not job["package_key"]:
                job["checkpoints"][LOSS] = job["anchor"]["loss_checkpoint_sha256"]
            for role, value in job["checkpoints"].items():
                require(sha(path/CHECKPOINTS[role]), value, key)
            entry = inspect_run(path, job, job.get("anchor"))
            require(entry["contract"]["phase"], "complete", key)
            require(entry["checkpoints"], job["checkpoints"], key)
            files = archive.inventory(path)
            for receipt_name, expected in job.get("receipts", {}).items():
                receipt = Path(receipt_name)
                if "stage2_transfer" in receipt.parts:
                    relative = Path(*receipt.parts[receipt.parts.index("stage2_transfer"):])
                    receipt = study.source / relative
                    require(sha(receipt), expected, receipt)
                    require(read(receipt)["files_sha256"], files, receipt)
            immutable(study.control/"history"/(key+".json"), files)
            job.update(inventory_sha256=digest(files), bound=True, time_init_sha256=files.get("time_tables_init.npz"))
        except Exception as exc:
            job.update(bound=False, reason=str(exc))


def package(study, job, sources):
    leaf, freq = job["package_key"], job["frequency"]
    paired = sources[freq+"/stage2_96"]
    anchor = sources[freq+"/adaptive0"]["anchor"]
    target = study.packages / leaf

    def verify(directory):
        check(directory.resolve() == directory and not any(p.is_symlink() for p in directory.iterdir()), directory)
        from experiment_archive import cpu_root, RESULTS
        if not directory.is_relative_to(cpu_root()/RESULTS/".audit-work"):
            root = study.root if directory.is_relative_to(study.root) else study.input
            require(directory.stat().st_dev, root.stat().st_dev, "classification storage")
        manifest, _, _, value = load_package(directory, frequency=freq, preprocess=job["preprocess"],
                                             k=job["k"], manifest_sha=paired["package_sha256"])
        require(manifest["source_audit_manifest_sha256"], paired["audit_anchor_sha256"], leaf)
        for field in ("run_id", "epoch", "checkpoint_sha256", "nid_sha256"):
            require(manifest["source"][field], anchor[field], field)
        return value

    reasons = []
    for path in (target, study.input/INPUT_REL/leaf, study.source/paired["relative"]/SNAPSHOT,
                 study.prior.report/"classification"/leaf):
        try:
            if path != target:
                from analysis.mstt_temporal_mix_e_stage2_audit.common import label_package
                install_package(label_package(path), target, verify)
            return dict(manifest_sha256=verify(target), source=str(target))
        except Exception as exc:
            reasons.append(str(exc))
    raise ValueError(reasons)


def stage(study, mounts):
    ops = study.control
    old = read(study.prior.report / "manifest.json")
    transfer = study.prior.report / "transfer_manifest.json"
    require(sha(transfer), old["transfer_sha256"], "prior inventory")
    os.environ["MSTT_REP_INPUT_SHA"] = old["transfer_sha256"]
    records = read(transfer)
    write(ops/"capacity.json", capacity(mounts, records, d80=study.d80))
    specs = list(representation_jobs(d80=study.d80))
    sources = pinned(study, specs if study.d80 else wide_jobs(), old)
    for job in specs:
        if study.d80:
            sources[job["key"]]["kind"] = D80_ARM
        if job.get("policy"):
            freq, key = job["frequency"], job["key"]
            wide = sources[freq+"/width112"]
            sources[key] = {**wide, **job, "kind": "frozen96", "source_id": key}
    study.sources = sources
    for item in sources.values():
        item["fixed_labels_only"] = True
    errors = verify_files(study, records, sources)
    if study.stop.exists():
        return
    history(study, sources, errors)
    state = ops / "state.json"
    matrix = ops / "matrix.json"
    if matrix.exists():
        fixed = read(matrix)
        require([dict(row, run_id=None) for row in fixed], [dict(s, run_id=None) for s in specs], "matrix")
        check(state.is_file(), "missing queue state for existing matrix")
        jobs = read(state)["jobs"]
        require([{k: j[k] for k in s} for j, s in zip(jobs, fixed, strict=True)], fixed, "saved jobs")
    else:
        jobs = queue.read(state, {}).get("jobs")
        if jobs:
            require([{k: j[k] for k in s} for j, s in zip(jobs, specs, strict=True)], specs, "pending matrix")
        else:
            # Both arms share a dataset and are registered by the same PID in the same second.
            jobs = [dict(s, run_id=f'{new_run_id("MSTT", s["dataset_id"])}_d{s["d_model"]}',
                         attempt=0, status="queued") for s in specs]
            queue.save_state(ops, jobs)
    packages, environments = {}, {}
    for job in jobs:
        key, freq, leaf = job["key"], job["frequency"], job["package_key"]
        if job["status"] in queue.ACTIVE:
            queue.reap(ops, job, {})
            check(job["status"] not in queue.ACTIVE, "worker still active")
        try:
            check(not errors.get(freq), errors.get(freq))
            from data_root import training_candidates
            parent = canonical_parent(output_root(), job)
            check(parent.resolve() == parent, parent)
            existing_parent = next(p for p in (parent, *parent.parents) if p.is_dir())
            require(mount(existing_parent, writable=True)["device"], mounts["output"]["device"], "publish parent")
            if leaf not in packages:
                packages[leaf] = package(study, job, sources)
            if freq not in environments:
                environments[freq] = queue.input_preflight(freq)
            if job.get("policy"):
                pinned_source = sources[freq+"/adaptive0"]
                parent_path = study.run(freq+"/adaptive0")
                require(parent_path.resolve(), parent_path, "parent directory")
                require(mount(parent_path)["device"], mounts["output"]["device"], "parent device")
            binding = queue.bind_job(job, packages[leaf], environments[freq], ops)
            if job.get("policy"):
                require(binding["class_time_parent"]["config_sha256"], pinned_source["config_sha256"],
                        "parent resolved configuration")
            require(binding, job.get("binding", binding), key)
            job.update(binding=binding, ready=True)
            existing = queue.canonical_result(job, output_root(), job["run_id"] if study.d80 or matrix.exists() else None)
            if existing:
                job.update(run_id=existing.name, result_rel=str(existing.relative_to(output_root())), official_run=str(existing), status="completed", reason="accepted")
                archive_one(ops, job)
            else:
                check(not job.get("official_run"), "published run disappeared")
                check(not any(p.is_dir() and not p.name.startswith(".") for leaf in training_candidates(parent/"probe")
                              for p in leaf.parent.glob("*")),
                      f"unverified existing result in {parent}")
                job.update(status="queued", failure_count=0, reason="verified")
            immutable(ops/"bindings"/(key+".json"), dict(run_id=job["run_id"], binding=binding))
        except (Exception, SystemExit) as exc:
            job.update(status="blocked", reason=str(exc))
        queue.save_state(ops, jobs)
    require(len({j["run_id"] for j in jobs}), len(specs), "distinct run IDs")
    immutable(matrix, [dict(s, run_id=j["run_id"]) for s, j in zip(specs, jobs, strict=True)])
    write(ops/"sources.json", sources)
    return jobs, sources, packages, old
