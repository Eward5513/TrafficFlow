"""Stage only pinned files and four verified leaves. Historical availability is per source."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import tempfile

from data_root import new_run_id, output_root, tmp_root
from MSTT import run_temporal_mix_e_stage2 as queue
from MSTT.class_time_data import (
    DATASETS, INPUT_REL, SNAPSHOT, canonical_parent, experiment_id, install_package, load_package,
    require, validate_binding_config, wide_jobs,
)
from MSTT.time_calendar import CALENDAR
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import E_EXPERIMENT, PRIMARY_EXPERIMENT
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CHECKPOINTS, DATA, MAIN, LOSS, PROTOCOL, check, digest, read, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.sources import input_files, inspect_run
from analysis.mstt_temporal_mix_e_stage2_single_frequency import archive


def pinned(study, specs, old):
    result = {}
    for spec in specs:
        freq, leaf = spec["frequency"], spec["package_key"]
        controls = {kind: freq + "/" + kind for kind in ("e", "adaptive0")}
        for kind, experiment in (("e", E_EXPERIMENT), ("adaptive0", PRIMARY_EXPERIMENT),
                                 ("stage2_96", experiment_id(spec["preprocess"], spec["k"]))):
            stage = kind == "stage2_96"
            key = freq + "/" + kind
            original = old["sources"][leaf if stage else key]
            require(original["dataset_id"], DATASETS[freq], key)
            require(original["frequency"], freq, key)
            require(original["experiment_id"], experiment, key)
            require(original["contract"]["phase"], "complete", key)
            if stage:
                require(original["run_id"], spec["paired_run_id"], key)
            parent = canonical_parent(study.source, original)
            from data_root import resolve_training
            locked = study.source / original["relative"]
            require(locked, resolve_training(parent / original["run_id"], locked), key)
            result[key] = dict(original, key=key, source_id=key, kind=kind, bound=False,
                               d_model=64 if kind == "adaptive0" else 96, gpu_audit=False,
                               roles=[MAIN, LOSS] if stage else [MAIN], package_key=leaf if stage else None,
                               control_source_ids=controls if stage else {})
        key = spec["key"]
        paired = result[freq+"/stage2_96"]
        result[key] = dict(spec, source_id=key, kind="new112", bound=False, gpu_audit=True,
                           roles=[MAIN, LOSS], control_source_ids=dict(controls, stage2_96=freq+"/stage2_96"),
                           package_sha256=paired["package_sha256"], audit_anchor_sha256=paired["audit_anchor_sha256"])
    return result


def mirror(study, archive_root, sources, transfer):
    # Use the old audited list of actual destinations. A resolved source may have multiple aliases.
    inventory = {}
    errors = defaultdict(list)
    old = study.prior
    inputs = Path("input/TrafficFlow")
    runs = Path("source/TrafficFlow")
    owners = {runs / j["relative"]: key for key, j in sources.items() if not j["gpu_audit"]}
    # The previous audit did not request the small, independently saved TOD/JH initializers.
    for root, key in owners.items():
        relative = root / "time_tables_init.npz"
        target = study.root / relative
        origin = archive_root / relative.relative_to(runs)
        try:
            source = target if target.exists() else origin
            if source.is_file():
                check(target.resolve().is_relative_to(study.source.resolve()), target)
                value = sha(source)
                inventory[target] = dict(size=source.stat().st_size, sha256=value, owners=[key],
                                         origin=str(origin), prior=str(old.root / relative), aliases=[str(target)])
                sources[key]["time_init_sha256"] = value
        except OSError as exc:
            sources[key]["time_init_error"] = str(exc)
    for item in transfer["files"].values():
        for name in item["destinations"]:
            rel = Path(name)
            if rel.is_relative_to(inputs / DATA) and not rel.is_relative_to(inputs / INPUT_REL):
                target = study.input / rel.relative_to(inputs)
                origin = archive_root / rel.relative_to(inputs)
                authorized = study.input
                keys = item["owners"]
            elif rel.is_relative_to(runs):
                root = next((p for p in rel.parents if p in owners), None)
                if root is None:
                    continue
                target, origin = study.root / rel, archive_root / rel.relative_to(runs)
                authorized = study.source
                keys = [owners[root]]
            elif name == "input/calendar.csv":
                target, origin = study.root / name, CALENDAR
                authorized, keys = study.root, list(DATASETS)
                require(sha(CALENDAR), item["sha256"], "official calendar")
            else:
                continue
            dest = target.resolve()
            check(dest.is_relative_to(authorized.resolve()), f"external link {target} -> {dest}")
            row = inventory.setdefault(dest, dict(size=item["size"], sha256=item["sha256"], owners=[],
                                                  origin=str(origin), prior=str(old.root / name), aliases=[]))
            require(row["sha256"], item["sha256"], dest)
            row["aliases"].append(str(target))
            row["owners"] = sorted(set(row["owners"]) | set(keys))

    def copy(pair):
        dest, row = pair
        try:
            check(not study.stop.exists(), "STOP")
            if dest.exists():
                check(dest.is_file() and dest.stat().st_size == row["size"] and sha(dest) == row["sha256"],
                      f"existing file differs from pinned inventory: {dest}")
                row["used"] = "verified_local"
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            for source in map(Path, (row["prior"], row["origin"])):
                if not source.is_file() or source.stat().st_size != row["size"]:
                    continue
                with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
                    shutil.copyfile(source, tmp.name)
                    if sha(Path(tmp.name)) != row["sha256"]:
                        continue
                    os.link(tmp.name, dest)
                row["used"] = str(source)
                return
            raise ValueError(f"no verified copy for {dest}")
        except Exception as exc:
            row["error"] = str(exc)

    needs = defaultdict(int)
    for path, row in inventory.items():
        if not path.is_relative_to(study.source) and not path.exists():
            parent = next(p for p in path.parents if p.is_dir())
            needs[parent.stat().st_dev] += row["size"]
    # Mapped float32 x, x_raw, y, y_raw for both training and audit plus publication and scratch.
    mapped = transfer["mapped_bytes_estimate"]
    remaining = sum(j["status"] != "completed" for j in read(study.control / "state.json")["jobs"])
    devices = {}
    for root in (study.input, tmp_root(), output_root()):
        parent = next(p for p in (root, *root.parents) if p.is_dir())
        devices[parent.stat().st_dev] = parent
    scratch = tmp_root().stat().st_dev
    needs[scratch] += (1 + bool(remaining))*mapped + (20 + 6*remaining)*queue.GIB
    output_device = next(p for p in (output_root(), *output_root().parents) if p.is_dir()).stat().st_dev
    needs[output_device] += 6*remaining*queue.GIB
    for device, reserve in needs.items():
        if reserve:
            queue.available_root(devices[device], reserve=reserve)
    # A missing comparison must never consume the space reserved for the new experiments.
    spare = shutil.disk_usage(tmp_root()).free - needs[scratch]
    for path, row in inventory.items():
        if path.is_relative_to(study.source) and not path.exists():
            if row["size"] > spare:
                row["error"] = f"insufficient history cache space for {path}"
            else:
                spare -= row["size"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(copy, ((p, r) for p, r in inventory.items() if "error" not in r)):
            pass
    for row in inventory.values():
        if "error" in row:
            for key in row["owners"]:
                if row["origin"].endswith("/time_tables_init.npz"):
                    sources[key].pop("time_init_sha256", None)
                    sources[key]["time_init_error"] = row["error"]
                else:
                    errors[key].append(row["error"])
    write(study.control / "transfer_manifest.json",
          dict(files={str(p): r for p, r in inventory.items()}, errors=errors, mapped_estimate=mapped))
    return errors


def bind(study, job, sources, archive_root):
    key, leaf, freq = job["key"], job["package_key"], job["frequency"]
    paired = sources[freq + "/stage2_96"]
    anchor = sources[freq + "/adaptive0"]["anchor"]
    target = study.input / INPUT_REL / leaf

    def verify(directory):
        manifest, _, _, value = load_package(directory, frequency=freq, preprocess=job["preprocess"],
                                             k=job["k"], manifest_sha=paired["package_sha256"])
        require(manifest["source_audit_manifest_sha256"], paired["audit_anchor_sha256"], leaf)
        for field in ("run_id", "epoch", "checkpoint_sha256", "nid_sha256"):
            require(manifest["source"][field], anchor[field], field)
        return value

    candidates = (target, study.prior.input / INPUT_REL / leaf, study.prior.report / "classification" / leaf,
                  archive_root / INPUT_REL / leaf, archive_root / paired["relative"] / SNAPSHOT)
    reasons = []
    for source in candidates:
        try:
            from analysis.mstt_temporal_mix_e_stage2_audit.common import label_package
            source = label_package(source)
            value = verify(source)
            if target != source:
                install_package(source, target, verify)
            break
        except Exception as exc:
            reasons.append(str(exc))
    else:
        raise ValueError(reasons)
    env = queue.input_preflight(freq)
    for rel in input_files(study.input, freq):
        check((study.input / rel).is_file(), rel)
    binding = queue.bind_job(job, dict(manifest_sha256=value), env, study.control)
    require(binding, job.get("binding", binding), f"immutable job {key}")
    job.update(binding=binding, ready=True)
    return dict(manifest_sha256=value, source=str(source), ids_sha256=binding["label_sha256"],
                ids_array_sha256=binding["label_array_sha256"])


def stage(study, archive_root):
    specs = wide_jobs()
    saved = queue.read(study.control / "state.json", {}).get("jobs")
    if saved:
        require([{k: j[k] for k in s} for s, j in zip(specs, saved)], specs, "persisted job order")
        jobs = saved
    else:
        jobs = [dict(j, run_id=new_run_id("MSTT", j["dataset_id"]), status="queued", attempt=0) for j in specs]
        queue.save_state(study.control, jobs)
    old = read(study.prior.report / "manifest.json")
    transfer = study.prior.report / "transfer_manifest.json"
    require(sha(transfer), old["transfer_sha256"], "prior transfer inventory")
    sources = pinned(study, specs, old)
    errors = mirror(study, archive_root, sources, read(transfer))
    packages = {}
    for job in jobs:
        if study.stop.exists():
            return jobs, sources, packages, old
        if job["status"] in queue.ACTIVE:
            queue.reap(study.control, job, {})
            check(job["status"] not in queue.ACTIVE, "previous training worker still active")
        try:
            freq = job["frequency"]
            check(not errors.get(freq), errors.get(freq))
            queue.available_root(canonical_parent(output_root(), job), reserve=0)
            packages[job["package_key"]] = bind(study, job, sources, archive_root)
            published = queue.canonical_result(job, output_root(), job["run_id"])
            if published:
                from experiment_delivery import register_training
                register_training(published, batch=study.name)
                job.update(result_rel=str(published.relative_to(output_root())), official_run=str(published), status="completed", reason="verified existing publication")
            else:
                check(not job.get("official_run"), "accepted publication disappeared")
                job.update(status="queued", failure_count=0, reason="verified package and data")
        except (Exception, SystemExit) as exc:
            job.update(status="blocked", reason=str(exc))
        queue.save_state(study.control, jobs)
    for key, job in sources.items():
        if job["gpu_audit"]:
            continue
        try:
            check(not errors.get(key), errors.get(key))
            path = study.source / job["relative"]
            # Only audited files were mirrored. The original contract covers the full canonical tree.
            require(sha(path / "resolved_config.json"), job["config_sha256"], key)
            for role, value in job["checkpoints"].items():
                require(sha(path / CHECKPOINTS[role]), value, key)
            cfg = read(path / "resolved_config.json")
            for field in ("experiment_id", "dataset_id", "run_id", "d_model"):
                require(cfg[field], job[field], field)
            if job["package_key"]:
                validate_binding_config(cfg, portable=True)
                require(cfg["class_time_manifest_sha256"], job["package_sha256"], key)
            job["bound"] = True
        except Exception as exc:
            job["reason"] = str(exc)
    write(study.control / "subset.json", packages)
    return jobs, sources, packages, old


def freeze(study, args, jobs, sources, packages, old, identity, resources, *, previous=None):
    for job in jobs:
        item = sources[job["key"]]
        item.update(run_id=job["run_id"], training_status=job["status"], reason=job.get("reason"))
        item["trained"] = job["status"] == "completed"
        if not item["trained"] and job.get("temp_run"):
            from MSTT.run_contract import assess_run
            verdict = assess_run(Path(job["temp_run"]), epochs=100, run_id=job["run_id"])
            item["trained"] = verdict.get("stages", {}).get("training") == "complete"
            item["last_assessment"] = verdict
        try:
            check(job["status"] == "completed", item["reason"])
            if getattr(study, "d80", False):
                check(item.get("inventory_sha256"), "missing verified CPU2 archive receipt")
            from data_root import resolve_training
            path = resolve_training(canonical_parent(output_root(), job) / job["run_id"], job["official_run"])
            require(str(path), job["official_run"], job["key"])
            queue.require_run(job, path)
            from experiment_delivery import register_training
            register_training(path, batch=study.name)
            entry = inspect_run(path, item, None)
            require(entry["contract"]["phase"], "complete", job["key"])
            require(entry["package_sha256"], item["package_sha256"], job["key"])
            item.update(entry, relative=str(path.relative_to(output_root())), bound=True)
        except Exception as exc:
            item.update(reason=str(exc))
    # A failed recheck of a previously bound source must not become a new partial pairing.
    for key, prior in (previous or {}).items():
        if prior["bound"]:
            current = sources[key]
            context = f"{key} run_id={prior['run_id']} {prior['relative']}"
            check(current["bound"], f"{context}: {current.get('reason')}")
            for field in ("run_id", "relative", "config_sha256", "inventory_sha256"):
                require(current.get(field), prior[field], f"{context} {field}")
    plan = dict(args=vars(args), identity=identity, resources=resources, datasets=DATASETS, sources=sources,
                packages=packages, protocol=PROTOCOL, errors=read(study.control / "transfer_manifest.json")["errors"],
                prior_transfer_sha256=old["transfer_sha256"],
                transfer_sha256=sha(study.control / "transfer_manifest.json"),
                fingerprint=digest([identity, old["transfer_sha256"]]))
    if getattr(study, "dual", False):
        from analysis.mstt_temporal_mix_e_rep_audit.functional import conditions
        plan["protocol"] = dict(PROTOCOL, roles=[MAIN, LOSS], splits=["validation", "test"],
                                conditions={k: conditions(item) for k, item in sources.items()},
                                test_selection=["test_windows", "test_gradient_windows"],
                                geometry_weights=["uniform", "train_product", "validation_product"])
    if getattr(study, "d80", False):
        plan["protocol"].update(gradient_per_seed=0, test_selection=["test_windows"],
                                conditions={k: conditions(item) for k, item in sources.items() if item["gpu_audit"]})
    pairs = study.control / "pairs" / (digest(sources) + ".json")
    if pairs.exists():
        require(read(pairs), sources, "immutable pairs")
    else:
        write(pairs, sources)
    write(study.plan, dict(plan, pairing_sha256=sha(pairs)))
    study.load()


def archive_runs(study, jobs, target):
    status = study.control / "archive.json"
    for job in jobs:
        if job["status"] != "completed" or study.stop.exists():
            continue
        if not target:
            archive.update_status(status, job["key"], dict(status="local_only", run_id=job["run_id"]))
            continue
        receipt = study.control / "receipts" / (job["key"] + ".json")
        options = ["--job", job["key"], "--run-id", job["run_id"], "--source-root", str(output_root()),
                   "--receipt", str(receipt), "--status-file", str(status)]
        try:
            archive.main(["inventory", *options])
            archive.main(["install", *options, "--target-root", str(target)])
        except (Exception, SystemExit) as exc:
            archive.update_status(status, job["key"], dict(status="archive_failed", reason=str(exc)))
