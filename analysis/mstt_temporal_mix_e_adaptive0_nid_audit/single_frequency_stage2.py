"""Prepare, verify and archive the independent Stage 2 classification packages."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile


CACHE_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError, EOFError, BadZipFile)


def audit_anchor(report):
    from MSTT.class_time_data import AUDIT_ID, require
    from .common import file_sha256, read_json

    from .common import audited_file
    path = audited_file(report, "manifest.json")
    audit = read_json(path)
    require(audit["audit_id"], AUDIT_ID, "source audit ID")
    require(audit["publication_complete"], True, "source audit publication")
    require(read_json(audited_file(report, "QC.json"))["status"], "pass", "source audit QC")
    return audit, file_sha256(path), read_json(audited_file(report, "coverage.json"))


def source_binding(frequency, anchor_data):
    from MSTT.class_time_data import require
    from .common import DATASETS, EVAL_SEEDS, INFLOW_CHECKPOINT, PRIMARY_EXPERIMENT, safe_id

    audit, _audit_sha, coverage = anchor_data
    audited = audit["primary_sources"][frequency]
    rows = [row for row in coverage["sources"] if row["source"] == "adaptive0" and row["frequency"] == frequency]
    if len(rows) != 1:
        raise ValueError(f"{frequency}: ambiguous audited source coverage")
    row = rows[0]
    for field, value in {"status": "ready", "run_id": audited["run_id"], "selection_rule": "best_by_inflow",
                         "checkpoint_sha256": audited["checkpoint_sha256"], "nid_sha256": audited["nid_sha256"]}.items():
        require(row.get(field), value, f"{frequency} coverage {field}")
    return {"dataset_id": DATASETS[frequency], "experiment_id": PRIMARY_EXPERIMENT, "frequency": frequency,
            "source": "adaptive0", "run_id": safe_id(audited["run_id"]), "epoch": row["epoch"],
            "checkpoint_role": "best_by_inflow", "checkpoint_file": INFLOW_CHECKPOINT,
            "model_seed": 42, "train_sampling_seed": 42, "evaluation_sampling_seeds": list(EVAL_SEEDS),
            "checkpoint_sha256": audited["checkpoint_sha256"], "nid_sha256": audited["nid_sha256"]}


def audited_source(frequency, archive_root, anchor_data):
    from data_root import resolve_role_path
    from MSTT.class_time_data import DATA_IDENTITY, PHYSICAL, canonical_parent, dataset_identity, require
    from .common import INFLOW_CHECKPOINT, file_sha256, read_json
    from .identity import _load_role, _verify_split_and_seeds, prove_node_order

    audit, audit_sha, _coverage = anchor_data
    audited = audit["primary_sources"][frequency]
    proof = source_binding(frequency, anchor_data)
    job = {key: proof[key] for key in ("dataset_id", "experiment_id")}
    run_id = proof["run_id"]
    from data_root import resolve_training
    run = resolve_training(canonical_parent(archive_root, job) / run_id)
    config = read_json(run / "resolved_config.json", {})
    meta = read_json(run / "run_metadata.json", {})
    for field, value in {**job, "run_id": run_id, "model_seed": 42, "train_sampling_seed": 42}.items():
        require(audited.get(field), value, f"{frequency} audit {field}")
        require(config.get(field), value, f"{frequency} checkpoint configuration {field}")
        require(meta.get(field), value, f"{frequency} run metadata {field}")
    for field, value in {"task": "AllSpC2All", "penetration": "p5_p15", "epochs": 100,
                         "physical_definition_version": PHYSICAL}.items():
        require(config.get(field), value, f"{frequency} resolved {field}")

    checkpoint = run / INFLOW_CHECKPOINT
    require(file_sha256(checkpoint), audited["checkpoint_sha256"], f"{frequency} checkpoint {checkpoint}")
    roads = prove_node_order(run)
    window = resolve_role_path(config["data_root"], role="input", parameter="source windows")
    actual = dataset_identity(frequency, roads["graph_path"], roads["r_nodes"], window,
                              {"node_ids": roads["road_ids"], "graph_sha256": roads["graph_sha256"]})
    for field in DATA_IDENTITY:
        expected = config.get(field) if field == "calendar_sha256" else audited[field]
        require(actual[field], expected, f"{frequency} audited {field}")
        if field in audit:
            require(actual[field], audit[field], f"{frequency} shared {field}")
    require(meta["graph"]["graph_sha256"], actual["graph_sha256"], f"{frequency} metadata graph")
    inflow = _load_role(run, INFLOW_CHECKPOINT, expected_rule="best_by_inflow", roads=roads, primary=True)
    require(inflow["graph_sha256"], actual["graph_sha256"], f"{frequency} checkpoint graph")
    for field in ("checkpoint_sha256", "nid_sha256"):
        require(inflow[field], audited[field], f"{frequency} {field}")
    verified = _verify_split_and_seeds(run, inflow, meta, primary=True)
    require(verified["splits"], audited["splits"], f"{frequency} split dates")
    require(verified["evaluation_sampling_seeds"], audited["evaluation_sampling_seeds"], f"{frequency} eval seeds")
    require(inflow["epoch"], proof["epoch"], f"{frequency} audited checkpoint epoch")
    return {"identity": actual, "roads": roads, "nid": inflow["nid"], "audit_sha": audit_sha, "source": proof}


def verified_draws(directory, spec):
    import numpy as np

    from MSTT.class_time_data import require
    from .clustering import _algorithm, _valid_draws, load_draws, shard_fingerprint
    from .common import done_matches, file_sha256, read_json

    fingerprint = shard_fingerprint(spec)
    loaded = load_draws(directory)
    summary = loaded["summary"]
    if not done_matches(directory / "done.json", fingerprint) or not _valid_draws(loaded, spec["seeds"], spec["k"]):
        raise ValueError(f"{directory}: incomplete or wrong KMeans partition")
    for key, value in {
        **{key: spec[key] for key in ("source", "frequency", "preprocess", "k", "role")},
        "seeds": list(spec["seeds"]), "fingerprint": fingerprint, "expected_draws": 20,
        "draws_sha256": file_sha256(directory / "draws.npz"),
        "n_init": 1, "algorithm": _algorithm(), "init": "k-means++", "distance": "euclidean",
    }.items():
        require(summary.get(key), value, f"{directory} summary {key}")
    done = read_json(directory / "done.json")
    require(done.get("k"), spec["k"], f"{directory} done K")
    with np.load(directory / "draws.npz", allow_pickle=False) as arrays:
        inertia = arrays["inertia"]
        if (arrays["ok"].dtype.kind != "b" or loaded["seeds"].dtype.kind not in "iu"
                or inertia.shape != (20,) or inertia.dtype.kind != "f" or not np.isfinite(inertia).all()
                or (inertia < 0).any()):
            raise ValueError(f"{directory}: invalid KMeans seed, status or inertia arrays")
    winner = int(loaded["seeds"][np.argmin(inertia)])
    require(done.get("winner_seed"), winner, f"{directory} done winner")
    require(summary.get("winner_seed"), winner, f"{directory} summary winner")
    require(summary.get("winner_inertia"), float(inertia.min()), f"{directory} summary winning inertia")
    require([(row["seed"], row["status"], row["inertia"]) for row in summary["draws"]],
            [(s, "ok", float(i)) for s, i in zip(spec["seeds"], inertia)], f"{directory} draw ledger")
    return loaded


def cache_draws(source, preprocess, k, cache, recovery):
    import numpy as np
    import sklearn

    from MSTT.class_time_data import AUDITED_SKLEARN, require
    from .clustering import cluster_shard, default_seeds
    from .common import array_sha256, atomic_npy, read_json

    proof = source["source"]
    frequency = proof["frequency"]
    require(sklearn.__version__, AUDITED_SKLEARN, f"{frequency}/{preprocess}/k_{k} original audit sklearn")
    spec = {**proof, "preprocess": preprocess, "k": k, "seeds": default_seeds(), "role": "inflow"}
    shard = Path("cluster/adaptive0") / frequency / preprocess / f"k_{k}"
    identity = cache / "identity/adaptive0" / frequency
    try:
        manifest = read_json(identity / "manifest.json")
        for field in ("run_id", "experiment_id", "frequency", "dataset_id"):
            require(manifest[field], proof[field], f"{identity} {field}")
        require(manifest["status"], "ready", f"{identity} status")
        require(manifest["primary"], True, f"{identity} primary")
        for field in ("checkpoint_sha256", "nid_sha256", "epoch"):
            require(manifest["inflow"][field], proof[field], f"{identity} inflow {field}")
        require(manifest["inflow"]["selection_rule"], proof["checkpoint_role"], f"{identity} role")
        cached = np.load(identity / "nid.npy", allow_pickle=False)
        require(array_sha256(cached), proof["nid_sha256"], f"{identity} NID array")
        return verified_draws(cache / shard, spec), {"mode": "original_audit_cache"}
    except CACHE_ERRORS as error:
        fallback = str(error)
    try:
        loaded = verified_draws(recovery / shard, spec)
    except CACHE_ERRORS:
        table = recovery / "identity/adaptive0" / frequency / "nid.npy"
        atomic_npy(table, source["nid"])
        result = cluster_shard({**spec, "table_path": table, "destination": recovery / shard, "rerun": True})
        if result["status"] != "complete":
            raise ValueError(f"{frequency}/{preprocess}/k_{k}: recovery failed: {result.get('reason', result['status'])}")
        loaded = verified_draws(recovery / shard, spec)
    return loaded, {"mode": "recovered", "original_cache_issue": fallback}


def write_candidate(directory, source, loaded, preprocess, k):
    import numpy as np
    import sklearn

    from MSTT.class_time_data import AUDIT_ID, FILES, PHYSICAL, RATE, SCOPE, VERSION
    from .common import array_sha256, assert_partition, atomic_json, atomic_npy, file_sha256, renumber_by_min_index, write_csv
    from .consensus import _average_linkage, _coassociation, _hungarian, _margins, _validate_coassociation

    proof, summary = source["source"], loaded["summary"]
    frequency = proof["frequency"]
    matrix = _coassociation(loaded["labels"])
    _validate_coassociation(matrix)
    distance = np.clip(1.0 - matrix, 0.0, None)
    np.fill_diagonal(distance, 0.0)
    labels = renumber_by_min_index(_average_linkage(np.ascontiguousarray((distance + distance.T) * 0.5), k))
    assert_partition(labels, k)
    hits = np.zeros(labels.shape, dtype=np.int64)
    for draw in loaded["labels"]:
        aligned, _ = _hungarian(draw, labels)
        hits += aligned == labels
    stability = hits / 20
    winner = np.flatnonzero(loaded["seeds"] == summary["winner_seed"])[0]
    representative = renumber_by_min_index(loaded["labels"][winner])
    aligned, match = _hungarian(representative, labels)
    own, other, margin, singleton = _margins(matrix, labels)
    roads = source["roads"]["road_ids"]
    mapping, metrics, frequencies, unstable = [], [], [], []
    for i, road in enumerate(roads):
        row = {"node_index": i, "road_id": road, "class_id": int(labels[i])}
        diagnosis = {**row, "stability": float(stability[i]), "margin": None if singleton[i] else float(margin[i]),
                     "own_coassociation": None if singleton[i] else float(own[i]),
                     "other_coassociation": float(other[i]), "singleton": int(singleton[i])}
        mapping.append(row)
        metrics.append(diagnosis)
        frequencies.append({"node_index": i, "road_id": road, "consensus_class_id": int(labels[i]),
                            f"{frequency}_representative_class_id": int(representative[i]),
                            f"{frequency}_aligned_class_id": int(aligned[i])})
        if singleton[i] or stability[i] < 0.5 or margin[i] < 0.05:
            unstable.append(diagnosis)
    sizes = np.bincount(labels, minlength=k).tolist()
    atomic_npy(directory / "road_class_ids.npy", labels.astype(np.int64))
    write_csv(directory / "road_class_mapping.csv", mapping)
    write_csv(directory / "road_class_stability.csv", metrics)
    write_csv(directory / "frequency_labels.csv", frequencies)
    write_csv(directory / "unstable_roads.csv", unstable, list(metrics[0]))
    shutil.copyfile(source["roads"]["node_mapping"], directory / "node_mapping.csv")
    hashes = {name: file_sha256(directory / name) for name in FILES}
    manifest = {
        "version": VERSION, "scope": SCOPE, "status": "published", "frequency": frequency,
        "frequencies": [frequency], "frequency_weights": {frequency: 1.0}, "dataset_id": proof["dataset_id"],
        "observation_key": RATE, "physical_definition_version": PHYSICAL, "preprocess": preprocess, "k": k,
        "hard_class": True, "static_road_attribute": True, "time_varying": False, "n_nodes": len(roads),
        "class_sizes": sizes, "min_class_size": min(sizes),
        "classes_with_fewer_than_10_roads": [i for i, size in enumerate(sizes) if size < 10],
        "expected_draws": 20, "actual_draws": {frequency: 20}, "cluster_seeds": loaded["seeds"].tolist(),
        "algorithm": "single-frequency co-association (20 equally weighted draws), average linkage on 1-S",
        "kmeans": {key: summary[key] for key in ("algorithm", "init", "n_init", "distance", "preprocess_detail")},
        "sklearn": sklearn.__version__, "label_order": "ascending minimum node_index per class",
        "frequency_labels": "consensus uses all draws; representative is the minimum inertia draw, aligned to this consensus",
        "representative_seed": summary["winner_seed"], "representative_alignment": match,
        "stability_definition": "fraction of 20 draws agreeing after Hungarian alignment to this frequency's consensus",
        "stability_lt_half_count": int(np.count_nonzero(hits < 10)),
        "stability_eq_half_count": int(np.count_nonzero(hits == 10)),
        "stability_le_half_count": int(np.count_nonzero(hits <= 10)),
        "stability_all_draws_count": int(np.count_nonzero(hits == 20)),
        "class_stability": [{"class_id": i, "p10_p50_p90": np.quantile(stability[labels == i], [.1, .5, .9]).tolist()}
                            for i in range(k)],
        "unstable_count": len(unstable), "unstable_rule": "singleton or stability < 0.5 or margin < 0.05",
        **source["identity"], "source_audit_id": AUDIT_ID, "source_audit_manifest_sha256": source["audit_sha"],
        "source": {**proof, "shard_fingerprint": summary["fingerprint"], "draws_sha256": summary["draws_sha256"]},
        "files_sha256": hashes, "mapping_sha256": hashes["road_class_mapping.csv"],
        "ids_sha256": hashes["road_class_ids.npy"], "ids_array_sha256": array_sha256(labels),
    }
    atomic_json(directory / "manifest.json", manifest)


def prepare_one(job, destination, source, cache, recovery):
    from MSTT.class_time_data import DATA_IDENTITY, install_package, load_package, require

    frequency, preprocess, k = (job[field] for field in ("frequency", "preprocess", "k"))
    path = destination / job["key"]

    def verify(directory):
        manifest, _labels, _roads, sha = load_package(directory, frequency=frequency, preprocess=preprocess, k=k)
        for field in DATA_IDENTITY:
            require(manifest[field], source["identity"][field], f"{job['key']} {field}")
        for field, value in source["source"].items():
            require(manifest["source"][field], value, f"{job['key']} source {field}")
        require(manifest["source_audit_manifest_sha256"], source["audit_sha"], f"{job['key']} source audit")
        return sha

    loaded, diagnostic = cache_draws(source, preprocess, k, cache, recovery)
    recovery.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=recovery, prefix="label-") as stage:
        staged = Path(stage)
        write_candidate(staged, source, loaded, preprocess, k)
        install_package(staged, path, verify)
    return {"status": "ready", "manifest_sha256": verify(path), "cache": diagnostic}


def prepare_all(report, archive_root, cache, *, workers, threads):
    from threadpoolctl import threadpool_limits

    from data_root import assert_code_and_data_separated, data_root
    from task_runtime import scheduler_dir
    from MSTT.class_time_data import INPUT_REL, VERSION, jobs
    from .common import atomic_json

    assert_code_and_data_separated()
    destination = data_root() / INPUT_REL
    recovery = scheduler_dir("mstt_temporal_mix_e_stage2_single_frequency") / "classification_cache"
    if recovery.resolve().is_relative_to(cache) or cache.is_relative_to(recovery.resolve()):
        raise ValueError("Stage 2 recovery cache must be separate from the original audit cache")
    expected = jobs()
    destination.mkdir(parents=True, exist_ok=True)

    def prepare_frequency(items):
        from MSTT.class_time_data import DATA_IDENTITY, dataset_identity, load_package, require
        from MSTT.data.graph import load_r_graph
        from data_root import resolve_xuancheng_dataset, sampling_window_root

        source = None
        source_error = None
        found = {}
        for job in items:
            key, frequency = job["key"], job["frequency"]
            try:
                path = destination / key
                if path.exists():
                    manifest, _labels, roads, sha = load_package(
                        path, frequency=frequency, preprocess=job["preprocess"], k=job["k"],
                    )
                    proof = source_binding(frequency, anchor_data)
                    for field, value in proof.items():
                        require(manifest["source"][field], value, f"{key} archived source {field}")
                    audit, audit_sha, _coverage = anchor_data
                    require(manifest["source_audit_manifest_sha256"], audit_sha, f"{key} source audit")
                    graph = data_root() / "xuancheng26/training_data_3s/graph/r_graph.npz"
                    node_table = graph.with_name("r_nodes.csv")
                    spec = resolve_xuancheng_dataset(dataset_id=job["dataset_id"])
                    window = sampling_window_root(spec["sampling_root"], 42)
                    _graph, graph_info = load_r_graph(
                        graph, r_nodes_path=node_table, window_node_mapping=window / "node_mapping.csv",
                        expected_nodes=len(roads), direction="bidirectional",
                    )
                    require(roads, graph_info["node_ids"], f"{key} graph node order")
                    local = dataset_identity(frequency, graph, node_table, window, graph_info)
                    for field in DATA_IDENTITY:
                        require(manifest[field], local[field], f"{key} current {field}")
                        if field != "calendar_sha256":
                            require(manifest[field], audit["primary_sources"][frequency][field], f"{key} audited {field}")
                    found[key] = {"status": "ready", "manifest_sha256": sha, "cache": {"mode": "published_package"}}
                    continue
                if source is None and source_error is None:
                    try:
                        source = audited_source(frequency, archive_root, anchor_data)
                    except Exception as exc:
                        source_error = exc
                if source_error is not None:
                    raise ValueError(f"{frequency} original checkpoint verification failed: {source_error}")
                found[key] = prepare_one(job, destination, source, cache, recovery)
            except Exception as exc:
                found[key] = {"status": "blocked", "reason": str(exc)}
        return found

    with (destination.parent / f".{VERSION}.prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        anchor_data = audit_anchor(report)
        groups = [[job for job in expected if job["frequency"] == frequency]
                  for frequency in dict.fromkeys(job["frequency"] for job in expected)]
        with threadpool_limits(limits=threads), ThreadPoolExecutor(max_workers=workers) as executor:
            records = {key: value for group in executor.map(prepare_frequency, groups) for key, value in group.items()}
        # The portable index contains only immutable package identities and readiness.
        ready = sum(record["status"] == "ready" for record in records.values())
        atomic_json(destination / "manifest.json", {"version": VERSION, "ready": ready, "expected": 20,
                    "packages": {job["key"]: {key: records[job["key"]][key]
                                             for key in ("status", "manifest_sha256") if key in records[job["key"]]}
                                 for job in expected}})
        atomic_json(recovery / "prepare_status.json", records)
    return records


def verify_batch(directory):
    from MSTT.class_time_data import VERSION, jobs, load_package, require
    from .common import file_sha256, read_json

    directory = Path(directory)
    index = read_json(directory / "manifest.json")
    require(index["version"], VERSION, "batch version")
    require(index["expected"], 20, "batch expected")
    require(index["ready"], 20, "batch ready")
    require(set(index["packages"]), {job["key"] for job in jobs()}, "batch candidate keys")
    for job in jobs():
        record = index["packages"][job["key"]]
        require(record["status"], "ready", job["key"])
        load_package(directory / job["key"], frequency=job["frequency"], preprocess=job["preprocess"],
                     k=job["k"], manifest_sha=record["manifest_sha256"])
    return file_sha256(directory / "manifest.json")


def install_batch(source, target):
    from MSTT.class_time_data import FILES, VERSION, install_package, jobs, load_package, require
    from .common import read_json

    expected = verify_batch(source)
    # Share the publication lock with GPU1 preparation when restoring into an existing input root.
    target.parent.mkdir(parents=True, exist_ok=True)
    with (target.parent / f".{VERSION}.prepare.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        index_path = target / "manifest.json"
        current = read_json(index_path, {})
        if index_path.exists() and current.get("version") != VERSION:
            raise ValueError(f"{index_path} has an incompatible classification index")
        if target.exists() and current.get("ready") != 20:
            index = read_json(source / "manifest.json")
            for job in jobs():
                key = job["key"]
                sha = index["packages"][key]["manifest_sha256"]

                def verify(path):
                    return load_package(path, frequency=job["frequency"], preprocess=job["preprocess"],
                                        k=job["k"], manifest_sha=sha)[3]

                install_package(source / key, target / key, verify)
            with tempfile.TemporaryDirectory(dir=target, prefix=".index-") as temporary:
                staged_index = Path(temporary) / "manifest.json"
                shutil.copyfile(source / "manifest.json", staged_index)
                staged_index.replace(index_path)
        else:
            names = ["manifest.json"] + [f"{job['key']}/{file}" for job in jobs() for file in (*FILES, "manifest.json")]
            install_package(source, target, verify_batch, names)
        require(verify_batch(target), expected, "installed batch digest")
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare = modes.add_parser("prepare")
    add_prepare_arguments(prepare)
    verify = modes.add_parser("verify")
    verify.add_argument("--source", type=Path, required=True, help="versioned class package directory")
    verify.add_argument("--job", help="verify one FREQUENCY/PREPROCESS/k_K candidate in the source version")
    install = modes.add_parser("install")
    install.add_argument("--source", type=Path, required=True)
    install.add_argument("--target-root", type=Path, required=True, help="writable input root on the receiving machine")
    install.add_argument("--status-file", type=Path)
    install.add_argument("--job", help="install one FREQUENCY/PREPROCESS/k_K candidate in the source version")
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        records = prepare_from_args(args)
        for key, value in records.items():
            print(key, value.get("reason", value["status"]))
        return 0 if all(value["status"] == "ready" for value in records.values()) else 1
    from MSTT.class_time_data import CODE, INPUT_REL, install_package, jobs, load_package
    from .common import atomic_json

    job = None
    if args.job:
        job = next((entry for entry in jobs() if entry["key"] == args.job), None)
        if job is None:
            parser.error(f"unknown Stage 2 candidate {args.job}")

    def verify_one(path):
        return load_package(path, frequency=job["frequency"], preprocess=job["preprocess"], k=job["k"])[3]

    if args.mode == "install":
        target = args.target_root.resolve() / INPUT_REL
        if target.resolve().is_relative_to(CODE):
            parser.error("classification packages must be installed outside the checkout")
        if job:
            target = target / job["key"]
        try:
            if job:
                install_package(args.source / job["key"], target, verify_one)
                sha = verify_one(target)
            else:
                sha = install_batch(args.source, target)
            outcome = {"status": "archived", "target": str(target), "manifest_sha256": sha, "packages": 1 if job else 20}
        except Exception as exc:
            if args.status_file:
                atomic_json(args.status_file, {"status": "archive_failed", "reason": str(exc), "target": str(target)})
            raise
        if args.status_file:
            atomic_json(args.status_file, outcome)
        print(outcome)
    else:
        print(verify_one(args.source / job["key"]) if job else verify_batch(args.source))
    return 0


def add_prepare_arguments(parser, *, required=True):
    parser.add_argument("--audit-report", required=required, type=Path)
    parser.add_argument("--source-archive-root", required=required, type=Path)
    parser.add_argument("--audit-cache", required=required, type=Path, help="existing cache directory including audit ID")
    parser.add_argument("--prepare-workers", type=int, default=4)
    parser.add_argument("--operator-threads", type=int, default=4)


def prepare_from_args(args):
    cpus = len(os.sched_getaffinity(0))
    if min(args.prepare_workers, args.operator_threads) < 1:
        raise ValueError("worker and thread limits must be positive")
    threads = min(args.operator_threads, cpus)
    free_cores = max(threads, int(cpus - os.getloadavg()[0]))
    workers = min(args.prepare_workers, max(1, free_cores // threads), 4)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "MSTT_NUM_THREADS"):
        os.environ[variable] = str(threads)
    # OpenMP's thread limit is inherited by workers when set before importing numerical packages.
    return prepare_all(args.audit_report.resolve(), args.source_archive_root.resolve(), args.audit_cache.resolve(),
                       workers=workers, threads=threads)


if __name__ == "__main__":
    raise SystemExit(main())
