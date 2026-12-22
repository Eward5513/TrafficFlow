"""Read the GPU4 manifest unchanged. Only the location of files is resolved on CPU2."""
from data_root import parse_canonical_run
import subprocess
from pathlib import Path

from data_root import (code_root, output_root, sampling_run_results_dir, xuancheng26_training_3s_root,
                       xuancheng26_training_results_3s_root)
from .protocol import (BASE, DAYS, FREQ, N, NAME, SEEDS, SOURCE, SOURCE_COMMIT, STATES, W,
                       digest, read, records, require, sha)


def check(path, entry):
    require(path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"],
            f"size/SHA mismatch {path}")


def catalog():
    root = code_root()
    result = xuancheng26_training_results_3s_root()
    ref = root / "analysis" / NAME / "report/gpu4" / SOURCE
    index = ref / "artifact_manifest.json"
    blob = subprocess.check_output(["git", "rev-parse", f"{SOURCE_COMMIT}:{index.relative_to(root)}"],
                                   cwd=root, text=True).strip()
    require(subprocess.check_output(["git", "hash-object", str(index)], text=True).strip() == blob,
            "historical artifact manifest differs from Git")
    manifest = read(index)
    entries = {item["path"]: item for item in manifest["files"]}
    for name in ("QC.json", "task_manifest.json", "manifest.json", "metrics_by_seed.csv", "route_interventions.csv"):
        check(ref / name, entries[name])
    qc = read(ref / "QC.json")
    require(qc["passed"] and qc["completed"] == 24 and not qc["errors"] and not qc["blocked"], "old QC")
    source = result / "operations" / NAME / SOURCE / "task_manifest.json"
    tasks = read(source)
    require(tasks == read(ref / "task_manifest.json") and tasks["batch"] == SOURCE and
            manifest["generation"] and manifest["task_manifest_sha"] == entries["task_manifest.json"]["sha256"],
            "source task manifest")
    jobs = tasks["jobs"] + tasks["references"]
    by_key = {j["key"]: j for j in jobs}
    expected = {f"{g}_{f}" for g in (*"ABCDE", "Base") for f in FREQ}
    old = read(ref / "manifest.json")
    require(len(jobs) == len({j["run_id"] for j in jobs}) == 24 and
            set(by_key) == set(old["coverage"]["ready"]) == expected, "source grid")
    shared = xuancheng26_training_3s_root() / "shared"
    calendar = root / "analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv"
    files = [shared / name for name in ("node_mapping.csv", "split_manifest.json", "target_normalization.json",
                                        "physical_definition.json")] + [calendar]
    hashes = {p.name: sha(p) for p in files}
    target = read(shared / "target_normalization.json")
    require(tuple(target["channels"]) == STATES and target["physical_definition_version"] == "independent_fcd_v1",
            "physical target order")
    nodes = [r["edge_id"] for r in records(shared / "node_mapping.csv")]
    require(len(nodes) == len(set(nodes)) == N and all(nodes), "road order")
    split = read(shared / "split_manifest.json")
    require(all(split[s] == d for s, d in DAYS.items()) and len(set(sum(DAYS.values(), []))) == 9
            and len(set(split["train"])) == 20 and not set(split["train"]).intersection(sum(DAYS.values(), [])),
            "date split")
    daytypes = {r["date"]: int(r["arranged_rest"]) for r in records(calendar)}
    require(all(daytypes[d] in (0, 1) for dates in DAYS.values() for d in dates), "calendar")
    metrics = list(records(ref / "metrics_by_seed.csv"))
    routes = list(records(ref / "route_interventions.csv"))
    require(len(metrics) == 240 and len(routes) == 1120, "source CSV coverage")
    info = dict(source=SOURCE, source_commit=SOURCE_COMMIT, archive=str(ref), generation=manifest["generation"],
                source_manifest=str(source), source_sha=sha(source), archive_sha=sha(index), qc=qc,
                hashes=hashes, nodes=nodes, daytypes=daytypes, dates=DAYS, seeds=SEEDS, states=STATES,
                A=[r for r in metrics if r["group"] == "A"])
    result_map = {}
    for key, job in by_key.items():
        group, freq = job["group"], job["frequency"]
        if group == "A":
            continue
        require(key == f"{'Base' if group == BASE else group}_{freq}", key)
        audit = result / "audits" / NAME / SOURCE / key
        subset = {k: v for k, v in entries.items() if k.startswith(key + "/") or
                  k.startswith(job["relative"] + "/") and k.endswith("best_checkpoint.pt")}
        result_map[key] = dict(job=job, audit=str(audit), entries=subset,
                               identity=old["identities"][f"{freq}_{group}"],
                               metrics=[r for r in metrics if r["run_id"] == job["run_id"]],
                               routes=[r for r in routes if r["run_id"] == job["run_id"]])
    require(len(result_map) == 20, "selected grid")
    return info, result_map


def locate(job):
    rid = job["run_id"]
    require(Path(rid).name == rid and rid not in ("", ".."), rid)
    experiment = ("state_aux_gate_tod8_jointhour8_projected_all" if job["group"] == BASE
                  else job["config"]["experiment_id"])
    path = sampling_run_results_dir(xuancheng26_training_results_3s_root() / "MSTT", "all_sp_c", "all",
                                    "p5_p15", 42, dataset_id=job["dataset"], model_name="MSTT",
                                    physical_version="independent_fcd_v1", experiment_id=experiment, run_id=rid)
    require(str(path.relative_to(output_root())) == job["relative"] and
            Path(job["run"]).as_posix().endswith("/" + job["relative"]) and
            path.resolve().is_relative_to(output_root()), f"canonical path {path}")
    return output_root() / job["relative"]


def history_dir(job, seed):
    return (xuancheng26_training_3s_root() / "datasets" / job["dataset"] / "sampling_seeds" /
            f"seed_{seed}" / "flow/window_data")


def dependencies(item, history):
    job = item["job"]
    audit = Path(item["audit"])
    paths = [audit / "audit.json"]
    paths += [audit / Path(k).name for k, v in item["entries"].items() if "arrays" in v]
    paths += [locate(job) / k for k in item["identity"]["identity"]["files"]]
    if history and job["group"] == BASE:
        for seed in SEEDS:
            root = history_dir(job, seed)
            paths.append(root / "node_mapping.csv")
            for split, days in DAYS.items():
                paths.extend(root / "p5_p15" / split / d / f for d in days
                             for f in ("all_sp_c.npz", "day_identity.json"))
    stamps = {}
    for path in paths:
        try:
            s = path.stat()
            stamps[str(path)] = [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]
        except OSError as exc:
            stamps[str(path)] = str(exc)
    return digest(stamps)


def verify(item, info):
    job, entries = item["job"], item["entries"]
    key, rid = job["key"], job["run_id"]
    run = locate(job)
    folder = Path(item["audit"])
    path = folder / "audit.json"
    marker = entries[key + "/audit.json"]
    check(path, marker)
    data = read(path)
    require(marker["run_id"] == rid and data["generation"] and data["nodes"] == info["nodes"], path)
    require(all(data[k] == value for k, value in item["identity"].items()), f"identity {path}")
    require(data["implementation"]["sha256"] == digest(data["implementation"]["files"]), "historical code")
    require(job["dataset"] == f"variable_{job['frequency']}_p5_p15" and
            all(job["hashes"][k] == v for k, v in info["hashes"].items()), "shared package")
    for s, dates in DAYS.items():
        spec = job["samples"][s]
        require(spec["dates"] == dates and spec["slots"] == [11, 287] and spec["count"] == W*len(dates), s)
    identity = data["identity"]
    require(job["data_sha"] == digest(job["hashes"]) and job["samples_sha"] == digest(job["samples"]) and
            identity == dict(protocol="afr_v1", task=digest(job), data=job["data_sha"], samples=job["samples_sha"],
                             files=identity["files"]), f"original job fingerprint {key}")
    for name, value in identity["files"].items():
        require(sha(run / name) == value, f"source file changed {run / name}")
    checkpoint = "best_checkpoint.pt"
    if job["group"] == BASE:
        require(identity["files"][checkpoint] == job["expected_sha"], run)
    else:
        entry = entries[job["relative"] + "/" + checkpoint]
        require(entry["run_id"] == rid and entry["identity"] == digest(identity) and
                entry["sha256"] == identity["files"][checkpoint] and
                entry["bytes"] == (run / checkpoint).stat().st_size, run)
    cfg = read(run / "resolved_config.json")
    for name, value in dict(run_id=rid, dataset_id=job["dataset"], task="AllSpC2All", model_seed=42,
                            train_sampling_seed=42, evaluation_sampling_seeds=list(SEEDS),
                            experiment_id=parse_canonical_run(run)["experiment_id"], physical_definition_version="independent_fcd_v1",
                            projection_raw_loss_weight=.5, time_layout="tod_jointhour").items():
        require(cfg[name] == value, f"{run} {name}")
    missing = []
    for part in data["artifacts"]:
        name = part["path"]
        rel = key + "/" + name
        require(Path(name).name == name and entries[rel] ==
                dict(part, path=rel, run_id=rid, identity=digest(identity)), rel)
        if not (folder / name).is_file():
            missing.append(str(folder / name))
    require(not missing, f"missing candidates {missing}")
    return dict(job=job, local_run=str(run), audit=str(path), audit_sha=marker["sha256"],
                **{k: data[k] for k in ("generation", "identity", "implementation", "selected_epoch",
                                        "frozen_sha", "artifacts")})
