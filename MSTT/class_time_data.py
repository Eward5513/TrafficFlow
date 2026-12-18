"""Portable Stage 2 label contract shared by preparation, training and acceptance."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import (
    CLUSTER_SEEDS, DATASETS, EVAL_SEEDS, N_NODES, PRIMARY_EXPERIMENT, array_sha256,
    canonical_sha, file_sha256, read_csv, read_json, text_sha256,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import CANDIDATE_FILES, _labels, mapping_roads
from data_root import resolve_role_path, resolve_xuancheng_dataset, sampling_window_root
from MSTT.class_time_config import stage_widths


SCOPE = "single_frequency_stage2"
VERSION = "temporal_mix_e_adaptive0_single_frequency_v1"
INPUT_REL = Path("xuancheng26/training_data_3s/shared/road_classes") / VERSION
SNAPSHOT = "class_time_package"
WEIGHT_KEY = "class_time.class_ids"
AUDIT_ID = "gpu1-adaptive0-nid-four-frequency"
AUDITED_SKLEARN = "1.9.1"
PHYSICAL = "independent_fcd_v1"
TASK = "AllSpC2All"
RATE = "p5_p15"
CODE = Path(__file__).resolve().parents[1]
MATRIX = CODE / "MSTT/configs/temporal_mix_e_stage2/jobs.json"
CONFIG_PATH = "MSTT/configs/time_decomposition/tod_jointhour.json"
FILES = (*CANDIDATE_FILES, "node_mapping.csv")
CANDIDATES = (("raw", 5), ("raw", 4), ("row_l2", 5), ("raw", 7), ("row_l2", 4))
DATA_IDENTITY = (
    "graph_sha256", "node_order_sha256", "r_nodes_sha256", "node_mapping_sha256",
    "split_manifest_sha256", "schedule_sha256", "dataset_manifest_sha256", "calendar_sha256",
)


def require(actual, expected, what):
    if actual != expected:
        raise ValueError(f"{what}: got {actual!r}, expected {expected!r}")


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def candidate_key(frequency, preprocess, k):
    if frequency not in DATASETS or (preprocess, k) not in CANDIDATES:
        raise ValueError(f"unsupported stage2 job {frequency}/{preprocess}/k_{k}")
    return f"{frequency}/{preprocess}/k_{k}"


W112 = {
    "30min": ("raw", 5, "20261212T092210_083e0eb4"),
    "1h": ("raw", 4, "20261212T092211_0a38136a"),
    "2h": ("row_l2", 4, "20261212T092212_f8052d00"),
    "day": ("row_l2", 4, "20261212T092212_88c14baa"),
}


FROZEN = "adaptive0_best_inflow_freeze_nid_tod_jointhour_v1"


def package_root():
    from data_root import data_root
    override = os.environ.get("MSTT_REP_PACKAGES")
    return Path(override) if override else data_root() / INPUT_REL


def experiment_id(preprocess, k, width=96, *, frozen=False):
    if frozen:
        require(width, 96, "frozen Stage 2 width")
        return f"state_aux_gate_nid16_tod8_jointhour8_st24_pe8_d96_frozen_base_single_{preprocess}_k{k}"
    if width == 80:
        return f"state_aux_gate_nid16_tod8_st16_pe8_d80_no_jointhour_single_{preprocess}_k{k}"
    if width == 112:
        return f"state_aux_gate_nid32_tod8_jointhour8_st24_pe8_d112_single_{preprocess}_k{k}"
    return f"state_aux_gate_tod8_jointhour8_st24_pe8_single_{preprocess}_k{k}"


def wide_jobs():
    path = CODE / "MSTT/configs/temporal_mix_e_stage2_w112/jobs.json"
    matrix = read_json(path)
    require(matrix, dict(reference_config_path=CONFIG_PATH, task=TASK, observation_key=RATE,
                         evaluation_sampling_seeds=list(EVAL_SEEDS), jobs=[
        dict(frequency=f, dataset_id=DATASETS[f], preprocess=p, k=k, d_model=112,
             experiment_id=experiment_id(p, k, 112), package_key=candidate_key(f, p, k),
             paired_run_id=run, model_seed=42, train_sampling_seed=42)
        for f, (p, k, run) in W112.items()
    ]), path)
    return [dict(j, key=j["frequency"] + "/width112") for j in matrix["jobs"]]


D80_ARM = "d80_nojh_st16"


def representation_jobs(*, d80=False):
    if d80:
        arms = read_json(CODE / "MSTT/configs/temporal_mix_e_rep/d80.json")
        require(arms, {D80_ARM: dict(**stage_widths(80), time_layout="tod_only", window_position_dim=8,
                                     initialization="fresh")}, "D80 representation")
        for job in wide_jobs():
            yield dict(job, key=job["frequency"] + "/" + D80_ARM, **arms[D80_ARM],
                       experiment_id=experiment_id(job["preprocess"], job["k"], 80))
        return
    arms = read_json(CODE / "MSTT/configs/temporal_mix_e_rep/arms.json")
    require(arms, {"width112": {"d_model": 112, "initialization": "fresh"},
                   "frozen96": {"d_model": 96, "policy": FROZEN}}, "representation arms")
    for job in wide_jobs():
        yield job
        yield dict(job, key=job["frequency"] + "/frozen96", **arms["frozen96"],
                   experiment_id=experiment_id(job["preprocess"], job["k"], frozen=True))


def jobs():
    matrix = read_json(MATRIX)
    require(matrix, {
        "reference_config_path": CONFIG_PATH, "task": TASK, "observation_key": RATE,
        "model_seed": 42, "train_sampling_seed": 42, "evaluation_sampling_seeds": list(EVAL_SEEDS),
        "datasets": DATASETS,
        "candidates": [{"preprocess": p, "k": k, "experiment_id": experiment_id(p, k)} for p, k in CANDIDATES],
    }, MATRIX)
    return [
        {**candidate, "frequency": frequency, "dataset_id": dataset, "model_seed": 42,
         "train_sampling_seed": 42, "key": candidate_key(frequency, candidate["preprocess"], candidate["k"])}
        for candidate in matrix["candidates"] for frequency, dataset in DATASETS.items()
    ]


def reference_values():
    from MSTT.config import MODEL_DEFAULTS, TRAIN_DEFAULTS

    reference = {**MODEL_DEFAULTS, **TRAIN_DEFAULTS, **read_json(CODE / CONFIG_PATH)}
    # Runtime location and monitor provenance are resolved independently by the standard entry point.
    for key in ("output_root", "device", "monitor_level", "monitor_source", "monitor_legacy_level"):
        reference.pop(key, None)
    return reference


def expected_values(frequency, preprocess, k, width=96, *, parent=None, representation=None):
    if representation is not None:
        from MSTT.rep_config import experiment, profile
        arm = representation["arm"]
        require(arm in ("ST", "Full"), True, "centered ST layout")
        require((width, parent, preprocess, k), (96, None, *W112[frequency][:2]), "fixed centered layout")
        require(representation, profile(frequency, arm), "representation binding")
        return dict(expected_values(frequency, preprocess, k), representation=representation,
                    experiment_id=experiment(arm), save_validation_predictions=True)
    if width in (80, 112) or parent is not None:
        require((preprocess, k), W112[frequency][:2], "fixed Stage 2 classification")
    if parent is not None:
        require(parent["policy"], FROZEN, "freeze policy")
        for field in ("data_file_sha256", "normalization_sha256", "input_scaler_sha256",
                      "target_scaler_sha256", "config_sha256"):
            require(is_sha(parent[field]), True, f"parent {field}")
        require(set(parent["hashes"]), {"nid", "tod", "jointhour"}, "frozen tables")
        require(all(is_sha(v) for v in parent["hashes"].values()), True, "parent table hashes")
    return {**reference_values(), **stage_widths(width),
            **({"time_layout": "tod_only"} if width == 80 else {}),
            **({"class_time_parent": parent} if parent is not None else {}),
            "experiment_id": experiment_id(preprocess, k, width, frozen=parent is not None),
            "dataset_id": DATASETS[frequency],
            "use_class_time_embedding": True, "use_adaptive_embedding": False, "adaptive_embedding_dim": None,
            "class_time_class_count": k, "class_time_frequency": frequency, "class_time_preprocess": preprocess,
            "class_time_version": VERSION, "forecast_horizon": 0}


def binding_fields(manifest, manifest_sha):
    source = manifest["source"]
    return {
        "class_time_manifest_sha256": manifest_sha,
        "class_time_ids_sha256": manifest["ids_sha256"],
        "class_time_ids_array_sha256": manifest["ids_array_sha256"],
        "class_time_source_run_id": source["run_id"],
        "class_time_source_checkpoint_sha256": source["checkpoint_sha256"],
        "class_time_source_nid_sha256": source["nid_sha256"],
    }


def is_binding_field(key):
    return key.startswith("class_time_") and key.endswith(("_sha256", "_run_id"))


def config_identity(config):
    expected = expected_values(config["class_time_frequency"], config["class_time_preprocess"],
                               config["class_time_class_count"], config["d_model"], parent=config.get("class_time_parent"),
                               representation=config.get("representation"))
    # Binding fields are populated from the immutable data package.
    keys = {key for key in expected if not is_binding_field(key)}
    return canonical_sha({
        "experiment": {key: config[key] for key in keys},
        "classification_manifest": config["class_time_manifest_sha256"],
        "reference_config_path": CONFIG_PATH,
        "task": TASK, "observation_key": RATE, "physical_definition_version": PHYSICAL,
    })


def validate_binding_config(config, *, portable=False):
    frequency, preprocess, k = (config[key] for key in (
        "class_time_frequency", "class_time_preprocess", "class_time_class_count"))
    key = candidate_key(frequency, preprocess, k)
    expected = expected_values(frequency, preprocess, k, config["d_model"], parent=config.get("class_time_parent"),
                               representation=config.get("representation"))
    for field, value in expected.items():
        if is_binding_field(field):
            continue
        require(config.get(field), value, f"{key} config {field}")
    for field in ("manifest_sha256", "ids_sha256", "ids_array_sha256", "source_checkpoint_sha256",
                  "source_nid_sha256", "config_sha256"):
        if not is_sha(config.get(f"class_time_{field}")):
            raise ValueError(f"{key} requires a bound class_time_{field}")
    require(config["class_time_config_sha256"], config_identity(config), f"{key} configuration digest")
    relative = INPUT_REL / key / "manifest.json"
    if portable:
        require(Path(config["reference_config_path"]), Path(CONFIG_PATH), "Stage 2 portable reference config")
        require(Path(config["class_time_manifest_path"]), relative, f"{key} portable package location")
    else:
        reference = resolve_role_path(config["reference_config_path"], role="code", parameter="reference_config_path")
        require(reference, CODE / CONFIG_PATH, "Stage 2 reference config")
        location = resolve_role_path(config["class_time_manifest_path"], role="input", parameter="class_time_manifest_path")
        canonical = resolve_role_path(relative, role="input", parameter="stage2 label package")
        require(location, canonical, f"{key} class package location")


def load_package(directory, *, frequency, preprocess, k, manifest_sha=None):
    directory = Path(directory)
    key = candidate_key(frequency, preprocess, k)
    if not (directory / "manifest.json").is_file():
        raise ValueError(f"{key}: missing {directory}/manifest.json; restore the verified class package to its shared input path")
    actual_sha = file_sha256(directory / "manifest.json")
    if manifest_sha is not None:
        require(actual_sha, manifest_sha, f"{key} manifest SHA256")
    manifest = read_json(directory / "manifest.json")
    for field, value in {
        "scope": SCOPE, "version": VERSION, "status": "published", "frequency": frequency,
        "frequencies": [frequency], "frequency_weights": {frequency: 1.0}, "dataset_id": DATASETS[frequency],
        "preprocess": preprocess, "k": k, "n_nodes": N_NODES, "hard_class": True,
        "static_road_attribute": True, "time_varying": False, "expected_draws": 20, "actual_draws": {frequency: 20},
        "cluster_seeds": list(CLUSTER_SEEDS), "source_audit_id": AUDIT_ID, "observation_key": RATE,
        "sklearn": AUDITED_SKLEARN,
        "physical_definition_version": PHYSICAL,
    }.items():
        require(manifest.get(field), value, f"{key} manifest {field}")
    kmeans = manifest["kmeans"]
    for field, value in {"algorithm": "lloyd", "n_init": 1, "init": "k-means++", "distance": "euclidean"}.items():
        require(kmeans[field], value, f"{key} KMeans {field}")
    source = manifest["source"]
    for field, value in {"source": "adaptive0", "experiment_id": PRIMARY_EXPERIMENT, "frequency": frequency,
                         "dataset_id": DATASETS[frequency], "checkpoint_role": "best_by_inflow",
                         "model_seed": 42, "train_sampling_seed": 42,
                         "evaluation_sampling_seeds": list(EVAL_SEEDS)}.items():
        require(source.get(field), value, f"{key} source {field}")
    if type(source.get("epoch")) is not int or not 0 <= source["epoch"] < 100 or not source.get("run_id"):
        raise ValueError(f"{key}: invalid audited source epoch or run ID")
    for field in (*DATA_IDENTITY, "source_audit_manifest_sha256", "ids_sha256", "ids_array_sha256"):
        if not is_sha(manifest.get(field)):
            raise ValueError(f"{key}: invalid manifest SHA256 {field}")
    for field in ("checkpoint_sha256", "nid_sha256", "shard_fingerprint", "draws_sha256"):
        if not is_sha(source.get(field)):
            raise ValueError(f"{key}: invalid source SHA256 {field}")
    require(set(manifest["files_sha256"]), set(FILES), f"{key} package inventory")
    for name in FILES:
        require(file_sha256(directory / name), manifest["files_sha256"][name], f"{key} {name} SHA256")
    for name, field in (("node_mapping.csv", "node_mapping_sha256"), ("road_class_ids.npy", "ids_sha256"),
                        ("road_class_mapping.csv", "mapping_sha256")):
        require(manifest["files_sha256"][name], manifest[field], f"{key} {field}")
    roads = mapping_roads(directory / "node_mapping.csv")
    require(text_sha256("\n".join(roads) + "\n"), manifest["node_order_sha256"], f"{key} node order SHA256")
    labels = _labels(directory, manifest, roads, verify_files=False)
    stability = np.array([float(row["stability"]) for row in read_csv(directory / "road_class_stability.csv")])
    if not np.isin(stability, np.arange(21) / 20).all():
        raise ValueError(f"{key}: stability must describe the agreement of 20 draws")
    for field, mask in {
        "stability_lt_half_count": stability < 0.5, "stability_eq_half_count": stability == 0.5,
        "stability_le_half_count": stability <= 0.5, "stability_all_draws_count": stability == 1.0,
    }.items():
        require(manifest[field], int(mask.sum()), f"{key} {field}")
    return manifest, labels, roads, actual_sha


def dataset_identity(frequency, graph_path, r_nodes_path, window_root, graph_info):
    from MSTT.time_calendar import calendar_sha256

    dataset = resolve_xuancheng_dataset(dataset_id=DATASETS[frequency])
    require(tuple(dataset["observation_keys"]), (RATE,), f"{frequency} observation keys")
    require(Path(window_root).resolve(), sampling_window_root(dataset["sampling_root"], 42).resolve(), f"{frequency} windows")
    schedule = read_json(dataset["dataset_root"] / "penetration_schedule.json")
    # This is variable_penetration.schedule_sha256: canonical JSON omitting its own digest.
    require(canonical_sha({key: value for key, value in schedule.items() if key != "schedule_sha256"}),
            dataset["schedule_sha256"], f"{frequency} schedule contents")
    require(read_json(dataset["manifest_path"])["schedule_sha256"], dataset["schedule_sha256"], f"{frequency} dataset schedule")
    window = Path(window_root)
    require(read_json(window / "state_normalization.json")["physical_definition_version"], PHYSICAL, f"{frequency} physical version")
    require(file_sha256(Path(graph_path)), graph_info["graph_sha256"], f"{frequency} training graph")
    return {
        "graph_sha256": graph_info["graph_sha256"],
        "node_order_sha256": text_sha256("\n".join(graph_info["node_ids"]) + "\n"),
        "r_nodes_sha256": file_sha256(Path(r_nodes_path)),
        "node_mapping_sha256": file_sha256(window / "node_mapping.csv"),
        "split_manifest_sha256": file_sha256(window / "split_manifest.json"),
        "dataset_manifest_sha256": file_sha256(dataset["manifest_path"]),
        "schedule_sha256": dataset["schedule_sha256"],
        "calendar_sha256": calendar_sha256(),
    }


def verify_binding(config, task, rate, graph_info=None, *, package_dir=None):
    validate_binding_config(config, portable=package_dir is not None)
    require(task, TASK, "Stage 2 task")
    require(rate, RATE, "Stage 2 observation key")
    require(config["physical_definition_version"], PHYSICAL, "Stage 2 physical version")
    frequency = config["class_time_frequency"]
    if package_dir is not None:
        directory = Path(package_dir)
    elif os.environ.get("MSTT_REP_PACKAGES"):
        directory = package_root() / candidate_key(
            frequency, config["class_time_preprocess"], config["class_time_class_count"])
    else:
        directory = resolve_role_path(config["class_time_manifest_path"], role="input",
                                      parameter="class_time_manifest_path").parent
    manifest, labels, roads, sha = load_package(
        directory, frequency=frequency, preprocess=config["class_time_preprocess"],
        k=config["class_time_class_count"], manifest_sha=config["class_time_manifest_sha256"],
    )
    for field, value in binding_fields(manifest, sha).items():
        require(config[field], value, f"{frequency} {field}")
    if config.get("class_time_parent") is not None:
        parent = config["class_time_parent"]
        require(parent["source"], manifest["source"], "frozen parent source")
        require(parent["hashes"]["nid"], manifest["source"]["nid_sha256"], "frozen NID")
    if graph_info is not None:
        require(roads, graph_info["node_ids"], f"{frequency} graph road order")
        local = dataset_identity(frequency, config["graph_path"], config["r_nodes"], config["data_root"], graph_info)
        for field, value in local.items():
            require(manifest[field], value, f"{frequency} {field}")
    return manifest, labels, directory


def snapshot_binding(config, source, run_dir):
    def verify(directory):
        return load_package(
            directory, frequency=config["class_time_frequency"], preprocess=config["class_time_preprocess"],
            k=config["class_time_class_count"], manifest_sha=config["class_time_manifest_sha256"],
        )[3]

    install_package(source, run_dir / SNAPSHOT, verify)


def canonical_parent(root, job, experiment=None):
    return (Path(root) / "xuancheng26/training_results_3s/datasets" / job["dataset_id"] /
            f"physical_{PHYSICAL}/MSTT/in_all_sp_c__out_all/{RATE}" /
            (experiment or job["experiment_id"]) / "seed_42")


def install_package(source, destination, verify, names=(*FILES, "manifest.json")):
    """Serialize cooperating publishers and rename a verified same-filesystem tree."""
    source, destination = Path(source), Path(destination)
    expected = verify(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{destination.name}.install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if destination.exists():
            require(verify(destination), expected, f"{destination} immutable inventory")
            return
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as temp:
            staged = Path(temp) / "package"
            staged.mkdir()
            for name in names:
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, target)
            require(verify(staged), expected, f"{staged} staged inventory")
            staged.rename(destination)
