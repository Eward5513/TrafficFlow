"""Evidence shared by LOO v3 training, finish, publication and replay."""
from MSTT.prediction_archive import capture_path
from MSTT.run_contract import SEEDS, SPLITS, read_object

DAYS = {s: [f"2023_04_{i:02d}" for i in days if i != 9] for s, days in
        (("train", range(1,22)), ("validation",range(22,26)), ("test",range(26,31)))}
COUNTS = {s: len(days)*277 for s,days in DAYS.items()}


def expect(path, field, value, expected):
    if value != expected:
        raise ValueError(f"{path}: {field}={value!r}, expected {expected!r}")


def training_manifest(path, identity):
    manifest = read_object(path)
    expect(path, "schema", manifest.get("schema"), 3)
    expect(path, "identity", manifest.get("identity"), identity)
    expect(path, "samples", manifest.get("samples"), COUNTS["train"])
    return manifest


def check_prediction_tag(tag, identity, split, seed):
    item = read_object(tag)
    for field, value in (("loo_identity", identity), ("run_id", identity["run_id"]),
                         ("split", split), ("seed", seed), ("sample_count", COUNTS[split])):
        expect(tag, field, item.get(field), value)
    return int(item["sample_count"])


def check_captures(directory, identity, status):
    """A missing archive may have same-checkpoint captures ready for installation."""
    for stage, role, key in (("archives_root","inflow","checkpoint_sha"), ("archives_loss","by_loss","loss_sha")):
        if stage not in status["missing"]:
            continue
        for split in SPLITS:
            for seed in status["seeds"]:
                path = capture_path(directory / "_capture", role, status[key], split, seed)
                tag = path.with_suffix(".identity.json")
                if path.is_file() and tag.is_file():
                    check_prediction_tag(tag, identity, split, seed)


def evaluation_counts(directory, config, meta, seeds, run_id):
    """Check existing evidence before planning repairs. Missing captures remain repairable."""
    path = directory / "run_metadata.json"
    saved = directory / "resolved_config.json"
    identity = config.get("loo_identity")
    if not isinstance(identity, dict) or not identity.get("sources", {}).get("split_manifest.json"):
        raise ValueError(f"{saved}: missing loo_identity or loo_identity.sources.split_manifest.json")
    # Publication verifies a randomly named staging copy, so use the logical ID.
    expect(saved, "loo_identity.run_id", identity.get("run_id"), run_id)
    expect(saved, "loo_identity.dataset", identity.get("dataset"), config["dataset_id"])
    expect(saved, "run_id", config.get("run_id"), identity["run_id"])
    expect(saved, "loo_identity.role", identity.get("role"), config["loo_role"])
    expect(path, "evaluation_sampling_seeds", tuple(seeds), SEEDS)
    for field, expected in (("loo_identity", identity), ("run_id", identity["run_id"]),
                            ("split_manifest_sha256", identity["sources"]["split_manifest.json"])):
        if field in meta:
            expect(path, field, meta[field], expected)
    recorded = meta.get("sample_counts", {})
    if not isinstance(recorded, dict) or set(recorded)-COUNTS.keys():
        raise ValueError(f"{path}: invalid sample_counts={recorded!r}")
    for split, count in recorded.items():
        expect(path, f"sample_counts.{split}", count, COUNTS[split])
    found = {split:int(recorded[split]) for split in SPLITS if split in recorded}
    for base in (directory, directory / "by_loss"):
        for split in SPLITS:
            metrics = base / f"{split}_metrics.json"
            report = read_object(metrics)
            if "sample_count" in report:
                expect(metrics, "sample_count", report["sample_count"], COUNTS[split])
                found[split] = int(report["sample_count"])
            for seed in seeds:
                tag = base / "predictions" / f"seed_{seed}" / f"{split}.identity.json"
                if tag.is_file():
                    found[split] = check_prediction_tag(tag, identity, split, seed)
    return found if len(found) == len(SPLITS) else None


def metadata_counts(directory, config, meta, counts, run=None):
    """Only called after the per-seed archives and online evidence pass."""
    path = directory / "run_metadata.json"
    identity = config["loo_identity"]
    expect(path, "loo_identity", meta.get("loo_identity"), identity)
    for field in ("run_id", "dataset_id", "experiment_id"):
        expect(path, field, meta.get(field), config[field])
    expect(path, "data_file_sha256", meta.get("data_file_sha256"), identity["train_sha256"])
    expect(path, "split_manifest_sha256", meta.get("split_manifest_sha256"), identity["sources"]["split_manifest.json"])
    manifest = training_manifest(directory / "monitoring/loo_v3/manifest.json", identity)
    if counts is None:
        raise ValueError(f"{directory}/predictions: missing validation/test sample_count")
    merged = {"train": manifest["samples"], **{split: counts[split] for split in SPLITS}}
    for split, count in meta.get("sample_counts", {}).items():
        expect(path, f"sample_counts.{split}", count, merged[split])
    if run is not None:
        source = run.data_root / "split_manifest.json"
        expect(source, "sha256", run.package["split_manifest_sha256"], meta["split_manifest_sha256"])
        expect(source, "sample_counts", run.package["sample_counts"], merged)
    return merged


def verify_parameters(directory, identity, model=None):
    path = directory / "expert_initialization.json"
    init = read_object(path)
    expect(path, "identity", init.get("identity"), identity)
    parameters, trainable = init["parameters"], init["trainable"]
    expected = parameters if identity["role"] == "S1" else {
        "blocks.0.ffn.router.weight": 4608, "blocks.0.ffn.router.bias": 4}
    expect(path, "trainable", trainable, expected)
    for name, size in trainable.items():
        expect(path, "parameters."+name, parameters.get(name), size)
    total, active = sum(parameters.values()), sum(trainable.values())
    counts = dict(total=total, frozen=total-active, trainable=active)
    expect(path, "parameter_counts", init.get("parameter_counts"), counts)
    if model is not None:
        expect(path, "parameters", parameters, {k:p.numel() for k,p in model.named_parameters()})
        expect(path, "trainable", trainable, {k:p.numel() for k,p in model.named_parameters() if p.requires_grad})
    for name in ("resolved_config.json", "run_metadata.json"):
        path = directory / name
        report = read_object(path)
        arch = report.get("architecture", {})
        expect(path, "architecture.total_parameters", arch.get("total_parameters"), total)
        expect(path, "architecture.parameter_counts", arch.get("parameter_counts"), counts)
        listed = {p["name"]:p["numel"] for p in arch.get("trainable_parameters", [])}
        expect(path, "architecture.trainable_parameters", listed, trainable)
        if name == "run_metadata.json":
            expect(path, "parameter_count", report.get("parameter_count"), active)
    return counts
