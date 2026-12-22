"""Authoritative Xuancheng26 sampling paths and sequential CPU data loading."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np

from data_root import (
    SAMPLING_SEEDS, TRAIN_SAMPLING_SEED, new_run_id, resolve_xuancheng_dataset,
    sampling_window_root, sampling_root_from_window, sampling_run_results_dir,
)
from reimplementation.common.data.r_only_npz_dataset import (
    bind_observation_keys, build_dataloader, load_json, rate_tag,
)
from reimplementation.common.utils.hashing import sha256_file


def configure_sampling(
    config: Mapping,
    *,
    model_name: str | None = None,
    allowed_train_sampling_seeds: tuple[int, ...] | list[int] | None = None,
) -> dict:
    """Resolve sampling paths.

    The default caller may train only on seed 42. A caller that has its own
    published-seed check, currently MSTT, passes ``allowed_train_sampling_seeds``.
    Evaluation order stays 42, 43, 44, 45, 46 either way.
    """
    cfg = dict(config)
    explicit = set(cfg.get("explicit_path_keys") or [])
    dataset_id = cfg.get("dataset_id")
    sampling_value = cfg.get("sampling_root")
    if "dataset_id" in explicit and "sampling_root" not in explicit and dataset_id not in (None, "fixed_uniform"):
        sampling_value = None
    if "sampling_root" in explicit and "dataset_id" not in explicit and dataset_id == "fixed_uniform":
        dataset_id = None
    spec = resolve_xuancheng_dataset(dataset_id=dataset_id, sampling_root=sampling_value)
    root = Path(spec["sampling_root"])
    train_seed = int(cfg.get("train_sampling_seed", TRAIN_SAMPLING_SEED))
    seeds = tuple(int(s) for s in cfg.get("evaluation_sampling_seeds", SAMPLING_SEEDS))
    allowed = (
        (int(TRAIN_SAMPLING_SEED),)
        if allowed_train_sampling_seeds is None
        else tuple(int(item) for item in allowed_train_sampling_seeds)
    )
    if seeds != tuple(SAMPLING_SEEDS):
        raise ValueError("official protocol requires training seed 42 and evaluation seeds 42–46")
    if train_seed not in SAMPLING_SEEDS or train_seed not in allowed:
        if allowed == (int(TRAIN_SAMPLING_SEED),):
            raise ValueError("official protocol requires training seed 42 and evaluation seeds 42–46")
        if train_seed not in allowed:
            raise ValueError(
                f"train_sampling_seed {train_seed} is not in the caller-allowed published seeds {list(allowed)}"
            )
        raise ValueError(
            f"train_sampling_seed {train_seed} is not a published sampling seed {list(SAMPLING_SEEDS)}"
        )
    model_seed = int(cfg.get("model_seed", cfg.get("seed", 42)))
    bind_observation_keys(spec["observation_keys"])
    window = sampling_window_root(root, train_seed)
    cfg.update(model_seed=model_seed, seed=model_seed, train_sampling_seed=train_seed,
               evaluation_sampling_seeds=list(seeds), sampling_root=str(root),
               dataset_id=spec["dataset_id"], observation_keys=list(spec["observation_keys"]),
               data_root=str(window), checkpoint_selection="mean_validation_mae")
    if model_name:
        cfg["model_name"] = str(model_name)
    cfg.setdefault("experiment_id", "baseline")
    if not cfg.get("run_id"):
        cfg["run_id"] = new_run_id(str(cfg.get("model_name") or "model"), str(spec["dataset_id"]))
    if spec.get("schedule_sha256"):
        cfg["schedule_sha256"] = spec["schedule_sha256"]
    normalization = window / "state_normalization.json"
    if normalization.is_file():
        cfg["normalization_sha256"] = sha256_file(normalization)
        normalization_payload = load_json(normalization)
        if normalization_payload.get("physical_definition_version"):
            cfg["physical_definition_version"] = normalization_payload["physical_definition_version"]
            if normalization_payload.get("definition_sha256"):
                cfg["definition_sha256"] = normalization_payload["definition_sha256"]
    for key, name in (("split_manifest", "split_manifest.json"), ("normalization", "state_normalization.json"),
                      ("data_validation", "validation_summary.json"), ("node_mapping", "node_mapping.csv")):
        cfg[key] = str(window / name)
    cfg.pop("explicit_path_keys", None)
    return cfg


def tag_configured_rates(rates, *, dataset_id=None, sampling_root=None) -> list[str]:
    """Validate CLI rates against one dataset. Fixed commands still accept 5 or p05."""
    spec = resolve_xuancheng_dataset(
        dataset_id=dataset_id,
        sampling_root=str(sampling_root) if sampling_root else None,
    )
    bind_observation_keys(spec["observation_keys"])
    return [rate_tag(item, allowed=spec["observation_keys"]) for item in rates]


def is_sampling_loader(loader) -> bool:
    root = getattr(getattr(loader, "dataset", None), "data_root", None)
    if root is None:
        return False
    try:
        sampling_root_from_window(root)
    except ValueError:
        return False
    except RuntimeError:
        return False
    return getattr(loader.dataset, "split", None) in ("validation", "test")


def _equal_in_chunks(left, right, rows: int = 256) -> bool:
    """Same result as ``array_equal`` without one boolean array the size of the split."""
    if getattr(left, "shape", None) != getattr(right, "shape", None):
        return False
    if int(np.ndim(left)) == 0:
        return bool(np.array_equal(left, right))
    count = int(left.shape[0])
    for start in range(0, count, rows):
        stop = start + rows
        if not np.array_equal(np.array(left[start:stop], copy=True), np.array(right[start:stop], copy=True)):
            return False
    return True


def iter_sampling_loaders(loader):
    """Retain the seed42 loader; create and release each additional CPU dataset."""
    from reimplementation.common.data.state_windows import AlignedStateWindowDataset
    base = loader.dataset
    root = sampling_root_from_window(base.data_root)
    import numpy as np
    for seed in SAMPLING_SEEDS:
        path = sampling_window_root(root, seed)
        if path.absolute() == Path(base.data_root).absolute():
            yield seed, loader
        else:
            cache = getattr(loader, "validation_cache", None)
            cached = cache.get(seed, base) if cache is not None else None
            if cached is not None:
                yield seed, cached
                del cached
                continue
            if hasattr(base, "reopen"):
                dataset = base.reopen(path)
            else:
                dataset = AlignedStateWindowDataset(
                    path, base.rate, base.split, input_type=base.input_type, target_type=base.target_type,
                    n_his=base.x.shape[1], num_nodes=base.x.shape[2], output_steps=base.y.shape[1],
                    expected_count=len(base),
                )
            for key in ("y", "y_raw", "day_index", "window_start_slot", "target_slot"):
                if not _equal_in_chunks(getattr(dataset, key), getattr(base, key)):
                    raise ValueError(f"sampling seed {seed} has different labels or window indices: {key}")
            for name in ("split_manifest.json", "state_normalization.json", "node_mapping.csv"):
                if (Path(base.data_root) / name).exists() and sha256_file(path / name) != sha256_file(Path(base.data_root) / name):
                    raise ValueError(f"sampling metadata mismatch: {seed}/{name}")
            other = build_dataloader(dataset, batch_size=loader.batch_size, shuffle=False,
                                     num_workers=loader.num_workers, seed=42)
            if cache is not None:
                cache.put(seed, other)
            yield seed, other
            del other, dataset


def validate_sampling_package(
    root: Path,
    *,
    n_his: int,
    num_nodes: int,
    rates: list[str],
    splits=("train", "validation", "test"),
    input_type: str | None = None,
) -> dict:
    """Validate shared metadata and hash all dated inputs; no flat-NPZ fallback."""
    import numpy as np
    from reimplementation.common.data.state_windows import CHANNELS, read_state_target_scaler
    from reimplementation.common.data.r_only_npz_dataset import expected_split_counts
    sampling_root_from_window(root)
    manifest = load_json(root / "split_manifest.json")
    norm = load_json(root / "state_normalization.json")
    state = load_json(root / "state_window_manifest.json")
    report = load_json(root / "validation_summary.json")
    if report.get("failures") or report.get("overall_validation_passed") is False:
        raise ValueError("sampling validation failed")
    if norm.get("fit_split") != "train" or norm["training_days"] != manifest["train"]:
        raise ValueError("scaler must be fitted on training days only")
    if tuple(norm["channels"]) != CHANNELS or tuple(state["channels"]) != CHANNELS:
        raise ValueError("channel order differs")
    if state["num_nodes"] != num_nodes or state["n_his"] != n_his:
        raise ValueError("node/window shape differs")
    with (root / "node_mapping.csv").open() as f:
        nodes = [r["edge_id"] for r in csv.DictReader(f)]
    if len(nodes) != num_nodes or len(set(nodes)) != num_nodes:
        raise ValueError("invalid node mapping")
    counts = expected_split_counts(manifest)
    kinds = (*CHANNELS, "all")
    extra_scaler = None
    if str(input_type or "") == "all_sp_c":
        kinds = (*kinds, "all_sp_c")
        from reimplementation.common.data.state_windows import all_sp_c_normalization_file

        extra_scaler = all_sp_c_normalization_file(root)
        if not extra_scaler.is_file():
            raise ValueError(f"missing all_sp_c scaler {extra_scaler}")
    signature = []
    for rate in rates:
        for split in splits:
            for day in manifest[split]:
                for kind in kinds:
                    path = root / rate / split / day / f"{kind}.npz"
                    if kind == "all_sp_c" and not path.is_file():
                        raise ValueError(f"missing all_sp_c window {path}")
                    stat = path.stat()
                    signature.append([str(path.relative_to(root)), int(stat.st_size), int(stat.st_mtime_ns)])
    if extra_scaler is not None:
        stat = extra_scaler.stat()
        signature.append(["all_sp_c_normalization.json", int(stat.st_size), int(stat.st_mtime_ns)])
    for name in ("state_normalization.json", "split_manifest.json", "state_window_manifest.json", "validation_summary.json", "node_mapping.csv"):
        path = root / name
        stat = path.stat()
        signature.append([name, int(stat.st_size), int(stat.st_mtime_ns)])
    cache_key = {
        "n_his": int(n_his),
        "num_nodes": int(num_nodes),
        "rates": [str(item) for item in rates],
        "splits": [str(item) for item in splits],
        "files": signature,
    }
    override = os.environ.get("TRAFFICFLOW_VALIDATION_CACHE")
    cache_path = root / ".validation_cache.json"
    if override:
        cache_path = Path(override) / (hashlib.sha256(str(root.resolve()).encode()).hexdigest() + ".json")
    cached = None
    if cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict) and loaded.get("key") == cache_key and isinstance(loaded.get("hashes"), dict):
            cached = loaded
    hashes = {}
    if cached is not None:
        hashes = {str(key): str(value) for key, value in cached["hashes"].items()}
        normalization_sha256 = str(cached["normalization_sha256"])
        split_manifest_sha256 = str(cached["split_manifest_sha256"])
    else:
        for rate in rates:
            for split in splits:
                digest = hashlib.sha256()
                for day in manifest[split]:
                    for kind in kinds:
                        path = root / rate / split / day / f"{kind}.npz"
                        digest.update(f"{day}/{kind}:".encode())
                        digest.update(sha256_file(path).encode())
                if extra_scaler is not None:
                    digest.update(b"all_sp_c_normalization:")
                    digest.update(sha256_file(extra_scaler).encode())
                # Stable logical key retained in checkpoint metadata, not an input filename.
                hashes[f"{rate}/{split}.npz"] = digest.hexdigest()
        normalization_sha256 = sha256_file(root / "state_normalization.json")
        split_manifest_sha256 = sha256_file(root / "split_manifest.json")
        temporary = cache_path.with_name(f".validation_cache.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(
                    {
                        "key": cache_key,
                        "hashes": hashes,
                        "normalization_sha256": normalization_sha256,
                        "split_manifest_sha256": split_manifest_sha256,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            os.replace(temporary, cache_path)
        except OSError:
            temporary.unlink(missing_ok=True)
    mean, std = read_state_target_scaler(root, "inflow")
    return dict(sample_counts=counts, mean_y_full=mean, std_y_full=std, node_ids=nodes,
                file_hashes=hashes, normalization_sha256=normalization_sha256,
                split_manifest_sha256=split_manifest_sha256,
                target_mode="last-observed-step", did_not_refit_scaler=True,
                prepared_data_report_status="passed", data_validation_status="passed",
                split_manifest_target_mode="last-observed-step", split_sample_keys_disjoint=True,
                denorm_max_abs_error={})


def sampling_rate_dir(output_root, config: Mapping, rate) -> Path:
    """Canonical run directory for one observation key. Does not append another task/rate/seed layer."""
    run_id = config.get("run_id")
    if not run_id:
        raise ValueError("config is missing run_id; configure_sampling must run before creating a result directory")
    dataset_id = config.get("dataset_id")
    result = sampling_run_results_dir(
        output_root,
        str(config.get("input_type") or "inflow"),
        str(config.get("target_type") or "inflow"),
        rate,
        int(config.get("model_seed", config.get("seed", 42))),
        physical_version=config.get("physical_definition_version"),
        dataset_id=str(dataset_id) if dataset_id else None,
        model_name=str(config.get("model_name") or "") or None,
        experiment_id=str(config.get("experiment_id") or "baseline"),
        run_id=str(run_id), result_rel=config.get("results_by_rate", {}).get(str(rate)) or config.get("result_rel"),
    )
    from data_root import parse_canonical_run
    if isinstance(config, dict) and parse_canonical_run(result):
        start = result.parts.index("training_results_3s") - 1
        rel = Path(*result.parts[start:]).as_posix()
        config.setdefault("results_by_rate", {})[str(rate)] = rel
        if len(config.get("rates") or []) == 1:
            config["result_rel"] = rel
    return result


def task_metadata_dir(output_root, config: Mapping) -> Path:
    """Per-task logs live in the canonical run directory when the process has one rate."""
    from data_root import model_report_dir

    rates = [str(item) for item in (config.get("rates") or [])]
    if len(rates) == 1 and config.get("run_id"):
        return sampling_rate_dir(output_root, config, rates[0])
    return model_report_dir(str(config.get("model_name") or ""))


def protect_historical_results(root: Path) -> None:
    """Refuse to reuse one completed run whose selection protocol is not the current one.

    Child runs are separate directories. A shared model pointer is not itself a run,
    so this check does not walk ``p*/seed_*``.
    """
    root = Path(root)
    path = root / "resolved_config.json"
    if not path.is_file():
        return
    cfg = load_json(path)
    if cfg.get("checkpoint_selection") != "mean_validation_mae":
        raise RuntimeError(
            f"historical result directory is protected: {root}; "
            "start a new run_id instead of overwriting it"
        )
