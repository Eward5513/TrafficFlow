"""Read-only, role-specific provenance. Test payloads are bound only after the freeze barrier."""

from datetime import datetime
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from analysis.mstt_id_pretrain.multik import array_sha256
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import canonical_sha
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, read, rows, sha, write
from data_root import (
    output_root, resolve_xuancheng_dataset, sampling_run_results_dir, sampling_window_root,
    xuancheng26_training_results_3s_root,
)
from MSTT.time_calendar import load_calendar

from . import D, HERE, N, SEEDS, SPEC, T

OLD = HERE.parent / "mstt_id_pretrain_ffn96"
CONFIG = HERE.parents[1] / "MSTT/configs/id_pretrain/road16_value32_tsf48_ffn96.json"
PHYSICAL = "independent_fcd_v1"
RATE = "p5_p15"
META = ("split_manifest.json", "state_window_manifest.json", "state_normalization.json",
        "node_mapping.csv", "validation_summary.json")


def expect(obj, path, **wanted):
    for key, value in wanted.items():
        check(key in obj and obj[key] == value, f"{path}: {key}={obj.get(key)!r}, expected {value!r}")


def one(items, path, **wanted):
    matches = [r for r in items if all(r.get(k) == v for k, v in wanted.items())]
    check(len(matches) == 1, f"{path}: {wanted} matched {len(matches)} records")
    return matches[0]


def locations(freq):
    dataset = f"variable_{freq}_{RATE}"
    run_id, _, _ = SPEC["sources"][freq]
    run = sampling_run_results_dir(
        xuancheng26_training_results_3s_root(), "all_sp_c", "all", RATE, 42,
        physical_version=PHYSICAL, dataset_id=dataset, model_name="MSTT",
        experiment_id=SPEC["experiment"], run_id=run_id)
    check(run.resolve() == run and run.stat().st_dev == output_root().stat().st_dev, run)
    return run, resolve_xuancheng_dataset(dataset_id=dataset)


def legacy(freq, run, dataset):
    key = f"road_{freq}_ffn96"
    run_id, expected, mae = SPEC["sources"][freq]
    src = OLD / "manifest.json"
    ref = one(read(src)["runs"], src, key=key)
    expect(ref, src, completed=True, run_id=run_id, ffn_hidden_dim=96,
           best_checkpoint_sha256=expected, cluster_manifest=expected)
    status = OLD / "run_status.csv"
    row = one(rows(status), status, axis="road", frequency=freq, run_id=run_id,
              dataset_id=dataset, experiment_id=SPEC["experiment"])
    expect(row, status, train_status="completed", parameters="60632", ffn_hidden_dim="96",
           config_sha256=sha(CONFIG), run_directory=ref["run_dir"])
    check(ref["run_dir"].endswith("/" + run.relative_to(output_root()).as_posix()), (src, key, run))
    scores = OLD / "checkpoint_comparison.csv"
    primary = one(rows(scores), scores, axis="road", frequency=freq, ffn_hidden_dim="96",
                  rule="best_by_inflow", primary_audit_checkpoint="1")
    check(int(primary["epoch_no"]) == int(row["best_epoch"]) + 1 and
          float(primary["validation_inflow_mae"]) == mae, (key, scores, primary))
    return dict(key=key, reference=ref, epoch=int(row["best_epoch"]), validation_mae=mae)


def window_root(spec, seed):
    return sampling_window_root(spec["sampling_root"], seed)


def input_files(spec, split, seed, day):
    root = window_root(spec, seed) / RATE / split / day
    return [root / f"{kind}.npz" for kind in ("all_sp_c", "all")]


def fingerprints(paths):
    result = {}
    root = output_root()
    for p in paths:
        actual = p.resolve(strict=True)
        check(actual.is_relative_to(root) and actual.stat().st_dev == root.stat().st_dev, p)
        result[str(p.relative_to(root))] = sha(p)
    return result


def source(freq, split):
    from MSTT.data.dataset import input_scaler, target_scaler, validate_state_package
    from MSTT.config import task_spec
    from reimplementation.common.data.state_windows import assert_physical_package

    run, spec = locations(freq)
    dataset = spec["dataset_id"]
    record = legacy(freq, run, dataset)
    config = run / "resolved_config.json"
    raw = read(config)
    expected = dict(task="AllSpC2All", penetration=RATE, run_id=run.name, dataset_id=dataset,
                    experiment_id=SPEC["experiment"], smoke=False, physical_definition_version=PHYSICAL,
                    input_type="all_sp_c", target_type="all", n_his=12, output_steps=1,
                    model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=list(SEEDS),
                    schedule_sha256=spec["schedule_sha256"])
    expect(raw, config, **expected)
    # Ignore disabled table widths and obsolete paths. Check the live settings again after construction.
    keys = """pretrain_id_axis d_model num_heads num_layers input_window num_nodes target_mode
              value_embedding_mode value_embedding_dim node_embedding_dim use_tod use_dow
              use_node_embedding use_adaptive_embedding attention_order attention_layout
              spatial_attention ffn_hidden_dim ffn_placement head_type conservation_mode
              projection_supervision projection_raw_loss_weight projection_consistency_weight
              input_normalization_mode loss channel_balance amp allow_tf32 use_qk_norm use_rope
              identity_init_seed seed steps_per_day""".split()
    cfg = read(CONFIG)
    expect(raw, config, **{key: cfg[key] for key in keys})
    graph = spec["training_root"] / "graph"
    shared = spec["training_root"] / "shared"
    target = shared / "target_normalization.json"
    schedule_path = spec["dataset_root"] / "penetration_schedule.json"
    schedule = read(schedule_path)
    schedule_sha = canonical_sha({k: v for k, v in schedule.items() if k != "schedule_sha256"})
    expect(schedule, schedule_path, schedule_sha256=schedule_sha)
    expect(read(spec["manifest_path"]), spec["manifest_path"], mode=freq, sampling_seeds=list(SEEDS),
           fit_sampling_seed=42, observation_keys=[RATE], physical_definition_version=PHYSICAL,
           schedule_seed=schedule["schedule_seed"], schedule_sha256=schedule_sha)
    ready = spec["dataset_root"] / "all_sp_c_ready.json"
    aux = spec["dataset_root"] / "all_sp_c_normalization.json"
    expect(read(ready), ready, normalization_sha256=sha(aux))
    paths = [config, run / "best_checkpoint.pt", graph / "r_nodes.csv", graph / "r_graph.npz",
             spec["manifest_path"], aux, ready, schedule_path, target,
             shared / "split_manifest.json", shared / "node_mapping.csv"]
    seeds = [42] if split == "train" else list(SEEDS)
    if split != "train":
        paths.append(run / f"{split}_sampling_metrics.json")
    calendar = load_calendar()
    task = task_spec("AllSpC2All")
    root = window_root(spec, 42)
    package = validate_state_package(root, num_nodes=N, n_his=12)
    scaler = read(root / "state_normalization.json")
    expect(scaler, root, target_source_sha256=sha(target), target=read(target)["target"],
           schedule_sha256=schedule_sha, fit_sampling_seed=42)
    fields = {k: scaler[k] for k in ("input", "target", "definition_sha256")}
    day_scaler = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    node_sha = sha(shared / "node_mapping.csv")
    check(package["split_manifest_sha256"] == sha(shared / "split_manifest.json")
          and sha(root / "node_mapping.csv") == node_sha, root)
    days = package["days"][split]
    check(len(package["days"]["train"]) == D and days and len(set(days)) == len(days)
          and package["sample_counts"][split] == len(days)*T, (root, split, days))
    for day in days:
        item = calendar[day]
        expect(item, day, split=split, dow=str(datetime.strptime(day, "%Y_%m_%d").weekday()))
        check(item["arranged_rest"] in ("0", "1"), item)
    for seed in seeds:
        folder = window_root(spec, seed)
        assert_physical_package(folder)
        paths.extend(folder / f for f in META)
        for day in days:
            paths.extend(input_files(spec, split, seed, day))
            identity = folder / RATE / split / day / "day_identity.json"
            paths.append(identity)
            expect(read(identity), identity, dataset_id=dataset, sampling_seed=seed, date=day, split=split,
                   observation_key=RATE, physical_definition_version=PHYSICAL, schedule_sha256=schedule_sha,
                   scaler_sha256=day_scaler, node_order_sha256=node_sha)
    files = fingerprints(paths)
    for seed in seeds:
        for name in ("split_manifest.json", "state_normalization.json", "node_mapping.csv"):
            check(files[str((window_root(spec, seed) / name).relative_to(output_root()))] ==
                  files[str((root / name).relative_to(output_root()))], (seed, name))
    expect(raw, config, normalization_sha256=package["state_normalization_sha256"],
           definition_sha256=read(root / "state_normalization.json")["definition_sha256"])
    check(files[str((run / "best_checkpoint.pt").relative_to(output_root()))] == SPEC["sources"][freq][1],
          (record["key"], run / "best_checkpoint.pt", "sha256"))
    nodes = list(rows(root / "node_mapping.csv"))
    ids = [r["edge_id"] for r in nodes]
    check(len(set(ids)) == len(ids) == N and [int(r["node_index"]) for r in nodes] == list(range(N)), root)
    record.update(files=files, run=str(run), days=[calendar[d] for d in days], seeds=seeds, split=split,
                  roads=ids, input_scaler=input_scaler(root, RATE, task), target_scaler=target_scaler(root, task),
                  config=expected, schedule_seed=schedule["schedule_seed"], node_sha=node_sha, aux_sha=sha(aux))
    if split == "train":
        # Same byte stream and order as MSTT.data.dataset.train_data_sha256, without rereading the NPZs.
        h = hashlib.sha256()
        for kind in ("all_sp_c", "all"):
            for day in days:
                path = root / RATE / split / day / f"{kind}.npz"
                h.update(f"{kind}/{day}:".encode())
                h.update(files[str(path.relative_to(output_root()))].encode())
        record.update(data_sha=h.hexdigest(), nid4=classes(freq, run, ids))
    return record


def classes(freq, run, ids):
    directory = OLD / "clusters/road" / freq / "k_4"
    m = read(directory / "manifest.json")
    expect(m, directory, axis="road", k=4, checkpoint_sha256=SPEC["sources"][freq][1])
    parent = directory.parent / "manifest.json"
    expect(read(parent), parent, frozen=True, axis="road", checkpoint_sha256=m["checkpoint_sha256"],
           run_dir=m["run_dir"], row_order_sha256=array_sha256(np.asarray(ids)),
           embedding_sha256=m["embedding_sha256"])
    check(m["run_dir"].endswith("/" + run.relative_to(output_root()).as_posix()), directory)
    table = list(rows(directory / "assignments.csv"))
    from analysis.mstt_temporal_mix_e_stage2_audit.common import source_file
    labels = np.load(source_file(directory / "assignments.npy"), allow_pickle=False)
    check(array_sha256(labels) == m["assignment_sha256"] and
          [int(r["row"]) for r in table] == list(range(N)) and [r["edge_id"] for r in table] == ids
          and [int(r["class_id"]) for r in table] == labels.tolist()
          and np.bincount(labels).tolist() == m["class_sizes"], directory)
    return dict(labels=labels, manifest=m)


def bind_source(stage, split):
    def produce(path):
        src = source(stage.freq, split)
        if split != "train":
            train = read(stage.base / "bind/train_source/source.json")
            for key in src["files"].keys() & train["files"].keys():
                check(src["files"][key] == train["files"][key], f"changed {key}")
        write(path / "source.json", src)
        if split == "train":
            write(path / "resolved_config.json", read(Path(src["run"]) / "resolved_config.json"))
            write(path / "index.json", dict(dates=src["days"], road_ids=src["roads"], sampling_seed=42,
                                            valid_target=[slot >= 11 for slot in range(288)],
                                            target_slots=list(range(11, 288)), axes=["date", "target_slot", "road", "feature"]))
    return stage.block(split + "_source", produce)


def verify_sources(base):
    for name, split in (("bind", "train"), ("classify", "validation"), ("test_inputs", "test")):
        path = base / name / (split + "_source") / "source.json"
        if path.exists():
            src = read(path)
            for key, expected in src["files"].items():
                p = output_root() / key
                check(sha(p) == expected, f"{src['key']} source changed {p}")


def read_day(spec, src, seed, index):
    """Bound memory to one pair of dated payloads. Use the original split-local sample index."""
    from MSTT.config import ALL_SP_C_CHANNELS
    from reimplementation.common.data.state_windows import _assert_same_windows

    day = src["days"][index]
    incoming, outgoing = input_files(spec, src["split"], seed, day["date"])

    def load(path, keys):
        blob = path.read_bytes()
        check(hashlib.sha256(blob).hexdigest() == src["files"][str(path.relative_to(output_root()))], path)
        with np.load(io.BytesIO(blob), allow_pickle=False) as data:
            return {k: data[k] for k in keys}

    times = ("day_index", "target_slot", "window_start_slot")
    expected = dict(dataset_id=spec["dataset_id"], sampling_seed=seed, date=day["date"], observation_key=RATE,
                    node_order_sha256=src["node_sha"], scaler_sha256=src["aux_sha"],
                    source_all_sha256=src["files"][str(outgoing.relative_to(output_root()))])
    x = load(incoming, (*times, "x", "x_raw", "channels", *expected))
    expect({key: x.pop(key).item() for key in expected}, incoming, **expected)
    y = load(outgoing, (*times, "y", "y_raw"))
    _assert_same_windows(incoming.parent, x, y)
    check(tuple(x.pop("channels").tolist()) == ALL_SP_C_CHANNELS, incoming)
    check(np.array_equal(x["window_start_slot"], np.arange(T)) and
          np.array_equal(x["target_slot"], np.arange(11, 288)) and
          np.array_equal(x["day_index"], np.full(T, int(day["dow"]))), incoming)
    for data, key, shape, scaler in ((x, "x", (T, 12, N, 6), "input_scaler"),
                                     (y, "y", (T, 1, N, 4), "target_scaler")):
        mean, std = map(np.asarray, src[scaler])
        raw = data[key + "_raw"]
        check(raw.shape == data[key].shape == shape and data[key].dtype == np.float32, (incoming, key))
        for start in range(0, T, 16):
            part = slice(start, start+16)
            restored = data[key][part] * std + mean
            check(np.allclose(restored, raw[part], atol=1e-3, rtol=1e-6) and np.isfinite(restored).all(),
                  (incoming, key, start, scaler))
    return {**x, **y, **{key: y[key].astype(np.int64) for key in times},
            "sample_index": np.arange(index*T, (index+1)*T)}


def open_model(freq, src):
    import torch
    from MSTT.config import load_config, restore_saved_model_fields, with_legacy_defaults
    from MSTT.identity_runtime import _assert_built
    from MSTT.model.attention import GlobalSpatialAttention
    from MSTT.model.ffn import SwiGLU
    from MSTT.trainer import (
        TaskRun, assert_conservation_checkpoint, assert_model_checkpoint_matches, assert_statistics_checkpoint,
    )
    from reimplementation.common.utils.checkpoint import assert_checkpoint_compatible, load_checkpoint

    directory, spec = locations(freq)
    cp = directory / "best_checkpoint.pt"
    config = directory / "resolved_config.json"
    for file in (cp, config):
        check(sha(file) == src["files"][str(file.relative_to(output_root()))], (src["key"], file))
    raw = read(config)
    saved = with_legacy_defaults(raw)
    cfg = load_config(None)
    # Keep the current graph and r_nodes defaults. configure_sampling resolves the seed and dataset.
    for key in cfg:
        if key in saved and key not in {"data_root", "sampling_root", "graph_path", "r_nodes", "output_root"}:
            cfg[key] = saved[key]
    restore_saved_model_fields(cfg, raw)
    cfg.update(device="cuda:0", sampling_root=str(spec["sampling_root"]), dataset_id=spec["dataset_id"],
               run_id=directory.name, output_root=str(xuancheng26_training_results_3s_root()))
    run = TaskRun(cfg, task="AllSpC2All", rate=RATE, output_root=xuancheng26_training_results_3s_root(), splits=())
    check(run.run_dir == directory and run.device.type == "cuda" and torch.cuda.device_count() == 1, directory)
    check(list(map(str, run.graph_info["node_ids"])) == src["roads"], config)
    payload = load_checkpoint(cp, map_location="cpu")
    expect(payload, cp, epoch=src["epoch"], selection_rule="best_by_inflow", model_parameter_count=60632,
           model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=list(SEEDS), task="AllSpC2All")
    check(abs(payload["selection_metric_value"] - src["validation_mae"]) < 1e-6, (cp, "selection_metric_value"))
    expect(payload["config"], cp, **src["config"])
    assert_checkpoint_compatible(payload, penetration_rate=RATE, graph_sha256=run.graph_info["graph_sha256"],
                                 data_file_sha256=src["data_sha"], num_nodes=N, n_his=12, output_steps=1,
                                 input_channels=6, output_channels=4)
    assert_conservation_checkpoint(payload, run.config, normalization_sha256=run.package["state_normalization_sha256"])
    assert_model_checkpoint_matches(payload, run.model_config.to_dict())
    assert_statistics_checkpoint(payload, run)
    model = run.build_model()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    _assert_built(model, axis="road", nodes=N, ffn_hidden=96)
    check(len(model.blocks) == 1 and isinstance(model.blocks[0].spatial, GlobalSpatialAttention)
          and model.blocks[0].spatial.gate is None and isinstance(model.blocks[0].ffn, SwiGLU)
          and model.class_time is None and model.config.time_layout == "tod_dow" and
          model.embedding.identity_axis == "road" and sum(p.numel() for p in model.parameters()) == 60632
          and all(p.dtype == torch.float32 for p in model.parameters()), cp)
    table = model.embedding.identity_parameter().detach()
    check(array_sha256(table.cpu().numpy()) == src["nid4"]["manifest"]["embedding_sha256"], (cp, "NID4"))
    return run, model, table, spec
