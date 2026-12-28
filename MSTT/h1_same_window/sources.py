"""Pin the two v1 releases, then follow their receipt links to the eight published runs."""
import hashlib
import io
import json

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, require

from . import (B, BASE, CHANNELS, DAYS, FREQ, INPUTS, KEY, PHYSICAL, PRIMARY, PUBLISHED, S, S_KEYS,
               S_MODE, SEEDS, SOURCES, dataset)


def check(obj, where, **fields):
    for k, value in fields.items():
        require(k in obj and obj[k] == value, f"{where}: wrong {k}")


def paths(f):
    result = {}
    for side, model, inputs, experiment, run in (
        ("S", "staeformer", "all_sp_c", "staeformer_forecast_h1_direct", f"{S}_{f}_{KEY}"),
        ("B", "MSTT", "all", "timee_forecast_h1_from_four", f"{B}_{f}"),
    ):
        root = dr.xuancheng26_training_results_3s_root()
        parent = dr.experiment_dir(ar.RESULTS, dataset(f), PHYSICAL, model, inputs, "all", KEY, experiment)
        rel = parent / "training" / "seed_42" / run
        path = dr.sampling_run_results_dir(root, inputs, "all", KEY, 42, physical_version=PHYSICAL,
                                          dataset_id=dataset(f), model_name=model, experiment_id=experiment,
                                          run_id=run, result_rel=rel)
        require(rt.official_result(rel) == path and dr.parse_canonical_run(rel)["layout"] == "training", path)
        result[side] = str(rel)
    return result


class Evidence:
    """Check the exact bytes being decoded. Never unpack weights or the other methods in a joint NPZ."""

    def __init__(self, rel, key):
        root = ar.cpu_root()
        rel = str(rel)
        require(identifier(rel) == key, rel)
        marker = ar.safe(root, ar.REGISTRY / "objects" / key / "verified.json")
        body = marker.read_bytes()
        info = json.loads(body)
        require(info["path"] == rel, marker)
        self.root = ar.safe(root, rel)
        require(self.root.stat().st_dev == root.stat().st_dev, self.root)
        self.files = info["files"]
        self.identity = info["identity"]
        self.receipt = dict(path=rel, receipt=str(marker.relative_to(root)), sha256=hashlib.sha256(body).hexdigest(),
                            files=len(self.files), bytes=sum(v["bytes"] for v in self.files.values()))
        self.used = {}

    def member(self, name):
        path = ar.safe(self.root, name)
        data = path.read_bytes()
        entry = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        require(entry == self.files[name], f"member mismatch {path}")
        self.used[name] = entry
        return data

    def json(self, name):
        return json.loads(self.member(name))

    def npz(self, name):
        return np.load(io.BytesIO(self.member(name)), allow_pickle=False)

    def sha(self, name):
        return self.files[name]["sha256"]


def joint(side):
    pin = SOURCES[side]
    module, batch = pin["module"], pin["batch"]
    source = Evidence(ar.RESULTS / "audits" / module / batch / "products/report/all/v1", pin["key"])
    check(source.identity, side, module=module, batch=batch, generation="v1")
    name = f"analysis/{module}/report/{batch}/v1/REPORT.md"
    report = idx.blob_at(pin["report_commit"], name)
    require(report.startswith(source.member("REPORT.md")) and source.receipt["receipt"].encode() in report,
            f"{side} report provenance: {name}")
    source.report = dict(**pin, path=name, sha256=hashlib.sha256(report).hexdigest())
    return source


def training(f, side, rel, parent, *, metadata_only=False):
    link = parent.identity["runs"][rel]
    run = Evidence(rel, S_KEYS[f] if side == "S" else identifier(rel))
    parsed = dr.parse_canonical_run(rel)
    parsed.pop("results_root")
    expected = dict(**parsed, frequency=f, train_sampling_seed=42, eval_sampling_seeds=SEEDS)
    check(run.identity, rel, **expected)
    check(link, rel, **expected, receipt=run.receipt["receipt"], sha256=run.receipt["sha256"])
    cfg, meta = run.json("resolved_config.json"), run.json("run_metadata.json")
    check(cfg, rel, **{k: parsed[k] for k in ("run_id", "dataset_id", "experiment_id", "model_name",
                                              "physical_definition_version", "input_type", "target_type")},
          result_rel=rel, batch_id=SOURCES[side]["batch"], model_seed=42, train_sampling_seed=42,
          evaluation_sampling_seeds=SEEDS, schedule_seed=42, fit_sampling_seed=42, n_his=12, output_steps=1,
          num_nodes=1406, output_channels=4)
    check(meta, rel, status="completed", run_id=cfg["run_id"])
    require(meta["sample_counts"]["test"] == (1380 if side == "S" else 1325), rel)
    run.cfg = cfg
    if not metadata_only:
        run.native = run.json("test_sampling_metrics.json")
        require(set(run.native["per_seed"]) == set(map(str, SEEDS)), rel)
    history = run.json("training_history.json")
    require([r["epoch"] for r in history] == list(range(len(history))), rel)
    if side == "S":
        check(cfg, rel, **S_MODE, task="AllSpC2All", observation_key=KEY, frequency=f, input_channels=6,
              checkpoint_selection=PRIMARY, clip_negative_predictions=False, producer_batch=BASE[3:])
        selection = run.json("selection.json")
        check(selection, rel, checkpoint_selection=PRIMARY, history_sha256=run.sha("training_history.json"),
              epochs=len(history))
        weight = selection[PRIMARY]
        if f == "1h":
            require(selection["mean_validation_mae"]["epoch"] == 37, "1h native monitor")
        check(meta, rel, config=cfg, checkpoint=weight, selection=selection, checkpoint_selection=PRIMARY)
        check(run.json("evaluation_weight.json"), rel, **weight, checkpoint_selection=PRIMARY,
              selection_sha256=run.sha("selection.json"))
        check(run.json("evaluation_complete.json"), rel, checkpoint=weight, checkpoint_selection=PRIMARY)
        check(run.json("validation_passed.json"), rel, checkpoint=weight)
        field, filename, epoch = PRIMARY, weight["path"], PUBLISHED[f][0]
    else:
        check(cfg, rel, task="All2All", observation_keys=[KEY], input_channels=4, time_layout="tod_jointhour",
              forecast_sample_protocol="paired_h1", forecast_input_source="frozen_reconstruction",
              target_mode="next-observed-step", forecast_horizon=1, reconstructor_run_id=f"{B}_{f}_m42_s42",
              forecast_supervision=dict(role="B", indices=list(range(1406))), smoke=False)
        selection = run.json("forecast_selection.json")
        check(selection, rel, run_id=cfg["run_id"], config=run.sha("resolved_config.json"),
              history=run.sha("training_history.json"), forecast_sha256=identifier(cfg["forecast_data"]),
              supervision_sha256=identifier(cfg["forecast_supervision"]))
        field, filename, epoch = "val_inflow_mae", "best_checkpoint.pt", PUBLISHED[f][1]
        weight = selection[filename]
        check(meta, rel, best_epoch=weight["epoch"], epochs_in_history=100)
        require(len(history) == 100 and all(r["selection_value"] == r[field] for r in history), rel)
        check(run.json("paired_opening.json"), rel, passed=True, run_id=cfg["run_id"],
              selection=run.sha("forecast_selection.json"), replay=run.sha("paired_replay.json"))
        check(run.json("archive_acceptance.json"), rel, status="ok", test_seeds=SEEDS,
              checkpoint_sha256=weight["sha256"])
    # Read the recorded selection and verify its role. No reselection or evaluation of validation examples.
    require(weight["epoch"] == epoch - 1 and history[epoch-1][field] == weight["value"]
            and weight["sha256"] == run.sha(filename), rel)
    # The complete receipt scan checks the bytes of every checkpoint without loading a model.
    require(ar.sha(ar.safe(run.root, filename)) == weight["sha256"], filename)
    run.used[filename] = run.files[filename]
    run.weight = weight
    return run


def panel(f, runs, sj, bj):
    s, b = runs["S"], runs["B"]
    ds = dataset(f)
    info = s.json("source_manifest.json")
    binding = dict(dataset_id=ds, version=BASE,
                   manifest=dict(path=f"{ds}/ready.json", **s.used["source_manifest.json"]))
    check(info, ds, **S_MODE, version_id=BASE, batch=BASE[3:], version=PHYSICAL, status="ready",
          frequency=f, observation_key=KEY, dataset_id=ds, bin_seconds=300, history=12, inputs=INPUTS,
          outputs=CHANNELS, schedule_seed=42, sampling_seeds=SEEDS, fit_sampling_seed=42)
    edges = info["edges"]
    require(len(set(edges)) == len(edges) == 1406 and all(isinstance(e, str) and e for e in edges)
            and info["days"]["test"] == DAYS, ds)
    for run in (s, b):
        check(run.cfg, ds, schedule_sha256=info["schedule_sha"], calendar_sha256=info["calendar_sha"])
        check(run.cfg["forecast_data"], ds, **binding)
    check(s.cfg, ds, forecast_data=binding, target_scaler=info["target_scaler"])
    four = b.cfg["forecast_data"]["four"]
    check(four, ds, dataset_id=ds, frequency=f, batch=B, case=f"{f}_m42_s42", endpoint="four",
          version="v1_four_"+B, physical=PHYSICAL, edges=identifier(edges), channels=CHANNELS,
          labels=binding, target_scaler=info["target_scaler"], target_sha=info["target_sha"],
          calendar_sha=info["calendar_sha"], input_scaler=info["input_scaler"])
    require(set(four["jobs"]) == set("THLR") and {"alpha_H", "alpha_L", "lambda", "K"} <= four["params"].keys(), ds)
    old = sj.json("summary.json")["results"][ds]
    check(old, ds, data=binding, dataset_id=ds)
    check(bj.json("inputs.json")["reviews"][f], ds, training=b.receipt)
    s.scores = [r for r in old["rows"] if r["split"] == "test"]
    b.scores = bj.json(f"{ds}/scores.json")["test"]
    for run in (s, b):
        require([r["seed"] for r in run.scores] == SEEDS, ds)
    return info


def input_list(f, seed, runs, bj):
    pred = f"predictions/seed_{seed}/test"
    names = {"S": [pred+".npz", pred+".identity.json"], "B": [pred+".identity.json", pred+".npz"],
             "B_joint": [f"{dataset(f)}/test/seed_{seed}.npz"]}
    return {role: {p: run.files[p] for p in names[role]} for role, run in dict(**runs, B_joint=bj).items()}
