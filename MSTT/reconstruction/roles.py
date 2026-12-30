"""Explicit role provenance. Never inspect a legacy test summary to qualify a model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
import task_runtime as rt
from experiment_archive import read, require, sha
from reimplementation.common.utils.checkpoint import load_checkpoint
from MSTT import trainer
from MSTT.config import task_spec
from . import data
from .checkpoints import BEST, recovery_record
from .protocol import (NEW, OLD, PRIORS, snapshot, control, PARENT, PREFIX, TASK, VERSION, check_fields, check_native_result, immutable, native_scope,
                       product, reset_scope)


def mask(info, role):
    classes = np.asarray(info["groups"]["values"])
    require(role in OLD + NEW, role)
    if role in ("H", "RH"):
        return classes >= 2
    if role in ("L", "RL"):
        return classes < 2
    return np.ones(len(classes), bool)


def configuration(case, info, role):
    cfg = data.parent(case)
    job = case["jobs"][role]
    files = {}
    for split in info["days"]:
        by_seed = files[split] = {}
        for key in data.panel(case, info, split):
            source = by_seed.setdefault(str(key["seed"]), {})
            for kind, value in info["files"][key["name"]].items():
                source[f"{case['observation_key']}/{split}/{key['date']}/{kind}.npz"] = value
    tag = dict(version=VERSION, role=role, indices=np.flatnonzero(mask(info, role)).tolist(),
               fit_id=info["fit_id"], classes=info["groups"]["class_array_sha256"],
               graph=info["graph_sha"], data=info["train_sha"], calendar=info["calendar_sha"],
               files=files, days=info["days"],
               panels={s: case[s+"_sampling_seeds"] for s in ("validation", "test")})
    cfg.update(reconstruction=tag, experiment_id=job["experiment_id"], run_id=job["run_id"],
               result_rel=job["result_rel"], observation_mode="prior" if role in PRIORS else "full",
               normalization_sha256=info["normalization_sha"],
               evaluation_sampling_seeds=case["validation_sampling_seeds"], schedule_seed=case["schedule_seed"],
               save_validation_predictions=True, save_test_predictions=True)
    return cfg


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def train(plan, case, info, role):
    job = case["jobs"][role]
    require(job["train"] and not (product(plan, "test")/"opening.json").exists(), job)
    for root in (dr.output_root(), ar.cpu_root()):
        for path in dr.training_candidates(root/job["result_rel"]):
            require(not path.exists(), f"training collision {path}")
    cfg = configuration(case, info, role)
    require(role in NEW and not snapshot(plan, job).exists(), "unexpected training")
    require((control()/"reused.json").is_file(), "frozen validation must pass before training")
    base = rt.begin_task(job["run_id"])
    relative = dr.xuancheng26_model_results_3s_dir("MSTT").relative_to(dr.output_root())
    cfg["official_output_root"] = cfg["output_root"] = str(relative)
    token = native_scope(cfg, plan, "train")
    try:
        root = work(job)
        require(not root.exists() or (root/"owner.json").is_file() or not any(root.iterdir()),
                f"unowned temporary training result {root}")
        immutable(root/"owner.json", dict(plan=ar.identifier(plan), job=job))
        if not (root/"selection.json").exists():
            trainer.train_task(cfg, task=TASK, rate=case["observation_key"], output_root=base/relative)
        selection = history(root, case, info, role, native=True)
        immutable(root/"selection.json", selection)
    finally:
        reset_scope(token)


def receipt_for(job):
    rel = job["result_rel"]
    root = ar.cpu_root()
    folder = ar.safe(root, rel)
    require([p for p in dr.training_candidates(folder) if p.exists()] == [folder],
            f"missing or ambiguous training source {rel}")
    marker = ar.REGISTRY/"objects"/ar.identifier(rel)/"verified.json"
    digest = sha(root/marker)
    require(job["receipt_pin"] is None or digest == job["receipt_pin"],
            f"{job['role']} CPU2 receipt {marker} expected {job['receipt_pin']}, found {digest}")
    details = read(root/marker)
    receipt = dict(path=rel, receipt=str(marker), sha256=digest, files=len(details["files"]),
                   bytes=sum(entry["bytes"] for entry in details["files"].values()))
    require(ar.verify(receipt) == folder, rel)
    parsed = dr.parse_canonical_run(folder)
    parsed.pop("results_root")
    check_fields(details["identity"], {k:v for k,v in parsed.items() if k != "layout"}, rel)
    return folder, receipt


def _validation_evidence(root, row, seeds, samples, roads):
    """Recompute the equal-weight validation metrics from native epoch records."""
    expected = {str(s) for s in seeds}
    source = "training_history.json"
    records = {str(seed): {k: row[f"validation_seed_{seed}_{k}"]
                           for k in ("inflow_mae", "objective_loss", "sample_count")} for seed in seeds}
    require(set(records) == expected, f"incomplete validation seed coverage {root}")
    for seed, values in records.items():
        require(isinstance(values, dict) and all(isinstance(values.get(k), (int,float))
                and np.isfinite(values[k]) and values[k] >= 0 for k in ("inflow_mae","objective_loss")),
                f"invalid validation MAE or objective {root} seed {seed}")
        require(("sample_count" in values or "effective_count" in values)
                and values.get("sample_count", samples) == samples
                and values.get("effective_count", samples*roads) == samples*roads,
                f"invalid validation denominator {root} seed {seed}")
    for field, column in (("inflow_mae","selection_value"), ("objective_loss","val_objective_loss")):
        require(abs(np.mean([v[field] for v in records.values()])-row[column]) <= 2e-5,
                f"per-seed {field} disagrees with primary epoch {root}")
    return records, source


def history(root, case, info, role, *, native):
    rows = read(root/"training_history.json")
    groups = mask(info, role)
    count = int(groups.sum())
    epochs = int(read(PARENT)["epochs"])
    origin = rows[0]["epoch"]
    require(origin in (0, 1) and [r["epoch"] for r in rows] == list(range(origin, origin+epochs)), root)
    seeds = case["validation_sampling_seeds"]
    require(native, "only native g1f5d27a and this plan qualify")
    for row in rows:
        require(np.isfinite([row["selection_value"], row["val_objective_loss"]]).all()
                and row["selection_value"] == row["val_inflow_mae"], (root, row["epoch"]))
        for name, field in (("inflow_mae","selection_value"), ("objective_loss","val_objective_loss")):
            values = [row[f"validation_seed_{s}_{name}"] for s in seeds]
            require(abs(float(np.mean(values))-row[field]) < 1e-9, (root, field))
        for seed in seeds:
            prefix = f"validation_seed_{seed}_"
            require(row[prefix+"sample_count"] == info["counts"]["validation"]
                    and row["train_samples"] == info["counts"]["train"] and row["train_batches"] == 347
                    and row["train_inflow_count"] == info["counts"]["train"]*count
                    and np.isfinite(row["grad_norm_max"]) and row["grad_norm_max"] > 0
                    and len(row["order_sha256"]) == 64, prefix)
            if role in NEW:
                require(row[prefix+"effective_count"] == 1108*703
                        and row[prefix+"objective_elements"] == 1108*703*4
                        and np.isfinite([row[prefix+"full_inflow_mae"], row[prefix+"full_objective"]]).all(), prefix)
    winners = {}
    for name, field in (("I","selection_value"), ("J","val_objective_loss")):
        row = min(rows, key=lambda r: r[field])
        index = int(row["epoch"])-origin
        winners[name] = dict(index=index, number=index+1, value=row[field])
    primary = rows[winners["I"]["index"]]
    validation, source = _validation_evidence(root, primary, seeds, info["counts"]["validation"], count)
    hashes = {k: sha(root/v) for k,v in BEST.items() if (root/v).is_file()}
    require("I" in hashes and (not native or "J" in hashes), root)
    return dict(winners=winners, hashes=hashes, origin=origin, validation=validation, roads=count,
                validation_source=source, validation_samples=info["counts"]["validation"],
                primary_objective=primary["val_objective_loss"],
                history=sha(root/"training_history.json"), config=sha(root/"resolved_config.json"),
                last_present=(root/"last_checkpoint.pt").is_file(),
                recovery=recovery_record(root, read(root/"resolved_config.json"), rows) if native else None,
                resume_policy="own native batch only" if native else "inference only")


def _identity(root, cfg, expected, job, info, selection):
    role = job["role"]
    tag = expected["reconstruction"]
    native = "reconstruction" in cfg
    if native:
        require(job["experiment_id"] == PREFIX+role, job)
        owner = read(root/"owner.json")
        check_fields(owner["job"], dict(role=role, train=True, experiment_id=job["experiment_id"],
                     run_id=job["run_id"], result_rel=job["result_rel"]), role)
        stored = cfg["reconstruction"]
        require(stored == tag, "native panel mismatch")
        require(read(root/"selection.json") == selection, "native selection evidence")
    else:
        raise ValueError(f"{root} is not a native reconstruction")
    init = read(root/"initialization.json")
    check_fields(init, dict(identity=stored, from_scratch=True, supervised=tag["indices"]), role)
    require(init["model_seed"] == expected["model_seed"] and init["parameters"]
            and all(isinstance(v,str) and len(v)==64 for v in init["parameters"].values()),
            f"invalid initialization provenance {root}")
    return sha(root/"initialization.json")


def qualify(case, info, role, *, plan=None, source=None):
    from .bundle import restore_model, verified_graph

    job = case["jobs"][role]
    if job["train"]:
        require(role in NEW, job)
        root = source if source is not None else snapshot(plan, job)
        receipt = None
    else:
        root, receipt = receipt_for(job)
    cfg = read(root/"resolved_config.json")
    expected = configuration(case, info, role)
    selection = history(root, case, info, role, native="reconstruction" in cfg)
    primary = selection["hashes"]["I"]
    require(not job["checkpoint_pin"] or primary == job["checkpoint_pin"],
            f"{role} primary {root} expected {job['checkpoint_pin']}, found {primary}")
    provenance = _identity(root, cfg, expected, job, info, selection)
    spec = trainer.model_config(expected, task_spec(TASK)).to_dict()
    fields = {k:expected[k] for k in read(PARENT) if k not in
              ("output_root","device","save_validation_predictions","save_test_predictions","num_workers","monitor_enabled")}
    fields.update(task=TASK, input_type="all_sp_c", target_type="all", penetration=case["observation_key"],
                  dataset_id=case["dataset_id"], run_id=job["run_id"], calendar_sha256=info["calendar_sha"],
                  normalization_sha256=info["normalization_sha"], schedule_sha256=info["schedule_sha"],
                  input_channels=6, output_channels=4, n_his=info["history"], output_steps=1,
                  physical_definition_version=info["version"], definition_sha256=info["definition_sha"])
    check_fields(cfg, fields, role)
    if job["train"] or role in OLD:
        check_fields(cfg,dict(result_rel=job["result_rel"],monitor_enabled=True,
                     data_root=str(Path(expected["data_root"]).relative_to(dr.data_root())),
                     sampling_root=str(Path(expected["sampling_root"]).relative_to(dr.data_root()))),root)
    calendar = {s:data.digest(np.repeat([info["calendar"][d]["arranged_rest"] for d in info["days"][s]],
                                         info["windows"]).astype(np.int64)) for s in ("train","validation")}
    check_fields(cfg["day_type_sha256"], calendar, role)
    missing = set(spec) - set(cfg["model_config"])
    require(missing == ({"functional_routing", "road_class_ffn_fusion"} if role in OLD else set())
            and set(cfg["model_config"]) <= set(spec), (role, missing, set(cfg["model_config"])-set(spec)))
    check_fields(spec, cfg["model_config"], role)
    check_fields(cfg, dict(schedule_seed=42, monitor_enabled=True, observation_mode=spec["observation_mode"],
                           forecast_horizon=0, save_validation_predictions=True, save_test_predictions=True), role)
    trainer.assert_model_checkpoint_matches({"config":cfg}, spec)
    if role in PRIORS:
        require(cfg["observation_mode"] == cfg["model_config"]["observation_mode"] == "prior",
                "prior identity missing")
    graph = verified_graph(Path(expected["graph_path"]), info)
    state = None
    for which in selection["hashes"]:
        path = root/BEST[which]
        ck = load_checkpoint(path, map_location="cpu")
        check_fields(ck["config"], fields, f"{role} checkpoint")
        require(ck["config"]["model_config"] == cfg["model_config"], "checkpoint spec differs")
        check_fields(ck["config"]["day_type_sha256"], calendar, role)
        for key in ("high703", "flow_specialist", "reconstruction"):
            require(ck["config"].get(key) == cfg.get(key), key)
        for obj in (ck["config"], ck["config"]["model_config"], cfg):
            for key, default in (("count_projection","E"),("projection_weights","dynamic"),
                                 ("functional_routing","none"),("road_class_ffn_fusion","none"),
                                 ("observation_mode", "prior" if role in PRIORS else "full")):
                require(obj.get(key, default) == default, (role, key, obj.get(key)))
        trainer.assert_model_checkpoint_matches(ck, spec)
        trainer.assert_conservation_checkpoint(ck, expected, normalization_sha256=info["normalization_sha"])
        winner = selection["winners"][which]
        check_fields(ck, dict(task=TASK, penetration_rate=case["observation_key"], graph_sha256=info["graph_sha"],
                     seed=case["model_seed"], model_seed=case["model_seed"], data_file_sha256=info["train_sha"],
                     train_sampling_seed=case["train_sampling_seed"], evaluation_sampling_seeds=case["validation_sampling_seeds"],
                     selection_rule="best_by_inflow" if which == "I" else "best_by_loss"), role)
        require(ck["model_parameter_count"] == 699464 and
                ck["epoch"] == winner["index"]+selection["origin"]
                and ck.get("epoch_index", winner["index"]) == winner["index"]
                and ck.get("epoch_no", winner["number"]) == winner["number"]
                and abs(ck["selection_metric_value"]-winner["value"]) <= 1e-9, f"{role} {which} winner")
        weights = ck["model_state_dict"]
        restore_model(role, spec, graph, info, weights)
        if which == "I":
            state = weights
        elif winner["index"] == selection["winners"]["I"]["index"]:
            require(all(torch.equal(v, weights[k]) for k,v in state.items()),
                    f"{role} weights differ for same-epoch winners")
    last = load_checkpoint(root/"last_checkpoint.pt", map_location="cpu")
    restore_model(role, spec, graph, info, last["model_state_dict"])
    return dict(role=role, job=job, receipt=receipt, spec=spec, selection=selection, resolved=fields,
                initialization=provenance, prior_test_artifacts=(root/"test_metrics.json").is_file(),
                adapter="native-v1",
                inferred_inert_fields=sorted(set(spec)-set(cfg["model_config"])),
                checkpoint=primary, fit_id=info["fit_id"]), state


def verify_published(plan, case, info, role, receipt):
    """Apply the next batch's read-only reuse path to the actual CPU2 archive."""
    sealed = read(product(plan,"seal")/case["key"]/(role+".json"))
    job = dict(case["jobs"][role], train=False, checkpoint_pin=sealed["checkpoint"],
               receipt_pin=receipt["sha256"])
    reuse = dict(case, jobs={**case["jobs"], role:job})
    actual, _ = qualify(reuse, info, role)
    require(actual["receipt"] == receipt, f"published receipt mismatch {role}")
    check_fields(actual, {k:v for k,v in sealed.items()
                  if k not in ("job","receipt","prior_test_artifacts","weights")}, role)


def finish(plan, case, info, role, *, publish=False):
    from MSTT.train import _mstt_contract
    from MSTT.run_contract import assess_run
    from .transfer import accepted
    job = case["jobs"][role]
    require(role in NEW and job["train"], job)
    cfg = configuration(case, info, role)
    token = native_scope(cfg, plan, "publish" if publish else "finish")
    try:
        frozen = accepted(plan, case, role)
        root = work(job)
        final = rt.official_result(job["result_rel"])
        if not publish:
            require(not final.exists(), final)
            check_native_result(root, cfg)
            require(sha(root/"selection.json") == sha(frozen/"selection.json"), "snapshot mismatch")
            if assess_run(root)["phase"] != "complete":
                trainer.finalize_run(root, device="cuda:0")
            _mstt_contract(root)
            return
        _mstt_contract(root if root.exists() else final)
        rt.publish_result(job["run_id"], job["result_rel"], contract=_mstt_contract, cleanup=False)
        receipt = rt.read_publish_status(job["run_id"])["training_archive"]
        verify_published(plan, case, info, role, receipt)
        return receipt
    finally:
        reset_scope(token)


def training_reference(run):
    """Reject initialization differences before the first update, then check each permutation."""
    from .transfer import initial_state
    plan = read(control()/"plan.json")
    case = next(c for c in plan["cases"].values() if c["dataset_id"] == run.config["dataset_id"])
    src = dr.output_root()/case["jobs"]["R"]["result_rel"]
    initial_state(src,run.run_dir)
    rows = read(src/"training_history.json")
    return [{k:r[k] for k in ("epoch","train_batches","order_sha256","learning_rate")} for r in rows]


@torch.no_grad()
def check_first_batch(run, model, batch, outputs, parts, loss):
    tag = run.config["reconstruction"]
    plan = read(control()/"plan.json")
    case = next(c for c in plan["cases"].values() if c["dataset_id"] == run.config["dataset_id"])
    info = read(product(plan,"validation")/case["key"]/"data.json")
    role = tag["role"]
    scope = torch.as_tensor(mask(info, role), device=run.device)
    require(role in NEW and int(scope.sum()) == 703 and tag["indices"] == scope.nonzero().flatten().tolist(),
            "role indices")
    size = len(batch["x"])
    require(size == 16 and torch.equal(batch["target_slot"], batch["window_start_slot"]+11)
            and tuple(batch["x"].shape) == (size, 12, 1406, 6), "time geometry")
    denominator = size*703*4
    evidence = {}
    for key, part in (("final_pred", "supervised_mae"), ("raw_pred", "raw_mae")):
        error = (run.criterion.denormalize(outputs[key]) - batch["y_raw"]).abs()
        expected = float(error[..., scope, :].double().sum()/denominator)
        observed = float(parts[part])
        require(abs(observed-expected) < 2e-5, (part,observed,expected))
        evidence[part] = dict(expected=expected, observed=observed, outside=float(error[..., ~scope, :].mean()))
    require(abs(float(loss)-evidence["supervised_mae"]["expected"]-.5*evidence["raw_mae"]["expected"]) < 2e-5,
            "joint prior objective")
    buffer = model.embedding.mask_last_value
    require(buffer.shape == (1,1,1,32) and buffer.dtype == torch.float32 and not bool(buffer.any()), "Value32")
    ar.record(run.run_dir/"first_batch.json", dict(role=role, objective=float(loss), parts=evidence,
              denominator=denominator, samples=batch["sample_index"].tolist(), slots=batch["target_slot"].tolist(),
              indices=tag["indices"], mask=data.digest(buffer.cpu().numpy()), tolerance=2e-5))
