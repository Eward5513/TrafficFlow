"""Separate validation fit/replay and test consumers of frozen native H1 predictions."""
from __future__ import annotations

import io

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from MSTT import forecast_layer as layer, run_contract as contract
from MSTT.data import base_h1 as h1
from MSTT.forecast_report import CHANNELS
from MSTT.reconstruction.calibration import direct
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import PARENT, TASK, check_fields, immutable
from MSTT.time_tables import shapes

AXES = ("sample_index", "day_index", "day_type", "window_start_slot", "history_end_slot", "target_slot")
POINTS = {"validation": 1552224, "test": 1940280}
TOL = 2e-5


def verify_model(plan, job, receipt):
    """Check training evidence without decoding either split of predictions."""
    from MSTT.trainer import assert_model_checkpoint_matches, model_config
    from MSTT.config import task_spec
    root = ar.verify(receipt)
    require(root == dr.output_root()/job["result_rel"], job["key"])
    require(layer.read_receipt(receipt)["identity"] == delivery.training_info(root), root)
    cfg = read(root/"resolved_config.json")
    actual = layer.config_for(plan, job)
    fixed = set(read(PARENT)) - {"output_root"}
    fixed.update(("batch_id", "forecast_code", "forecast_data", "dataset_id", "observation_keys",
                  "schedule_sha256", "normalization_sha256", "physical_definition_version", "schedule_seed",
                  "fit_sampling_seed", "identity_init_seed", "observation_mode", "monitor_level", "run_id",
                  "result_rel", "road_class_routing_enabled", "joint_obs_lower_bound", *h1.MODE))
    check_fields(cfg, {k: actual[k] for k in fixed}, root)
    check_fields(cfg, dict(task=TASK, penetration=job["observation_key"], forecast_sample_counts=h1.COUNTS,
                          smoke=False, input_channels=6, output_channels=4), root)
    require("reconstruction" not in cfg and cfg.get("forecast_supervision") == actual.get("forecast_supervision")
            and read(root/"config_diff_vs_reference.json")["reference_sha256"] == plan["parent"], root)
    info = h1.manifest(cfg["forecast_data"])
    meta = read(root/"run_metadata.json")
    check_fields(meta, dict(status="completed", sample_counts=h1.COUNTS, epochs_in_history=100,
                 run_id=job["run_id"], model_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=h1.SEEDS,
                 data_file_sha256=identifier(cfg["forecast_data"]), state_normalization_sha256=info["normalization_sha"]), root)
    ok, detail = contract.monitoring_ok(root, cfg, job["run_id"])
    require(ok, detail)
    mask = plan["masks"][job["role"]]
    roads = len(mask["indices"])
    init = read(root/"forecast_init.json")
    check_fields(init, dict(parameter_count=699464, supervised_roads=roads, from_scratch=True,
                            run_id=job["run_id"], train_data=identifier(cfg["forecast_data"]),
                            identity_init_seed=42, model_seed=42), root)
    if job["train"]:
        check_fields(meta, h1.completion_metadata(cfg), root)
        check_fields(init, dict(forward_roads=1406, supervision=mask), root)
        check_fields(read(root/"forecast_owner.json"), dict(plan=identifier(plan), job=job), root)
    step = read(root/"time_first_step.json")
    check_fields(step, dict(run_id=job["run_id"], optimizer_step_completed=True, time_layout="tod_jointhour",
                 calendar_sha256=info["calendar_sha"], day_type_sha256=info["day_type_sha256"],
                 data_file_sha256=identifier(cfg["forecast_data"])), root)
    require(step["gpu_uuid"] == step["cuda_visible_devices"] and step["gpu_uuid"].startswith("GPU-"), root)
    for k, shape in shapes("tod_jointhour").items():
        entry = step["tables"][k]
        require(tuple(entry["shape"]) == shape and entry["requires_grad"] and entry["max_abs_update"] > 0, k)
    first = read(root/"first_batch.json")
    require(first["sampling_seed"] == 42 and len(first["records"]) == 16, root)
    for sample in first["records"]:
        day, start = divmod(sample["sample_index"], 276)
        date = h1.DAYS["train"][day]
        slots = list(range(start, start+12))
        rest = info["calendar"][date]["arranged_rest"]
        check_fields(sample, dict(history=slots, date=date, target=start+12, day_type=rest,
                                  jointhour=[rest*24+i//12 for i in slots]), root)
    history = contract.history_rows(root)
    require(len(history) == 100 and contract.continuous(history), root)
    for row in history:
        check_fields(row, dict(train_batches=345, train_samples=5520, train_inflow_count=5520*roads,
                               selection_value=row["val_inflow_mae"]), root)
        require(len(row["order_sha256"]) == 64 and np.isfinite(row["grad_norm_max"])
                and abs(row["val_objective_loss"]-row["val_objective_final"]-.5*row["val_objective_raw"]) < TOL,
                (job["key"], row["epoch"]))
        h1.check_validation({str(s): {k: row[f"validation_seed_{s}_{k}"] for k in
                             ("inflow_mae", "objective_loss", "sample_count")} for s in h1.SEEDS}, row)
        if job["train"]:
            require(all(row[f"validation_seed_{s}_supervised_inflow_count"] == 1104*roads for s in h1.SEEDS), root)
    selected = read(root/"forecast_selection.json")
    check_fields(selected, dict(run_id=job["run_id"], forecast_sha256=identifier(cfg["forecast_data"])), root)
    if job["train"]:
        from MSTT.reconstruction.checkpoints import recovery_record
        check_fields(selected, dict(supervision_sha256=identifier(mask),
                                    recovery=recovery_record(root, cfg, history)), root)
    for name, field, rule in ((contract.BEST, "selection_value", "best_by_inflow"),
                              (contract.LOSS, "val_objective_loss", "best_by_loss")):
        row = min(history, key=lambda x: (x[field], x["epoch"]))
        winner = contract._torch_load(root/name)
        h1.check_checkpoint(winner, cfg)
        assert_model_checkpoint_matches(winner, model_config(actual, task_spec(TASK)).to_dict())
        check_fields(winner, dict(epoch=row["epoch"], selection_rule=rule, selection_metric_value=row[field],
                                  graph_sha256=info["graph_sha"]), name)
        require(identifier(winner["history"]) == identifier(history[:row["epoch"]+1]), name)
        check_fields(selected[name], dict(epoch=row["epoch"], value=row[field], sha256=sha(root/name)), name)
    main = selected[contract.BEST]
    if not job["train"]:
        require([main["epoch"]+1, main["sha256"]] == plan["pins"][job["frequency"]], root)
    return dict(job=job, receipt=receipt, batch=cfg["batch_id"], code=cfg["forecast_code"],
                metadata_target_mode=meta["target_mode"], resolved_target_mode=cfg["target_mode"],
                data=cfg["forecast_data"], mask=mask, selection=selected,
                initialization=identifier(init["parameters"]), order=identifier([r["order_sha256"] for r in history]),
                history=sha(root/"training_history.json"), first=identifier(first), gpu=step["gpu_uuid"],
                train_points=5520*roads, epochs=len(history), config=sha(root/"resolved_config.json"),
                monitoring=sha(root/"monitoring/summary.json"))


def model_record(plan, key):
    proof = read(layer.control(plan["batch"])/"models"/(key+".json"))
    require(proof["plan"] == identifier(plan), key)
    path = layer.work(plan["batch"])/"models"/key/"review.json"
    require(sha(path) == proof["sha256"], path)
    result = read(path)
    require(result["job"] == plan["jobs"][key], key)
    return result


def metrics(pred, truth):
    diff = pred - truth
    err = diff[..., 0]
    target = np.abs(truth[..., 0]).sum(dtype=np.float64)
    return dict(points=err.size, zero=int(np.count_nonzero(truth[..., 0] == 0)),
                inflow_rmse=float(np.sqrt(np.square(err).mean())),
                inflow_wape=float(100*np.abs(err).sum()/target) if target else None,
                **{name+"_mae": float(np.abs(diff[..., i]).mean()) for i, name in enumerate(CHANNELS)})


def residual(pred):
    r = np.abs(pred[..., 3]-pred[..., 2]-pred[..., 0]+pred[..., 1])
    require(np.isfinite(r).all(), "non-finite projection")
    return dict(mean=float(r.mean()), maximum=float(r.max()))


def read_prediction(path, identity, axes, truth, scaler, mask, native):
    check_fields(read(path.with_suffix(".identity.json")), identity, path)
    with np.load(path, allow_pickle=False) as z:
        require(all(np.array_equal(z[k], v) for k, v in axes.items()), f"misaligned axis {path}")
        y, pred, raw = z["y_raw"], z["pred_raw"], z["raw_pred_physical"]
        require(pred.shape == raw.shape == y.shape == truth.shape and np.array_equal(y, truth)
                and all(a.dtype == np.float32 and np.isfinite(a).all() for a in (y, pred, raw)), path)
        mean, std = np.asarray(scaler, np.float32)
        decoded = z["y_pred_normalized"]*std + mean
        require(np.allclose(decoded, pred, rtol=1e-6, atol=1e-5), path)
    pred = pred[:, 0].astype(np.float64)
    y = y[:, 0].astype(np.float64)
    ix = mask["indices"]
    scored = metrics(pred[:, ix], y[:, ix])
    require(scored["points"] == identity["sample_count"]*len(ix)
            and native["sample_count"] == identity["sample_count"], path)
    if "supervision_sha256" in identity:
        require(native["supervised_inflow_count"] == scored["points"], path)
    scored["objective_loss"] = float(np.abs(pred[:, ix]-y[:, ix]).mean()
                                     + .5*np.abs(raw[:, 0][:, ix]-y[:, ix]).mean())
    gaps = {k: abs(v-native[k]) for k, v in scored.items() if k not in ("points", "zero") and v is not None}
    require(all(v < TOL for v in gaps.values()), (path, gaps))
    return pred, dict(identity=identity, responsibility=scored, native_gaps=gaps, full=metrics(pred, y),
                      residual=residual(pred), target_max_gap=float(np.max(np.abs(truth[:, 0]-y))),
                      normalized_max_gap=float(np.max(np.abs(decoded-pred[:, None]))),
                      missing=0, duplicate=0, misaligned=0, nonfinite=0, sha256=sha(path))


def load_panel(plan, dataset, split):
    """Build aligned arrays for exactly one split. No combined-split report is an input."""
    require(split in POINTS, split)
    if split == "test":
        certified(plan, dataset)
    case = plan["cases"][dataset]
    gate = layer.gate(plan, dataset)
    info = h1.manifest(gate["binding"])
    require(identifier(info["edges"]) == plan["masks"]["T"]["edge_ids_sha256"], dataset)
    model = {r: model_record(plan, key) for r, key in case["roles"].items()}
    axes = {}
    predictions, reviews = {}, {}
    truth = None
    for seed in h1.SEEDS:
        days = [h1.read_day(h1.root(layer.VERSION), info, row) for row in info["rows"]
                if row["split"] == split and row["seed"] == seed]
        values = {k: np.concatenate([d[k] for d in days]) for k in (*AXES, "y_raw")}
        y = values.pop("y_raw")
        require(y.shape == (h1.COUNTS[split], 1, 1406, 4) and np.isfinite(y).all()
                and np.array_equal(values["sample_index"], np.arange(h1.COUNTS[split]))
                and (values["target_slot"]-values["history_end_slot"] == 1).all(), (dataset, split, seed))
        if truth is None:
            axes, truth = values, y
        require(np.array_equal(y, truth) and all(np.array_equal(values[k], axes[k]) for k in axes), seed)
    for role, record in model.items():
        name = record["job"]["key"]
        root = dr.output_root()/record["job"]["result_rel"]
        selection = record["selection"]
        require(read(root/"forecast_selection.json") == selection and record["data"] == gate["binding"]
                and record["mask"] == plan["masks"][role] and sha(root/contract.BEST) == selection[contract.BEST]["sha256"],
                name)
        files = layer.read_receipt(record["receipt"])["files"]
        def verified(rel):
            path = root/rel
            require(files[rel] == dict(bytes=path.stat().st_size, sha256=sha(path)), path)
            return path
        report = read(verified(split+"_sampling_metrics.json"))
        check_fields(report, dict(sampling_seeds=h1.SEEDS, std_ddof=1), name)
        require(set(report["per_seed"]) == set(map(str, h1.SEEDS)), name)
        history = read(verified("training_history.json"))
        winner = history[selection[contract.BEST]["epoch"]]
        predictions[role], reviews[role] = [], []
        for seed in h1.SEEDS:
            identity = dict(run_id=record["job"]["run_id"], checkpoint_sha256=selection[contract.BEST]["sha256"],
                            checkpoint_role="inflow", split=split, seed=seed, sample_count=h1.COUNTS[split],
                            forecast_sha256=identifier(record["data"]))
            if record["job"]["train"]:
                identity.update(supervision_sha256=identifier(record["mask"]), dataset_id=dataset,
                                observation_key=case["observation_key"], role=role)
            prefix = f"predictions/seed_{seed}/{split}"
            verified(prefix+".identity.json")
            native = report["per_seed"][str(seed)]
            pred, qc = read_prediction(verified(prefix+".npz"), identity, axes, truth,
                                       info["target_scaler"], record["mask"], native)
            if split == "validation":
                for metric in ("inflow_mae", "objective_loss"):
                    require(abs(native[metric]-winner[f"validation_seed_{seed}_{metric}"]) < TOL, (name, seed, metric))
            predictions[role].append(pred)
            reviews[role].append(qc)
        vals = [report["per_seed"][str(s)]["inflow_mae"] for s in h1.SEEDS]
        require(abs(np.mean(vals)-report["mean"]["inflow_mae"]) < 1e-12
                and abs(np.std(vals, ddof=1)-report["std"]["inflow_mae"]) < 1e-12, name)
    axes.update(date=np.repeat(h1.DAYS[split], 276), edge_ids=np.array(info["edges"]))
    provenance = dict(dataset=dataset, split=split, seeds=h1.SEEDS, data=case["binding"], groups=plan["group_sha"],
                      weights={r: v["selection"][contract.BEST] for r, v in model.items()},
                      predictions={r: [q["sha256"] for q in rows] for r, rows in reviews.items()},
                      axes={k: digest(v) for k, v in axes.items()}, truth=digest(truth))
    return predictions, truth[:, 0].astype(np.float64), axes, reviews, provenance


def fit_validation(predictions, truth, masks, provenance):
    require(provenance["split"] == "validation" and truth.shape == (1104, 1406, 4), "validation only")
    fits = {}
    for role in "HL":
        ix = masks[role]["indices"]
        t, m = (np.stack([v[:, ix, 0] for v in predictions[r]]) for r in ("T", role))
        result = direct(truth[:, ix, 0]-t, m-t)
        require(result["count"] == 3880560, role)
        result["boundary"] = result["weight"] in (0., 1.)
        fits[role] = result
    return dict(inputs=provenance, fits=fits)


def save_prediction(path, **arrays):
    if not path.exists():
        stream = io.BytesIO()
        np.savez(stream, **arrays)
        ar.atomic(path, stream.getvalue())
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == set(arrays) and all(np.array_equal(z[k], v) for k, v in arrays.items()), path)
    return sha(path)


def comparison(t, p, y):
    baseline, fused = metrics(t, y), metrics(p, y)
    delta = baseline["inflow_mae"] - fused["inflow_mae"]
    return dict(T=baseline, P=fused, delta=delta,
                percent=100*delta/baseline["inflow_mae"] if baseline["inflow_mae"] else None)


def evaluate(folder, panel, lock, masks, review_paths):
    predictions, truth, axes, reviews, provenance = panel
    split = provenance["split"]
    rows = []
    for i, seed in enumerate(h1.SEEDS):
        t = predictions["T"][i]
        p = np.empty_like(t)
        halves = {}
        for role in "HL":
            ix = masks[role]["indices"]
            a = lock["fits"][role]["weight"]
            require(0 <= a <= 1, role)
            u, v = t[:, ix], predictions[role][i][:, ix]
            direction = v-u
            p[:, ix] = v if a == 1 else u + a*direction
            endpoint_gap = float(np.max(np.abs(u+direction-v)))
            require(np.array_equal(u+0*direction, u) and endpoint_gap < 1e-12
                    and (a != 0 or np.array_equal(p[:, ix], u)) and (a != 1 or np.array_equal(p[:, ix], v)),
                    (role, seed, "endpoint"))
            half = comparison(u, p[:, ix], truth[:, ix])
            half.update(expert=reviews[role][i]["responsibility"], contribution=half["delta"]/2,
                        endpoints_match=True, endpoint_roundoff=endpoint_gap, alpha=a)
            require(half["T"]["points"] == POINTS[split]//2, role)
            halves[role] = half
        row = comparison(t, p, truth)
        require(row["T"]["points"] == POINTS[split] and
                abs(row["delta"]-sum(h["contribution"] for h in halves.values())) < 1e-12,
                (provenance["dataset"], split, seed))
        dates = {}
        for date in h1.DAYS[split]:
            select = axes["date"] == date
            require(select.sum() == 276, date)
            dates[date] = comparison(t[select], p[select], truth[select])["delta"]
        res = residual(p)
        require(res["maximum"] <= max(reviews[r][i]["residual"]["maximum"] for r in "THL")+1e-10,
                "fusion increased maximum conservation residual")
        checksum = save_prediction(folder/f"seed_{seed}.npz", **axes, dataset_id=provenance["dataset"],
                                   split=split, sampling_seed=seed, channels=np.array(CHANNELS),
                                   lock_sha256=identifier(lock), pred_raw=p[:, None], y_raw=truth[:, None])
        rows.append(dict(**row, seed=seed, daily=dates, halves=halves, residual=res, prediction=checksum))
    if split == "validation":
        for role, fit in lock["fits"].items():
            replay = np.mean([r["halves"][role]["P"]["inflow_mae"] for r in rows])
            require(abs(replay-fit["objective"]) < 1e-10, role)
    immutable(folder/"scores.json", dict(inputs=provenance, rows=rows, lock=identifier(lock)))
    for role, review in reviews.items():
        immutable(review_paths[role]/(split+".json"), review)
    return rows


def validation(plan, dataset):
    batch = plan["batch"]
    case = plan["cases"][dataset]
    folder = layer.work(batch)/"joint"/dataset
    root = layer.control(batch)
    path, opening = folder/"coefficients.json", root/"opening"/(dataset+".json")
    require(not opening.exists() and not (folder/"test").exists(), "validation already sealed")
    panel = load_panel(plan, dataset, "validation")
    if not path.exists():
        require(not (root/"locks"/(dataset+".json")).exists(), "missing frozen coefficient file")
        immutable(path, fit_validation(panel[0], panel[1], plan["masks"], panel[-1]))
    lock = read(path)
    require(lock["inputs"] == panel[-1], "validation inputs changed")
    immutable(root/"locks"/(dataset+".json"), dict(sha256=sha(path), plan=identifier(plan)))
    immutable(folder/"masks.json", plan["masks"])
    # Reopen the five validation draws from their registered paths for independent replay.
    del panel
    replay = load_panel(plan, dataset, "validation")
    require(replay[-1] == lock["inputs"], "changed validation predictions")
    paths = {r: layer.work(batch)/"models"/key for r, key in case["roles"].items()}
    evaluate(folder/"validation", replay, lock, plan["masks"], paths)
    manifest = ar.snapshot(folder/"validation")
    proof = dict(plan=identifier(plan), dataset=dataset, validation=manifest, masks=sha(folder/"masks.json"),
                 coefficients=sha(path), inputs=identifier(lock["inputs"]), code=idx.head())
    immutable(folder/"replay.json", proof)
    require(manifest == ar.snapshot(folder/"validation"), "validation replay changed")
    layer.event(plan, "validation", dataset, scope=f"验证五采样回放通过，系数封存 {sha(path)}")
    immutable(opening, dict(proof=sha(folder/"replay.json"), plan=identifier(plan)))


def certified(plan, dataset):
    batch = plan["batch"]
    root = layer.control(batch)
    folder = layer.work(batch)/"joint"/dataset
    opening = read(root/"opening"/(dataset+".json"))
    check_fields(opening, dict(proof=sha(folder/"replay.json"), plan=identifier(plan)), dataset)
    proof = read(folder/"replay.json")
    path = folder/"coefficients.json"
    locked = read(root/"locks"/(dataset+".json"))
    check_fields(locked, dict(sha256=sha(path), plan=identifier(plan)), path)
    lock = read(path)
    check_fields(proof, dict(coefficients=sha(path), plan=identifier(plan), dataset=dataset,
                 validation=ar.snapshot(folder/"validation"), masks=sha(folder/"masks.json"),
                 inputs=identifier(lock["inputs"])), "opening")
    require(read(folder/"masks.json") == plan["masks"] and lock["inputs"]["split"] == "validation", dataset)
    return lock


def test(plan, dataset):
    lock = certified(plan, dataset)
    batch = plan["batch"]
    folder = layer.work(batch)/"joint"/dataset
    paths = {r: layer.work(batch)/"models"/key for r, key in plan["cases"][dataset]["roles"].items()}
    panel = load_panel(plan, dataset, "test")
    check_fields(panel[-1], {k: lock["inputs"][k] for k in ("dataset", "weights", "data", "groups", "seeds")},
                 "test sources")
    rows = evaluate(folder/"test", panel, lock, plan["masks"], paths)
    require(len(rows) == 5, dataset)
    result = ar.snapshot(folder/"test")
    immutable(folder/"test_manifest.json", result)
    require(ar.snapshot(folder/"test") == result, dataset)
    layer.event(plan, "test", dataset, scope="测试五采样对账、逐日和半区贡献核验通过，系数沿用验证封存")
    return dict(test=identifier(result), lock=identifier(lock))


def single(plan, key):
    record = model_record(plan, key)
    job = record["job"]
    batch = plan["batch"]
    source = layer.work(batch)/"models"/key
    status = contract.assess_run(ar.verify(record["receipt"]))
    require(status["phase"] == "complete", status)
    immutable(source/"native.json", status["stages"])
    for split in POINTS:
        qc = read(source/(split+".json"))
        require([v["identity"]["seed"] for v in qc] == h1.SEEDS
                and all(v["identity"]["split"] == split for v in qc), key)
    origin = "本批新训" if job["train"] else "只读复用 "+record["batch"]
    item = delivery.deliver(source, layer.destination(plan), batch=batch, generation=plan["generation"],
                            module=layer.MODULE+"_native", runs=[job["result_rel"]], reports=[],
                            scope=f"{key} · {origin} · {job['run_id']} · {layer.VERSION} · AllSpC2All · "
                                  "model/init/train/schedule/fit=42 · 验证测试各 42–46 · 主副轮和责任区对账通过")
    return item["archive"]
