"""Pin the source tree, historical assignments and the four new training leaves before dispatch."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from MSTT import forecast_layer as layer, run_timee_forecast as native
from MSTT.config import task_spec, overlay_args, load_config
from MSTT.data import base_h1 as h1, four_h1 as paired
from MSTT.reconstruction import bundle, protocol as rp
from MSTT.reconstruction.protocol import check_fields, immutable

MODULE = "mstt_four_h1"
P_BATCH = "h1l1_261227T1134_9f3e9fa"
P_SHA = "055ba1f8307fada6739c0f52a9e82800be653685c89ec01f50e6d8583f938ed7"
KEY = "p5_p15"


def control(batch):
    return ar.safe(rt.scheduler_dir(MODULE), rt.validate_task_id(batch))


def work(batch):
    return rt.task_dir("four_"+batch)


def marker(plan, job, name):
    return control(plan["batch"])/name/(job["frequency"]+".json")


def environment(batch):
    cpu = ar.cpu_root()
    os.environ.update(TRAFFICFLOW_BATCH_ID=batch, TRAFFICFLOW_DATA_ROOT=str(cpu))
    fields = native.location(batch)
    require(dr.output_root() == dr.data_root() == cpu and os.access(cpu, os.W_OK)
            and os.access(dr.xuancheng26_training_3s_root(), os.W_OK)
            and work(batch).is_relative_to(cpu) and dr.code_root() == Path.cwd() and not sys.flags.optimize,
            "GPU4 roots or interpreter")
    rt.begin_task("four_"+batch)
    upstream = rp.CONFIG.parent/"reconstruction"
    fields.update(python=sys.executable, protocol=paired.MODE, version="v1_four_"+batch,
                  reconstruction_source=identifier({p.name:sha(p) for p in upstream.glob("*.py")}),
                  history_sha256=sha(rp.CONFIG/"reconstruction_history.json"),
                  inference_sha256=bundle.inference_id(), task=paired.TASK, experiment=paired.EXPERIMENT,
                  physical=dr.PHYSICAL_DEFINITION_VERSION, hard_limit=4, sharing="stable, budgeted, idle first")
    return fields


def member(receipt, name):
    path = ar.safe(dr.output_root()/receipt["path"], name)
    expected = layer.read_receipt(receipt)["files"][name]
    require(dict(bytes=path.stat().st_size, sha256=sha(path)) == expected, path)
    return path


def previous(index):
    path = ar.RESULTS/"audits"/layer.MODULE/P_BATCH/"products/report/all/v1"
    marker = ar.REGISTRY/"objects"/identifier(str(path))/"verified.json"
    require(any(P_BATCH in line and str(marker) in line and str(path) in line for line in index.splitlines()), path)
    p = dict(path=str(path), receipt=str(marker), sha256=P_SHA)
    details = layer.read_receipt(p)
    p.update(files=len(details["files"]), bytes=sum(v["bytes"] for v in details["files"].values()))
    a = layer.indexed_receipt(index, ar.RESULTS/"audits"/native.MODULE/layer.SOURCE/"products/report/all/v1")
    return a, p


def make(batch, fields, devices):
    up = rp.build_plan(argparse.Namespace(batch=batch, config=rp.CONFIG/"reconstruction.json", variants=["four"],
                        frequency=None, reuse=rp.CONFIG/"reconstruction_history.json", train_roles=[]))
    require(up["counts"]["train"] == 0 and up["counts"]["reuse"] == 16
            and up["config"]["frequencies"] == list(h1.FREQUENCIES) and up["config"]["observation_key"] == KEY
            and all(not job["train"] and job["receipt_pin"] and job["checkpoint_pin"]
                    for case in up["cases"].values() for job in case["jobs"].values()), "history only")
    for s in ("seal", "validation", "test"):
        require(not rp.product(up, s).exists(), "upstream generation collision")
    require(not (rp.control(batch)/"plan.json").exists(), "batch already belongs to a reconstruction queue")
    index = (dr.code_root()/idx.INDEX).read_text(encoding="utf-8")
    a, p = previous(index)
    old = layer.read_receipt(a)["identity"]["runs"]
    fusion = layer.read_receipt(p)["identity"]["runs"]
    spec = task_spec(paired.TASK)
    require(spec.baseline_leaf == "in_all__out_all", spec)
    jobs = {}
    for case in up["cases"].values():
        ds, f = case["dataset_id"], case["frequency"]
        exp = dr.experiment_dir(ar.RESULTS, ds, fields["physical"], "MSTT", "all_sp_c", "all", KEY, h1.EXPERIMENT)
        base = layer.indexed_receipt(index, dr.audit_generation_dir(exp, "base_h1_data", layer.SOURCE, "v1"))
        binding = layer.read_receipt(base)["identity"]
        check_fields(binding, dict(version=layer.VERSION, dataset_id=ds), base)
        info = h1.manifest(binding)
        check_fields(info, dict(batch=layer.SOURCE, code=layer.SOURCE_CODE, frequency=f, fit_seed=42, schedule_seed=42,
                     observation_key=KEY, bin_seconds=300, outputs=list(paired.CHANNELS)), ds)
        rel_a = rp.relative(case, h1.EXPERIMENT, layer.SOURCE+"_"+f, "training")
        direct = layer.indexed_receipt(index, rel_a)
        for group in (old, fusion):
            check_fields(group[rel_a], {k:direct[k] for k in ("receipt","sha256")}, ds)
        refs = {r:rp.relative(case, h1.EXPERIMENTS[r], P_BATCH+"_"+KEY+"_"+f+"_"+r, "training") for r in "HL"}
        require(all(rel in fusion for rel in refs.values()), ds)
        coeff = member(p, ds+"/coefficients.json")
        check_fields(read(coeff)["inputs"], dict(data=binding, dataset=ds, split="validation", seeds=h1.SEEDS), ds)
        # Native peaks include the 16-sample update, 32-sample validation and full monitoring.
        meta = read(member(direct, "run_metadata.json"))
        cfg = read(member(direct, "resolved_config.json"))
        check_fields(cfg, dict(batch_size=16, eval_batch_size=32, d_model=96, num_nodes=1406, input_window=12,
                     ffn_hidden_dim=176, num_heads=4, amp="none", monitor_level=4, forecast_data=binding), ds)
        check_fields(meta, dict(status="completed", epochs_in_history=100, sample_counts=h1.COUNTS), ds)
        peak = max([meta["peak_gpu_memory_reserved_mb"]] +
                   [r["peak_gpu_memory_reserved_mb"] for r in read(member(direct, "training_history.json"))])
        require(0 < meta["peak_gpu_memory_allocated_mb"] <= peak, ds)
        run = rt.validate_task_id(batch+"_"+f)
        experiment = dr.experiment_dir(ar.RESULTS, ds, fields["physical"], "MSTT", spec.input_type,
                                       spec.target_type, KEY, paired.EXPERIMENT)
        rel = experiment/"training"/"seed_42"/run
        dest = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), spec.input_type,
                      spec.target_type, KEY, 42, dataset_id=ds, model_name="MSTT",
                      experiment_id=paired.EXPERIMENT, run_id=run, result_rel=rel)
        require(dest == dr.output_root()/rel, "training layout")
        check_fields(dr.parse_canonical_run(dest), dict(dataset_id=ds, physical_definition_version=fields["physical"],
                     model_name="MSTT", input_type="all", target_type="all", model_seed="42", layout="training",
                     experiment_id=paired.EXPERIMENT, observation_key=KEY, run_id=run), dest)
        require(not any(d.exists() for d in dr.training_candidates(dest)) and not rt.task_dir(run).exists()
                and not rt.read_publish_status(run) and not paired.root(fields["version"], ds).exists(), run)
        jobs[f] = dict(frequency=f, dataset_id=ds, case=case["key"], observation_key=KEY, run_id=run,
                       result_rel=str(dest.relative_to(dr.output_root())), role="B", base=base, binding=binding,
                       A=direct, P_experts=refs, coefficients=sha(coeff), device=meta["gpu_name"], reserved=peak)
    return dict(**fields, jobs=jobs, upstream=up, code=idx.head(), created=idx.timestamp(), devices=devices,
                A=a, P=p, controls=[layer.SOURCE,P_BATCH], generation="v1", schedule_seed=42, fit_seed=42,
                train_sampling_seed=42, model_seed=42, identity_init_seed=42, evaluation=h1.SEEDS,
                calibration="training SX/SY, validation 5 x 4 x 277, separate halves + shared dual flow",
                counts=dict(upstream_new=0, reuse_roles=16, predictor_new=4, controls_new=0, days=260,
                            windows=paired.COUNTS, epochs=100, validation=20, test=20),
                acceptance="strict four opening, daily causal alignment, primary and loss replay before test, "
                           "paired pointwise equality, native gaps < 2e-5, CPU2 per-file names, bytes and SHA256",
                resume="python -u -m MSTT.four_forecast --batch "+batch)


def load(batch, fields, devices=None):
    base = control(batch)
    path = base/"plan.json"
    if not path.exists():
        require(devices and not (base/"identity.json").exists(), "missing batch plan")
        immutable(path, make(batch, fields, devices))
    plan = read(path)
    check_fields(plan, fields, path)
    immutable(base/"identity.json", dict(plan=identifier(plan)))
    if devices is not None:
        require(plan["devices"] == devices, "authorized UUIDs changed")
        free = shutil.disk_usage(work(batch)).free
        require(free > 160 << 30, "insufficient space on CPU2")
        immutable(work(batch)/"plan.json", plan)
    return plan


def event(plan, stage, job=None, receipt=None, detail="", failure=None):
    f = job["frequency"] if job else "all"
    item = idx.event(MODULE, [stage, f], plan["batch"])
    item.update(identity=f"{MODULE} / v1 · {stage} · {f}", time=idx.timestamp(), code=idx.head(),
                conditions=f"{job['dataset_id'] if job else '四频'} · {KEY} · {plan['physical']} · MSTT All2All · "
                f"{paired.EXPERIMENT} · paired_h1 · model/init/train/fit/schedule=42 · eval=42–46",
                runs=job["result_rel"] if job else " · ".join(j["run_id"] for j in plan["jobs"].values()),
                scope=f"{plan['upstream']['generation']}_seal · {plan['version']} · {detail}")
    item.pop("failure", None)
    if failure:
        item["failure"] = delivery.public(str(failure))[:256]
    if receipt:
        item["archive"] = receipt
    idx.update(item)


def configuration(plan, job):
    binding = read(marker(plan, job, "learning"))
    check_fields(binding, job["binding"], job["dataset_id"])
    parent = load_config(rp.PARENT)
    changes = dict(**paired.MODE, value_embedding_mode="separate_mlp", experiment_id=paired.EXPERIMENT,
                   dataset_id=job["dataset_id"], reconstructor_run_id=plan["batch"]+"_"+job["case"],
                   reference_config_path=str(rp.PARENT.relative_to(dr.code_root())))
    cfg = overlay_args(dict(parent), argparse.Namespace(**changes))
    cfg.update(run_id=job["run_id"], result_rel=job["result_rel"], forecast_data=binding,
               forecast_supervision=dict(role="B", indices=list(range(1406))), batch_id=plan["batch"],
               schedule_seed=42, fit_sampling_seed=42, forecast_code=plan["code"])
    check_fields(cfg, {k:v for k,v in parent.items() if k not in {*changes, "sampling_root", "data_root"}}, "TimeE")
    paired.check_config(cfg)
    return cfg
