"""Provenance, frozen configurations and canonical paths. No test panel reads here."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from MSTT import forecast_layer as layer, run_timee_forecast as native
from MSTT.config import load_config, overlay_args
from MSTT.data import base_h1 as base, four_h1 as q, road_flow_classes as roads
from MSTT.four_forecast.plan import previous, member
from MSTT.h1_same_window import B, BASE, FREQ, INPUTS, KEY, PHYSICAL, PRIMARY, SEEDS, dataset, sources
from MSTT.reconstruction.data import groups
from MSTT.reconstruction.protocol import PARENT, check_fields, immutable

MODULE = "mstt_downstream_h1"
SB = "sb265_261228T1908_8fe9af2"
SEAL = "v1_dffcf71c595b8097"
ROLES = {
    "E": ("staeformer", "Q", "staeformer_forecast_h1_from_four"),
    "H": ("MSTT", "Q", q.EXPERTS["H"]),
    "L": ("MSTT", "Q", q.EXPERTS["L"]),
    "O4": ("stid", "O4", "stid_forecast_h1_partial_four"),
    "O6": ("stid", "O6", "stid_forecast_h1_partial_six"),
    "Q": ("stid", "Q", "stid_forecast_h1_from_four"),
}


def control(batch):
    return ar.safe(rt.scheduler_dir(MODULE), rt.validate_task_id(batch))


def work(batch):
    return rt.task_dir(batch)


def flag(plan, key, name):
    return control(plan["batch"])/name/(key+".json")


def joint(plan):
    return work(plan["batch"])/"joint"


def environment(batch):
    cpu = ar.cpu_root()
    os.environ.update(TRAFFICFLOW_DATA_ROOT=str(cpu), TRAFFICFLOW_BATCH_ID=batch)
    fields = native.location(batch)
    require(batch.startswith("down265_") and dr.code_root() == Path.cwd() and not sys.flags.optimize
            and cpu == dr.data_root() == dr.output_root() and os.access(cpu, os.W_OK)
            and rt.begin_task(batch).is_relative_to(cpu), "GPU4/CPU2 roots")
    fields.update(module=MODULE, python=sys.executable, hard_limit=4, version="v1", physical=PHYSICAL,
                  protocol=dict(target_mode="next-observed-step", forecast_horizon=1, daily=265,
                                history=12, target=[23,287], base=BASE, four="v1_four_"+B, seal=SEAL+"_seal"))
    return fields


def event(plan, stage, key, detail, receipt=None, failure=None):
    item = idx.event(MODULE, [stage,key], plan["batch"])
    job = plan.get("jobs", {}).get(key)
    desc = (f"{job['dataset_id']} {job['model']} {job['source']} {job['experiment_id']}"
            if job else "四频 STID / STAEformer / TimeE")
    item.update(identity=f"{MODULE} / v1 · {stage} · {key}", code=idx.head(), time=idx.timestamp(),
                conditions=f"{desc} · {KEY} · {PHYSICAL} · 265窗 · model/init/train/fit/schedule=42 · eval=42–46",
                runs=job["result_rel"] if job else detail, scope=detail)
    item.pop("failure", None)
    if failure:
        item["failure"] = delivery.public(str(failure))[:256]
    if receipt:
        item["archive"] = receipt
    idx.update(item)


def specification(model):
    path = dr.xuancheng26_model_config(model)
    cfg = read(path)
    expected = dict(model_name=model, n_his=12, num_nodes=1406, seed=42, model_seed=42, train_sampling_seed=42,
                    evaluation_sampling_seeds=SEEDS, optimizer="Adam", lr_scheduler="MultiStepLR",
                    clip_negative_predictions=False, num_workers=0, does_not_use_adjacency=True)
    if model == "stid":
        expected.update(input_len=12, output_len=1, embed_dim=32, node_dim=32, temp_dim_tid=32, temp_dim_diw=32,
                        if_node=True, if_T_i_D=True, if_D_i_W=True, time_of_day_size=288, day_of_week_size=7,
                        day_of_week_source="original_sequential_index_mod_7", num_layer=3, dropout=.15,
                        learning_rate=.002, weight_decay=.0001, lr_milestones=[1,50,80], lr_gamma=.5,
                        clip_grad_norm=True, max_grad_norm=5., batch_size=64, epochs=100, early_stopping=False,
                        early_stopping_patience=None, loss="mae_all_raw")
    else:
        expected.update(in_steps=12, out_steps=1, steps_per_day=288, input_embedding_dim=24, tod_embedding_dim=24,
                        dow_embedding_dim=24, spatial_embedding_dim=0, adaptive_embedding_dim=80, feed_forward_dim=256,
                        num_heads=4, num_layers=3, dropout=.1, use_mixed_proj=True, attention_mask=False,
                        day_of_week_source="original_pems_npz_sequential_index_mod_7", loss="huber_raw", huber_delta=1.,
                        learning_rate=.001, weight_decay=.0005, adam_eps=1e-8, lr_milestones=[15,30,50], lr_gamma=.1,
                        clip_grad=None, clip_grad_norm=False, batch_size=6, epochs=300, early_stop=20)
    check_fields(cfg, expected, path)
    return dict(fields=expected, sha256=sha(path), reference_differences=[])


def configuration(plan, job):
    case = plan["cases"][job["frequency"]]
    role, source, model = job["role"], job["source"], job["model"]
    common = dict(dataset_id=job["dataset_id"], run_id=job["run_id"], result_rel=job["result_rel"],
                  experiment_id=job["experiment_id"], batch_id=plan["batch"], schedule_seed=42,
                  fit_sampling_seed=42, forecast_code=plan["code"], windows_per_day=265)
    if source == "Q":
        binding = dict(case["binding"], consumer=dict(batch=plan["batch"], run=job["run_id"], role=role,
                       producer=B, opening=case["historical_opening"], test=case["test"]))
        mode = dict(q.MODE, reconstructor_run_id=B+"_"+binding["four"]["case"])
    else:
        binding = dict(case["base"], crop=plan["crop"], channels=INPUTS[:job["width"]])
        mode = dict(base.MODE, forecast_sample_protocol="paired_h1")
    if model == "MSTT":
        changes = dict(**mode, value_embedding_mode="separate_mlp", experiment_id=job["experiment_id"],
                       dataset_id=job["dataset_id"], reference_config_path=str(PARENT.relative_to(dr.code_root())))
        cfg = overlay_args(dict(load_config(PARENT)), argparse.Namespace(**changes))
        cfg.update(**common, forecast_data=binding, forecast_supervision=plan["masks"][role])
        q.check_config(cfg)
        prior = read(member(case["B"], "resolved_config.json"))
        keys = (set(read(PARENT))-{"experiment_id","output_root"}) | {"schedule_sha256", "normalization_sha256",
                "time_layout", "identity_init_seed", "monitor_level", "forecast_input_source", "reconstructor_run_id"}
        check_fields(cfg, {k:prior[k] for k in keys}, "match B protocol")
    else:
        spec = plan["recipes"][model]
        require(sha(dr.xuancheng26_model_config(model)) == spec["sha256"], model)
        width = job["width"]
        info = base.manifest(case["base"])
        cfg = dict(**spec["fields"], **common, **mode, role=role, input_kind=source, forecast_data=binding,
                   observation_key=KEY, physical_definition_version=PHYSICAL, source_config_sha256=spec["sha256"],
                   frequency=job["frequency"], input_channels=width, input_dim=width+2, output_channels=4,
                   output_dim=4, output_steps=1, input_type=job["input_type"], target_type="all", amp="none",
                   allow_tf32=False, checkpoint_spatial=model=="staeformer",
                   forecast_sample_counts=q.COUNTS, target_scaler=info["target_scaler"],
                   input_scaler=info["target_scaler"] if source=="Q" else [v[:width] for v in info["input_scaler"]],
                   normalization_sha256=info["target_sha"] if source=="Q" else info["normalization_sha"],
                   calendar_sha256=info["calendar_sha"], schedule_sha256=info["schedule_sha"],
                   checkpoint_selection=PRIMARY, native_selection="mean_validation_mae",
                   task="AllSpC2All" if width==6 else "All2All")
    return cfg


def new_job(batch, f, role):
    model, source, exp = ROLES[role]
    ds = dataset(f)
    key = f+"_"+role
    run = rt.validate_task_id(batch+"_"+key)
    inputs = "all_sp_c" if source == "O6" else "all"
    rel = dr.experiment_dir(ar.RESULTS, ds, PHYSICAL, model, inputs, "all", KEY, exp)/"training/seed_42"/run
    dest = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), inputs, "all", KEY, 42,
                dataset_id=ds, model_name=model, experiment_id=exp, run_id=run, result_rel=rel)
    check_fields(dr.parse_canonical_run(rel), dict(physical_definition_version=PHYSICAL, dataset_id=ds,
                 model_name=model, input_type=inputs, target_type="all", observation_key=KEY, experiment_id=exp,
                 model_seed="42", run_id=run, layout="training"), dest)
    require(dest == rt.official_result(rel) and not any(p.exists() for p in dr.training_candidates(dest))
            and not rt.task_dir(run).exists() and not rt.read_publish_status(run)
            and not (ar.cpu_root()/ar.REGISTRY/"objects"/identifier(str(rel))/"verified.json").exists(), run)
    return dict(key=key, run_id=run, result_rel=str(rel), role=role, model=model, source=source, input_type=inputs,
                width=6 if source=="O6" else 4, experiment_id=exp, dataset_id=ds, frequency=f, observation_key=KEY,
                model_seed=42, batch_size={"MSTT":16,"stid":64,"staeformer":6}[model],
                eval_batch_size={"MSTT":32,"stid":64,"staeformer":6}[model])


def pinned(f, sj, bj, sb, index, upstream, edges):
    ds = dataset(f)
    runs = {k:sources.training(f,k,path,sj if k=="S" else bj,metadata_only=True)
            for k,path in sources.paths(f).items()}
    s,b = runs["S"],runs["B"]
    for run in runs.values():
        check_fields(sb.identity["runs"][run.receipt["path"]], {k:run.receipt[k] for k in ("sha256","receipt")},ds)
    binding = b.cfg["forecast_data"]
    source, original = binding["four"],s.cfg["forecast_data"]
    check_fields(binding, original, ds)
    info = base.manifest(original)
    check_fields(info, dict(frequency=f, batch=BASE[3:], fit_seed=42, schedule_seed=42, inputs=INPUTS,
                 edges=edges, outputs=list(q.CHANNELS), sampling_seeds=SEEDS, bin_seconds=300, observation_key=KEY), ds)
    require(info == s.json("source_manifest.json") and len(set(edges)) == 1406, ds)
    exp = dr.experiment_dir(ar.RESULTS,ds,PHYSICAL,"MSTT","all_sp_c","all",KEY,base.EXPERIMENT)
    release = layer.indexed_receipt(index, dr.audit_generation_dir(exp,"base_h1_data",layer.SOURCE,"v1"))
    require(layer.read_receipt(release)["identity"] == original, ds)
    case = f+"_m42_s42"
    check_fields(source, dict(batch=B, case=case, frequency=f, dataset_id=ds, endpoint="four",
                 version="v1_four_"+B, physical=PHYSICAL, edges=identifier(edges), channels=list(q.CHANNELS),
                 labels=original, target_scaler=info["target_scaler"], target_sha=info["target_sha"],
                 input_scaler=info["input_scaler"], calendar_sha=info["calendar_sha"],
                 package=upstream["seal"]["path"]+"/"+case), ds)
    seal = member(upstream["seal"],case+"/manifest.json")
    opening = member(upstream["test"],"opening.json")
    require(sha(seal)==source["manifest"] and sha(opening)==source["opening"]
            and read(opening)["cases"][case]["manifest"]==sha(seal), ds)
    check_fields(read(seal),dict(batch=B, generation=SEAL, main="four", version="timee-dual-v1",
                 params=source["params"], inference_sha256=source["inference_sha256"]), seal)
    check_fields(read(seal)["case"],dict(jobs=source["jobs"], variants=["four"], dataset_id=ds), ds)
    gate = q.verify_selection(b.root,b.cfg,b.json("forecast_selection.json"),opened=True)
    test = b.json("paired_test.json")
    review = bj.json("inputs.json")["reviews"][f]
    require(review["training"]==b.receipt and review["releases"]==dict(binding["learning"],test=test), ds)
    for split,r in review["releases"].items():
        details = layer.read_receipt(r)
        check_fields(details["identity"],dict(four=identifier(source), split=split,
                     opening=gate if split=="test" else None),ds)
        require(len(details["files"])== (51 if split=="test" else 41),ds)
    scores = bj.json(ds+"/scores.json")
    old = scores["sources"]
    require(set(old)==set("THL") and all(v["path"] in bj.identity["runs"] for v in old.values()),ds)
    for role,r in old.items():
        cfg = read(member(r,"resolved_config.json"))
        check_fields(cfg,dict(**base.MODE, forecast_data=original, experiment_id=base.EXPERIMENTS[role],
                     dataset_id=ds, model_seed=42, evaluation_sampling_seeds=SEEDS),r["path"])
        w = read(member(r,"forecast_selection.json"))["best_checkpoint.pt"]
        require(sha(member(r,"best_checkpoint.pt")) == w["sha256"],role)
    return dict(S=s.receipt, B=b.receipt, base=original, binding=binding, base_receipt=release,
                historical_opening=gate, test=test, weights=dict(S=s.weight,B=b.weight),
                direct=old, coefficients=scores["coefficients"], info_sha=identifier(info))


def make(fields, devices):
    from .devices import history
    batch = fields["batch"]
    index = (dr.code_root()/idx.INDEX).read_text(encoding="utf-8")
    sj, bj = sources.joint("S"), sources.joint("B")
    sb = sources.Evidence(ar.RESULTS/"audits/mstt_h1_same_window"/SB/"products/report/all/v1",
                          "161fecd8f6bdb1d961766dafce94bfb191ec737495bfc43aa2774449272a4e79")
    _, p = previous(index)
    check_fields(sb.identity,dict(batch=SB,module="mstt_h1_same_window",generation="v1",
                 audits=dict(S=sj.receipt,B=bj.receipt)),SB)
    for r in (bj.receipt, sb.receipt, p):
        require(r["receipt"] in index and r["path"] in index, r["path"])
    upstream = bj.json("inputs.json")["upstream"]
    table = roads.load_road_classes(roads.default_class_path())
    edges = table["road_ids"]
    cases = {f:pinned(f,sj,bj,sb,index,upstream,edges) for f in FREQ}
    for f, case in cases.items():
        require(sha(member(p,dataset(f)+"/coefficients.json")) == case["coefficients"], f)
    masks = {r:base.supervision(r,edges,table["road_class_id"],table["sha256"]) for r in "HL"}
    require(sorted(masks["H"]["indices"]+masks["L"]["indices"])==list(range(1406)), "halves")
    jobs = {j["key"]:j for f in FREQ for j in (new_job(batch,f,r) for r in ROLES)}
    require(len(jobs)==len({j["result_rel"] for j in jobs.values()})==24, "matrix")
    plan = dict(**fields, devices=devices, code=idx.head(), created=idx.timestamp(), cases=cases, jobs=jobs,
                references=dict(S=sj.receipt,B=bj.receipt,SB=sb.receipt,P=p), upstream=upstream,
                recipes={m:specification(m) for m in ("staeformer","stid")}, masks=masks,
                baseline=sj.report, peaks=history(bj), schedule_seed=42, fit_sampling_seed=42,
                train_sampling_seed=42, model_seed=42, identity_init_seed=42, eval_seeds=SEEDS,
                crop=dict(per_day=265, original="276*d+u-12", sample="265*d+u-23", input="[u-12,u)", Q="[u-23,u-11)"),
                counts=dict(new=24, old_training=0, reused_predictors=20, reused_upstream=16,
                            validation=120, test=120, fusion=40, coefficients=8, Q_days=260),
                selection="earliest mean validation inflow MAE, native MAE or specialist objective independently",
                gates="learning -> train -> lock -> dual validation replay -> test; BHL validation -> seal -> replay -> F test",
                acceptance="exact axes/truth, gaps <2e-5, archived FP64 <1e-12, full manifests and 4 physical UUIDs",
                resume="python -u -m MSTT.downstream_h1 --batch "+batch)
    plan["configs"] = {k:identifier(configuration(plan,j)) for k,j in jobs.items()}
    return plan


def load(batch, fields, devices=None):
    folder = control(batch)
    path = work(batch)/"plan.json"
    if not path.exists():
        require(devices and not (folder/"identity.json").exists(), "missing frozen plan")
        immutable(path, make(fields,devices))
    plan = read(path)
    check_fields(plan,fields,path)
    immutable(folder/"identity.json",dict(plan=identifier(plan),path=str(path)))
    if devices is not None:
        require(plan["devices"] == devices and shutil.disk_usage(work(batch)).free > 300 << 30, "devices or storage")
    return plan


def partition(plan):
    table = roads.load_road_classes(roads.default_class_path())
    stats,_ = groups(dict(dataset_id=dataset(FREQ[0])),base.DAYS["train"],table["road_ids"],288)
    require(stats["definition"]==roads.DEFINITION and stats["npz_sha256"]==table["sha256"]
            and np.array_equal(roads.flow_deciles(stats["means"]),table["flow_decile"]), "training means")
    immutable(joint(plan)/"groups.json",dict(stats=stats,edges=table["road_ids"],masks=plan["masks"]))
