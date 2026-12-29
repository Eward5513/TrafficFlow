"""The fixed GPU4 matrix and its CPU2-backed storage."""
from pathlib import Path

import data_root as dr
import task_runtime as runtime
from experiment_archive import require
from ..inputs import DATA, KEY, N, p
from ..protocol import BRANCH, GEN, MODULE, final, model_settings, work

BATCH = "chicago_1000_p5_p15_i2i_gpu4_20261229"
FREQ = ("30min", "1h", "2h", "day")
ARMS = ("TimeE-6", "STAEformer", "STID")
CAP = 4
SINGLE = "last_slot_validation"
REPORT = f"analysis/shrp2/{BATCH}"


def scratch():
    return runtime.task_dir(BATCH)


def cache():
    return scratch()/"cache"


def journal():
    return scratch()/"execution"


def local():
    return runtime.scheduler_dir(BATCH)


def audit_path(job=None):
    if job is None:
        return Path("shrp2/audits")/MODULE/BATCH/"products/report/all"/GEN
    return dr.audit_generation_dir(Path(job["result_rel"]).parents[2], SINGLE, BATCH, GEN)


def settings(arm):
    model = "MSTT" if arm == ARMS[0] else arm.lower()
    timee = model == "MSTT"
    kind, target = ("all_sp_c","all") if timee else ("inflow","inflow")
    cfg = model_settings(model, kind)
    cfg.update(model_name=model, arm=arm, input_type=kind, target_type=target, num_nodes=N,
               input_channels=p.KINDS[kind], target_channels=p.KINDS[target],
               task="AllSpC2All" if timee else "I2I", selection="inflow_mae",
               target_mode="last-observed-step", scene_cache_version="chicago_g01_i2i_v1",
               window_storage="verified_scene_cache", device="cuda:0", precision="fp32")
    if timee:
        fixed = dict(value_embedding_mode="state_aux_gate", d_model=96, num_heads=4, num_layers=1,
                     value_embedding_dim=32, node_embedding_dim=16, adaptive_embedding_dim=32,
                     head_type="flatten", projection_supervision="all", projection_raw_loss_weight=0.5,
                     projection_consistency_weight=0., spatial_chunk_size=64, spatial_checkpoint=True,
                     attention_order="TS", steps_per_day=288, input_window=12, ffn_hidden_dim=176,
                     learning_rate=.001, weight_decay=.0001, clip_grad_norm=5., lr_scheduler="cosine",
                     lr_warmup_epochs=5, eval_batch_size=32, eval_microbatch=8)
    elif model == "staeformer":
        fixed = dict(input_dim=3, output_dim=1, in_steps=12, out_steps=1, steps_per_day=288,
                     optimizer="Adam", learning_rate=.001, weight_decay=.0005, lr_scheduler="MultiStepLR",
                     lr_milestones=[15,30,50], lr_gamma=.1, clip_grad_norm=False, clip_grad=None,
                     loss="huber_raw", huber_delta=1., global_query_chunk=1024, train_microbatch=3,
                     attention_mask=False, use_mixed_proj=True)
    else:
        fixed = dict(input_dim=3, output_dim=1, input_len=12, output_len=1, time_of_day_size=288,
                     optimizer="Adam", learning_rate=.002, weight_decay=.0001, lr_scheduler="MultiStepLR",
                     lr_milestones=[1,50,80], lr_gamma=.5, clip_grad_norm=True, max_grad_norm=5.,
                     loss="mae_all_raw", if_node=True, if_T_i_D=True, if_D_i_W=True)
    for k, v in fixed.items():
        require(cfg[k] == v, (arm, k, cfg[k], v))
    return cfg


def matrix(meta):
    jobs = []
    for freq in FREQ:
        ds = f"variable_{freq}_{KEY}"
        for arm in ARMS:
            job = settings(arm)
            run = f"{BATCH}_{len(jobs)+1:02d}"
            exp = f"chicago_last_{freq}_{job['model_name'].lower()}_{job['task'].lower()}_gpu4_v2"
            sampling = dr.shrp2_training_root()/"datasets"/ds/"sampling_seeds"
            job.update(batch=BATCH, run_id=run, experiment_id=exp, frequency=freq, dataset_id=ds,
                       source="shrp2", physical_definition_version="shrp2_interval_v1",
                       feature_version="shrp2_completed_speed_v1", algorithm_version="shrp2_chicago_variable_v1",
                       observation_key=KEY, package_sha256=DATA, calendar_known=False, day_index=-1, day_type=0,
                       seed=42, model_seed=42, schedule_seed=42, fit_sampling_seed=42, train_sampling_seed=42,
                       evaluation_sampling_seeds=p.SEEDS, sampling_root=str(sampling),
                       data_root=str(dr.sampling_window_root(sampling,42)), output_root=str(dr.shrp2_results_root()),
                       hashes=meta["datasets"][ds]["hashes"], schedule_sha256=meta["datasets"][ds]["schedule"])
            root = dr.shrp2_results_root()
            path = dr.sampling_run_results_dir(root, job["input_type"], job["target_type"], KEY, 42,
                    source="shrp2", physical_version=job["physical_definition_version"], dataset_id=ds,
                    model_name=job["model_name"], experiment_id=exp, run_id=run)
            rel = path.relative_to(dr.output_root())
            parsed = dr.parse_canonical_run(rel)
            require(parsed["results_root"] == "shrp2/training_results" and parsed["layout"] == "training"
                    and all(str(job[k]) == v for k,v in parsed.items() if k not in ("results_root","layout"))
                    and dr.resolve_training(path, rel) == path, path)
            job["result_rel"] = str(rel)
            require(final(job) == path and work(job) != path and audit_path(job).parent.name == BATCH, path)
            jobs.append(job)
    expected = [(f,m,t,i,o) for f in ("30min","1h","2h","day") for m,t,i,o in (
        ("MSTT","AllSpC2All","all_sp_c","all"), ("staeformer","I2I","inflow","inflow"),
        ("stid","I2I","inflow","inflow"))]
    require([(j["frequency"],j["model_name"],j["task"],j["input_type"],j["target_type"]) for j in jobs]
            == expected and len({j["run_id"] for j in jobs}) == len({j["result_rel"] for j in jobs}) == 12, "matrix")
    return jobs
