"""One immutable eight-run submission, with explicit model-specific parent settings."""
from pathlib import Path

import data_root as dr
from experiment_archive import read, require, sha
import task_runtime as runtime
from .inputs import DATA, FREQ, KEY, N, p

BATCH = "chicago_1000_p5_p15_last_20261229"
BRANCH = "exp/mstt-functional-routing"
MODULE = "last_slot_reconstruction"
GEN = "g01"
ARMS = ("TimeE-6", "TimeE-4", "STAEformer", "STID")
REFERENCE = (ARMS[1], ARMS[2], ARMS[3])


def control():
    return runtime.scheduler_dir(BATCH)


def cache():
    return runtime.task_cache_dir(BATCH)


def model_settings(model, kind):
    if model == "MSTT":
        from MSTT.config import default_config, finalize_monitor, validate_config
        parent = dr.code_root()/"MSTT/configs/time_decomposition/tod_jointhour.json"
        cfg = default_config()
        cfg.update(read(parent))
        finalize_monitor(cfg, read(parent))
        cfg.update(num_nodes=N, value_embedding_mode="state_aux_gate" if kind == "all_sp_c" else "separate_mlp",
                   isolate_aux_rng=True, save_validation_predictions=True,
                   graph_path=str(dr.shrp2_training_root()/"graph/r_graph.npz"),
                   r_nodes=str(dr.shrp2_training_root()/"shared/node_mapping.csv"),
                   optimizer="AdamW", eval_microbatch=8)
        validate_config(cfg)
        require(cfg["epochs"] == 100 and cfg["early_stop_patience"] is None and cfg["monitor_level"] == 4
                and cfg["batch_size"] == 16 and cfg["time_layout"] == "tod_jointhour"
                and cfg["conservation_mode"] == "projected" and cfg["spatial_attention"] == "global"
                and cfg["amp"] == "none" and not cfg["allow_tf32"], parent)
    else:
        # Only the published baseline architecture and optimization fields. No city paths or data.
        parent = dr.xuancheng26_model_config(model)
        params = read(parent)
        common = "batch_size epochs num_workers loss optimizer learning_rate weight_decay lr_scheduler lr_milestones lr_gamma clip_grad_norm dropout"
        if model == "staeformer":
            fields = ("in_steps out_steps steps_per_day input_embedding_dim tod_embedding_dim dow_embedding_dim "
                      "spatial_embedding_dim adaptive_embedding_dim feed_forward_dim num_heads num_layers "
                      "use_mixed_proj attention_mask huber_delta adam_eps clip_grad early_stop")
            require((params["batch_size"], params["epochs"], params["early_stop"]) == (6,300,20), parent)
        else:
            fields = ("input_len output_len embed_dim num_layer if_node if_T_i_D if_D_i_W node_dim temp_dim_tid "
                      "temp_dim_diw time_of_day_size day_of_week_size max_grad_norm early_stopping_patience")
            require((params["batch_size"], params["epochs"], params["early_stopping"]) == (64,100,False), parent)
        cfg = {key: params[key] for key in (common+" "+fields).split()}
        require(kind in ("all_sp_c","inflow"), kind)
        cfg.update(input_dim=len(p.KINDS[kind])+2, output_dim=1 if kind == "inflow" else 4,
                   day_of_week_source="unknown_constant_zero",
                   eval_batch_size=cfg["batch_size"], eval_microbatch=cfg["batch_size"])
        if model == "staeformer":
            cfg.update(global_query_chunk=1024, train_microbatch=3)
    cfg.update(parent_config=str(parent), parent_sha256=sha(parent))
    return cfg


def matrix():
    jobs = []
    for freq in FREQ:
        ds = f"variable_{freq}_{KEY}"
        for arm in ARMS:
            model = "MSTT" if arm.startswith("TimeE") else arm.lower()
            kind = "all" if arm == "TimeE-4" else "all_sp_c"
            cfg = model_settings(model, kind)
            run = f"{BATCH}_{len(jobs)+1:02d}"
            experiment = f"chicago_last_{freq}_{arm.lower().replace('-', '_')}_v1"
            sampling = dr.shrp2_training_root()/"datasets"/ds/"sampling_seeds"
            cfg.update(source="shrp2", batch=BATCH, run_id=run, experiment_id=experiment,
                       frequency=freq, dataset_id=ds, observation_key=KEY, physical_definition_version="shrp2_interval_v1",
                       feature_version="shrp2_completed_speed_v1", algorithm_version="shrp2_chicago_variable_v1",
                       model_name=model, arm=arm, input_type=kind, target_type="all", num_nodes=N,
                       task="All2All" if kind == "all" else "AllSpC2All", target_mode="last-observed-step",
                       input_channels=p.KINDS[kind], target_channels=p.STATES, calendar_known=False,
                       day_index=-1, day_type=0, device="cuda:0", seed=42, model_seed=42, schedule_seed=42,
                       fit_sampling_seed=42, train_sampling_seed=42, evaluation_sampling_seeds=p.SEEDS,
                       sampling_root=str(sampling), data_root=str(dr.sampling_window_root(sampling, 42)),
                       output_root=str(dr.shrp2_results_root()), package_sha256=DATA,
                       selection="inflow_mae" if model == "MSTT" else "mae",
                       schedule_sha256=p.SPECS[ds]["schedule_sha256"], window_storage="verified_scene_cache")
            path = dr.sampling_run_results_dir(dr.shrp2_results_root(), kind, "all", KEY, 42, source="shrp2",
                    physical_version=cfg["physical_definition_version"], dataset_id=ds,
                    model_name=model, experiment_id=experiment, run_id=run)
            rel = path.relative_to(dr.output_root())
            parsed = dr.parse_canonical_run(rel)
            require(parsed["results_root"] == "shrp2/training_results" and parsed["layout"] == "training"
                    and all(str(cfg[k]) == v for k,v in parsed.items() if k not in ("results_root","layout")), path)
            cfg["result_rel"] = str(rel)
            jobs.append(cfg)
    require(len({j["run_id"] for j in jobs}) == len({j["result_rel"] for j in jobs}) == 8, "queue")
    return jobs


def work(job):
    return runtime.working_result(job["run_id"], job["result_rel"])


def final(job):
    return runtime.official_result(job["result_rel"])


def audit_path():
    return Path("shrp2/audits")/MODULE/BATCH/"products/report/all"/GEN
