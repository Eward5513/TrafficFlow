"""Frozen experimental matrix and named CPU2 locations. No CUDA imports."""
import os
from pathlib import Path
import re
import socket
import subprocess
from functools import lru_cache

import data_root as dr
import task_runtime as rt
from dataset.city_training.contract import BRANCH, DATES, SEEDS, SOURCES, SPEED, dates, weekday
from experiment_archive import cpu_root, identifier, read, receipt_path, require, safe, sha
from experiment_index import ref
from MSTT.config import task_spec, finalize_monitor

RELEASE = "20261230T1414Z"
BATCH = os.environ["TRAFFICFLOW_BATCH_ID"]
require(re.fullmatch(r"\d{8}T\d{4,6}Z", BATCH) and BATCH != RELEASE, BATCH)
GEN = "g01"
CAP = 4
WIDE = BATCH == "20261231T1434Z"
KEY = "p5_p35" if WIDE else "p5_p15"
UPPER = .35 if WIDE else .15
FREQ = {"30min": 48, "1h": 24, "2h": 12, "day": 1}
MODELS = ("MSTT", "staeformer", "stid")
N = {"dongguan": 656, "tartu": 4198}
DIGEST = {"dongguan": "925679effa8ad89a3d487c417ed4102c10a2010e93bc1b8fabb1ba6090272398",
          "tartu": "d554591f5a0a14a2a030ff8c86bcfbd181d754d1a71e1946de0a601a3989a505"}
AUDITS = {"dongguan": "401eace4570f9ea40182211d38062980c95a537d91101447c50d396ca7485d6f",
          "tartu": "131011705f8cbffdc047489b698fc1b9dbdf32472f70748ef6fefad0b5e34b15"}
EXPECTED = {"dongguan": [(243, 6), (647, 2), (61, 38)], "tartu": [(104, 14), (277, 6), (26, 62)]}
POINTS = {"dongguan": 32708160, "tartu": 139541520}
PHYSICAL = dr.PHYSICAL_DEFINITION_VERSION
WINDOWS = 277
MODULE = "city_reconstruction"
MATRIX_VERSION = "current_slot_v1"
if WIDE:
    from dataset.SHRP2.training.package import SPLITS
    DATES = {"shrp2": SPLITS, "tartu": DATES["tartu"]}
    N = {"shrp2": 4805, "tartu": 4198}
    EXPECTED = {"shrp2": [(48, 4), (126, 6), (12, 52)], "tartu": EXPECTED["tartu"]}
    POINTS = {"shrp2": 108977400, "tartu": POINTS["tartu"]}
    MATRIX_VERSION = "chicago_r8_p5_p35_v1"


def windows(city):
    return 189 if city == "shrp2" else WINDOWS


def mount():
    require(socket.gethostname() == "gpu4" and ref() == BRANCH and
            Path.cwd() == dr.code_root() == Path(__file__).resolve().parents[2], "wrong launch site")
    root = cpu_root()
    info = subprocess.check_output(["findmnt", "-n", "-T", str(root), "-o",
                                    "SOURCE,FSTYPE,TARGET,OPTIONS"], text=True).split()
    require(root == dr.output_root() and "rw" in info[3].split(",") and os.access(root, os.W_OK), info)
    space = os.statvfs(root)
    require(space.f_bavail > 0 and space.f_favail > 0, "CPU2 full")
    return dict(export=info[:3], free=space.f_bavail*space.f_frsize, inodes=space.f_favail)


def local():
    return rt.scheduler_dir(MODULE + "_" + BATCH)


@lru_cache(None)
def scratch():
    return rt.task_dir(MODULE + "_" + BATCH)


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def final(job):
    return rt.official_result(job["result_rel"])


def package(city, audit=False):
    require(city in N, city)
    if city == "shrp2":
        require(dr.data_root() == dr.output_root(), "Chicago requires CPU2 data")
        if audit:
            return safe(dr.output_root(), "shrp2/audits/training_data/chicago_1000_v1/products/report/all/g01")
        return dr.shrp2_training_root()
    suffix = f"audits/training_data/{RELEASE}/g01" if audit else "training_data"
    return safe(dr.output_root(), Path(city)/suffix)


def group(job):
    return job["city"] + "_" + job["frequency"]


def cache(job):
    base = scratch()/"cache"/MATRIX_VERSION/job["city"]/job["package_sha256"]/job["dataset_id"]/KEY
    return base/job["test_schedule_sha256"] if WIDE else base


def audit_rel(city, job=None):
    if job is not None:
        require(job["city"] == city, "audit origin")
        name = "last_slot_validation" if city == "shrp2" else "current_slot_qc"
        return dr.audit_generation_dir(Path(job["result_rel"]).parents[2], name, BATCH, GEN)
    if city == "shrp2":
        return Path("shrp2/audits/last_slot_reconstruction")/BATCH/"products/report/all"/GEN
    return Path(city)/"training_results/audits"/MODULE/BATCH/"products/report/all"/GEN


def report(city):
    return f"analysis/{city}/{BATCH}/report.md"


def parameters(model):
    if model == "MSTT":
        path = dr.code_root()/"MSTT/configs/time_decomposition/tod_jointhour.json"
        cfg = read(path)
        finalize_monitor(cfg, dict(cfg))
        expected = dict(time_layout="tod_jointhour", d_model=96, adaptive_embedding_dim=32,
                        value_embedding_mode="state_aux_gate", node_embedding_dim=16, num_heads=4,
                        input_window=12, num_layers=1, use_qk_norm=True, use_rope=True, ffn_hidden_dim=176,
                        embedding_dropout_scope="base", spatial_attention="global", attention_order="TS",
                        head_type="flatten", conservation_mode="projected", projection_supervision="all",
                        projection_raw_loss_weight=.5, projection_consistency_weight=0, batch_size=16,
                        eval_batch_size=32, epochs=100, lr_warmup_epochs=5, lr_scheduler="cosine",
                        learning_rate=.001, weight_decay=.0001, clip_grad_norm=5, loss="mae_raw",
                        monitor_level=4, amp="none", allow_tf32=False, early_stop_patience=None)
        require(all(cfg[k] == v for k,v in expected.items()), path)
        cfg.update(optimizer="AdamW", save_validation_predictions=True, checkpoint_residuals=True,
                   eval_microbatch=8, window_storage="city_daily", chunked_eval=True)
    else:
        suffix = dr.xuancheng26_model_config(model).relative_to(dr.data_root())
        path = safe(dr.output_root(), suffix)
        original = read(path)
        cfg = dict(input_dim=3, optimizer="Adam", lr_scheduler="MultiStepLR", seed=42,
                   num_workers=0, clip_negative_predictions=False)
        if model == "staeformer":
            cfg.update(output_dim=1, in_steps=12, out_steps=1, steps_per_day=288,
                       input_embedding_dim=24, tod_embedding_dim=24, dow_embedding_dim=24,
                       spatial_embedding_dim=0, adaptive_embedding_dim=80, feed_forward_dim=256,
                       num_heads=4, num_layers=3, dropout=.1, use_mixed_proj=True, attention_mask=False,
                       loss="huber_raw", huber_delta=1., learning_rate=.001, weight_decay=.0005, adam_eps=1e-8,
                       lr_milestones=[15,30,50], lr_gamma=.1, clip_grad=None, clip_grad_norm=False,
                       epochs=300, early_stop=20)
        else:
            cfg.update(input_len=12, output_len=1, embed_dim=32, num_layer=3, if_node=True, node_dim=32,
                       if_T_i_D=True, if_D_i_W=True, temp_dim_tid=32, temp_dim_diw=32,
                       time_of_day_size=288, day_of_week_size=7, dropout=.15, loss="mae_all_raw",
                       learning_rate=.002, weight_decay=.0001, lr_milestones=[1,50,80], lr_gamma=.5,
                       clip_grad_norm=True, max_grad_norm=5., epochs=100, early_stopping=False)
        require(all(original[k] == v for k,v in cfg.items()), (path, cfg))
        cfg.update(output_dim=1, batch_size=6 if model == "staeformer" else 64)
        cfg.update(eval_batch_size=cfg["batch_size"], eval_microbatch=cfg["batch_size"])
        if model == "staeformer":
            cfg.update(train_microbatch=3, spatial_attention="global_fp32_tiled_sdpa")
    cfg.update(parent_sha256=sha(path), precision="fp32", allow_tf32=False, device="cuda:0",
               selection="inflow_mae", target_mode="last-observed-step")
    return cfg


def prior(job):
    """Read only config and initialization digests from the matching, archived GPU4 arm."""
    city, freq, model = job["city"], job["frequency"], job["model_name"]
    rank = MODELS.index(model)+1
    suffix = f"{model.lower()}_{job['task'].lower()}"
    if city == "shrp2":
        old = "chicago_1000_p5_p15_i2i_gpu4_20261229"
        run = f"{old}_{list(FREQ).index(freq)*3+rank:02}"
        exp = f"chicago_last_{freq}_{suffix}_gpu4_v2"
    else:
        old = "20261230T1522Z"
        run = f"city_{old}_{list(FREQ).index(freq)*6+3+rank:02}"
        exp = f"current_R8_{suffix}_{old}"
    folder = dr.sampling_run_results_dir(dr.city_results_root(city), job["input_type"], job["target_type"],
             "p5_p15", 42, source=city, physical_version=dr.city_physical(city), model_name=model,
             dataset_id=f"variable_{freq}_p5_p15", experiment_id=exp, run_id=run)
    rel = folder.relative_to(dr.output_root())
    marker = dr.output_root()/receipt_path(rel)
    proof = read(marker)
    require(proof["path"] == str(rel), rel)
    for name in ("resolved_config.json","initialization.json"):
        require(sha(folder/name) == proof["files"][name]["sha256"], folder/name)
    cfg = read(folder/"resolved_config.json")
    require(cfg["batch"] == old and cfg["run_id"] == run and cfg["result_rel"] == str(rel)
            and cfg["observation_key"] == "p5_p15" and cfg["frequency"] == freq
            and cfg["model_name"] == model and cfg["task"] == job["task"], run)
    changes = {}
    variable = {"number","batch","dataset_id","observation_key","result_rel","run_id","experiment_id",
                "data_root","sampling_root","protocol","schedule_sha256","hashes","parent_config",
                "scene_cache_version","window_storage"}
    for k in sorted(job.keys() | cfg.keys()):
        if k not in job or k not in cfg or cfg[k] != job[k]:
            require(k in variable or k not in job or k not in cfg,(run, k, cfg.get(k),job.get(k)))
            changes[k] = [cfg.get(k),job.get(k)]
    return dict(config_sha256=sha(folder/"resolved_config.json"), path=str(rel), receipt_sha256=sha(marker),
                initialization=identifier(read(folder/"initialization.json")["params"]), differences=changes)


def bind(job, test_key):
    from . import chicago, inputs, span
    from dataset.city_training import contract as c
    from dataset.city_training.windows import scales
    city, ds, freq = job["city"], job["dataset_id"], job["frequency"]
    model = job["model_name"]
    if city == "shrp2":
        bundle = chicago.verify_metadata()["datasets"][ds]
        standard = bundle["schedule"]
        job.update(source_version="chicago_1000_v1/g01", release="chicago_1000_v1",
                   feature_version="shrp2_completed_speed_v1", algorithm_version="shrp2_chicago_variable_v1",
                   calendar_known=False, day_index=-1, day_type=0, hashes=bundle["hashes"],
                   window_storage="verified_scene_cache", scene_cache_version=MATRIX_VERSION,
                   arm=("TimeE-6","STAEformer","STID")[MODELS.index(model)])
        if model == "MSTT":
            job.update(isolate_aux_rng=True, temporal_sequence_chunk=32768,
                       graph_path=str(package(city)/"graph/r_graph.npz"),
                       r_nodes=str(package(city)/"shared/node_mapping.csv"))
        else:
            job.update(day_of_week_source="unknown_constant_zero")
            if model == "staeformer":
                job.update(global_query_chunk=1024, spatial_attention="global_fp32_checkpointed_query_sdpa")
            else:
                job.update(early_stopping_patience=None)
    else:
        inputs.inventory(city, True)
        _, standard = inputs.dataset(city, ds, freq)
        (setting,) = [i for i, row in enumerate(c.SETTINGS) if row[:3] == (ds, KEY, freq)]
        require(read(package(city)/"datasets"/ds/"penetration_schedule.json") == c.schedule(city,setting), ds)
        job.update(hashes=scales(package(city), ds, KEY)[2], calendar_known=True,
                   algorithm_version=c.variable.ALGORITHM_VERSION)
    special = city == "tartu" and freq == "day"
    job.update(source=city, windows=windows(city), schedule_sha256=standard, test_schedule_seed=span.ROLL if special else 42,
               test_schedule_sha256=test_key if special else standard, test_protocol=span.MODULE if special else "standard")
    if special:
        job["observation_receipt_sha256"] = read(span.receipt())["sha256"]
    job["reference"] = prior(job)


def matrix():
    if WIDE:
        from . import chicago, span
        test_key = span.verify()
    jobs = []
    params = {m: parameters(m) for m in MODELS}
    for freq in FREQ:
        ds = dr.variable_dataset_id(freq, .05, UPPER)
        require(ds == f"variable_{freq}_{KEY}", ds)
        for city,n in N.items():
            root = package(city)
            sampling = root/"datasets"/ds/"sampling_seeds"
            for m in MODELS:
                task = task_spec("AllSpC2All" if m == "MSTT" else "I2I")
                number = f"{len(jobs)+1:02d}"
                run = f"city_{BATCH}_{number}"
                exp = f"current_{dr.CITY_VERSIONS[city]}_{m.lower()}_{task.name.lower()}_{BATCH}"
                if WIDE:
                    exp = f"current_{city}_{freq}_{m.lower()}_{task.name.lower()}_{KEY}_{BATCH}"
                base = dr.shrp2_results_root() if city == "shrp2" else dr.city_results_root(city)
                path = dr.sampling_run_results_dir(base, task.input_type, task.target_type, KEY, 42,
                    source=city, physical_version=dr.city_physical(city), dataset_id=ds, model_name=m, experiment_id=exp, run_id=run)
                rel = path.relative_to(dr.output_root())
                cfg = params[m].copy()
                cfg.update(number=number, city=city, revision=dr.CITY_VERSIONS[city], source_version=SOURCES.get(city,{}).get("version"),
                           dataset_id=ds, frequency=freq, num_nodes=n, task=task.name, model_name=m, batch=BATCH,
                           input_type=task.input_type, target_type=task.target_type, input_channels=list(task.input_channels),
                           target_channels=list(task.output_channels), package_sha256=chicago.DATA if city == "shrp2" else DIGEST[city], release=RELEASE,
                           physical_definition_version=dr.city_physical(city), feature_version=SPEED, observation_key=KEY,
                           seed=42, model_seed=42, train_sampling_seed=42, fit_sampling_seed=42, schedule_seed=42,
                           evaluation_sampling_seeds=list(SEEDS), experiment_id=exp, run_id=run, result_rel=str(rel),
                           sampling_root=str(sampling), data_root=str(dr.sampling_window_root(sampling,42)),
                           output_root=str(base), protocol=MATRIX_VERSION, dates=DATES[city])
                if WIDE:
                    bind(cfg, test_key)
                    require(audit_rel(city,cfg).parent.name == BATCH, rel)
                parsed = dr.parse_canonical_run(rel)
                require(parsed.get("results_root") == f"{city}/training_results" and parsed["layout"] == "training"
                        and all(str(cfg[k]) == v for k,v in parsed.items() if k not in ("results_root","layout"))
                        and dr.resolve_training(path, rel) == path == final(cfg)
                        and rel.parts[-6] == task.baseline_leaf and work(cfg) != path, rel)
                jobs.append(cfg)
    require(len(jobs) == len({j["run_id"] for j in jobs}) == len({j["result_rel"] for j in jobs}) ==
            len({(j["city"], j["frequency"], j["model_name"]) for j in jobs}) == 24, "matrix")
    if WIDE:
        require(len({j["experiment_id"] for j in jobs}) == 24 and
                {m:sum(j["model_name"] == m for j in jobs) for m in MODELS} == dict.fromkeys(MODELS,8)
                and sum(j["test_schedule_seed"] != 42 for j in jobs) == 3, "unbalanced matrix")
    return jobs
