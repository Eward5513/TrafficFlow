"""GPU1 variable p5–p15 TimeE comparison. All new roles use the same train-only road partition."""
import csv
import json
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.count_protocol import BRANCH, NAME, input_data
from MSTT.projection_aux_truth import CHANNELS, source_manifest
from MSTT.run_observation_correction import (CONFIG, FREQ, OUT, RATE, ROOT, SEEDS, TASK,
                                              configuration, read, require, sources, write)
from MSTT.signed_projection_protocol import guard, sampling, windows

FILE = CONFIG/"observation_correction/flow_stock.json"
SPEC = read(FILE)
BATCH = "mstt-obs-flow-stock-active-gpu1-v1"
BASE = OUT/ar.RESULTS
OPS = BASE/"operations"/NAME/BATCH
PLAN = OPS/"batch.json"
STATUS = OPS/"status.json"
AUDIT = BASE/"audits"/NAME/BATCH/"products/report/all"
DOCS = ROOT/"analysis"/NAME/"report/gpu1"/BATCH
PACKAGE = ROOT/"analysis"/NAME/"flow_stock"
NEW = ("B","C","D")
ARMS = ("E0",*NEW)
PAIRS = (("B","A"), ("C","A"), ("C","B"), ("D*","A"), ("D","A"), ("D*","D"))


def versions():
    files = sources()["training"]
    for path in (FILE, *(ROOT/"MSTT"/(n+".py") for n in
                 ("flow_stock","afr_runtime","identity_runtime","nid_zero_tail","monitor_functional_routing",
                  "monitor_ffn_capacity","monitor_io_joint","monitor_road_experts","functional_routing"))):
        files[str(path.relative_to(ROOT))] = ar.sha(path)
    audit = {p.stem:ar.sha(p) for p in sorted(PACKAGE.glob("*.py"))}
    for path in (PACKAGE.parent/"audit.py",PACKAGE.parent/"counts/replay.py",
                 PACKAGE.parent/"signed_projection/replay.py"):
        audit[str(path.relative_to(ROOT))] = ar.sha(path)
    common = {n:ar.sha(ROOT/n) for n in ("experiment_archive.py","experiment_delivery.py","experiment_index.py",
              "MSTT/run_observation_correction.py","MSTT/count_protocol.py","MSTT/run_time_decomposition.py",
              "MSTT/run_local_observation_calibration.py","MSTT/run_signed_projection.py",
              "MSTT/signed_projection_protocol.py","MSTT/projection_aux_truth.py",
              "MSTT/run_flow_stock.py","MSTT/flow_stock_protocol.py")}
    return dict(training=ar.identifier(files), files=files, audit=audit, common=common)


def graph():
    nodes = {}
    for f in FREQ:
        nodes["reuse","E0_"+f] = []
        for a in ("C","B","D"):
            key = a+"_"+f
            nodes["train",key] = []
            nodes["archive",key] = [("train",key)]
        nodes["probe",f] = [("archive",a+"_"+f) for a in NEW]+[("reuse","E0_"+f)]
        nodes["seal_probe",f] = [("probe",f)]
        nodes["score",f] = [("seal_probe",f)]
    nodes["summary","all"] = [("score",f) for f in FREQ]
    return nodes


def train_mask(data):
    dates, ids = data["days"]["train"], data["edges"]
    root = dr.sequence_targets_dir()
    manifest = source_manifest(root)
    totals = np.zeros((1406,4), dtype=np.int64)
    windows_only = np.zeros_like(totals)
    prefix = {}
    hashes = {}
    for day in dates:
        p = root/"train"/(day+".npz")
        hashes[day] = ar.sha(p)
        require(hashes[day] == manifest[day]["sha256"] and manifest[day]["split"] == "train", p)
        with np.load(p) as z:
            y = z["full_raw"]
            require(y.shape==(288,1406,4) and z["channels"].tolist()==CHANNELS and z["edge_ids"].tolist()==ids
                    and str(z["date"])==day and np.array_equal(z["time_bin"], np.arange(288))
                    and np.isfinite(y).all() and (y>=0).all() and np.array_equal(y,y.round()),p)
            totals += y.sum(axis=0,dtype="i8")
            windows_only += y[11:].sum(axis=0,dtype="i8")
            prefix[day] = y[:11].copy()
    zero = ~totals.any(axis=1)
    target_zero = ~windows_only.any(axis=1)
    require(len(dates)==20 and zero.sum()==254 and np.array_equal(zero,totals[:,0]==0)
            and np.array_equal(target_zero,windows_only[:,0]==0) and not (zero & ~target_zero).any(),
            ("train-only zero roads",int(zero.sum())))
    # Last-step windows omit slots 0–10. Audit every difference without changing the full-day mask.
    excluded = []
    for j in np.flatnonzero(zero != target_zero):
        for day,values in prefix.items():
            for t in np.flatnonzero(values[:,j].any(axis=1)):
                excluded.append(dict(day=day,slot=int(t),index=int(j),road=ids[j],states=values[t,j].tolist()))
    require(excluded==[dict(day="2023_04_05",slot=2,index=570,road="34180201916",states=[1,1,0,0])],
            ("unexpected prefix activity",excluded))
    history = ar.evidence("analysis/mstt_road_pattern_nid_audit/road_statistics.csv")
    with history.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    for i, channel in enumerate(CHANNELS):
        part = [r for r in rows if r["channel"] == channel]
        require([r["edge_id"] for r in part] == ids and [int(r["node_index"]) for r in part] == list(range(1406))
                and np.array_equal([float(r["max"])==0 for r in part],totals[:,i]==0),channel)
    top = np.argsort(-windows_only[:,0],kind="stable")[:422]
    result = dict(dates=dates, sources=hashes, channels=CHANNELS, full_slots=288, formal_slots=277, ids=ids,
                  formal_zero=np.flatnonzero(target_zero).tolist(),prefix_only=excluded,
                  history=ar.sha(history), rule="all four channels exactly zero in all 5760 raw train slots",
                  totals=totals.tolist(), target_totals=windows_only.tolist(), mask=(~zero).tolist(),
                  Z=np.flatnonzero(zero).tolist(), S=np.flatnonzero(~zero).tolist(), top=top.tolist(),
                  zero_ids=np.asarray(ids)[zero].tolist(), active_ids=np.asarray(ids)[~zero].tolist())
    return dict(**result,sha256=ar.identifier(result))


def plan():
    from MSTT.config import validate_config, task_spec
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory
    matrix = read(CONFIG/"observation_correction/matrix.json")
    require(SPEC["parent"] == matrix["parent"] == "time_decomposition/tod_jointhour.json"
            and tuple(SPEC["frequencies"]) == FREQ and SPEC["batch"] == BATCH
            and [SPEC[a]["tsf_mode"] for a in NEW] == ["flow_stock_ffn","flow_stock_parallel","shared"]
            and task_spec(TASK).target_type == "all", SPEC)
    code = versions()["training"]
    required = dict(num_nodes=1406, input_window=12, target_mode="last-observed-step", d_model=96,
                    value_embedding_mode="state_aux_gate", time_layout="tod_jointhour", num_layers=1,
                    head_type="flatten", ffn_hidden_dim=176, num_heads=4, observation_keys=[RATE],
                    train_sampling_seed=42, evaluation_sampling_seeds=SEEDS, seed=42, model_seed=42,
                    projection_weights="dynamic", count_projection="E", joint_obs_lower_bound=False,
                    projection_supervision="all", projection_mlp_hidden_dim=32, conservation_mode="projected",
                    projection_consistency_weight=0., projection_raw_loss_weight=.5, loss="mae_raw",
                    clip_grad_norm=5., epochs=100, batch_size=16, eval_batch_size=32, lr_scheduler="cosine",
                    lr_warmup_epochs=5, learning_rate=.001, weight_decay=.0001, early_stop_patience=None,
                    max_train_batches=None, max_eval_batches=None, amp="none", allow_tf32=False,
                    monitor_enabled=True, lr_min=1e-6, lr_warmup_init=1e-6, chunked_eval=True, num_workers=0,
                    window_storage="mapped", result_write_mode="staging", channel_balance="none",
                    dropout=.1, attention_dropout=.1, embedding_dropout=.1, use_tod=False, use_dow=False,
                    embedding_dropout_scope="base", adaptive_embedding_dim=32, use_qk_norm=True, use_rope=True,
                    spatial_attention="global", attention_order="TS", tsf_mode="shared", spatial_checkpoint=True)
    jobs, reuse, data, caches = {}, {}, {}, {}
    for f in FREQ:
        parent = configuration(f, "E")
        require(parent["experiment_id"] == "state_aux_gate_tod8_jointhour8_projected_all"
                and parent["run_id"] == matrix["controls"][f] and not parent.get("projection_aux")
                and all(parent[k] == v for k,v in required.items()), f)
        data[f] = input_data(f, parent)
        require(data[f]["edges"] == data[FREQ[0]]["edges"], "road order")
        historical = read(dr.training_candidates(run_directory(resolve_output_root(parent),RATE,TASK,42,parent))[1]
                          /"resolved_config.json")
        for k,v in required.items():
            if k in ("result_write_mode","observation_keys","projection_weights","count_projection","tsf_mode"):
                require(historical.get(k,v)==v,(f,k))
            else:
                require(historical[k]==v,(f,k,historical[k],v))
        data[f]["sampling"] = sampling(f,parent,data[f])
        caches[f] = windows(f, data[f], parent)
        if not jobs:
            mask = train_mask(data[f])
        for arm in ARMS:
            key = f"{arm}_{f}"
            new = arm in NEW
            cfg = dict(parent)
            if new:
                cfg.update(SPEC[arm], run_id=f"{BATCH}_{key}", reference_config_path="MSTT/configs/"+SPEC["parent"],
                           monitor_mechanism_epochs=[1,10,30,60,90,100],
                           flow_stock=dict(arm=arm, signature=code, mask_sha256=mask["sha256"],
                                           supervised=mask["S"] if arm=="D" else None))
            validate_config(cfg)
            path = run_directory(resolve_output_root(cfg), RATE, TASK, 42, cfg)
            if not new:
                path = dr.training_candidates(path)[1]
            rel = str(path.relative_to(OUT))
            info = dr.parse_canonical_run(rel)
            require(info["layout"] == ("training" if new else "legacy") and info["run_id"] == cfg["run_id"]
                    and info["model_name"] == "MSTT" and info["model_seed"] == "42"
                    and info["observation_key"] == RATE and info["dataset_id"] == cfg["dataset_id"]
                    and info["physical_definition_version"] == "independent_fcd_v1"
                    and info["input_type"] == "all_sp_c" and info["target_type"] == "all"
                    and info["experiment_id"] == cfg["experiment_id"], rel)
            delta = {k:v for k,v in cfg.items() if v != parent.get(k)}
            if new:
                require(set(delta) <= {"run_id","experiment_id","reference_config_path","tsf_mode","monitor_mechanism_epochs","flow_stock"}, key)
            (jobs if new else reuse)[key] = dict(key=key, frequency=f, arm=arm, run_id=path.name,
                                                relative_path=rel, config=cfg, delta=delta)
            print("train" if new else "reuse", key, rel, flush=True)
    require(set(jobs) == {a+"_"+f for a in NEW for f in FREQ} and len(reuse) == 4
            and len({j["run_id"] for j in jobs.values()}) == len({j["relative_path"] for j in jobs.values()}) == 12
            and len({j["config"]["experiment_id"] for j in jobs.values()})==3, "matrix")
    for f in FREQ:
        require(data[f]["sampling"]["draws"].keys()==data[FREQ[0]]["sampling"]["draws"].keys()
                and all(v[0]==data[FREQ[0]]["sampling"]["draws"][k][0] for k,v in data[f]["sampling"]["draws"].items()),f)
    result = dict(batch=BATCH, branch=BRANCH, code=ROOT, training=code, jobs=jobs, reuse=reuse, data=data,
                  windows=caches, scratch=runtime.tasks_root(), locks=runtime.gpu_lock_dir(), output=OUT,
                  input=dr.data_root(), cpu2=ar.cpu_root(), gpu_policy="all_authorized_from_first_scan",
                  mask=mask, pairs=PAIRS, selection="D uses S with constant Z from matched TimeE",
                  graph={"/".join(n):list(map("/".join,p)) for n,p in graph().items()})
    return json.loads(json.dumps(result, default=str))


def index_training(job, scope, archive=None):
    item = delivery.training_event(job["relative_path"], BATCH)
    if item.get("archive") and not archive:
        return
    info = dr.parse_canonical_run(job["relative_path"])
    info.pop("results_root")
    info.update(frequency=job["frequency"], schedule_seed=42, train_sampling_seed=42, eval_sampling_seeds=SEEDS)
    item.update(scope=scope, conditions=delivery.conditions(info), time=idx.timestamp())
    if not item.get("archive"):
        item["code"] = idx.head()
    if archive:
        item.update(archive=archive)
        item.pop("failure", None)
    idx.update(item)


def receipt(stage, key):
    return OPS/"receipts"/stage/(key+".json")


def product(stage, key):
    row = read(receipt(stage, key))
    path = Path(row["folder"])/"result.json"
    require((row["stage"],row["key"],row["batch"]) == (stage,key,BATCH)
            and ar.sha(path) == row["sha256"], path)
    return read(path)


def group(batch, f):
    return {a:(batch["jobs"] if a in NEW else batch["reuse"])[a+"_"+f] for a in ARMS}


def generation(req):
    path = AUDIT / "_".join((req["stage"], req["key"], req["attempt"]))
    path.mkdir(parents=True, exist_ok=False)
    return path


def seal(path, jobs, label, reports=()):
    item = delivery.deliver(path, DOCS if reports else DOCS/path.name, module=NAME, batch=BATCH, generation=path.name,
                            runs=[j["relative_path"] for j in jobs], scope=label, reports=reports)
    require(item["index"]=="written" and ar.verify(item["archive"])==path, path)
    return item["archive"]
