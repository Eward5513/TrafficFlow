"""Locked eight-run TimeE auxiliary supervision matrix and stage dependencies."""
import json
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.afr_runtime import check_mount
from MSTT.count_protocol import BASE, BRANCH, NAME, SCRATCH, input_data
from MSTT.run_observation_correction import (CONFIG, FREQ, OUT, RATE, ROOT, SEEDS, TASK,
                                             configuration, read, require, sources, write)

FILE = CONFIG / "observation_correction/projection_aux.json"
SPEC = read(FILE)
BATCH = SPEC["batch"]
LIMIT = SPEC["gpu_limit"]
OPS = BASE/"operations"/NAME/BATCH
PLAN = OPS/"batch.json"
STATUS = OPS/"status.json"
AUDIT = BASE/"audits"/NAME/BATCH/"products/report/all"
DOCS = ROOT/"analysis"/NAME/"report/gpu4"/BATCH
PACKAGE = ROOT/"analysis"/NAME/"projection_aux"
ARMS = ("E0", "A", "B")
PAIRS = (("E0","A"), ("E0","B"), ("A","B"))


def versions():
    files = sources()["training"]
    for path in (FILE, ROOT/"MSTT/projection_aux.py", ROOT/"MSTT/projection_aux_truth.py",
                 ROOT/"MSTT/count_monitor.py", ROOT/"MSTT/afr_runtime.py"):
        files[str(path.relative_to(ROOT))] = ar.sha(path)
    audit = {p.stem: ar.sha(p) for p in sorted(PACKAGE.glob("*.py"))}
    for path in (PACKAGE.parent/"audit.py", PACKAGE.parent/"counts/replay.py", PACKAGE.parent/"counts/calibrate.py"):
        audit[path.stem+"_base"] = ar.sha(path)
    return dict(training=ar.identifier(files), files=files, audit=audit, protocol=ar.sha(Path(__file__)),
                runner=ar.sha(ROOT/"MSTT/run_projection_aux.py"), common=ar.sha(ROOT/"MSTT/count_protocol.py"))


def graph():
    nodes = {}
    for f in FREQ:
        for arm in ("A","B"):
            key = arm+"_"+f
            nodes["train",key] = []
            nodes["archive",key] = [("train",key)]
        nodes["freeze",f] = [("archive",a+"_"+f) for a in ("A","B")]
        prev = "freeze"
        for stage in ("validation_sources","validation_infer","validation","fit",
                      "test_sources","test_infer","test","score"):
            nodes[stage,f] = [(prev,f)]
            prev = stage
    nodes["summary","all"] = [("score",f) for f in FREQ]
    nodes["deliver","all"] = [("summary","all")]
    return nodes


def windows(f, data, cfg):
    from MSTT.data.mapped_windows import _fingerprint, _manifest_fresh
    old = SCRATCH/"timee_count_ste_gpu4_v1"/"windows"/f
    new = dict(path=str(SCRATCH/BATCH/"windows"/f), readonly=False)
    check_mount(old)
    manifests = {}
    for seed in SEEDS:
        root = dr.sampling_window_root(cfg["sampling_root"], seed)
        for split, days in data["days"].items():
            if split == "train" and seed != 42:
                continue
            key = _fingerprint(root, RATE, split, "all_sp_c", "all", days, 12, 1406, 1)
            path = old/key/"manifest.json"
            if not path.is_file():
                return new
            m = read(path)
            expected = {str(root/RATE/split/d/n) for d in days for n in ("all_sp_c.npz","all.npz")}
            if (m["days"] != days or m["directory"] != str(path.parent) or not _manifest_fresh(m, root)
                    or {src["path"] for src in m["sources"]} != expected
                    or any(ar.sha(Path(src["path"])) != src["sha256"] for src in m["sources"])):
                return new
            manifests[key] = ar.sha(path)
    return dict(path=str(old), readonly=True, manifests=manifests)


def plan():
    from MSTT.config import validate_config, task_spec
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory
    matrix = read(CONFIG/"observation_correction/matrix.json")
    require(SPEC["parent"] == matrix["parent"] == "time_decomposition/tod_jointhour.json"
            and tuple(SPEC["frequencies"]) == FREQ and LIMIT == 4 and BATCH == "timee_projection_aux_ab_gpu4_v1"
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
                    monitor_enabled=True, window_storage="mapped", result_write_mode="staging")
    jobs, reuse, data, caches = {}, {}, {}, {}
    for f in FREQ:
        parent = configuration(f, "E")
        require(parent["experiment_id"] == "state_aux_gate_tod8_jointhour8_projected_all"
                and parent["run_id"] == matrix["controls"][f] and not parent.get("projection_aux")
                and all(parent[k] == v for k,v in required.items()), f)
        data[f] = input_data(f, parent)
        require(data[f]["edges"] == data[FREQ[0]]["edges"], "road order")
        caches[f] = windows(f, data[f], parent)
        for arm in ("A","B","E0","H"):
            key = f"{arm}_{f}"
            new = arm in ("A","B")
            cfg = configuration(f,"A") if arm == "H" else dict(parent)
            if new:
                cfg.update(experiment_id=SPEC[arm]["experiment_id"], run_id=f"{BATCH}_{key}",
                           reference_config_path="MSTT/configs/"+SPEC["parent"],
                           projection_aux=dict(teacher=SPEC[arm]["teacher"], lambda_aux=SPEC["lambda_aux"],
                                               epsilon=SPEC["epsilon"], signature=code))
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
                require(set(delta) <= {"run_id","experiment_id","reference_config_path","projection_aux"}, key)
            (jobs if new else reuse)[key] = dict(key=key, frequency=f, arm=arm, run_id=path.name,
                                                relative_path=rel, config=cfg, delta=delta)
            print("train" if new else "reuse", key, rel, flush=True)
    require(set(jobs) == {a+"_"+f for a in ("A","B") for f in FREQ} and len(reuse) == 8
            and len({j["run_id"] for j in jobs.values()}) == len({j["relative_path"] for j in jobs.values()}) == 8
            and {SPEC[a]["teacher"] for a in ("A","B")} == {"mse4","mae4_inflow"}, "matrix")
    result = dict(batch=BATCH, branch=BRANCH, code=ROOT, training=code, jobs=jobs, reuse=reuse, data=data,
                  windows=caches, scratch=runtime.tasks_root(), locks=runtime.gpu_lock_dir(), output=OUT,
                  input=dr.data_root(), limit=LIMIT, graph={"/".join(n):list(map("/".join,p)) for n,p in graph().items()})
    return json.loads(json.dumps(result, default=str))


def index_training(job, scope, archive=None):
    item = delivery.training_event(job["relative_path"], BATCH)
    if item.get("archive") and not archive:
        return
    info = dr.parse_canonical_run(job["relative_path"])
    info.pop("results_root")
    info.update(frequency=job["frequency"], train_sampling_seed=42, eval_sampling_seeds=SEEDS)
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
    return {a: (batch["jobs"] if a in ("A","B") else batch["reuse"])[a+"_"+f] for a in (*ARMS,"H")}


def joint(req):
    path = AUDIT / "_".join((req["stage"], req["key"], req["attempt"]))
    path.mkdir(parents=True, exist_ok=False)
    return path


def seal(path, jobs, label, reports=()):
    item = delivery.deliver(path, DOCS/path.name, module=NAME, batch=BATCH, generation=path.name,
                            runs=[j["relative_path"] for j in jobs], scope=label, reports=reports)
    require(item["index"] == "written" and OUT/item["archive"]["path"] == path, path)
    return item["archive"]
