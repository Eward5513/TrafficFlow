"""Signed TimeE on GPU1. The controls retain their original CPU2 identities."""
import json
import os
from pathlib import Path
import subprocess
import sys

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.count_protocol import BRANCH, NAME, input_data
from MSTT.run_observation_correction import (CONFIG, FREQ, OUT, RATE, ROOT, SEEDS, TASK,
                                             configuration, read, require, sources, write)

FILE = CONFIG / "observation_correction/signed_projection.json"
SPEC = read(FILE)
BATCH = "timee_signed_projection_abcd_gpu1_v1"
BASE = OUT/ar.RESULTS
OPS = BASE/"operations"/NAME/BATCH
PLAN = OPS/"batch.json"
STATUS = OPS/"status.json"
AUDIT = BASE/"audits"/NAME/BATCH/"products/report/all"
DOCS = ROOT/"analysis"/NAME/"report/gpu1"/BATCH
PACKAGE = ROOT/"analysis"/NAME/"signed_projection"
NEW = ("A","B","C","D")
ARMS = ("E0", *NEW)
PAIRS = tuple((a,"E0") for a in NEW) + tuple((a,"A") for a in NEW[1:]) + (("B","D"),("C","D"),("B","C"))
QC = dict(sum_atol=1e-6, replay_atol=1e-4, native_atol=1e-4, algebra_atol=1e-9,
          tie=1e-8, small=1e-4, bins=[1e-4,1e-3,1e-2,.1,1.])


def guard():
    """Check the configured export, pin its mount ID, and refuse writes after unmount."""
    cpu = ar.cpu_root()
    source, kind, mount = subprocess.check_output(
        ["findmnt","-n","-T",str(cpu),"-o","SOURCE,FSTYPE,TARGET"], text=True).split()
    dev = cpu.stat().st_dev
    require(os.access(cpu,os.W_OK|os.X_OK) and os.access(OUT,os.W_OK|os.X_OK), "publication permissions")
    def check():
        with open("/proc/self/mounts") as stream:
            if not any(v[:3] == [source,mount,kind] and "rw" in v[3].split(",")
                       for v in map(str.split,stream)):
                raise OSError("CPU2 export missing or read-only")
        if Path(mount).stat().st_dev != dev or cpu.stat().st_dev != dev:
            raise OSError("CPU2 filesystem changed")
    check()
    def hook(event,args):
        if event == "open":
            if not args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT):
                return
        elif event not in ("os.mkdir","os.rename","os.remove"):
            return
        for name in args[:2 if event=="os.rename" else 1]:
            if isinstance(name,(str,bytes)) and os.fsdecode(name).startswith(mount+"/"):
                check()
                break
    sys.addaudithook(hook)
    return dict(root=str(cpu), source=source, kind=kind, mount=mount, device=dev,
                in_place=cpu==OUT)


def versions():
    files = sources()["training"]
    for path in (FILE, *(ROOT/"MSTT"/(n+".py") for n in
                 ("projection_aux","projection_aux_truth","signed_projection","count_monitor",
                  "afr_runtime","identity_runtime","nid_zero_tail","monitor_functional_routing",
                  "monitor_ffn_capacity","monitor_io_joint","monitor_road_experts","functional_routing"))):
        files[str(path.relative_to(ROOT))] = ar.sha(path)
    audit = {p.stem:ar.sha(p) for p in sorted(PACKAGE.glob("*.py"))}
    for path in (PACKAGE.parent/"audit.py",PACKAGE.parent/"counts/replay.py",PACKAGE.parent/"counts/calibrate.py"):
        audit[path.stem+"_base"] = ar.sha(path)
    common = {n:ar.sha(ROOT/n) for n in ("experiment_archive.py","experiment_delivery.py","experiment_index.py",
              "MSTT/run_observation_correction.py","MSTT/count_protocol.py","MSTT/run_time_decomposition.py",
              "MSTT/run_local_observation_calibration.py","MSTT/run_signed_projection.py",
              "MSTT/signed_projection_protocol.py","MSTT/configs/observation_correction/local_calibration_144.json")}
    return dict(training=ar.identifier(files), files=files, audit=audit, common=common)


def graph():
    nodes = {}
    for f in FREQ:
        for arm in ("E0","H"):
            nodes["reuse",arm+"_"+f] = []
        for arm in NEW:
            key = arm+"_"+f
            nodes["train",key] = []
            nodes["archive",key] = [("train",key)]
        nodes["freeze",f] = [("archive",a+"_"+f) for a in NEW] + [("reuse",a+"_"+f) for a in ("E0","H")]
        prev = "freeze"
        for stage in ("validation_sources","validation_infer","validation","fit",
                      "test_sources","test_infer","test","score"):
            nodes[stage,f] = [(prev,f)]
            prev = stage
    nodes["summary","all"] = [("score",f) for f in FREQ]
    nodes["deliver","all"] = [("summary","all")]
    return nodes


def windows(f, data, cfg):
    from MSTT.data.mapped_windows import cache_root, open_mapped_split, FIELDS
    root = cache_root()
    manifests, arrays = {}, {}
    for seed in SEEDS:
        base = dr.sampling_window_root(cfg["sampling_root"], seed)
        for split, days in data["days"].items():
            if split == "train" and seed != 42:
                continue
            ds = open_mapped_split(base,RATE,split,input_type="all_sp_c",target_type="all",n_his=12,
                                   num_nodes=1406,output_steps=1,expected_count=277*len(days))
            m = ds.manifest
            key = m["fingerprint"]
            expected = {str(base/RATE/split/d/n) for d in days for n in ("all_sp_c.npz","all.npz")}
            require(ds.directory == root/key and m["days"] == days and m["directory"] == str(ds.directory)
                    and {s["path"] for s in m["sources"]} == expected
                    and all(ar.sha(Path(s["path"])) == s["sha256"] for s in m["sources"]), (f,key))
            manifests[key] = ar.sha(ds.directory/"manifest.json")
            for field in FIELDS:
                p = ds.directory/(field+".npy")
                st = p.stat()
                arrays[str(p)] = [st.st_size,st.st_mtime_ns,ar.sha(p)]
    require(len(manifests)==11,f)
    return dict(path=str(root), readonly=True, manifests=manifests, arrays=arrays)


def sampling(f, cfg, data):
    ds = Path(cfg["sampling_root"]).parent
    original = ar.safe(ar.cpu_root(),ds.relative_to(dr.data_root()))
    evidence = original/"audit/stage_vehicles.json"
    log, m, sched = read(evidence), read(ds/"dataset_manifest.json"), read(ds/"penetration_schedule.json")
    dates = sum((data["days"][k] for k in ("train","validation","test")),[])
    seconds = {"30min":1800,"1h":3600,"2h":7200,"day":86400}[f]
    require(m["fit_sampling_seed"]==42 and m["mode"]==sched["mode"]==f
            and sched["p_min"]==m["p_min"]==.05 and sched["p_max"]==m["p_max"]==.15
            and sched["segment_seconds"]==m["segment_seconds"]==seconds
            and log["complete_dataset"] and dates==log["dates"]==sched["dates"]
            and sorted(r["date"] for r in log["rows"])==dates, f)
    locked = {}
    for row in log["rows"]:
        day = row["date"]
        segments = [s for s in sched["segments"] if s["date"]==day]
        groups = [g for g in row["groups"] if g["dataset_id"]==cfg["dataset_id"]]
        require(row["ok"] and sorted(g["sampling_seed"] for g in groups)==SEEDS
                and len(segments)*seconds==86400 and len({g["sha256"] for g in groups})==5, (f,day))
        for g in groups:
            seed = g["sampling_seed"]
            csv = ds/"sampling_seeds"/f"seed_{seed}"/"sampled_vehicle"/RATE/(day+".csv")
            require(ar.sha(csv)==g["sha256"] and len(g["segments"])==len(segments)
                    and g["prefix_check"]==("day_prefix" if f=="day" else "segment_prefix")
                    and sum(s["selected_count"] for s in g["segments"])==g["selected_count"],csv)
            for i,(s,t) in enumerate(zip(segments,g["segments"])):
                require(s["segment_index"]==t["segment_index"]==i and s["start_s"]==t["start_s"]==i*seconds
                        and s["end_s"]==t["end_s"]==(i+1)*seconds and s["p"]==t["target_p"]
                        and .05<=s["p"]<=.15, (csv,i))
            locked[f"{day}/{seed}"] = [g["derived_seed"],g["sha256"]]
    return dict(sha256=ar.sha(evidence),draws=locked)


def plan():
    from MSTT.config import validate_config, task_spec
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory
    matrix = read(CONFIG/"observation_correction/matrix.json")
    require(SPEC["parent"] == matrix["parent"] == "time_decomposition/tod_jointhour.json"
            and tuple(SPEC["frequencies"]) == FREQ and SPEC["batch"] == BATCH
            and SPEC["alpha_proj"] == SPEC["lambda_aux"] == 1.
            and [SPEC[a]["direction"] for a in NEW] == ["off","linear","square","weight_square"]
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
                    window_storage="mapped", result_write_mode="staging")
    jobs, reuse, data, caches = {}, {}, {}, {}
    for f in FREQ:
        parent = configuration(f, "E")
        require(parent["experiment_id"] == "state_aux_gate_tod8_jointhour8_projected_all"
                and parent["run_id"] == matrix["controls"][f] and not parent.get("projection_aux")
                and all(parent[k] == v for k,v in required.items()), f)
        data[f] = input_data(f, parent)
        require(data[f]["edges"] == data[FREQ[0]]["edges"], "road order")
        data[f]["sampling"] = sampling(f,parent,data[f])
        caches[f] = windows(f, data[f], parent)
        for arm in (*NEW,"E0","H"):
            key = f"{arm}_{f}"
            new = arm in NEW
            cfg = configuration(f,"A") if arm == "H" else dict(parent)
            if new:
                cfg.update(experiment_id=SPEC[arm]["experiment_id"], run_id=f"{BATCH}_{key}",
                           reference_config_path="MSTT/configs/"+SPEC["parent"],
                           projection_weights="signed",
                           signed_projection=dict(direction=SPEC[arm]["direction"],alpha_proj=SPEC["alpha_proj"],
                                                  lambda_aux=None if arm=="A" else SPEC["lambda_aux"], signature=code))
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
                require(set(delta) <= {"run_id","experiment_id","reference_config_path","projection_weights","signed_projection"}, key)
            (jobs if new else reuse)[key] = dict(key=key, frequency=f, arm=arm, run_id=path.name,
                                                relative_path=rel, config=cfg, delta=delta)
            print("train" if new else "reuse", key, rel, flush=True)
    require(set(jobs) == {a+"_"+f for a in NEW for f in FREQ} and len(reuse) == 8
            and len({j["run_id"] for j in jobs.values()}) == len({j["relative_path"] for j in jobs.values()}) == 16
            and len({j["config"]["experiment_id"] for j in jobs.values()})==4, "matrix")
    for f in FREQ:
        require(data[f]["sampling"]["draws"].keys()==data[FREQ[0]]["sampling"]["draws"].keys()
                and all(v[0]==data[FREQ[0]]["sampling"]["draws"][k][0] for k,v in data[f]["sampling"]["draws"].items()),f)
    result = dict(batch=BATCH, branch=BRANCH, code=ROOT, training=code, jobs=jobs, reuse=reuse, data=data,
                  windows=caches, scratch=runtime.tasks_root(), locks=runtime.gpu_lock_dir(), output=OUT,
                  input=dr.data_root(), cpu2=ar.cpu_root(), gpu_policy="all_authorized_from_first_scan",
                  calibration=[a+"_"+f for f in FREQ for a in ARMS], qc=QC, pairs=PAIRS,
                  graph={"/".join(n):list(map("/".join,p)) for n,p in graph().items()})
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
    return {a: (batch["jobs"] if a in NEW else batch["reuse"])[a+"_"+f] for a in (*ARMS,"H")}


def joint(req):
    path = AUDIT / "_".join((req["stage"], req["key"], req["attempt"]))
    path.mkdir(parents=True, exist_ok=False)
    return path


def seal(path, jobs, label, reports=()):
    item = delivery.deliver(path, DOCS/path.name, module=NAME, batch=BATCH, generation=path.name,
                            runs=[j["relative_path"] for j in jobs], scope=label, reports=reports)
    require(item["index"] == "written" and ar.verify(item["archive"]) == ar.cpu_root()/path.relative_to(OUT), path)
    return item["archive"]
