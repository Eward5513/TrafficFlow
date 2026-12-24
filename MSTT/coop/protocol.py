"""Single 30-minute cohort. No other dataset, arm or GPU queue is reachable here."""
import os
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha
from MSTT.frozen.protocol import (BASE, BRANCH, COUNTS, DAYS, PROJECT, RATE, SEEDS, TASK,
                                  configuration, digest, path_for, stable)

MODULE = "mstt_timee_high703_coop"
PLAN = PROJECT/"MSTT/configs/timee_high703_coop.json"
GROUPS = "DEABC"
DATASET = "variable_30min_p5_p15"
PICKS = {"I": "best_checkpoint.pt", "J": "best_by_loss_checkpoint.pt", "last": "last_checkpoint.pt"}
LIMIT = 3


def control():
    return rt.scheduler_dir("timee_high703_coop5_30min_v1")


def work(job):
    return rt.working_result(job["run_id"], job["result_rel"])


def scratch(s):
    return Path(s["scratch"])


def progress(key, **data):
    row = dict(time=idx.timestamp(), pid=os.getpid(), key=key, **data)
    record(control()/"progress"/(key+".json"), row)
    print(row, flush=True)


def design(batch, gen):
    p = read(PLAN)
    eq = dict(T=1, S=1, F=1)
    require(p["dataset_id"] == DATASET and p["max_devices"] == LIMIT and p["epochs"] == 10
            and p["terms"] == dict(A=dict(T=1, S=1), B=dict(F=1), C=dict(L=.5, F=.5), D=eq, E=eq)
            and p["fixed_T"] == "B" and p["detach_T_in_F"] == "E"
            and p["physical_definition_version"] == dr.PHYSICAL_DEFINITION_VERSION == "independent_fcd_v1"
            and p["task"] == TASK and p["observation_key"] == RATE
            and p["learning_rate"] == 1e-5 and p["warmup_prefix"] and p["t_initial"] == 5, PLAN)
    jobs = {}
    for g in GROUPS:
        run = batch+"_coop_"+g+"_30min"
        exp = "timee_high703_coop_"+g.lower()+"_v1"
        root = path_for(DATASET, exp, run)
        jobs[g] = dict(key=g, dataset_id=DATASET, run_id=run, experiment_id=exp, freq="30min",
                       result_rel=str(root.relative_to(dr.output_root())))
        for split in ("validation", "test"):
            path = dr.audit_generation_dir(root.parents[2], "coop_"+split, batch, gen)
            jobs[g][split] = str(path.relative_to(dr.output_root()))
    joint = ar.RESULTS/"audits"/MODULE/batch/"products/report/all"/gen
    rel = {k: str(joint.with_name(gen+"_"+k)) for k in ("seal", "score", "review")}
    for g, j in jobs.items():
        rel[g+"_training"] = j["result_rel"]
        for split in ("validation", "test"):
            rel[g+"_"+split] = j[split]
    require(len(set(rel.values())) == len(rel) == 18, "duplicate destination")
    return p, jobs, rel


def settings(s, g):
    j = s["jobs"][g]
    cfg = configuration(j)
    p = s["plan"]
    cfg.update(epochs=10, task=TASK, penetration=RATE, schedule_seed=42, learning_rate=p["learning_rate"],
               warmup_prefix=True, t_initial=5, output_root=str(dr.output_root()), batch=s["batch"],
               source_digest=s["input_sha"], coop=p, group=g, lr_table=s["lr"], revision=s["revision"])
    return cfg


def receipt(name):
    return read(control()/"receipts"/(name+".json"))


def product(s, name):
    return dr.output_root()/s["paths"][name]


def opened(s):
    folder = product(s, "seal")
    z, token = read(folder/"freeze.json"), read(folder/"opening.json")
    proof = receipt("seal")
    require(proof["path"] == s["paths"]["seal"] and sha(dr.output_root()/proof["receipt"]) == proof["sha256"]
            and read(dr.output_root()/proof["receipt"])["files"]["freeze.json"]["sha256"] ==
            token["sha256"] == sha(folder/"freeze.json") and token["utc"] > z["utc"]
            and z["jobs"] == s["jobs"] and z["batch"] == token["batch"] == s["batch"]
            and z["input_sha"] == s["input_sha"] and z["plan"] == s["plan"]
            and set(z["fits"]) == set("0ABCDE") and set(z["selected"]) == set(GROUPS)
            and all(z["validation"][g] == receipt(g+"_validation") for g in GROUPS), "test barrier")
    return z


def inputs(s):
    p = scratch(s)/"inputs.json"
    require(sha(p) == s["input_sha"], p)
    return read(p)


def windows(s, cfg, identity, split, seed):
    import numpy as np
    from MSTT.config import task_spec
    from MSTT.data.mapped_windows import open_mapped_split
    from MSTT.time_calendar import attach
    if split == "test":
        opened(s)
    require(split in COUNTS and seed in ([42] if split == "train" else SEEDS), split)
    root = dr.sampling_window_root(cfg["sampling_root"], seed)
    task = task_spec(TASK)
    d = open_mapped_split(root, RATE, split, input_type=task.input_type, target_type=task.target_type,
                          n_his=12, num_nodes=1406, output_steps=1, expected_count=COUNTS[split],
                          cache_dir=scratch(s)/"mapped")
    files = {str(root/RATE/split/day/(k+".npz")) for day in DAYS[split] for k in ("all_sp_c", "all")}
    require(len(d) == COUNTS[split] and d.manifest["days"] == DAYS[split]
            and {r["path"]:r["sha256"] for r in d.manifest["sources"]} == {p:identity["windows"][p] for p in files}
            and np.array_equal(d.target_slot, np.tile(np.arange(11,288), len(DAYS[split])))
            and np.array_equal(d.window_start_slot, d.target_slot-11), (split, seed))
    return attach(d, split)


def build(cfg, identity):
    from MSTT.config import task_spec
    from MSTT.data.graph import load_r_graph
    from MSTT.data.dataset import target_scaler
    from MSTT.data.road_flow_classes import resolve_softmix_classes
    from MSTT.frozen.protocol import teacher
    base = Path(cfg["data_root"])
    graph, info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                               window_node_mapping=base/"node_mapping.csv", expected_nodes=1406,
                               direction=cfg["spatial_direction"])
    table = resolve_softmix_classes(cfg.copy())
    require(info["node_ids"] == table["road_ids"] and info["graph_sha256"] == identity["sources"]["graph"]
            and digest(table["road_class_id"] >= 2) == identity["high_mask"]
            and digest(table["flow_decile"]) == identity["deciles_sha"], "graph or class")
    scale = target_scaler(base, task_spec(TASK))
    nets = {}
    for k, ref in identity["parents"].items():
        nets[k] = teacher(cfg, graph, *scale, dict(ref, sources=identity["sources"],
                                                 train_sha256=identity["train_sha256"]))
    return nets, table, scale


def authenticate(s):
    """Only manifests, hashes and training evidence for deferred test members."""
    import numpy as np
    from MSTT.frozen.protocol import inspect
    from MSTT.high703.protocol import plan
    from analysis.mstt_timee_as_fusion4 import sources as old
    from analysis.mstt_timee_as_fusion4.protocol import PIN, ROOTS
    from reimplementation.common.experiment_protocol import libcity_cosine_lr
    job = s["jobs"]["D"]
    cfg = configuration(job)
    p = s["plan"]
    progress("check", phase="parent identities and opaque input hashes")
    identity = inspect(job, plan(), defer_test=True)
    base = ar.cpu_root()
    seal = base/ar.RESULTS/"audits/mstt_timee_as_fusion4"/p["as_seal"]
    require(sha(seal/"freeze.json") == p["as_sha256"] == read(seal/"opening.json")["sha256"]
            and sha(base/ROOTS["seal"]/"freeze.json") == PIN, "source seal")
    previous = read(seal/"freeze.json")
    src = old.old_seal()["inputs"]["30min"]
    refs = previous["sources"]["30min"]["refs"]
    require(previous["flow12"] == PIN and all(src[k] == identity[k] for k in
            ("sources","train_sha256","high_mask","checkpoint","run","manifest","deciles_sha")), "source drift")
    suffix = {str(Path(path).relative_to(dr.data_root())):h for path,h in identity["windows"].items()}
    require(len(suffix) == len(src["windows"]) == 130 and all(
        [v for name,v in src["windows"].items() if name.endswith("/"+k)] == [h] for k,h in suffix.items()), "NPZ")
    identity.update(parents={}, refs={k:refs[k] for k in ("E","S_training","S_validation","S_replay")})
    for k, family in (("T","E"), ("S","S_training")):
        exp, run, epoch, h = p[k]
        rec = refs[family]
        root = path_for(DATASET, exp, run, rec["path"])
        marker = base/rec["receipt"]
        require(sha(marker) == rec["sha256"] and read(marker)["path"] == rec["path"]
                and read(marker)["files"]["best_checkpoint.pt"]["sha256"] == h, k)
        old.official("30min", "E" if k=="T" else "S", rec["path"], run, h, epoch, src, rec)
        saved = read(root/"resolved_config.json")
        require(all(saved[f] == cfg[f] for f in ("dataset_id","normalization_sha256","definition_sha256",
                "physical_definition_version","schedule_sha256","model_seed","evaluation_sampling_seeds"))
                and all(saved[f] == v for f,v in read(BASE).items() if f not in ("experiment_id","output_root"))
                and saved["calendar_sha256"] == identity["sources"]["calendar"], k)
        identity["parents"][k] = dict(file=str(root/"best_checkpoint.pt"), run=run, experiment=exp,
                                       epoch_zero_based=epoch-1, checkpoint=h, path=rec["path"])
    nets, table, _ = build(cfg, identity)
    cls = table["road_class_id"]
    require(np.bincount(cls).tolist()==[421,282,281,422] and np.array_equal(cls>=2,table["flow_decile"]>5)
            and read(base/refs["S_training"]["path"]/"initialization.json")["supervised"]==np.flatnonzero(cls>=2).tolist(),
            "High703 mask")
    # teacher() freezes the strict reload. parameter_count() counts only trainable elements.
    require(all(n.parameter_counts()==dict(total=699464, frozen=699464, trainable=0)
                for n in nets.values()), "frozen parent size")
    with np.load(base/refs["S_validation"]["path"]/"network.npz") as net:
        require(net["road_id"].tolist()==table["road_ids"] and np.array_equal(net["cls"],cls)
                and np.array_equal(net["decile"],table["flow_decile"]), "S axis")
    ar.verify(refs["S_validation"])
    identity["lr"] = [libcity_cosine_lr(i, base_lr=1e-5, t_initial=5, lr_min=1e-6, warmup_t=5,
                                        warmup_lr_init=1e-6, warmup_prefix=True) for i in range(10)]
    require(identity["lr"][5] == max(identity["lr"]) and abs(identity["lr"][5]-1e-5)<1e-16, "LR")
    for split in ("train","validation"):
        for seed in ([42] if split=="train" else SEEDS):
            progress("check", phase="cache", split=split, seed=seed)
            windows(s,cfg,identity,split,seed)
    stable(scratch(s)/"inputs.json",identity)
    progress("check", phase="authenticated", lr=identity["lr"], mask=identity["high_mask"])
