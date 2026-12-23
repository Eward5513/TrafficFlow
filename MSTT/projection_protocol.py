"""One TimeE frequency, three new runs and one pinned legacy source."""
import json
from pathlib import Path

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as runtime
from MSTT.afr_runtime import check_mount
from MSTT.count_protocol import BRANCH, NAME, BASE, SCRATCH, input_data
from MSTT.run_observation_correction import (CONFIG, OUT, RATE, ROOT, SEEDS, TASK, configuration,
                                             read, require, sources, write)

SPEC_FILE = CONFIG / "observation_correction/projection_30min.json"
SPEC = read(SPEC_FILE)
BATCH = SPEC["batch"]
OPS = BASE / "operations" / NAME / BATCH
AUDIT = BASE / "audits" / NAME / BATCH / "products/report/all"
DOCS = ROOT / "analysis" / NAME / "report/gpu4" / BATCH
MODES = dict(A="identity", B="uniform", C="global", D="dynamic")
FREQ = "30min"


def versions():
    files = sources()["training"]
    files[str(SPEC_FILE.relative_to(ROOT))] = ar.sha(SPEC_FILE)
    return dict(training=ar.identifier(files), protocol=ar.sha(Path(__file__)),
                runner=ar.sha(ROOT / "MSTT/run_projection_30min.py"),
                audit=ar.sha(ROOT / "analysis" / NAME / "projection_30min.py"))


def windows(data, cfg):
    """Reuse only a complete matching CPU2 mapping. Never rebuild another batch's cache."""
    from MSTT.data.mapped_windows import _fingerprint, _manifest_fresh

    old = SCRATCH / "timee_count_ste_gpu4_v1/windows/30min"
    new = dict(path=str(SCRATCH / BATCH / "windows"), readonly=False)
    check_mount(old)
    for seed in SEEDS:
        root = dr.sampling_window_root(cfg["sampling_root"], seed)
        for split, days in data["days"].items():
            if split == "train" and seed != 42:
                continue
            key = _fingerprint(root, RATE, split, "all_sp_c", "all", days, 12, 1406, 1)
            path = old / key / "manifest.json"
            if not path.is_file():
                return new
            m = read(path)
            expected = {str(root/RATE/split/d/n) for d in days for n in ("all_sp_c.npz", "all.npz")}
            if (m["days"] != days or m["directory"] != str(path.parent) or not _manifest_fresh(m, root)
                    or {src["path"] for src in m["sources"]} != expected
                    or any(ar.sha(Path(src["path"])) != src["sha256"] for src in m["sources"])):
                return new
    return dict(path=str(old), readonly=True)


def plan():
    from MSTT.config import validate_config
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory

    matrix = read(CONFIG / "observation_correction/matrix.json")
    parent = configuration(FREQ, "E")
    require(SPEC["parent"] == matrix["parent"] == "time_decomposition/tod_jointhour.json"
            and parent["run_id"] == matrix["controls"][FREQ] == "20261208T170949_d053eed0_e"
            and parent["experiment_id"] == "state_aux_gate_tod8_jointhour8_projected_all", "TimeE source")
    required = dict(dataset_id="variable_30min_p5_p15", observation_keys=[RATE], seed=42, model_seed=42,
                    train_sampling_seed=42, evaluation_sampling_seeds=SEEDS, target_mode="last-observed-step",
                    input_window=12, num_nodes=1406, d_model=96, num_heads=4, num_layers=1, ffn_hidden_dim=176,
                    value_embedding_mode="state_aux_gate", time_layout="tod_jointhour", head_type="flatten",
                    conservation_mode="projected", projection_weights="dynamic", count_projection="E",
                    projection_raw_loss_weight=0.5, projection_consistency_weight=0.0, monitor_enabled=True,
                    epochs=100, batch_size=16, eval_batch_size=32, early_stop_patience=None, amp="none",
                    max_train_batches=None, max_eval_batches=None, allow_tf32=False, result_write_mode="staging")
    require(parent["dataset_id"] == SPEC["dataset_id"] and all(parent[k] == v for k,v in required.items()),
            "TimeE controls")
    jobs = {}
    for arm, mode in MODES.items():
        cfg = dict(parent)
        if arm != "D":
            require(set(SPEC[arm]) == {"experiment_id", "projection_weights"}, arm)
            cfg.update(SPEC[arm], run_id=f"{BATCH}_{arm}", reference_config_path="MSTT/configs/"+SPEC["parent"])
        validate_config(cfg)
        path = run_directory(resolve_output_root(cfg), RATE, TASK, 42, cfg)
        if arm == "D":
            path = dr.training_candidates(path)[1]
        rel = str(path.relative_to(OUT))
        info = dr.parse_canonical_run(rel)
        require(info["layout"] == ("legacy" if arm == "D" else "training")
                and info["experiment_id"] == cfg["experiment_id"] and info["run_id"] == cfg["run_id"]
                and info["dataset_id"] == SPEC["dataset_id"] and info["physical_definition_version"] == "independent_fcd_v1"
                and info["model_name"] == "MSTT" and info["model_seed"] == "42" and info["observation_key"] == RATE
                and info["input_type"] == "all_sp_c" and info["target_type"] == "all"
                and cfg["projection_weights"] == mode, rel)
        jobs[arm] = dict(arm=arm, relative_path=rel, config=cfg, run_id=path.name)
        print("reuse" if arm == "D" else "train", arm, mode, rel, flush=True)
    control = jobs.pop("D")
    require(set(jobs) == set("ABC") and len({j["run_id"] for j in jobs.values()}) == 3
            and len({j["config"]["experiment_id"] for j in jobs.values()}) == 3
            and len({j["config"]["projection_weights"] for j in jobs.values()}) == 3
            and {(j["config"]["dataset_id"], j["config"]["model_seed"]) for j in jobs.values()}
            == {(SPEC["dataset_id"], 42)}, "training scope")
    data = input_data(FREQ, parent)
    batch = dict(batch=BATCH, branch=BRANCH, jobs=jobs, reuse=control, data=data, windows=windows(data, parent),
                 code=ROOT, scratch=runtime.tasks_root(), output=OUT, locks=runtime.gpu_lock_dir())
    return json.loads(json.dumps(batch, default=str))


def stage_index(job, scope, archive=None):
    rel = job["relative_path"]
    item = delivery.training_event(rel, BATCH)
    if item.get("archive") and archive is None:
        return
    info = dr.parse_canonical_run(rel)
    info.pop("results_root")
    info.update(frequency=FREQ, train_sampling_seed=42, eval_sampling_seeds=SEEDS)
    item.update(scope=scope, conditions=delivery.conditions(info), time=idx.timestamp())
    if archive:
        item["archive"] = archive
        item.pop("failure", None)
    idx.update(item)


def reuse(job):
    rel = job["relative_path"]
    marker = ar.REGISTRY / "objects" / SPEC["D"]["receipt"] / "verified.json"
    receipt = dict(path=rel, receipt=str(marker), sha256=ar.sha(OUT/marker))
    root = ar.verify(receipt)
    details = read(OUT/marker)
    sha = ar.sha(root/"best_checkpoint.pt")
    meta = read(root/"run_metadata.json")
    require(details["identity"] == delivery.training_info(root) and sha == SPEC["D"]["checkpoint_sha256"]
            and meta["best_epoch"] == 77 and meta["status"] == "completed"
            and not (root/"last_checkpoint.pt").exists(), rel)
    receipt.update(files=len(details["files"]), bytes=sum(v["bytes"] for v in details["files"].values()))
    stage_index(job, f"只读复用 D · TimeE 第 78 轮 · {sha} · 无末轮", receipt)
    return dict(sha=sha, archive=receipt)


def product(key):
    r = read(OPS/"receipts"/(key+".json"))
    path = Path(r["folder"])/"result.json"
    require(r["batch"] == BATCH and r["key"] == key and ar.sha(path) == r["sha256"], path)
    return read(path)


def scored(batch, generation):
    """Update the same audit row that deliver() will seal once all receipts pass."""
    runs = sorted(j["relative_path"] for j in [*batch["jobs"].values(), batch["reuse"]])
    destination = (DOCS/generation).relative_to(ROOT)
    item = idx.event("audit", [NAME, BATCH, generation, str(destination), runs], BATCH)
    if not item.get("archive"):
        item.update(identity=f"{NAME} / {generation}", conditions=SPEC["dataset_id"]+" / "+RATE,
                    runs="三项训练与只读 TimeE 已验收", scope="配对与科学 QC 通过，待核验 CPU2 联合原件")
        idx.update(item)


def deliver(batch):
    source = AUDIT / product("score")["generation"]
    require(ar.sha(source/"manifest.json") == product("score")["manifest"], source)
    for name, record in read(source/"manifest.json").items():
        path = ar.safe(source, name)
        require(path.stat().st_size == record["bytes"] and ar.sha(path) == record["sha256"], path)
    jobs = [*batch["jobs"].values(), batch["reuse"]]
    item = delivery.deliver(source, DOCS/source.name, module=NAME, batch=BATCH, generation=source.name,
                            runs=[j["relative_path"] for j in jobs], reports=["REPORT.md"],
                            scope="30min 守恒权重配对 QC 通过，A/B/C 从头训练，D 复用，模型与训练采样 42，评估采样 42–46")
    require(item["index"] == "written" and ar.verify(item["archive"]) == source, source)
    for j in jobs:
        rec = delivery.training_event(j["relative_path"], BATCH)
        rec["reports"] = item["reports"]
        rec["linked_audit"] = f'联合审计已核验 · {source.name} · {item["archive"]["receipt"]}'
        rec["scope"] = (f'{j["arm"]} · ' + ("只读复用 TimeE 第 78 轮，无末轮" if j["arm"] == "D"
                         else "100 轮完成，发布与 CPU2 逐文件核验通过"))
        idx.update(rec)
    return dict(archive=item["archive"], reports=item["reports"], index=item["key"])
