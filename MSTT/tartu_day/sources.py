"""Read only the pinned R8 package, the original day comparison and its three runs."""
import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import read, require, sha
from MSTT.city_reconstruction import inputs
from MSTT.city_reconstruction.protocol import package, parameters
from dataset.city_training.windows import scales
from .protocol import (BASE, DS, EXPECTED, GEN, KEY, MODELS, N, ORIGINAL, PHYSICAL, SEEDS, SOURCE,
                       SPEED, DIGEST, AUDITS, run_path, sim, DAYS)

COMPARISON = "c5f086bb0b49b3ce0401901638c0f0c29b644d82d176413ff5d04d7ba6e71922"


def comparison():
    return dr.city_results_root("tartu") / "audits/city_reconstruction" / ORIGINAL / "products/report/all/g01"


def sources():
    root = dr.output_root()
    old = comparison()
    rel = str(old.relative_to(root))
    ref = str(ar.receipt_path(rel))
    proof = dict(path=rel, receipt=ref, files=16, bytes=1808651, sha256=COMPARISON)
    index = idx.blob_at(BASE, idx.INDEX).decode()
    require(ar.verify(proof) == old and ref in index and rel in index
            and (old / "report.md").read_bytes() == idx.blob_at(BASE, f"analysis/tartu/{ORIGINAL}/report.md"), ref)
    receipts = read(old / "sources.json")
    plan = read(old / "plan.json")
    require(receipts == read(root / ref)["identity"]["runs"], ref)
    summary = [r for r in inputs.rows(old / "runs.csv") if r["frequency"] == "day"]
    require(len(summary) == 3, summary)
    meta = inputs.city_meta("tartu")
    sx, sy, hashes = scales(package("tartu"), DS, KEY)
    result = {}
    for model in MODELS:
        d = run_path(model)
        num, epoch, _, _ = EXPECTED[model]
        (entry,) = [r for r in summary if r["model"] == model]
        rc = receipts[d.name]
        audit = dr.audit_generation_dir(d.parents[2], "current_slot_qc", ORIGINAL, GEN)
        require(entry["run"] == d.name and int(entry["epoch"]) == epoch and rc["job"] == num
                and ar.verify(rc["training"]) == d and ar.verify(rc["audit"]) == audit
                and all(rc[k]["receipt"] in index and rc[k]["path"] in index for k in ("training", "audit")), d)
        cfg = read(d / "resolved_config.json")
        (job,) = [j for j in plan["jobs"] if j["run_id"] == d.name]
        parsed = dr.parse_canonical_run(d)
        parent = parameters(model)
        parent.update(output_root=str(dr.city_results_root("tartu")), experiment_id=d.parents[2].name, num_nodes=N)
        require(cfg == job and parsed.get("layout") == "training"
                and all(str(cfg[k]) == v for k, v in parsed.items() if k not in ("results_root", "layout"))
                and all(cfg[k] == v for k, v in parent.items())
                and cfg["dataset_id"] == DS and cfg["frequency"] == "day" and cfg["num_nodes"] == N
                and cfg["package_sha256"] == DIGEST["tartu"] and cfg["source_version"] == SOURCE["version"]
                and cfg["feature_version"] == SPEED and cfg["physical_definition_version"] == PHYSICAL
                and cfg["dates"]["test"] == DAYS and cfg["evaluation_sampling_seeds"] == list(SEEDS)
                and cfg["schedule_seed"] == cfg["train_sampling_seed"] == cfg["fit_sampling_seed"] == 42, d)
        x, y = len(cfg["input_channels"]), len(cfg["target_channels"])
        require(read(d / "input_identity.json") == dict(**meta, **hashes,
                input_scaler=[v[:x].tolist() for v in sx], target_scaler=[v[:y].tolist() for v in sy]), d)
        seal = read(d / "selection.json")["seal"]
        main = seal["choices"]["best_checkpoint.pt"]
        qc = read(audit / "qc.json")
        reload = read(d / "validation_reload.json")
        require(seal["run_id"] == d.name and seal["selection"] == "inflow_mae"
                and seal["history"] == sha(d / "training_history.json") and seal["config"] == sha(d / "resolved_config.json")
                and sha(d / "selection.json") == sha(audit / "selection.json") == reload["selection_sha256"]
                and reload["strict"] and reload["passed"] and reload["main"] == main == qc["main"]
                and main["epoch"] == epoch-1 and main["epoch_no"] == epoch and main["field"] == "selection_value"
                and sha(d / "best_checkpoint.pt") == main["sha256"] and qc == read(d / "qc.json")
                and qc["run_id"] == d.name and not any(qc["checks"].values())
                and read(d / "run_metadata.json")["qc"] == sha(d / "qc.json")
                and read(d / "checkpoint_comparison.json")["test_checkpoint"] == "best_checkpoint.pt", d)
        peak = read(d / "gpu_completed.json")
        require(peak == qc["peak"] and peak["code"] == entry["code"]
                and peak["reserved_mib"] >= peak["peak_mib"] > 0, peak)
        result[model] = dict(run=d.name, main=main, config=seal["config"], selection=sha(d / "selection.json"),
                             receipts=rc, original_comparison=proof, peak=peak)
        print("source verified", d.name, main, flush=True)
    return result
