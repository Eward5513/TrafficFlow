"""Fixed protocol. Only the controller deals with machine admission."""
from pathlib import Path

from data_root import code_root, xuancheng26_training_results_3s_root
from ..frozen.inventory import extraction_code
from ..frozen.store import KEYS, stopped
from ..full_representation import design as v4
from ..protocol import CHANNELS, NAME, read, require, sha

VERSION = "afr_temporal_flatten_two_stage_v5"
BATCH = "timee_afr_v5_temporal_flatten_two_stage_gpu4"
BASE = "ede423bc2c2bc11efaa55e1312acce3653c7ce3d"
GEN = "f364d9cf43bb4014a7f12a3172113517"
HERE = Path(__file__).resolve().parent
LIGHT = ["M16", "M64", "F16", "F64", "F64-MAE"]
EXTRA = ("C_30min", "C_day")
FIT = ("light", "T-MAE", "T-CE")
GPU = ("cache", "rebuild", *FIT, "test", "score")
STAGES = ("source", "prepare", *GPU, "audit", "threshold", "report")
MAE = v4.MAE


def boundary(req):
    if stopped(req):
        raise InterruptedError("STOP")


def methods(key):
    return LIGHT + ["T-MAE"] + (["T-CE"] if key in EXTRA else [])


def plan():
    slots = [[k, m] for k in KEYS for m in methods(k)]
    require(len(slots) == len(set(map(tuple, slots))) == 50, "matrix")
    return dict(protocol=VERSION, batch=BATCH, slots=slots, keys=KEYS, stages=list(STAGES),
                references=[v4.BASE, BASE], generations=[v4.GEN, GEN], model_seed=42, shuffle_seed=42,
                train_seed=42, fixed_route_seed=20261212, schedule_seed=42, scoring_seeds=list(range(42, 47)), channels=list(CHANNELS),
                cache="FP32 [277*1406,1152] by split/seed/date/slot 11..287/node, time then channel",
                inputs="AllSpC2All zscore, TOD8 + arranged_rest*24+hour, Adaptive32",
                heads={m: [96 if m.startswith("M") else 1152, 16 if m.endswith("16") else 64, 2]
                       for m in (*LIGHT, "T-MAE", "T-CE")},
                positions=dict(C="blocks.0.ffn_norm", E="head.norm"),
                candidates="two physical raw/final predictions per road-window; zeros included",
                ce="unweighted original production winner, near <= 1e-6*(1+max abs loss) to fixed bit",
                mae="hard ST on candidates, four-state final MAE + 0.5 raw MAE",
                inference="argmax logits, ties to 0", precision="FP32, no AMP/TF32, FP64 inflow aggregation",
                selection="earliest strict validation inflow minimum, equal five seeds",
                light=dict(batch_size=16384, optimizer="Adam", lr=.001, weight_decay=.0001,
                           minimum=10, epochs=50, patience=8, delta=.00001),
                tsf=dict(batch_size=16, eval_batch_size=32, optimizer="AdamW", learning_rate=.001,
                         weight_decay=.0001, clip_grad_norm=5., epochs=100, lr_scheduler="cosine",
                         lr_min=1e-6, lr_warmup_epochs=5, lr_warmup_init=1e-6),
                gpu_workers=4, storage="shared tmpfs train/validation, streamed test, physical archives on CPU2")


def paths():
    base = xuancheng26_training_results_3s_root()
    return (base/"operations"/NAME/BATCH, base/"audits"/NAME/BATCH,
            code_root()/"analysis"/NAME/"report/gpu4"/BATCH)


def test_score_root(req):
    # Fused test runs share a generation, retaining the separate score tree.
    return paths()[1]/"score"/(req["key"]+".test")/req["signature"]


def review4():
    return v4.paths()[2]/GEN


def inventory():
    folder = review4()
    path = folder/"artifact_manifest.json"
    require(v4.git("rev-parse", f"{BASE}:{path.relative_to(code_root())}") == v4.git("hash-object", str(path)),
            "v4 review manifest differs from pinned blob")
    items = {r["path"]: r for r in read(path)["files"]}
    for name in ("QC.json", "dataset_manifest.json", "selection_lock.json",
                 "classifier_metrics.csv", "metrics_by_day_seed.csv"):
        require(sha(folder/name) == items[name]["sha256"], name)
    qc = read(folder/"QC.json")
    require(qc["passed"] and qc["generation"] == GEN and qc["package"] == "combined"
            and set(qc["evaluated"]) == set(KEYS), qc)
    return dict(v3=v4.inventory(), v4=sha(path))


def fingerprint(stage):
    common = ["design", "scheduler", "__init__", "__main__", "resident"]
    extra = (["cache", "fit"] if stage in FIT else
             dict(source=[], prepare=["cache"], cache=["cache"], rebuild=["cache"],
                  test=["cache", "fit", "score"], score=["cache", "fit", "score"],
                  audit=["audit", "cache"], threshold=["audit"], report=["report"])[stage])
    files = [HERE/(name+".py") for name in common+extra]
    files.extend(HERE.parent/(n+".py") for n in ("cost_sensitive/repair", "full_representation/source",
                 "cost_sensitive/source", "frozen/extract", "cost_sensitive/evaluate", "full_representation/evaluate"))
    files.extend([code_root()/"MSTT/model/temporal_router/__init__.py",
                  code_root()/"reimplementation/common/experiment_protocol.py", HERE.parent/"frozen/fit.py"])
    if stage == "report":
        files.append(HERE/"README.md")
    shared = v4.fingerprint(stage if stage in ("report", "source", "threshold") else "evaluate")
    return {**shared, **extraction_code(), **{str(p.relative_to(code_root())): sha(p) for p in files}}
