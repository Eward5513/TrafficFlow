"""Immutable experiment and stage-specific implementation identities."""
from pathlib import Path
import subprocess

from data_root import code_root, data_root, output_root, xuancheng26_training_results_3s_root
from MSTT.afr_runtime import check_mount
from ..cost_sensitive.design import BATCH as V3, MAE, BA
from ..frozen.store import KEYS
from ..protocol import CHANNELS, NAME, read, require, sha

VERSION = "afr_independent_full_representation_v4"
BATCH = "timee_afr_v4_independent_full_representation_gpu4"
BRANCH = "exp/mstt-functional-routing"
BASE = "4a51969aeed933d60da37bd8f7fff3d896772106"
GEN = "cc17d47e17494db88a9c3276e75e801b"
METHODS = ["FULL_I_CE", "FULL_I_GAP_CE"]
STAGES = ["source", "fit", "evaluate", "threshold", "report"]
HERE = Path(__file__).resolve().parent


def plan():
    return dict(protocol=VERSION, batch=BATCH, keys=KEYS, priority=METHODS,
                slots=[[key, m] for key in KEYS for m in METHODS],
                references={key: dict(mean96=["I_CE", "I_GAP_CE", "P_CE"], Base="TimeE",
                                      random=("B" if key.startswith("C") else "D")+key[1:]) for key in KEYS},
                historical_commit=BASE, historical_generation=GEN, model_seed=42, shuffle_seed=42,
                train_seed=42, scoring_seeds=list(range(42, 47)), channels=list(CHANNELS),
                identity="dataset/split/seed/date/target_slot/edge_id; window-major node-minor",
                input="standardized [12,6], global node_index, actual TOD, arranged_rest",
                representation="gated Value32 | NID16 | TOD8 | JointHour8 | relative Adaptive32",
                initialization="fresh CPU defaults, joint optimization, identity gate",
                embedding_dropout_scope="base", embedding_dropout=.1, head_dropout=0,
                head="time-major flatten -> Linear(1152,16) -> SiLU -> Linear(16,2)",
                targets=dict(FULL_I_CE="inflow CE", FULL_I_GAP_CE="inflow CE * FP32(gap/train42_mean)"),
                precision="FP32, no AMP/TF32/compile; FP64 inflow errors, normalization and aggregation",
                deployment="argmax logits, ties to zero; select method only by validation inflow MAE",
                selection={MAE: "validation inflow MAE", BA: "validation production BA"},
                min_delta=dict(balanced_accuracy=.0001, inflow_mae=.00001), maximum=50,
                neural=dict(batch_size=16384, optimizer="Adam", lr=.001, weight_decay=.0001,
                            minimum=10, patience=8), threshold="validation p1 > t, tied groups, default by logits")


def paths():
    result = xuancheng26_training_results_3s_root()
    return (result/"operations"/NAME/BATCH, result/"audits"/NAME/BATCH,
            code_root()/"analysis"/NAME/"report/gpu4"/BATCH)


def mapping():
    mount = check_mount()
    canonical = Path(mount["source"].split(":", 1)[1])/output_root().relative_to(mount["mount"])
    return dict(mount=mount, canonical=str(canonical), mounted=str(output_root()), local_input=str(data_root()))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=code_root(), text=True, stderr=subprocess.STDOUT).strip()


def review():
    return code_root()/"analysis"/NAME/"report/cpu2"/V3/GEN


def inventory():
    folder = review()
    index = folder/"artifact_manifest.json"
    require(git("rev-parse", f"{BASE}:{index.relative_to(code_root())}") == git("hash-object", str(index)),
            "v3 review manifest differs from pinned Git blob")
    entries = {r["path"]: r for r in read(index)["files"]}
    names = ["QC.json", "plan.json", "source_manifest.json", "dataset_manifest.json",
             "selection_lock.json", "decision_manifest.json", "classifier_metrics.csv", "metrics_by_day_seed.csv"]
    for name in names:
        path = folder/name
        require(path.stat().st_size == entries[name]["bytes"] and sha(path) == entries[name]["sha256"], path)
    qc = read(folder/"QC.json")
    require(qc["passed"] and qc["generation"] == GEN and qc["package"] == "combined"
            and set(qc["main"]["evaluated"]) == set(KEYS) and qc["historical_v2"] == "partial", qc)
    return dict(index=sha(index), entries={n: entries[n] for n in names})


def fingerprint(stage):
    common = ["__main__", "design", "scheduler", "__init__"]
    parts = dict(source=["source"], fit=["fit", "inference"], evaluate=["evaluate", "inference"],
                 threshold=["threshold"], report=["report"])
    files = [HERE/(f+".py") for f in common + parts[stage]]
    shared = ["protocol", "run", "frozen/store", "frozen/runtime", "frozen/inventory", "cost_sensitive/design"]
    shared += dict(source=["samples", "evidence", "frozen/inventory", "frozen/extract", "cost_sensitive/source"],
                   fit=["frozen/fit", "frozen/classifiers"], evaluate=["cost_sensitive/evaluate",
                   "frozen/evaluate", "frozen/classifiers", "samples"], threshold=["cost_sensitive/threshold",
                   "frozen/classifiers"], report=["delivery", "cost_sensitive/report"])[stage]
    files.extend(HERE.parent/(f+".py") for f in shared)
    root = code_root()
    files.extend(root/f for f in ("data_root.py", "task_runtime.py", "MSTT/afr_runtime.py",
                                  "MSTT/run_time_decomposition.py"))
    if stage == "source":
        files.extend(root/f for f in ("MSTT/functional_routing.py", "MSTT/config.py",
                                      "reimplementation/common/data/state_windows.py", "MSTT/data/dataset.py"))
    if stage in ("fit", "evaluate"):
        files.extend(root/"MSTT"/(f+".py") for f in ("time_tables", "model/input_router", "model/embedding",
                                                      "model/auxiliary_gate", "model/adaptive_embedding"))
    if stage == "report":
        files.extend([HERE/"README.md", HERE/"MACHINE_CONTEXT_GPU4.md"])
    return {str(f.relative_to(root)): sha(f) for f in files}
