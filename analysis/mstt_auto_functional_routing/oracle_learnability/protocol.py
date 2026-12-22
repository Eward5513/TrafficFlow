"""Shared file conventions and the predeclared experimental design (stdlib only)."""
import csv
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from data_root import code_root, tmp_root, xuancheng26_training_results_3s_root

NAME = "mstt_auto_functional_routing"
SOURCE = "timee_afr_v1_gpu4"
SOURCE_COMMIT = "171b2828ff62a4937af7378e52852ba6f42be7a9"
BATCH = "timee_afr_v1_oracle_learnability_cpu2"
FREQ = ("30min", "1h", "2h", "day")
SEEDS = tuple(range(42, 47))
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
CHANNELS = STATES + ("average_speed_raw", "speed_observation_count")
VAL = [f"2023_04_{i}" for i in range(22, 26)]
TEST = [f"2023_04_{i}" for i in range(26, 31)]
DAYS = {"validation": VAL, "test": TEST}
N, W = 1406, 277
SIZE = N * W
BASE = "Base_TimeE"
GRID = [i / 20 for i in range(21)]
TREE = dict(max_iter=32, max_depth=4, max_leaf_nodes=12, min_samples_leaf=500,
            learning_rate=.1, l2_regularization=1., early_stopping=False, random_state=42,
            categorical_features=[0, 1], max_bins=128)
CAP = 200000
CONTROLS = ["actual", "fixed_bit", "permuted", "majority", "fixed", "fixed_task",
            "force_0", "force_1", "mean", "blend", "oracle_task", "oracle_inflow"]


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def paths(batch):
    result = xuancheng26_training_results_3s_root() / "audits" / NAME / batch
    scratch = tmp_root() / "trafficflow/tasks" / batch
    archive = code_root() / "analysis" / NAME / "report/cpu2" / batch
    return result, scratch, archive


def source_file(path):
    from experiment_archive import evidence
    path = Path(path)
    if path.is_relative_to(code_root()/"analysis") and "report" in path.parts and path.suffix.lower() != ".md":
        return evidence(path)
    return path


def sha(path):
    path = source_file(path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    path = source_file(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + uuid4().hex)
    with tmp.open("w", encoding="utf-8") as file:
        if isinstance(data, str):
            file.write(data)
        else:
            json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def records(path):
    path = source_file(path)
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    require(fields, f"empty table {path}")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def folds():
    return [dict(id=d, fit=[x for x in VAL if x != d], holdout=[d]) for d in VAL] + [
        dict(id="refit", fit=VAL, holdout=TEST)]


def plan(versions, history):
    levels = dict(F0=["P4"], F1=["P1", "P2", "P3", "P4", "P5"],
                  F2=["P1", "P2", "P3", "P4", "P4HL", "P5"], F2logits=["P4", "P5"])
    if history:
        levels["F3"] = ["P4", "P5"]
    if not versions.get("scikit-learn"):
        levels = {k: [m for m in v if m != "P5"] for k, v in levels.items()}
    return dict(versions=versions, folds=folds(), sampling_seeds=SEEDS, levels=levels, level_order=list(levels),
                controls=CONTROLS + ["Base"], tree=TREE, grid_weight_1=GRID,
                physical_cap=CAP, seed=42, sampling="smallest BLAKE2b-64 big endian 42|date|slot|edge_id per day",
                selection="mean LODO final inflow MAE, exact ties by list order: stat_delta, stat_vote, then levels",
                features=dict(F0="road categorical, slot, sin/cos(2pi slot/288), arranged_rest",
                              F1="F0 + observed inflow/speed/count, inflow==0, count==0",
                              F2="F1 + final/raw [p0,p1,mean,p1-p0,abs(p1-p0)] per state, inflow p1>p0",
                              F2logits="F2 + logits 0,1 and 1-0",
                              F3="F2 + history six-channel last,mean,last-first,nonzero rate,mean abs step"
                              if history else "disabled"),
                channels=CHANNELS, road="implicit one-hot linear, two categorical digits radix 64 tree",
                missing="require finite, keep recorded zero fill and count flag",
                bins="fit quartiles, unique, searchsorted left, zero/missing separated for observations",
                targets=dict(P1="exact task winner", P2="exact inflow winner", P3="inflow CE weighted |delta|/mean",
                             P4="ridge delta", P4HL="ridge e_high-e_low", P5="HistGradientBoosting delta"),
                linear="fit zscore, sum loss + 10/2 L2 except intercept, CE 60 L-BFGS steps or NumPy fallback",
                stats="shrink road and hour-daytype to global (100), road-hour-daytype to parent mean (50), n/5",
                ties="Oracle exact fixed bit, predicted score 0 or equal HL predictions use calibration fixed",
                offsets="unclipped median abs residual and mean half-distance, inflow only")


def methods(spec, f3):
    return ["stat_delta", "stat_vote"] + [
        f"{level}_{model}" for level, models in spec["levels"].items()
        if level != "F3" or f3 for model in models]
