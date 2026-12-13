"""Shared audit protocol and filesystem boundaries (standard library only)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

from data_root import code_root, tmp_root
from task_runtime import validate_task_id

OPS = "mstt_temporal_mix_e_stage2_full_audit"
DATA = Path("xuancheng26/training_data_3s")
MAIN, LOSS = "best_by_inflow", "best_by_loss"
CHECKPOINTS = {MAIN: "best_checkpoint.pt", LOSS: "best_by_loss_checkpoint.pt"}
SEEDS = (42, 43, 44, 45, 46)
QUOTAS = (26, 26, 26, 25, 25)
SPLITS = ("validation", "test")
STATES = ("inflow", "outflow", "accumulation_start", "accumulation_end")
TABLES = dict(nid="embedding.node_embedding.weight", tod="embedding.time_tables.tod",
              jointhour="embedding.time_tables.jointhour", st="class_time.st_table", pe="class_time.pe_table")
PERMUTE = ("nid", "tod", "jointhour", "pe")
WEIGHTS = ("uniform", "train_product")
REPLACE = ("mean", "drop_space", "drop_time", "drop_interaction", "space_only", "time_only")
CONDITIONS = [
    "baseline", *("zero_" + name for name in TABLES), "zero_st_pe",
    *(f"permute_{name}_{seed}" for name in PERMUTE for seed in SEEDS[:3]),
    *(f"st_{mode}_{part}" for mode in WEIGHTS for part in REPLACE),
]
PROTOCOL = dict(atol=1e-4, rtol=1e-5, mae_atol=1e-4, sampling_seeds=SEEDS, probe_seed=42,
                quotas=QUOTAS, gradient_per_seed=4, conditions=CONDITIONS, states=STATES,
                wape="100*sum(abs(pred-y))/sum(abs(y))", bias="mean(pred-y)",
                mask="all finite, reject nonfinite", aggregation="equal seeds, sample std ddof=1; pooled from sums")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, default=scalar)


def scalar(value):
    if isinstance(value, Path):
        return str(value)
    return value.tolist()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(encode(value) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def check(test, reason):
    if not test:
        raise ValueError(str(reason))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def csv_table(path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for record in records:
            writer.writerow({k: encode(v) if isinstance(v, (list, tuple, dict)) or getattr(v, "ndim", 0) else v
                             for k, v in record.items()})
    if not os.environ.get("MSTT_REP_CACHE"):
        check(path.stat().st_size < 90 * 1024**2, f"oversize table {path}")


def package_key(job):
    return job.get("package_key", job["key"] if job["kind"] == "stage2" else None)


def roles(job):
    return tuple(job.get("roles", (MAIN, LOSS) if job["kind"] == "stage2" else (MAIN,)))


def controls(job):
    return job.get("control_source_ids", {k: job["frequency"] + "/" + k for k in ("e", "adaptive0")})


class Audit:
    def __init__(self, name):
        self.name = validate_task_id(name)
        base = tmp_root() / "trafficflow"
        self.root = base / "audits" / self.name
        self.control = base / "control" / OPS / self.name
        self.report = code_root() / "analysis" / Path(__file__).parent.name / "report" / self.name
        self.input = self.root / "input/TrafficFlow"
        self.source = self.root / "source/TrafficFlow"
        self.plan = self.control / "plan.json"
        self.stop = self.control / "STOP"
        check(not tmp_root().is_relative_to(code_root()), "TMP_ROOT must be outside the checkout")
        for p in (self.root, self.control):
            check(p.resolve().is_relative_to(tmp_root()), p)

    def load(self):
        self.config = read(self.plan)
        self.sources = self.config["sources"]
        self.cache = self.root / "cache" / self.config["fingerprint"]
        return self

    def run(self, key):
        return self.source / self.sources[key]["relative"]

    def package_index(self):
        from MSTT.class_time_data import INPUT_REL, VERSION, require
        index = read(self.input / INPUT_REL / "manifest.json")
        require((index["version"], index["expected"], index["ready"]), (VERSION, 20, 20), "package index")
        return index["packages"]

    def shard(self, stage, key):
        return self.cache / stage / key

    def prep(self, frequency):
        return self.shard("prepare", frequency)

    def status(self, stage, key):
        return self.control / stage / key / "status.json"

    def window(self, freq, seed):
        dataset = self.config["datasets"][freq]
        return self.input / DATA / "datasets" / dataset / f"sampling_seeds/seed_{seed}/flow/window_data"
