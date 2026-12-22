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


def source_file(path):
    """Resolve a single logical evidence member without restoring a report tree."""
    path = Path(path)
    if not {"report", "mstt_id_pretrain_ffn96"}.intersection(path.parts):
        return path
    if not path.is_relative_to(code_root()/"analysis"):
        return path
    rel = path.relative_to(code_root())
    if rel.parts[1] == "mstt_id_pretrain_ffn96":
        from experiment_archive import evidence
        return evidence(path)
    if len(rel.parts) >= 5 and rel.parts[2] == "report" and path.suffix != ".md":
        from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import audited_file
        return audited_file(code_root().joinpath(*rel.parts[:4]), Path(*rel.parts[4:]))
    return path


def label_package(path):
    """Materialize only the requested small classification input under CPU2 scratch."""
    import shutil
    from MSTT.class_time_data import FILES
    from experiment_archive import scratch, safe, identifier, locked, sha as checksum
    if not path.is_relative_to(code_root()/"analysis"):
        return path
    members = {n: source_file(path/n) for n in (*FILES, "manifest.json")}
    dest = scratch("class_time_inputs", identifier(str(path)), checksum(members["manifest.json"]))
    with locked(dest.parent/"input.lock"):
        for name, src in members.items():
            dst = safe(dest, name)
            if not dst.exists():
                temp = safe(dest, name+".partial")
                shutil.copyfile(src, temp)
                check(checksum(temp) == checksum(src), src)
                os.replace(temp, dst)
            check(checksum(dst) == checksum(src), src)
    return dest


def read(path):
    return json.loads(source_file(path).read_text(encoding="utf-8"))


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
    with source_file(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def check(test, reason):
    if not test:
        raise ValueError(str(reason))


def rows(path):
    with source_file(path).open(encoding="utf-8", newline="") as stream:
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


def finish_report(study, out, scope, finalize=None):
    """Keep per-run raw shards separate from the joint comparison and its receipt."""
    from experiment_delivery import handoff
    from experiment_archive import archive, verify, identifier, snapshot, RESULTS
    from data_root import training_candidates, audit_generation_dir
    sources = read(out/"sources.json")
    runs = {key: Path(job["relative"]) for key, job in sources.items()
            if job.get("bound") and job.get("relative")}
    module = study.report.parents[1].name
    receipts = {}
    if not getattr(study, "share96", False):
        for key, run in runs.items():
            for stage in ("static", "prediction", "gpu"):
                folder = study.shard(stage, key)
                if not folder.is_dir() or not any(p.is_file() for p in folder.rglob("*")):
                    continue
                identity = dict(run=str(run), stage=stage, key=key, digest=identifier(snapshot(folder)))
                experiment = training_candidates(run)[1].parents[1]
                target = audit_generation_dir(experiment, module, study.name, identifier(identity))
                receipts[stage+"/"+key] = archive(folder, target, identity)
        for freq in sorted({job["frequency"] for job in sources.values() if "frequency" in job}):
            folder = study.prep(freq)
            if folder.is_dir() and any(p.is_file() for p in folder.rglob("*")):
                token = identifier(snapshot(folder))
                target = RESULTS/"audits"/module/study.name/"products"/"prepare"/freq/token
                receipts["prepare/"+freq] = archive(folder, target, dict(frequency=freq, digest=token))
        write(out/"originals.json", receipts)
    for ref in receipts.values():
        verify(ref)
    if finalize:
        finalize()
    item = handoff(out, study.report, batch=study.name, generation=out.name, runs=runs.values(),
                   reports=["REPORT.md"], scope=scope)
    write(study.control/"deliveries"/(out.name+".json"), item)
    return item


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
