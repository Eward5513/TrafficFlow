"""Closed set of test inputs, immutable generations and stage receipts."""
from functools import lru_cache
from pathlib import Path
import sys

import data_root as dr
import task_runtime as rt
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import read, record, require, sha
from dataset.city_training.contract import DATES, SEEDS, SOURCES
from MSTT.city_reconstruction.protocol import (BATCH, BRANCH, DIGEST, AUDITS, GEN, KEY, MODELS, PHYSICAL, RELEASE,
                                               SPEED, mount, package)

BASE = "191e8d69ce416d4854c025beaf05b463b6061f99"
ORIGINAL = "20261230T1522Z"
MODULE = "tartu_day_expected_span_v1"
TASK = MODULE + "_" + BATCH
DS = "variable_day_p5_p15"
DAYS = DATES["tartu"]["test"]
SOURCE = SOURCES["tartu"]
N = 4198
ROLL = 1290063813
REPORT = f"analysis/tartu/{BATCH}/report.md"
EXPECTED = {"MSTT": ("22", 25, "1.112010", "0.005216"),
            "staeformer": ("23", 14, "1.011944", "0.002336"),
            "stid": ("24", 60, "1.150097", "0.001433")}
require(BATCH == "20261231T1348Z" and DAYS == ["2023_06_11", "2023_06_14"]
        and list(SEEDS) == list(range(42, 47)) and tuple(EXPECTED) == MODELS, BATCH)


@lru_cache(None)
def scratch():
    return rt.task_dir(TASK)


def local():
    return rt.scheduler_dir(TASK)


def common(product):
    base = dr.city_results_root("tartu").relative_to(dr.output_root())
    return base / "audits" / MODULE / BATCH / "products" / product / "all" / GEN


def sim():
    return ar.safe(dr.output_root(), Path("tartu/simulation_data/versions") / SOURCE["version"])


def truth(day):
    require(day in DAYS, day)
    return package("tartu") / "shared/sequence_targets_12step/test" / (day + ".npz")


def run_path(model):
    num = EXPECTED[model][0]
    task = "allspc2all" if model == "MSTT" else "i2i"
    x, y = ("all_sp_c", "all") if model == "MSTT" else ("inflow", "inflow")
    return dr.sampling_run_results_dir(dr.city_results_root("tartu"), x, y, KEY, 42,
        source="tartu", physical_version=PHYSICAL, dataset_id=DS, model_name=model,
        experiment_id=f"current_R8_{model.lower()}_{task}_{ORIGINAL}", run_id=f"city_{ORIGINAL}_{num}")


def destination(stage):
    if stage in MODELS:
        return dr.audit_generation_dir(run_path(stage).parents[2], MODULE, BATCH, GEN).relative_to(dr.output_root())
    require(stage in ("observations", "report"), stage)
    return common(stage)


def receipt_file(stage):
    return scratch() / "receipts" / (stage + ".json")


def official(stage):
    return ar.safe(dr.output_root(), destination(stage))


def schedule():
    return official("observations") / "schedule.json"


def identity(stage, sources):
    models = [stage] if stage in MODELS else MODELS
    return dict(city="tartu", revision="R8", dataset_id=DS, physical_definition_version=PHYSICAL,
                module=MODULE, batch=BATCH, generation=GEN, stage=stage,
                runs={run_path(m).name: sources[m]["receipts"] for m in models})


def index(stage, sources, scope, receipt=None, *, failure=None, report=None):
    item = idx.event("audit", [MODULE, stage, GEN], BATCH)
    models = [stage] if stage in MODELS else MODELS
    names = []
    for m in models:
        prefix = "AllSpC2All" if m == "MSTT" else "I2I"
        src = (sources or {}).get(m)
        if src:
            names.append(f'{prefix} {src["receipts"]["training"]["path"]} '
                         f'主轮 {src["main"]["epoch_no"]} SHA-256 {src["main"]["sha256"]} '
                         f'{src["receipts"]["training"]["receipt"]}')
    item.update(identity=f"Tartu R8 · {MODULE}/{stage}/{GEN}", code=idx.head(), time=idx.timestamp(),
        conditions=f'{DS} · {PHYSICAL} · {SPEED} · {SOURCE["version"]} · 数据 {RELEASE} · 06-11/14 · 采样 42–46 · '
                   f'模型与拟合、旧日程 42 · 补充 {ROLL} · p 10.347298/10.658883% → 9.275585/5.942252%',
        scope=scope, runs="只读复用 " + " · ".join(names) if names else "待核验")
    if receipt:
        # A later readback or report registration must retain the producing revision.
        execution = read(official(stage) / "execution.json")
        require(execution["stage"] == stage and execution["batch"] == BATCH
                and execution["generation"] == GEN, stage)
        item.update(archive=receipt, code=execution["code"], time=execution["time"])
    if failure:
        item["failure"] = failure
    else:
        item.pop("failure", None)
    if report and stage != "report":
        item["report_link"] = REPORT.removeprefix("analysis/")
    idx.update(item, {REPORT: report} if report and stage == "report" else None)
    return item


def publish(stage, sources, folder=None):
    """Resume at a sealed payload, a partially copied archive or an existing receipt."""
    mount()
    rel = destination(stage)
    marker = receipt_file(stage)
    who = identity(stage, sources)
    if marker.exists():
        receipt = read(marker)
    else:
        if folder is None:
            folder = official(stage)
            require((dr.output_root() / ar.receipt_path(rel)).is_file(), stage)
        require(read(folder / "qc.json")["passed"], stage)
        receipt = ar.archive(folder, rel, who)
    dest = ar.verify(receipt)
    require(dest == official(stage) and read(dest / "qc.json")["passed"]
            and read(dr.output_root() / receipt["receipt"])["identity"] == who, stage)
    if not marker.exists():
        record(marker, receipt)
    print(idx.timestamp(), "verified", stage, receipt, flush=True)
    return receipt


def sealed(stage, sources, build):
    """Never mutate completed stages. A failed builder leaves its attempt for diagnosis."""
    import tempfile
    ready = scratch() / "sealed" / stage
    if receipt_file(stage).exists() or (dr.output_root() / ar.receipt_path(destination(stage))).exists():
        return publish(stage, sources)
    if not ready.exists():
        ready.parent.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=stage + "-", dir=scratch()))
        build(folder)
        require(read(folder / "qc.json")["passed"], folder)
        record(folder / "execution.json", dict(code=idx.head(), batch=BATCH, stage=stage, generation=GEN,
               time=idx.timestamp(), command=[sys.executable, "-B", "-u", "-m", "MSTT.tartu_day"]))
        record(folder / "manifest.json", ar.snapshot(folder))
        mount()
        folder.rename(ready)
    files = ar.snapshot(ready)
    files.pop("manifest.json")
    require(files == read(ready / "manifest.json"), ready)
    return publish(stage, sources, ready)
