"""Seal the two new test days independently of model fitting and evaluation."""
import os
from pathlib import Path
import tempfile
import traceback

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
import task_runtime as rt
from dataset.city_training.contract import DATES, SEEDS, SOURCES, SPEED
from experiment_archive import read, record, require, sha
from MSTT import afr_runtime
from . import devices
from .protocol import BATCH, GEN, KEY, WIDE, local, mount, package, scratch

MODULE = "tartu_day_expected_span_p5_p35_v1"
DS = "variable_day_p5_p35"
DAYS = DATES["tartu"]["test"]
SOURCE = SOURCES["tartu"]
N = 4198
ROLL = 1290063813
require(WIDE and KEY == "p5_p35" and DAYS == ["2023_06_11", "2023_06_14"], BATCH)


def sim():
    return ar.safe(dr.output_root(), Path("tartu/simulation_data/versions") / SOURCE["version"])


def truth(day):
    require(day in DAYS, day)
    return package("tartu") / "shared/sequence_targets_12step/test" / (day + ".npz")


def relative():
    return Path("tartu/training_results/audits/city_reconstruction") / BATCH / "products/observations/all" / GEN


def receipt():
    return scratch() / "receipts/observations.json"


def verify():
    result = read(receipt())
    base = ar.verify(result)
    require(base == dr.output_root() / relative(), base)
    qc = read(base / "qc.json")
    key = sha(base / "schedule.json")
    require(qc["passed"] and qc["units"] == 10 and qc["schedule_sha256"] == key
            == sha(scratch() / "schedule.json") and read(base / "execution.json")["batch"] == BATCH, qc)
    from MSTT.tartu_day.observations import probabilities
    spec = read(base / "schedule.json")
    require(all(spec[k] == v for k, v in probabilities().items()) and spec["raw"]["source"] == SOURCE
            and spec["dataset_id"] == DS and spec["observation_key"] == KEY, "wrong schedule")
    for day in DAYS:
        for seed, unit in zip(SEEDS, read(base / day / "units.json"), strict=True):
            path = base / day / f"seed_{seed}.npz"
            require(unit["date"] == day and unit["seed"] == seed and unit["schedule_sha256"] == key
                    and unit["file"]["sha256"] == sha(path) and unit["truth_sha256"] == spec["truth"][day]
                    and unit["vehicle_sha256"] == sha(path.with_suffix(".csv"))
                    and unit["input_digest"] != unit["original_input_digest"], path)
    return key


def index(key, link=None):
    item = idx.event("audit", [MODULE, "observations", GEN], BATCH)
    execution = read(dr.output_root() / relative() / "execution.json")
    item.update(identity=f"Tartu R8 · {MODULE}/{GEN}", conditions=f"{DS} · {SOURCE['version']} · "
                f"independent_fcd_v1 · {SPEED} · 训练拟合与标准日程 42 · 新日程 {ROLL} · 车辆 42–46",
                code=execution["code"], time=execution["time"], archive=read(receipt()),
                runs="20261230T1414Z/g01 · 06-11、06-14 · 三模型共用",
                scope=f"10 份观测与原组、全量逐格核验通过 · 日程 {key}")
    if link:
        item["report_link"] = link
    return idx.update(item)


def prepare(fd):
    from MSTT.tartu_day import observations
    ready = scratch() / "sealed_observations"
    dest = dr.output_root() / relative()
    if not receipt().exists():
        if not ready.exists():
            require(not dest.exists() and not (dr.output_root() / ar.receipt_path(relative())).exists(),
                    "untracked old observations")
            folder = Path(tempfile.mkdtemp(prefix="observations-", dir=scratch()))
            code = idx.head()
            observations.build(folder, fd)
            record(folder / "execution.json", dict(batch=BATCH, generation=GEN, code=code, time=idx.timestamp(),
                   roots=dr.runtime_roots(), site=mount(), module=MODULE))
            record(folder / "manifest.json", ar.snapshot(folder))
            folder.rename(ready)
        files = ar.snapshot(ready)
        files.pop("manifest.json")
        require(files == read(ready / "manifest.json") and read(ready / "qc.json")["passed"], ready)
        who = dict(city="tartu", revision="R8", physical_definition_version="independent_fcd_v1",
                   batch=BATCH, generation=GEN, dataset_id=DS, module=MODULE, schedule=sha(ready / "schedule.json"))
        result = ar.archive(ready, relative(), who)
        require(ar.verify(result) == dest, result)
        record(receipt(), result)
    key = verify()
    index(key)
    print("observations verified", key, read(receipt()), flush=True)


if __name__ == "__main__":
    os.umask(0o027)
    mount()
    afr_runtime.guard_writes()
    lock = devices.acquire(local() / "observations.lock")
    require(lock is not None, "observations already running")
    with lock:
        require(rt.begin_task("city_reconstruction_" + BATCH) == scratch(), BATCH)
        try:
            prepare(lock.fileno())
        except BaseException as exc:
            record(scratch() / ("span_failure_" + idx.head() + "_" + str(os.getpid()) + ".json"),
                   dict(time=idx.timestamp(), detail=traceback.format_exc()))
            from experiment_delivery import audit_failure
            audit_failure(MODULE, exc, batch=BATCH, key=str(os.getpid()))
            raise
