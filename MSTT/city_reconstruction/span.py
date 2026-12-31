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


def read_day(job, seed, day):
    """Each reader checks the archived matrix, channel order, truth and original-input exclusion."""
    import numpy as np
    from dataset.city_training import contract as c, windows
    from . import inputs
    require(job["city"] == "tartu" and job["dataset_id"] == DS and day in DAYS and seed in SEEDS, job["run_id"])
    key = job["test_schedule_sha256"]
    root = dr.output_root()/relative()
    rec = read(receipt())
    marker = dr.output_root()/ar.receipt_path(relative())
    require(sha(marker) == rec["sha256"] == job["observation_receipt_sha256"] and
            sha(root/"schedule.json") == key, root)
    files = read(marker)["files"]
    path = root/day/f"seed_{seed}.npz"
    for name in ("schedule.json", f"{day}/units.json", f"{day}/seed_{seed}.csv", str(path.relative_to(root))):
        require(c.info(root/name) == files[name], name)
    (unit,) = [r for r in read(root/day/"units.json") if r["seed"] == seed]
    spec = read(root/"schedule.json")
    meta = inputs.city_meta("tartu")
    sx, sy, hashes = windows.scales(package("tartu"), DS, KEY)
    require(spec["fit"] == hashes == job["hashes"] and unit["date"] == day and unit["schedule_sha256"] == key
            and spec["graph"] == meta["graph_sha256"] and spec["node_order"] == meta["identity"]["node_order_sha256"]
            and spec["truth"][day] == unit["truth_sha256"] == sha(truth(day)), day)
    with np.load(path) as z, np.load(truth(day)) as a:
        require(z["date"] == day and z["seed"] == seed and z["schedule_sha256"] == key
                and z["vehicle_sha256"] == unit["vehicle_sha256"] == sha(path.with_suffix(".csv"))
                and z["channels"].tolist() == list(c.CHANNELS + c.EXTRA)
                and z["edge_ids"].tolist() == a["edge_ids"].tolist() == meta["ids"]
                and np.array_equal(z["window_start_slot"], np.arange(277))
                and np.array_equal(z["target_slot"], np.arange(11,288)), path)
        x, raw, y = z["x"], z["x_raw"], a["full_raw"][11:]
    require(inputs.digest(x) == unit["x_day"] and inputs.digest(raw) == unit["raw_day"] != unit["original_raw_day"]
            and inputs.digest(raw[...,0]) == unit["raw_inflow"] != unit["original_inflow"]
            and inputs.digest(y) == unit["y_day"] and unit["input_digest"] != unit["original_input_digest"]
            and np.array_equal(windows.normalize(raw, sx), x), path)
    evidence = dict(unit, city="tartu", dataset_id=DS, observation_key=KEY, split="test", sampling_seed=seed,
                    tasks=c.TASKS, hashes=hashes, pairing_max=0, label_residual=0, receipt=rec["sha256"])
    return dict(x=x, x_raw=raw, y=windows.normalize(y,sy), y_raw=y), evidence
