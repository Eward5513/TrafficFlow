"""GPU4 observation experiment. Parent owns local coordination, children stage on CPU2."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

import data_root as roots
import task_runtime as runtime
from MSTT.afr_runtime import check_mount, guard_writes, resources, GIB
from MSTT.run_contract import assess_run, sha256_file
from MSTT.run_time_decomposition import GpuLease, query_gpus, start_ticks, cmdline

BATCH = "timee_obs_correction_gpu4_v1"
MODULE = "MSTT.run_observation_correction"
ROOT = roots.code_root()
OUT = roots.output_root()
RESULT = OUT / "xuancheng26/training_results_3s"
OPS = RESULT / "operations/mstt_observation_correction" / BATCH
SCRATCH = OUT / ".trafficflow-scratch" / BATCH
PACKAGE = ROOT / "analysis/mstt_observation_correction"
CONFIG = ROOT / "MSTT/configs"
FREQ = ("30min", "1h", "2h", "day")
SEEDS = list(range(42, 47))
TASK = "AllSpC2All"
RATE = "p5_p15"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n")
    os.replace(tmp, path)


def fingerprint(files):
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(files)}


def sources():
    train = [ROOT / name for name in ("task_runtime.py", "data_root.py", "MSTT/config.py",
             "MSTT/trainer.py", "MSTT/monitoring.py", "MSTT/observation_prior.py", "MSTT/update_monitor.py",
             "MSTT/time_calendar.py", "MSTT/time_tables.py", "MSTT/train.py", "MSTT/run_contract.py",
             "MSTT/prediction_archive.py", "MSTT/configs/time_decomposition/tod_jointhour.json",
             "MSTT/configs/observation_correction/matrix.json")]
    for folder in ("MSTT/model", "MSTT/data", "MSTT/utils", "reimplementation/common"):
        train.extend((ROOT / folder).rglob("*.py"))
    return dict(training=fingerprint(train), controller=sha256_file(Path(__file__)),
                audit=fingerprint(PACKAGE.glob("*.py")))


def configuration(freq, arm):
    from MSTT.config import overlay_args, load_config, validate_config
    matrix = read(CONFIG / "observation_correction/matrix.json")
    cfg = overlay_args(load_config(CONFIG / matrix["parent"]),
                       argparse.Namespace(dataset_id=f"variable_{freq}_p5_p15"))
    cfg["run_id"] = matrix["controls"][freq] if arm == "E" else f"{BATCH}_{arm}_{freq}"
    if arm != "E":
        cfg.update(matrix[arm])
    validate_config(cfg)
    require(cfg["physical_definition_version"] == "independent_fcd_v1", "physical version")
    return cfg


def plan(saved=None):
    from MSTT.train import resolve_output_root
    from MSTT.trainer import run_directory
    from MSTT.data.dataset import validate_state_package, input_scaler, target_scaler
    from MSTT.config import task_spec
    from experiment_archive import evidence as archived
    evidence = read(archived("analysis/mstt_time_decomposition/report/raw/metadata/run_evidence.json"))
    jobs, data, controls = {}, {}, {}
    for f in FREQ:
        for a in "EABC":
            cfg = configuration(f, a)
            if saved:
                previous = saved["controls"][f] if a == "E" else saved["jobs"][f"{a}_{f}"]
                cfg["result_rel"] = previous["relative_path"]
            path = run_directory(resolve_output_root(cfg), RATE, TASK, 42, cfg)
            cfg.pop("result_rel", None)
            job = dict(key=f"{a}_{f}", run_id=cfg["run_id"], relative_path=str(path.relative_to(OUT)),
                       parent=f"A_{f}" if a == "C" else None, config=cfg)
            if a != "E":
                jobs[job["key"]] = job
                continue
            row = next(x for x in evidence["runs"] if x["key"] == "E|" + f)
            require(row["run_id"] == path.name and row["experiment_id"] == cfg["experiment_id"], f)
            controls[f] = dict(job, sha256=row["archived_checkpoint_sha256"])
            root = Path(cfg["data_root"])
            package = validate_state_package(root, num_nodes=1406, n_his=12)
            days = package["days"]
            require([len(days[s]) for s in ("train", "validation", "test")] == [20, 4, 5], days)
            with (root / "node_mapping.csv").open() as stream:
                edges = [r["edge_id"] for r in csv.DictReader(stream)]
            require(len(set(edges)) == len(edges) == 1406, "edge keys")
            if data:
                require(edges == data[FREQ[0]]["edges"] and days == data[FREQ[0]]["days"], f)
            scales = [v.tolist() for v in (*input_scaler(root, RATE, task_spec(TASK)),
                                            *target_scaler(root, task_spec(TASK)))]
            require(list(map(len, scales)) == [6, 6, 4, 4], "non-global scaler")
            files = {}
            for seed in SEEDS:
                base = roots.sampling_window_root(cfg["sampling_root"], seed)
                for name in ("split_manifest.json", "node_mapping.csv", "state_normalization.json"):
                    require(sha256_file(base / name) == sha256_file(root / name), name)
                for split, dates in days.items():
                    if split == "train" and seed != 42:
                        continue
                    for day in dates:
                        for name in ("all_sp_c.npz", "all.npz"):
                            p = base / RATE / split / day / name
                            files[str(p)] = [p.stat().st_size, p.stat().st_mtime_ns]
            data[f] = dict(**package, edges=edges, scales=scales, files=files,
                           schedule=sha256_file(Path(cfg["sampling_root"]).parent / "penetration_schedule.json"))
    return dict(batch=BATCH, jobs=jobs, data=data, controls=controls, sources=sources(),
                scratch=str(SCRATCH), output=str(OUT), code=str(ROOT), locks=str(runtime.gpu_lock_dir()))


def receipt(key, stage):
    return OPS / "receipts" / key / (stage + ".json")


def train(job, stage):
    from MSTT.train import mstt_locations, resolve_output_root, _mstt_contract
    from MSTT.trainer import train_task, finalize_run
    cfg = job["config"].copy()
    cfg["result_rel"] = job["relative_path"]
    if job["parent"]:
        cfg["prior_binding"] = read(receipt(job["parent"], "archive"))["binding"]
    places = mstt_locations(cfg, TASK, RATE, resolve_output_root(cfg))
    dest, temp = places["official_run"], places["temp_run"]
    require(dest == OUT / job["relative_path"], dest)
    rid = job["run_id"]
    if stage == "archive":
        if not dest.exists():
            _mstt_contract(temp)
            runtime.publish_result(rid, places["result_rel"], contract=_mstt_contract, cleanup=False)
        _mstt_contract(dest)
        write(receipt(job["key"], "published"), dict(path=dest, time=time.time()))
        require(read(dest / "resolved_config.json")["run_id"] == rid, rid)
        manifest = {}
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                name = str(p.relative_to(dest))
                manifest[name] = [p.stat().st_size, sha256_file(p)]
                if temp.exists():
                    require(manifest[name][1] == sha256_file(temp / name), name)
        if temp.exists():
            require(set(manifest) == {str(p.relative_to(temp)) for p in temp.rglob("*") if p.is_file()}, rid)
        import torch
        from MSTT.model.functional_routing import digest
        ck = torch.load(dest / "best_checkpoint.pt", weights_only=False, map_location="cpu")
        require(ck["config"]["run_id"] == rid and "last_checkpoint.pt" in manifest, rid)
        binding = dict(relative_path=job["relative_path"], run_id=rid, epoch=ck["epoch"],
                       sha256=manifest["best_checkpoint.pt"][1], state_sha256=digest(ck["model_state_dict"].items()))
        from experiment_delivery import register_training
        delivery = register_training(dest, batch=BATCH)
        return dict(cpu2_verified=True, mount=check_mount(dest), files=manifest, binding=binding,
                    delivery=delivery["key"])
    require(not dest.exists(), f"collision {dest}")
    runtime.begin_task(rid)
    verdict = assess_run(temp, run_id=rid, epochs=100)
    print(verdict, flush=True)
    require(verdict["phase"] != "blocked", verdict)
    if verdict["phase"] == "finish":
        finalize_run(temp, device="cuda:0")
    elif verdict["phase"] != "complete":
        require(stage != "finish" or verdict.get("next_epoch") == 100, verdict)
        cfg["official_output_root"] = str(places["official_base"].relative_to(OUT))
        train_task(cfg, task=TASK, rate=RATE, output_root=places["write_base"])
    _mstt_contract(temp)
    return dict(trained=True, prior=cfg.get("prior_binding"), recovery=verdict)


def worker(request):
    req = read(request)
    key, stage = req["key"], req["stage"]
    folder = request.parent
    try:
        manifest = read(OPS / "batch.json")
        require(req["batch_sha"] == sha256_file(OPS / "batch.json"), key)
        if req["uuid"]:
            lock = runtime.gpu_lock_dir() / (req["uuid"] + ".lock")
            require(os.path.samestat(os.fstat(req["fd"]), lock.stat()), "lease")
            import torch
            require(torch.cuda.device_count() == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == req["uuid"], key)
            torch.cuda.set_device(0)
            torch.empty(1, device="cuda")
            require(any(c["uuid"] == req["uuid"] and os.getpid() in c["pids"]
                        for c in query_gpus().values()), "GPU handshake")
        write(folder / "handshake.json", dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), **req))
        os.environ["TRAFFICFLOW_TMP_ROOT"] = str(SCRATCH)
        os.environ["MSTT_OBS_SCRATCH"] = str(SCRATCH)
        if stage == "audit":
            from analysis.mstt_observation_correction.audit import audit
            result = audit(manifest, key, folder)
        elif stage == "report":
            from analysis.mstt_observation_correction.report import report
            result = report(manifest, folder)
        else:
            result = train(manifest["jobs"][key], stage)
        record = dict(request=req, pid=os.getpid(), finished=time.time(), **result)
        write(folder / "result.json", record)
        write(receipt(key, "train" if stage == "finish" else stage), record)
    except BaseException as exc:
        from experiment_delivery import audit_failure
        audit_failure("mstt_observation_correction", exc, batch=BATCH, key=stage+"/"+key)
        write(folder / "failure.json", dict(error=traceback.format_exc(), request=req))
        raise


def idle(c):
    return (not c["pids"] and (c["memory_free"] or 0) >= 12000 and c["uuid"].startswith("GPU-")
            and c["compute_mode"].lower().replace(" ", "_") in ("default", "exclusive_process"))


def lease(cards, batch=BATCH):
    while cards:
        i, c = cards.pop(0)
        token = GpuLease(c["uuid"])
        if not token.acquire(dict(batch=batch, pid=os.getpid(), time=time.time())):
            continue
        try:
            fresh = query_gpus(check_compute_mode=True).get(i)
            if fresh and fresh["uuid"] == token.uuid and idle(fresh):
                return token
        except Exception:
            token.release()
            raise
        token.release()


def launch(key, stage, token, rid):
    folder = OPS / "attempts" / key / stage / str(time.time_ns())
    folder.mkdir(parents=True)
    uid = token.uuid if token else ""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uid, NVIDIA_TF32_OVERRIDE="0", PYTHONDONTWRITEBYTECODE="1")
    for name in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TRAFFICFLOW_VALIDATION_CACHE"):
        env[name] = str(folder)
    for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "MSTT"):
        env[name + "_NUM_THREADS"] = "4"
    fd = token.handle.fileno() if token else None
    req = dict(key=key, stage=stage, run_id=rid, uuid=uid, fd=fd, attempt=str(folder),
               batch_sha=sha256_file(OPS / "batch.json"), sources=sources(), started=time.time())
    write(folder / "request.json", req)
    args = [sys.executable, "-B", "-u", "-m", MODULE, "--worker", str(folder / "request.json"), "--id", rid]
    with (folder / "worker.log").open("a") as log:
        p = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                             pass_fds=(fd,) if token else ())
    if token:
        token.handle.close()  # child holds the same open file description until exit
    record = dict(pid=p.pid, ticks=start_ticks(p.pid), folder=str(folder), stage=stage, uuid=uid, run_id=rid)
    write(OPS / "active" / (key + ".json"), record)
    return record


def live(record):
    pid = record["pid"]
    line = cmdline(pid)
    return (record["ticks"] == start_ticks(pid) and MODULE in line and record["run_id"] in line
            and record["folder"] in line)


def pending(batch, stage):
    work = []
    if stage in ("all", "train", "archive", "finish"):
        for key, job in sorted(batch["jobs"].items()):
            if receipt(key, "archive").exists():
                if not read(receipt(key, "archive")).get("delivery"):
                    work.append((key, "archive"))
                continue
            if receipt(key, "train").exists():
                work.append((key, "archive"))
            elif stage != "archive" and (not job["parent"] or receipt(job["parent"], "archive").exists()):
                if stage == "finish":
                    tmp = SCRATCH / "trafficflow/tasks" / job["run_id"] / job["relative_path"]
                    state = assess_run(tmp, epochs=100, run_id=job["run_id"])
                    if state["phase"] not in ("finish", "complete") and state.get("next_epoch") != 100:
                        continue
                work.append((key, "finish" if stage == "finish" else "train"))
    if stage in ("all", "audit", "report"):
        for f in FREQ:
            marker = receipt(f, "audit")
            if marker.exists() and read(marker)["request"]["sources"]["audit"] == sources()["audit"]:
                continue
            if stage != "report" and all(receipt(a+"_"+f, "archive").exists() for a in "ABC"):
                work.append((f, "audit"))
        if not work and all(receipt(f, "audit").exists() for f in FREQ):
            from experiment_delivery import accepted
            report = receipt("combined", "report")
            if not report.exists() or not accepted(read(report).get("delivery")) or any(
                    receipt(f, "audit").stat().st_mtime_ns > receipt("combined", "report").stat().st_mtime_ns
                    for f in FREQ):
                work.append(("combined", "report"))
    return work


def supervise(batch, stage):
    active = {p.stem: read(p) for p in (OPS / "active").glob("*.json")}
    failed = {}
    while True:
        check_mount(OPS)
        for key, r in list(active.items()):
            if live(r):
                continue
            marker = Path(r["folder"]) / "result.json"
            if not marker.exists():
                failed[key] = r
            del active[key]
            (OPS / "active" / (key+".json")).unlink(missing_ok=True)
        work = pending(batch, stage)
        if stage == "report" and not active and not failed and all(receipt(f, "audit").exists() for f in FREQ):
            work = [("combined", "report")]
        stop = (OPS / "STOP").exists()
        hw = resources()
        cards = query_gpus(check_compute_mode=True)
        ready = [(i, c) for i, c in cards.items() if idle(c)]
        for key, phase in work:
            if stop or key in active or key in failed:
                continue
            if ((len(active)+1)*4 > hw["cpus"] or (len(active)+1)*32*GIB > hw["available"]-hw["reserve"]
                    or shutil.disk_usage(OPS).free < 32*GIB):
                break
            gpu = phase in ("train", "finish", "audit")
            if not gpu and any(not r["uuid"] for r in active.values()):
                continue
            token = lease(ready) if gpu else None
            if gpu and not token:
                continue
            rid = batch["jobs"].get(key, {}).get("run_id", key)
            active[key] = launch(key, phase, token, rid)
            if phase == "report":
                stage = "reporting"
        status = dict(pid=os.getpid(), ticks=start_ticks(os.getpid()), heartbeat=time.time(), active=active,
                      failed=failed, waiting=work, resources=hw, devices=cards, stop=stop,
                      trained=[k for k in batch["jobs"] if receipt(k, "train").exists()],
                      verified=[k for k in batch["jobs"] if receipt(k, "archive").exists()],
                      audited=[f for f in FREQ if receipt(f, "audit").exists()])
        write(OPS / "status.json", status)
        if not active and (stop or not any(k not in failed for k, _ in work)):
            return 3 if stop else 2 if failed or (stage == "all" and len(status["verified"]) != 12) else 0
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("preflight", "all", "train", "finish", "archive", "audit", "report",
                                             "stop", "status"), default="all")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--id")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require(socket.gethostname() == "gpu4" and ROOT == Path.cwd() and not os.getenv("MSTT_AFR_DIRECT"), ROOT)
    guard_writes()
    os.environ["TRAFFICFLOW_BATCH_ID"] = BATCH
    if args.worker:
        worker(args.worker)
        return 0
    require(subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
            == "exp/mstt-observation-correction", "branch")
    if args.stage == "status":
        print((OPS / "status.json").read_text())
        return 0
    if args.stage == "stop":
        (OPS / "STOP").touch()
        return 0
    OPS.mkdir(parents=True, exist_ok=True)
    with (runtime.scheduler_dir(BATCH) / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(os.access(runtime.gpu_lock_dir(), os.W_OK) and os.statvfs(OPS).f_favail > 100000, OPS)
        p = OPS / "batch.json"
        batch = json.loads(json.dumps(plan(read(p) if p.exists() else None), default=str))
        if p.exists():
            require(args.resume, "existing batch requires --resume")
            old = read(p)
            require(old["sources"]["training"] == batch["sources"]["training"], "training implementation changed")
            require(all(old[k] == v for k, v in batch.items() if k != "sources"), "batch identity changed")
        else:
            for job in batch["jobs"].values():
                require(not (OUT / job["relative_path"]).exists(), job["relative_path"])
            write(p, batch)
        print(check_mount(), resources(), query_gpus(check_compute_mode=True), flush=True)
        if args.stage == "preflight":
            return 0
        return supervise(batch, args.stage)


if __name__ == "__main__":
    sys.exit(main())
