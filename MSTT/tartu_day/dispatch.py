"""Single GPU4 dispatcher with permanent cap, inherited UUID locks and risk checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import traceback
import uuid

import experiment_index as idx
import task_runtime as rt
from experiment_archive import read, record, require, sha, identifier
from MSTT.city_reconstruction import devices as gpu
from MSTT.city_reconstruction.dispatch import live, process, BUSY
from .inference import pending, predict
from .protocol import (BATCH, TASK, MODELS, local, mount, receipt_file, schedule, scratch, run_path)

ENTRY = "MSTT.tartu_day"


def telemetry(uid=None):
    rows = gpu.probe(uid)
    for row in rows.values():
        try:
            row["external"] = [process(pid) for pid in sorted(set(row["pids"]))]
        except (OSError, ValueError):
            row["valid"] = False
    return rows


def admit(series, budget):
    # The same device family, model, precision, attention tiling and evaluation
    # batch were used in the original run. Its allocator peak also covers fitting.
    if not all(r["valid"] and r["model"] == "NVIDIA GeForce RTX 4090" for r in series):
        return None
    low = min(r["free"] for r in series)
    if low < sum(budget.values()):
        return None
    if all(gpu.empty(r) for r in series):
        return "idle"
    if (series[0]["external"] and all(r["external"] == series[0]["external"] for r in series)
            and max(r["util"] for r in series) <= 35 and max(r["free"] for r in series)-low <= 128):
        return "shared"
    return None


def state_path():
    return local() / "dispatch.json"


def task_lock(model):
    return local() / (model + ".lock")


def folder(a):
    return scratch() / "attempts" / a["model"] / a["token"]


def event(state, name, **fields):
    gpu.check_limit(state["active"])
    row = dict(time=idx.timestamp(), event=name, active={k:v["uuid"] for k,v in state["active"].items()}, **fields)
    state["events"].append(row)
    record(state_path(), state)
    print(row, flush=True)


class Avoid(Exception):
    pass


@contextmanager
def watch(a, start):
    """Keep monitoring even if the parent is disconnected, stop this worker at batch boundaries."""
    path, uid, pid = folder(a), a["uuid"], os.getpid()
    stop = threading.Event()
    risk = []
    def monitor():
        try:
            with (path / "headroom.jsonl").open("x", buffering=1) as log:
                while not stop.is_set():
                    r = telemetry(uid)[uid]
                    rest = [p for p in r.get("external", []) if p["pid"] != pid]
                    print(json.dumps(r), file=log)
                    if (not r["valid"] or r["free"] < a["budget"]["margin"] + a["budget"]["growth"]
                            or rest != start["external"] or gpu.binding(uid) != a["lock"]):
                        risk.append(r)
                        return
                    stop.wait(0.7)
        except Exception as exc:
            risk.append(exc)
    def guard():
        if risk:
            if isinstance(risk[0], Exception):
                raise risk[0]
            raise Avoid(risk[0])
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        yield guard
        guard()
    finally:
        stop.set()
        thread.join()


def worker(model, token, job_fd, device_fd):
    state = read(state_path())
    a = state["active"][model]
    plan = read(scratch() / "plan.json")
    uid, p = a["uuid"], folder(a)
    require(token == a["token"] and a["lock"] == gpu.binding(uid) == plan["locks"][uid], token)
    gpu.verify_fd(int(job_fd), task_lock(model))
    gpu.verify_fd(int(device_fd), Path(a["lock"]["path"]))
    record(p / "worker.json", process(os.getpid()))
    code = 1
    try:
        mount()
        require(gpu.allowed() == {uid: plan["cards"][uid]} and idx.head() == a["code"]
                and state["batch"] == BATCH and a["schedule"] == sha(schedule()), uid)
        series = read(p / "admission.json")["series"]
        def under_lock():
            current = read(state_path())
            gpu.check_limit(current["active"])
            require(current["active"][model]["token"] == token and current["cap"] == 4 and pending(model)
                    and not receipt_file(model).exists() and gpu.binding(uid) == a["lock"], token)
            series.append(telemetry(uid)[uid])
            record(p / "recheck.json", series)
            if admit(series, a["budget"]) != a["mode"]:
                raise Avoid("worker recheck")
        under_lock()
        gpu.check_device(uid)
        import torch
        under_lock()
        with watch(a, series[-1]) as guard:
            guard()
            torch.cuda.set_device(0)
            props = torch.cuda.get_device_properties(0)
            require(str(props.uuid).removeprefix("GPU-").lower() == uid[4:] and torch.cuda.device_count() == 1, props)
            def confirm_resident():
                # Device enumeration may precede CUDA context creation. Require
                # the actual resident model's PID before consuming any window.
                deadline = time.monotonic() + 10
                while True:
                    guard()
                    snapshot = telemetry(uid)[uid]
                    require(snapshot["valid"] and gpu.binding(uid) == a["lock"], snapshot)
                    if os.getpid() in snapshot["pids"]:
                        record(p / "start.json", dict(device=snapshot, time=idx.timestamp()))
                        return
                    require(time.monotonic() < deadline, snapshot)
                    time.sleep(0.25)
            predict(model, read(scratch() / "sources.json")[model], p, guard, confirm_resident)
        code = 0
    except Avoid as exc:
        record(p / "avoid.json", dict(reason=str(exc), time=idx.timestamp()))
        code = BUSY
    except BaseException:
        traceback.print_exc()
    finally:
        record(p / "exit.json", dict(code=code, time=idx.timestamp()))
    return code


def launch(plan, state, children, model, uid, series, mode):
    with ExitStack() as stack:
        fds = []
        for path in (task_lock(model), Path(plan["locks"][uid]["path"])):
            handle = gpu.acquire(path)
            if handle is None:
                return "contended"
            stack.enter_context(handle)
            gpu.verify_fd(handle.fileno(), path)
            fds.append(handle.fileno())
        budget = plan["budget"][model]
        require(gpu.binding(uid) == plan["locks"][uid] and gpu.allowed() == plan["cards"]
                and idx.head() == state["code"] and pending(model) and not receipt_file(model).exists()
                and len(state["active"]) < 4 and model not in state["active"]
                and uid not in [v["uuid"] for v in state["active"].values()], uid)
        series.append(telemetry(uid)[uid])
        if admit(series, budget) != mode:
            return "unsafe"
        a = dict(model=model, uuid=uid, mode=mode, budget=budget, token=uuid.uuid4().hex, lock=gpu.binding(uid),
                 reserved=idx.timestamp(), code=idx.head(), schedule=sha(schedule()), run=run_path(model).name)
        p = folder(a)
        p.mkdir(parents=True)
        record(p / "admission.json", dict(**a, series=series))
        state["active"][model] = a
        event(state, "reserve", **a)
        env = rt.runtime_env(task_id=TASK)
        env.update(CUDA_VISIBLE_DEVICES=uid, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with (p / "worker.log").open("xb") as log:
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", ENTRY, "worker", model,
                                     a["token"], *map(str, fds)], env=env, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=fds, start_new_session=True)
            children[a["token"]] = proc
            a["process"] = process(proc.pid)
            event(state, "launch", **a)
    return "launched"


def reconcile(state, children, failures):
    for model, a in list(state["active"].items()):
        p, uid = folder(a), a["uuid"]
        proc = children.get(a["token"])
        rc = proc.poll() if proc else None
        who = read(p / "worker.json") if (p / "worker.json").exists() else a.get("process")
        lock = gpu.acquire(task_lock(model))
        if lock is None:
            require(gpu.binding(uid) == a["lock"], a)
            if live(who):
                require(gpu.acquire(Path(a["lock"]["path"])) is None, "UUID lock lost")
            continue
        lock.close()
        if live(who) or (proc and rc is None):
            continue
        row = telemetry(uid)[uid]
        require(row["valid"], row)
        if who and who["pid"] in row["pids"]:
            continue
        exit_code = read(p / "exit.json")["code"] if (p / "exit.json").exists() else 1
        if rc is not None and rc != exit_code:
            exit_code = rc or 1
        actual = (p / "start.json").exists()
        release = dict(**a, actual=actual, released=idx.timestamp(), after=row, exit_code=exit_code)
        record(p / "release.json", release)
        del state["active"][model]
        if actual:
            state.setdefault("first_exit", a["token"])
        if exit_code not in (0, BUSY) or (exit_code == 0 and pending(model)):
            failures[model] = str(p)
        event(state, "release", **release)


def dispatch(plan, publish):
    children, failures, jobs = {}, {}, {}
    if state_path().exists():
        state = read(state_path())
        require(state["plan"] == identifier(plan) and state["cap"] == 4 and state["batch"] == BATCH, "state")
    else:
        state = dict(plan=identifier(plan), cap=4, batch=BATCH, active={}, events=[])
    state.update(code=idx.head(), controller=process(os.getpid()))
    event(state, "controller", process=state["controller"], code=state["code"])
    with ThreadPoolExecutor(3) as pool:
        while True:
            reconcile(state, children, failures)
            ready = []
            for m in MODELS:
                if m in state["active"] or m in failures or m in jobs:
                    continue
                if not pending(m) or receipt_file(m).exists():
                    jobs[m] = pool.submit(publish, m)
                else:
                    ready.append(m)
            if not ready and not state["active"]:
                record(local() / "heartbeat.json", dict(time=idx.timestamp(), waiting=[], active={}, failures=failures))
                break
            if ready:
                history = [telemetry()]
                for _ in range(3):
                    time.sleep(0.65)
                    history.append(telemetry())
                candidates = {u:[sample[u] for sample in history] for u in plan["cards"]
                              if u not in [v["uuid"] for v in state["active"].values()]}
                outcomes = []
                for mode in ("idle", "shared"):
                    for uid, series in sorted(candidates.items(), key=lambda x: -min(r.get("free", 0) for r in x[1])):
                        if not ready or len(state["active"]) == 4:
                            break
                        if uid in [v["uuid"] for v in state["active"].values()]:
                            continue
                        model = next((m for m in ready if admit(series, plan["budget"][m]) == mode), None)
                        if model is None:
                            continue
                        result = launch(plan, state, children, model, uid, series, mode)
                        outcomes.append([uid, mode, model, result])
                        if result == "launched":
                            ready.remove(model)
                with (scratch() / "admission.jsonl").open("a") as log:
                    print(json.dumps(dict(time=idx.timestamp(), samples=candidates, outcomes=outcomes, waiting=ready)), file=log)
            record(local() / "heartbeat.json", dict(time=idx.timestamp(), waiting=ready, active=state["active"]))
            time.sleep(random.uniform(1.0, 2.0) if ready else 0.6)
        for m, future in jobs.items():
            try:
                future.result()
            except Exception:
                failures[m] = traceback.format_exc()
    event(state, "closed", failures=failures)
    require(not failures and not state["active"] and "first_exit" in state
            and all(receipt_file(m).exists() for m in MODELS), failures)
    return state
