"""Bounded, dependency-aware audit with renewable, per-card worker slots."""
from collections import deque
import json
import subprocess
import sys
import time

from data_root import code_root
from task_runtime import gpu_lock_dir, runtime_env
from MSTT.run_temporal_mix_e_stage2 import GPU_PROBE_LIMIT, lock, selectors
from MSTT.run_temporal_mix_e_adaptive0 import query_gpus
from analysis.mstt_temporal_mix_e_stage2_audit.common import MAIN, WEIGHTS, check, digest, encode, read, write
from analysis.mstt_temporal_mix_e_stage2_audit.run import threads, valid
from . import Study


def authorized(cards, requested):
    for token in requested.split(","):
        check(token.strip() in ("0", "1") or token.strip() in {c["uuid"] for c in cards.values()}, token)
    indices = [i for i in selectors(cards, requested) if i in (0, 1)]
    check(indices, "no authorized GPU after CUDA_VISIBLE_DEVICES intersection")
    return indices


def slots(leases, active, args, wanted=None):
    cards = query_gpus(timeout=15)
    available = []
    limit = args["gpu_audit_slots_per_card"]
    select = authorized
    if args.get("dual"):
        from analysis.mstt_temporal_mix_e_rep_audit.resources import authorized as select
    indices = select(cards, args["gpus"])
    if args.get("dual"):
        check(any(int(cards[i]["memory_total"].split()[0]) >= 8192 for i in indices),
              "no authorized GPU meets the single-worker memory budget")
    for index in indices:
        if wanted is not None and len(available) >= wanted:
            break
        card = cards[index]
        uuid = card["uuid"]
        ours = {child.pid for child, record in active.items() if record["gpu"] == uuid}
        if card["pids"] - ours or len(ours) >= limit:
            continue
        if uuid not in leases:
            try:
                leases[uuid] = lock(gpu_lock_dir() / (uuid + ".lock"))
            except BlockingIOError:
                continue
            confirmed = query_gpus(timeout=15).get(index)
            if not confirmed or confirmed["uuid"] != uuid or confirmed["pids"]:
                leases.pop(uuid).close()
                continue
            card = confirmed
        end = limit
        if args.get("dual"):
            used = int(card["memory_used"].split()[0])
            if not ours and used >= 1024:
                continue
            free = int(card["memory_total"].split()[0]) - used
            end = min(limit, len(ours) + max(0, (free - 2048)//6144))
        available.extend((n, index, uuid) for n in range(len(ours), end))
    return [uuid for _, _, uuid in sorted(available)]


def signature(study, stage, key, verified):
    freq = key.split("/")[0]
    deps = {}
    refs = {}
    config = study.config
    source = None
    if stage == "prepare":
        source = {k: v["manifest_sha256"] for k, v in config["packages"].items() if k.startswith(freq+"/")}
        if config["args"].get("dual"):
            check(not config["errors"].get(freq), config["errors"].get(freq))
    else:
        job = study.sources[key]
        check(job["bound"], job.get("reason", key))
        source = [job["config_sha256"], job["checkpoints"], job.get("package_sha256"), job["run_id"],
                  job.get("time_init_sha256")]
        dependencies = ["prepare/"+freq]
        if stage == "static":
            refs = {r: k for r, k in job["control_source_ids"].items() if "static/"+k in verified}
            dependencies.extend("static/"+k for k in refs.values())
        if stage in ("prediction", "gpu"):
            dependencies.append("static/"+key)
        if stage == "gpu":
            dependencies.append("prediction/"+key)
        for name in dependencies:
            check(name in verified, f"missing verified {name}")
            state = verified[name]
            if stage in ("prediction", "gpu") and name == "static/"+key:
                # A newly available historical comparison changes the static tables only.
                deps[name] = state["summary"]["parameters"]
                if stage == "gpu" and job["package_key"]:
                    deps["replacements"] = [state["files"][f"{MAIN}_{mode}.npz"] for mode in WEIGHTS]
            else:
                deps[name] = state["output_sha256"]
        if job["package_key"]:
            check(verified["prepare/"+freq]["summary"]["packages"][job["package_key"]]["status"] == "verified_input",
                  "unverified package")
    if config["args"].get("dual") and stage != "prepare":
        source.append(job.get("inventory_sha256"))
        if stage == "gpu":
            deps["static"] = verified["static/"+key]["output_sha256"]
    return digest([config["fingerprint"], stage, key, source, deps]), refs


def dispatch(study, stage, keys, verified, controller, update, report_only):
    limit, count = study.config["resources"]["stages"][stage]
    args = dict(study.config["args"])
    pending = deque()
    for key in keys:
        try:
            fingerprint, refs = signature(study, stage, key, verified)
            state = valid(study, stage, key, fingerprint)
            if state:
                verified[stage+"/"+key] = state
            elif not report_only:
                pending.append((key, fingerprint, refs))
                write(study.status(stage, key), dict(status="pending", fingerprint=fingerprint))
        except Exception as exc:
            if not report_only:
                write(study.status(stage, key), dict(status="blocked", reason=str(exc)))
    active, leases = {}, {}
    failures, retry_at = 0, 0
    try:
        while pending or active:
            for child, record in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[child]
                key = record["key"]
                state = valid(study, stage, key, record["fingerprint"]) if not code else None
                path = study.status(stage, key)
                if state and state["pid"] == child.pid:
                    verified[stage+"/"+key] = state
                else:
                    state = read(path) if path.exists() else {}
                    state.update(status="failed", reason=state.get("reason", f"worker exit {code}, invalid shard"))
                    if (stage == "gpu" and args.get("dual") and "out of memory" in str(state["reason"]).lower()
                            and args["gpu_audit_slots_per_card"] > 1):
                        args["gpu_audit_slots_per_card"] = 1
                        pending.append((key, record["fingerprint"], {}))
                        write(study.control/"gpu_oom.json", dict(key=key, reason=state["reason"], slots=1))
                state.update(log=record["log"], exit_code=code)
                write(path, state)
            if study.stop.exists():
                pending.clear()
            ready = [None]*(limit-len(active))
            wait = None
            if stage == "gpu":
                ready = []
                if pending and time.monotonic() >= retry_at:
                    try:
                        wanted = min(len(pending), limit-len(active)) if getattr(study, "d80", False) else None
                        ready = slots(leases, active, args, wanted)
                        failures = 0
                    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                        failures += 1
                        wait = str(exc)
                        if failures >= GPU_PROBE_LIMIT:
                            while pending:
                                key = pending.popleft()[0]
                                write(study.status(stage, key), dict(status="failed", reason=wait))
                    retry_at = time.monotonic() + args["poll_seconds"]
                if pending and not ready and not wait:
                    wait = "waiting for an authorized UUID lock or free audit slot"
            if args.get("dual") and pending:
                from analysis.mstt_temporal_mix_e_rep_audit.resources import admission
                cap = admission(study.control, stage, count, len(active), limit)
                ready = ready[:max(0, min(limit, cap)-len(active))]
                if not ready and not wait:
                    wait = "CPU, RAM or I/O admission"
            for gpu in ready:
                if not pending or study.stop.exists():
                    break
                key, fingerprint, refs = pending.popleft()
                path = study.root / "workers" / stage / key
                path.mkdir(parents=True, exist_ok=True)
                log = path / f"{time.time_ns()}.log"
                prefix = "d80-" if getattr(study, "d80", False) else "w112-"
                env = runtime_env(task_id=prefix + digest([study.name, stage, key])[:24])
                env.update(threads(count), CUDA_VISIBLE_DEVICES=gpu or "", CUDA_DEVICE_ORDER="PCI_BUS_ID")
                fds = (controller.fileno(),) + ((leases[gpu].fileno(),) if gpu else ())
                worker = type(study).__module__ + ".worker" if args.get("dual") else __package__+".scheduler"
                cmd = [sys.executable, "-m", worker, study.name, stage, key, fingerprint, encode(refs)]
                try:
                    with log.open("wb") as stream:
                        child = subprocess.Popen(cmd, env=env, cwd=code_root(), pass_fds=fds,
                                                 stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    active[child] = dict(key=key, fingerprint=fingerprint, gpu=gpu, log=str(log))
                except OSError as exc:
                    write(study.status(stage, key), dict(status="failed", reason=str(exc)))
            for gpu in list(leases):
                if not any(record["gpu"] == gpu for record in active.values()):
                    leases.pop(gpu).close()
            update(study, stage, waiting=wait, pending=len(pending), active={p.pid: r for p, r in active.items()})
            if active or pending:
                time.sleep(1 if active else args["poll_seconds"])
    finally:
        for lease in leases.values():
            lease.close()


def pipeline(study, controller, update, report_only):
    done = {}
    keys = list(study.sources)
    controls = [k for k in keys if not study.sources[k]["package_key"]]
    paired = [k for k in keys if study.sources[k]["kind"] == "stage2_96"]
    new = [k for k in keys if study.sources[k]["gpu_audit"]]
    dual = study.config["args"].get("dual")
    historical_gpu = dual and not getattr(study, "d80", False)
    check((len(controls), len(paired), len(new)) == (8, 4, 8 if historical_gpu else 4), "unexpected study matrix")
    for stage, group in (("prepare", study.config["datasets"]), ("static", controls), ("static", paired),
                         ("static", new), ("prediction", keys), ("gpu", keys if historical_gpu else new)):
        if study.stop.exists() and not report_only:
            return
        update(study, stage)
        dispatch(study, stage, group, done, controller, update, report_only)
    write(study.control / "verified.json", done)


if __name__ == "__main__":
    from analysis.mstt_temporal_mix_e_stage2_audit.worker import execute
    batch, phase, source, signature_value, references = sys.argv[1:]
    sys.exit(execute(Study(batch).load(), phase, source, signature_value, json.loads(references)))
