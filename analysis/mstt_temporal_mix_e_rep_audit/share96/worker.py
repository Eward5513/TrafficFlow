"""One process per lease. No worker launches another CUDA process."""
import fcntl
import os
from pathlib import Path
import sys
import time
import traceback
import threading

from MSTT.run_time_decomposition import start_ticks
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, write
from . import Study, control
from .parts import seal, verify
from .runtime import checked, failure_kind, identity, persist, runtime


def execute(study, spec, out):
    from . import sources
    stage, arm, args = spec["stage"], spec["arm"], spec["args"]
    if stage == "prepare":
        return sources.prepare_data(study, out)
    if stage == "package":
        return sources.package(study, out)
    if stage in ("history", "bind", "train", "publish", "archive"):
        return getattr(sources, stage)(study, arm, out)
    if stage in ("gradient", "directions", "graph", "update"):
        from . import gradients
        if stage in ("directions", "graph"):
            return getattr(gradients, stage)(study, *args, out)
        return getattr(gradients, stage)(study, arm, *args, out)
    if stage in ("cost", "review", "replacement", "response", "offline", "joint", "offline_graph"):
        from . import cost
        if stage in ("review", "replacement"):
            return getattr(cost, stage)(study, arm, *args, out)
        return getattr(cost, stage)(study, *args, out)
    if stage in ("static", "residual"):
        from . import geometry
        return getattr(geometry, stage)(study, arm, *args, out)
    if stage == "match":
        from .matching import lock_matches
        return lock_matches(study, out)
    from . import scoring
    return getattr(scoring, stage)(study, arm, *args, out)


def main(token):
    from .scheduler import DONE, signature, target
    path = control()/"attempts"/token
    attempt = checked(path/"launch.json")
    check(os.environ["SHARE96_TOKEN"] == token and attempt["token"] == token, "attempt token")
    for fd, name in attempt["locks"]:
        check(os.path.samestat(os.fstat(fd), os.stat(name)), "inherited lease")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def heartbeat():
        while True:
            (path/"heartbeat").touch()
            time.sleep(15)
    threading.Thread(target=heartbeat, daemon=True).start()
    pid = os.getpid()
    persist(path/"pid.json", dict(token=token, pid=pid, start=start_ticks(pid), command=sys.argv,
                                 time=time.time(), uuid=attempt["uuid"]))
    try:
        settings = checked(control()/"settings.json")
        check(identity() == settings["identity"], "worker code, storage or environment drift")
        tasks = checked(control()/"matrix.json")
        spec = tasks[attempt["key"]]
        check(attempt["spec"] == spec, "worker spec")
        check(os.environ["CUDA_VISIBLE_DEVICES"] == (attempt["uuid"] or ""), "worker GPU")
        state = checked(control()/"state.json")
        jobs = state["jobs"]
        check(digest(settings) == state["settings"] and digest(tasks) == settings["matrix"], "registration")
        check(jobs[attempt["key"]]["attempt"]["token"] == token and
              bool(attempt["uuid"]) == spec["gpu"] and len(attempt["locks"]) == 1+int(spec["gpu"]), "lease owner")
        inputs = {k: jobs[k]["checksum"] for k in spec["needs"]}
        check(inputs == attempt["inputs"] and signature(settings, spec, inputs) == attempt["signature"],
              "changed dependencies")
        for k, value in inputs.items():
            physical = jobs[k].get("alias", k)
            parent = jobs[physical]
            check(parent["status"] in DONE and verify(target(settings, tasks[physical]),
                  parent["signature"])["checksum"] == value, f"upstream receipt {k}")
        runtime(Path(settings["root"]), token)
        study = Study(settings, spec["freq"])
        study.signature = attempt["signature"]
        study.progress = path/"progress.json"
        from MSTT.utils.threads import apply_thread_cap
        apply_thread_cap()
        import torch
        if attempt["uuid"]:
            check(torch.cuda.device_count() == 1, "UUID isolation")
        out = study.part(spec["arm"], spec["stage"], *spec["args"])
        check(out.resolve() == out, out)
        if not (out/"done.json").exists():
            out.mkdir(parents=True, exist_ok=True)
            receipt = out/"request.json"
            if receipt.exists():
                check(read(receipt)["signature"] == study.signature, "stale partial request")
            write(receipt, dict(signature=study.signature, task=spec, inputs=attempt["inputs"]))
            started = time.monotonic()
            result = execute(study, spec, out)
            if attempt["uuid"]:
                torch.cuda.synchronize()
                result["peak_allocated"] = torch.cuda.max_memory_allocated()
            result["elapsed"] = time.monotonic()-started
            seal(out, study.signature, result)
        done = verify(out, study.signature)
        persist(path/"exit.json", dict(token=token, status="ok", checksum=done["checksum"]))
    except BaseException as exc:
        traceback.print_exc()
        kind = failure_kind(exc)
        status = {"permanent": "failed", "transient": "retry", "mount": "mount"}[kind]
        persist(path/"exit.json", dict(token=token, status=status, failure_kind=kind,
                error_type=type(exc).__name__, recoverable=kind != "permanent", reason=repr(exc), time=time.time()))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
