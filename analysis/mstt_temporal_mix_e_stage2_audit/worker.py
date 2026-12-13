"""One subprocess owns one shard. Numerical libraries are imported after exec."""
import os
import sys
import traceback

from .common import Audit, check, controls, digest, read, sha, write


def inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name not in ("done.json", "progress.json")
            and ("mapped" not in p.relative_to(root).parts or p.suffix == ".json")}


def execute(audit, stage, key, fingerprint, references=None):
    out = audit.shard(stage, key)
    out.mkdir(parents=True, exist_ok=True)
    status = audit.status(stage, key)
    # A failed re-run must not leave a previous completion marker in place.
    (out / "done.json").unlink(missing_ok=True)
    (out / "progress.json").unlink(missing_ok=True)
    state = dict(stage=stage, key=key, fingerprint=fingerprint, pid=os.getpid(),
                 operator_threads=int(os.environ["MSTT_NUM_THREADS"]),
                 gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), status="running")
    write(status, state)
    import torch
    torch.set_num_threads(int(os.environ["MSTT_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    try:
        if stage == "gpu" and getattr(audit, "dual", False):
            from analysis.mstt_temporal_mix_e_rep_audit.functional import replay as action
        elif stage == "prepare":
            from .prepare import prepare as action
        elif stage == "static":
            from .static import analyze as action
        elif stage == "prediction":
            from .metrics import score as action
        elif stage == "gpu":
            from .replay import replay as action
        else:
            raise ValueError(stage)
        if stage == "static":
            refs = controls(audit.sources[key]) if references is None else references
            details = action(audit, key, out, {r: audit.shard("static", k) for r, k in refs.items()})
        else:
            details = action(audit, key, out)
        files = inventory(out)
        check(files, "no shard outputs")
        state.update(status="done", files=files, summary=details, output_sha256=digest(files))
        if getattr(audit, "dual", False):
            state.update(schema=1, summary_sha256=digest(details),
                         torch_threads=torch.get_num_threads(), interop=torch.get_num_interop_threads())
    except Exception as exc:
        traceback.print_exc()
        state.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        if (out / "progress.json").exists():
            state["progress"] = read(out / "progress.json")
    finally:
        if stage == "gpu" and torch.cuda.is_initialized():
            state.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if state["status"] == "done":
            write(out / "done.json", state)
        write(status, state)
    return int(state["status"] != "done")


if __name__ == "__main__":
    sys.exit(execute(Audit(sys.argv[1]).load(), *sys.argv[2:]))
