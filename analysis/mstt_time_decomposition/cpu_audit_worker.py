"""Spawn workers for one audit stage.

The module top level imports only the standard library. Torch is imported in
``init_worker`` after that process's thread caps are set.
"""

from __future__ import annotations

import os
import sys

_AUXILIARY = (
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def init_worker(intra_threads: int) -> None:
    """Set this worker's numeric-library caps, then import Torch."""
    intra_threads = int(intra_threads)
    try:
        if "torch" in sys.modules or "analysis.mstt_time_decomposition.cpu_audit" in sys.modules:
            raise RuntimeError("torch was imported before the worker thread cap was set")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["OMP_NUM_THREADS"] = str(intra_threads)
        os.environ["MKL_NUM_THREADS"] = str(intra_threads)
        for key in _AUXILIARY:
            os.environ[key] = "1"
        from analysis.mstt_time_decomposition.cpu_audit import configure_torch

        configure_torch(intra_threads)
        import torch

        intra = int(torch.get_num_threads())
        inter = int(torch.get_num_interop_threads())
        if intra != intra_threads or inter != 1:
            raise RuntimeError(f"intra={intra} interop={inter}, expected {intra_threads} and 1")
        if os.environ.get("OMP_NUM_THREADS") != str(intra_threads) or os.environ.get("MKL_NUM_THREADS") != str(intra_threads):
            raise RuntimeError("OMP/MKL were overwritten after the worker cap was set")
        for key in _AUXILIARY:
            if os.environ.get(key) != "1":
                raise RuntimeError(f"{key}={os.environ.get(key)}")
    except Exception as exc:
        print(
            f"AUDIT_WORKER_INIT_FAILED pid={os.getpid()} intra_threads={intra_threads} "
            f"detail={type(exc).__name__}: {exc}",
            flush=True,
        )
        raise
    print(f"AUDIT_WORKER ready pid={os.getpid()} intra={intra_threads} interop=1", flush=True)


def run_assigned(stage: str, record: dict, ops: str, intra_threads: int) -> dict:
    """Run one light, decompose, deep, or probe task. The caller owns shared files."""
    pid = os.getpid()
    group = str(record["group"])
    frequency = str(record["frequency"])
    print(
        f"AUDIT_STAGE start stage={stage} group={group} frequency={frequency} pid={pid}",
        flush=True,
    )
    try:
        import torch

        from analysis.mstt_time_decomposition import cpu_audit

        if int(torch.get_num_threads()) != int(intra_threads) or int(torch.get_num_interop_threads()) != 1:
            raise RuntimeError(
                f"intra={torch.get_num_threads()} interop={torch.get_num_interop_threads()}, "
                f"expected {intra_threads} and 1"
            )
        if stage == "light":
            cpu_audit.run_light_one(ops, record)
        elif stage == "decompose":
            cpu_audit.run_decompose_one(ops, record)
        elif stage == "deep":
            cpu_audit.run_deep(ops, record)
        elif stage == "probe":
            cpu_audit.run_deep_probe(ops, record)
        else:
            raise RuntimeError(f"unknown stage {stage}")
        intra = int(torch.get_num_threads())
        inter = int(torch.get_num_interop_threads())
        if intra != int(intra_threads) or inter != 1:
            raise RuntimeError(f"intra={intra} interop={inter}, expected {intra_threads} and 1")
    except Exception:
        print(
            f"AUDIT_STAGE failed stage={stage} group={group} frequency={frequency} pid={pid}",
            flush=True,
        )
        raise
    print(
        f"AUDIT_STAGE done stage={stage} group={group} frequency={frequency} pid={pid}",
        flush=True,
    )
    return {
        "stage": stage,
        "key": str(record.get("key") or f"{group}|{frequency}"),
        "group": group,
        "frequency": frequency,
        "pid": pid,
        "torch_intra_threads": intra,
        "torch_interop_threads": inter,
    }
