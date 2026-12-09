"""CPU2 entry for the time-decomposition audit.

Set the CPU thread environment before NumPy or Torch are imported. The
implementation lives in ``cpu_audit`` and is imported only after that.
"""

from __future__ import annotations

import argparse
import os
import sys

_THREAD_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _thread_count(argv: list[str]) -> int:
    if "--startup-check" in argv:
        return 1
    if "--cpu-threads" in argv:
        index = argv.index("--cpu-threads")
        if index + 1 < len(argv):
            try:
                return max(1, int(argv[index + 1]))
            except ValueError:
                return 1
    return 1


def _prepare_environment(argv: list[str]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    text = str(_thread_count(argv))
    for key in _THREAD_KEYS:
        os.environ[key] = text


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _prepare_environment(argv)
    parser = argparse.ArgumentParser(
        prog="python -m analysis.mstt_time_decomposition.run_cpu_audit",
        description="CPU audit of the Xuancheng26 time-layout runs. "
        "Choose exactly one of --startup-check or --run.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--startup-check", action="store_true", help="inventory the 24 runs and forward one validation sample, then exit")
    mode.add_argument("--run", action="store_true", help="run the offline identity, light, decompose, select, deep, and report stages")
    parser.add_argument("--source-state", default=None, help="read-only training state.json used only to disambiguate run ids")
    parser.add_argument("--cpu-threads", type=int, default=1, help="thread cap for --run; --startup-check always uses one")
    args = parser.parse_args(argv)
    if args.startup_check:
        for key in _THREAD_KEYS:
            os.environ[key] = "1"
    from analysis.mstt_time_decomposition.cpu_audit import execute, startup_check

    if args.startup_check:
        return startup_check(args)
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
