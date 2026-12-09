"""CPU2 entry for the time-decomposition audit.

Parse arguments first, then set the numeric-library thread caps and hide CUDA,
and only then import Torch. ``--startup-check`` uses one thread. ``--run`` uses
``--cpu-threads`` for the single process intra-op pool and keeps inter-op at 1.
"""

from __future__ import annotations

import argparse
import os
import sys

_AUXILIARY = (
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analysis.mstt_time_decomposition.run_cpu_audit",
        description="CPU audit of the Xuancheng26 time-layout runs. "
        "Choose exactly one of --startup-check or --run.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--startup-check", action="store_true", help="inventory the 24 runs and forward one validation sample, then exit")
    mode.add_argument("--run", action="store_true", help="run identity, light, decompose, select, deep, and report in one process")
    parser.add_argument("--source-state", default=None, help="read-only training state.json used only to disambiguate run ids")
    parser.add_argument("--cpu-threads", type=int, default=8, help="Torch intra-op threads for --run; --startup-check always uses one")
    return parser


def _validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be a positive integer")


def _numeric_environment(threads: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(int(threads))
    os.environ["MKL_NUM_THREADS"] = str(int(threads))
    for key in _AUXILIARY:
        os.environ[key] = "1"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(argv)
    _validate(parser, args)
    _numeric_environment(1 if args.startup_check else args.cpu_threads)
    from analysis.mstt_time_decomposition.cpu_audit import execute, startup_check

    if args.startup_check:
        return startup_check(args)
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
