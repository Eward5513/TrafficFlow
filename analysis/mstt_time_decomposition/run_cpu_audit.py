"""CPU2 entry for the time-decomposition audit.

Parse arguments first. The coordinator sets numeric-library threads to 1 and
hides CUDA before importing Torch. Each batch is a set of ``Popen`` processes
that set their own caps. ``--startup-check`` stays one process, one thread,
and one sample.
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
    mode.add_argument(
        "--run", action="store_true",
        help="inventory, identity, light batch, decompose batch, select, deep batch, and report",
    )
    parser.add_argument("--source-state", default=None, help="read-only training state.json used only to disambiguate run ids")
    parser.add_argument(
        "--audit-id",
        default=None,
        help="ordinary directory name under analysis/mstt_time_decomposition/report/cpu2; "
        "the default is a new cpu2-time-decomposition-YYYYMMDD-NN",
    )
    return parser


def _coordinator_environment() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for key in _AUXILIARY:
        os.environ[key] = "1"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(argv)
    _coordinator_environment()
    from analysis.mstt_time_decomposition.cpu_audit import execute, startup_check

    if args.startup_check:
        return startup_check(args)
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
