"""Launch the CPU workers, then build the published tables.

The workers already ran for this commit. Re-running a worker overwrites that
model's data-disk cache and does not touch the training directories.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("MSTT_NUM_THREADS", "4")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, os.environ["MSTT_NUM_THREADS"])
    env = os.environ.copy()
    spec_dir = Path(os.environ["AUDIT_CACHE"]) / "specs"
    processes = []
    for path in sorted(spec_dir.glob("*.json")):
        processes.append(subprocess.Popen([sys.executable, "-u", str(HERE / "worker.py"), str(path)], cwd=CODE, env=env))
    failed = [process.args[-1] for process in processes if process.wait() != 0]
    if failed:
        print("failed", failed)
        return 1
    completed = subprocess.run([sys.executable, str(HERE / "summarize.py")], cwd=CODE, env=env)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
