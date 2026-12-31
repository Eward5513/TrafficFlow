"""Launch or recover the single fixed matrix from the repository root."""
import os
import sys

import task_runtime as rt
from MSTT import afr_runtime
from .protocol import BATCH, MODULE, mount


def main():
    os.umask(0o027)
    command,*args = sys.argv[1:]
    mount()
    afr_runtime.guard_writes()
    if command != "worker":
        base = rt.begin_task(MODULE+"_"+BATCH)/"cache"
        for key in ("XDG_CACHE_HOME","CUDA_CACHE_PATH","TORCH_HOME","TRITON_CACHE_DIR","MPLCONFIGDIR",
                    "NUMBA_CACHE_DIR","TORCHINDUCTOR_CACHE_DIR","TRAFFICFLOW_VALIDATION_CACHE"):
            os.environ[key] = str(base/key)
    from . import dispatch
    if command == "status":
        return dispatch.status()
    if command == "worker":
        return dispatch.worker(*args)
    if command == "deliver":
        from experiment_archive import read
        dispatch.closed_progress(read(dispatch.state_path()))
        result = "complete"
    elif command in ("run","resume"):
        result = dispatch.run(command=="resume")
    else:
        raise ValueError(command)
    if result == "restart":
        os.execv(sys.executable,[sys.executable,"-B","-u","-m",dispatch.ENTRY,"resume"])
    if result == "complete":
        from .report import finish
        from experiment_archive import locked
        from .protocol import local
        with locked(local()/"comparison.lock"):
            finish()


if __name__ == "__main__":
    sys.exit(main())
