"""python -m analysis.mstt_nid_time_audit {start,status,resume,report}"""

import argparse
import json
import os
import sys

from . import HERE


def main():
    os.environ.setdefault("TRAFFICFLOW_CODE_ROOT", str(HERE.parents[1]))
    from .machine import configure
    from .scheduler import controller, launch, status, worker

    if sys.argv[1:2] == ["_worker"]:
        return worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    if sys.argv[1:2] == ["_controller"]:
        return controller(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "resume", "report"))
    args = parser.parse_args()
    if args.action == "status":
        print(json.dumps(status(), ensure_ascii=False, indent=2))
        return 0
    configure()
    return launch(args.action)


if __name__ == "__main__":
    raise SystemExit(main())
