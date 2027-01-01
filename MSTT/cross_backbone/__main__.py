"""Run only the fixed cross-backbone matrix from its own worktree."""
import argparse
from . import controller, dispatch

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "status", "_worker"))
    parser.add_argument("token", nargs="?")
    parser.add_argument("--repair")
    args = parser.parse_args()
    if args.action == "_worker":
        return dispatch.worker(args.token)
    if args.action == "status":
        return controller.status()
    return controller.execute(args.action, args.repair)


if __name__ == "__main__":
    raise SystemExit(main())
