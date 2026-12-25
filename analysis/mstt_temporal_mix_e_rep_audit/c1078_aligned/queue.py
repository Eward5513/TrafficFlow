"""The controller and all children enter through this same fixed batch profile."""
from .. import c1078_aligned
from ..posgen96.queue import main

if __name__ == "__main__":
    raise SystemExit(main(c1078_aligned))
