"""The only entry for the three-frequency A continuation on GPU1."""
import sys

from MSTT.fusion4 import extension
from MSTT.run_timee_fusion4 import main


if __name__ == "__main__":
    sys.exit(main(extension))
