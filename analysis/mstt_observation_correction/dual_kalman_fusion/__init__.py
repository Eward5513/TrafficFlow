"""CPU2 offline audit. Set process limits before importing any numerical library."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

from ..kalman_io_bounds import BATCH as PARENT, BRANCH, DATES, FREQ, JOBS, NAME, N, SEEDS, STATES

BATCH = "timee_dual_kalman_fusion_cpu2_v1"
BASE = "92dc87143fc7423762374a4be9e931c437d350af"
REVIEW = "review_45c5b950b1264276dc3e0164"
SIGNATURE = "822439e43e4d2c4c68aaf4098ef0b85bcb8b9c485735df641ba3238bd499cfec"
GROUPS = "ABCDE"
MODES = ("", "-X4")
ARMS = tuple(a+b for b in MODES for a in GROUPS)
PAIRS = ("AB", "AC", "AD", "AE", "CD", "DE")
FOCUS = ("AD", "AE", "DE")
TOL = 1e-9
