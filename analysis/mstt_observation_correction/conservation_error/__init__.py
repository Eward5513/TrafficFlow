"""Offline TimeE conservation audit. Import before any numerical library."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_MAX_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[_name] = "1"

NAME = "mstt_observation_correction"
BATCH = "timee_conservation_error_cpu2_v1"
BRANCH = "exp/mstt-observation-correction"
SIGNED = "timee_signed_projection_abcd_gpu1_v1"
PAIR = "timee_projection_30min_gpu4_v1"
BASE = "3c12aea196a2da47f573cf2b25af5ec37529f5a2"
FREQ = ("30min", "1h", "2h", "day")
MAIN = ("E0", "A", "B", "C", "D")
OLD = ("MAE", "MSE")
PROJECT = ("P0", "P1", "P2")
SEEDS = list(range(42, 47))
DATES = {s: [f"2023_04_{i}" for i in days]
         for s, days in (("validation", range(22, 26)), ("test", range(26, 31)))}
N = 277 * 1406
STATES = ("I", "O", "N0", "N1")
DIRECTIONS = ("normal", "flow", "stock", "change")
PAIRS = (("A", "E0"), ("B", "A"), ("C", "A"), ("D", "A"), ("MSE", "MAE"))
