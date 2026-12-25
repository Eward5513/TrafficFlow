"""Frozen TimeE offline audit. Set process limits before any numerical import."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

BATCH = "timee_kalman_io_bounds_cpu2_v1"
NAME = "mstt_observation_correction"
BRANCH = "exp/mstt-observation-correction"
BASE = "bd593476bf07c111c585abf9cfad6e72d28c10df"
PREVIOUS = "timee_conservation_error_cpu2_v1"
ACCEPTED = "review_f96d9372574ee59fad99cbd7"
FREQ = ("30min", "1h", "2h", "day")
SEEDS = list(range(42, 47))
DATES = {s: [f"2023_04_{i}" for i in days]
         for s, days in (("validation", range(22, 26)), ("test", range(26, 31)))}
N = 277 * 1406
STATES = ("I", "O", "N0", "N1")
BASES = ("U", "KI", "KIO")
BOUNDS = ("-Z", "-X1", "-X4")
ARMS = tuple(a+b for a in BASES for b in ("", *BOUNDS))
JOBS = [(f, s, seed, day) for s, dates in DATES.items() for seed in SEEDS
        for day in range(len(dates)) for f in FREQ]
