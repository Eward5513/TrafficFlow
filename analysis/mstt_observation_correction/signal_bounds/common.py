"""CPU2-only audit. Reuse the historical audit's atomic I/O and day-block keys."""
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import data_root as dr
from experiment_archive import evidence as archived
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import (
    digest, read, records, require, sha, table, write,
)

BATCH = 'timee_signal_bounds_cpu2_v1'
BRANCH = 'exp/mstt-observation-correction'
ROOT = dr.code_root()
HERE = Path(__file__).resolve().parent
AREA = HERE.parent
OLD = AREA/'report/gpu4/timee_obs_correction_gpu4_v1'
DEST = AREA/'report/cpu2'/BATCH
OUT = dr.xuancheng26_training_results_3s_root()/'audits'/AREA.name/BATCH
OPS = OUT/'controller'
TMP = dr.tmp_root()/'trafficflow/tasks'/BATCH
TRAIN = dr.xuancheng26_training_3s_root()
SIM = dr.data_root()/'xuancheng26/simulation_data'
SRC = ROOT/'dataset/xuancheng26'
CAL = ROOT/'analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv'
FREQ = ('30min', '1h', '2h', 'day')
SEEDS = tuple(range(42, 47))
SPLITS = ('train', 'validation', 'test')
VERSION = 'independent_fcd_v1'
RATE = 'p5_p15'
STATES = ('inflow', 'outflow', 'accumulation_start', 'accumulation_end')
N, W = 1406, 277
RUNS = dict(zip(FREQ, ('20261208T170949_d053eed0_e', '20261208T170949_cb11c8bc_e',
                      '20261208T170949_925ad5a3_e', '20261208T170949_c53c3cc0_e')))
EXPERIMENT = 'state_aux_gate_tod8_jointhour8_projected_all'
POLICY = dict(quantiles=[.05, .95], minimum=100, minimum_dates=5,
              headway_quantile=.99, front_quantile=.95,
              speed_cm_s=30, stable_s=3, limit_cm=20000, chain_cm=1400,
              x_cuts=[1,2,3,5,8,12], t_cuts=[0,1,3,5,10,15,20,30,50],
              hours=[6,10,16,20], residual_min=50, evaluation='all frozen arms')

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def git(*args, stdin=None):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True, input=stdin).strip()

def dates():
    s = read(TRAIN/'shared/split_manifest.json')
    return {k:s[k] for k in SPLITS}

def groups(split):
    return [(f, s) for f in FREQ for s in ((42,) if split == 'train' else SEEDS)]

def tag(f, seed, date):
    return f'{f}_{date}_{seed}'

def dataset(f):
    return f'variable_{f}_{RATE}'

def paths(f, seed, date, split):
    ds = TRAIN/'datasets'/dataset(f)
    base = ds/'sampling_seeds'/f'seed_{seed}'
    return (base/'sampled_vehicle'/RATE/(date+'.csv'), base/'flow/partial_flow'/RATE/date,
            base/'model_prepared/traffic_observations'/RATE/(date+'.npz'),
            base/'flow/window_data'/RATE/split/date)

def block(f, seed, date, split):
    return archived(OLD/f/f'{split}_{date}_{seed}.npz')

def fcd(date):
    root = SIM/'fcd_data_3s'/date
    gz = root/f'fcd_{date}.xml.gz'
    return gz if gz.is_file() else gz.with_suffix('')

def read_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def save(path, **cols):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **cols)

def product(stage, key='all'):
    return Path(read(OPS/'receipts'/stage/(key+'.json'))['folder'])

def note(**info):
    write(Path(os.environ['SIGNAL_PROGRESS']), dict(time=now(), pid=os.getpid(), **info))
    print(now(), info, flush=True)

def meta():
    return read(product('inventory')/'mapping.json')

def clock():
    return read_arrays(product('inventory')/'clock.npz')

def check_equal(a, b, name, edges=None):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, (name,a.shape,b.shape))
    if not np.array_equal(a, b):
        bad = np.argwhere(a != b)
        path = Path(os.environ['SIGNAL_PROGRESS']).parent/'disagreement.npz'
        save(path, index=bad, actual=a[tuple(bad.T)], expected=b[tuple(bad.T)],
             label=np.asarray(str(name)), edges=np.asarray(edges or []))
        raise ValueError((name, len(bad), bad[:3].tolist(), str(path)))
