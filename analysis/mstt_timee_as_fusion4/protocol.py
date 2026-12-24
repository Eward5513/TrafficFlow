"""Fixed v2 design and evidence conventions. All point axes are in native road order."""
import io
from itertools import product
from pathlib import Path

import numpy as np

import experiment_archive as ar
from experiment_archive import read, require, sha
from MSTT.frozen.protocol import DAYS, FREQ, SEEDS, stable
from analysis.mstt_timee_flow_specialists12.design import PARTS, FOLDS, TIE

MODULE = "mstt_timee_as_fusion4"
PARENT = "20261224T024435_ce84f4cc"
FLOW = ar.RESULTS/"audits/mstt_timee_flow_specialists12"/PARENT/"products/report/all"
GEN = "20261223T184435Z_23fb0dc55f"
PIN = "1e6c0afc424653e73646fb7362b615e321693e83222395bc6e5d367dcd1924e9"
ROOTS = dict(seal=FLOW/(GEN+"_seal"), score=FLOW/GEN, review=FLOW/(GEN+"_review"))
CONFIG = Path("MSTT/configs/timee_flow_specialists12.json")
WIDTH = [421, 282, 281, 422]
N = 277*1406
SLOTS = np.arange(11, 288)
ALPHA = dict(aL=[0, 1], aH=[2, 3], a0=[0], a1=[1], a2=[2], a3=[3])
BETA = dict(b0=[0], b1=[1])
ORIGINAL = ["A2", "B3", "C4", "D0"]
FIX = ["E", "N", *ORIGINAL]
TRANSFER = ["BK", "NK", "A2K", "B3K", "C4K", "D0K", "R2K"]
METHODS = FIX + TRANSFER
WEIGHTS = dict(N=[0., 0., "aH", "aH"], A2=["aL","aL","aH","aH"], B3=["a0","a1","aH","aH"],
               C4=["a0","a1","a2","a3"], D0=[1., 1., .5, .5])
SPLITS = dict(full="validation", oof="validation", test="test")
PAIRS = [(u,v) for m in FIX[1:] for u,v in
         [("E",m), ("BK",m+"K"), ("E",m+"K"), (m,m+"K")]]
PAIRS += [(u+k,v+k) for k in ("","K") for u,v in
          [("A2","B3"), ("B3","C4"), ("A2","C4"), ("A2","D0"), ("B3","D0"), ("C4","D0")]]
PAIRS += [("E","R2K"), ("BK","R2K"), ("NK","A2K"), ("NK","R2K"), ("A2K","R2K"), ("B3K","R2K"),
          ("NK","B3K"), ("N","A2"), ("E","BK")]
PAIR_ID = [(METHODS.index(a), METHODS.index(b)) for a,b in PAIRS]
CELLS = ["all","low","high","C0","C1","C2","C3",*PARTS]
for g in range(2):
    CELLS.extend(f"C{g}:{key}" for key in ("X0","negative","zero","positive","missUnder","missEqual","missOver"))
FIELDS = "n absolute bias over under deficit negative below gap residual_abs".split()
TOL = dict(prediction=2e-4, metric=2e-5, conservation=1e-3, identity=TIE, tie=TIE)
PLAN = dict(version=2, freq=FREQ, seeds=SEEDS, days=DAYS, folds=FOLDS, slots=[11,287], widths=WIDTH,
            methods=METHODS, pairs=PAIRS, cells=CELLS, fields=FIELDS, tolerance=TOL,
            alpha=ALPHA, beta=BETA, weights=WEIGHTS, sides=SPLITS,
            alpha_fit="direct float64 lower weighted median (Y-E)/(T-E), mass abs(T-E), zero mass -> 0",
            beta_fit="C0/C1 X=0 only. upper weighted median Y/BK, mass abs(BK), zero mass -> 1",
            folds_rule="pool points over five draws and all but the held date. Test uses full only",
            prior="H=A_hist+K*(X-(1-c)*A_hist), BK=(1-lambda)*E+lambda*H",
            transfer="BK+(1-lambda)*alpha*(T-E). Same direct alpha for final and raw, all states",
            R2="N direct. On NK only, replace low X=0 inflow by beta[g]*BK once. No A",
            primary="unclamped transfer inflow MAE. Paired gain reference-candidate. Equal draws and frequencies",
            diagnostics="max(X,p) both sides last, pooled absolute p90/p99, physical residual, fixed omissions",
            units="vehicles per road per 5 min", counts=dict(alpha=120,beta=40,validation=80,test=100,candidates=20))


def keys(split):
    return list(product(DAYS[split], SEEDS))


def pack(path, **arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    ar.atomic(path, buf.getvalue())


def maximum(x, tol=TIE, label=""):
    arr = np.abs(np.asarray(x, dtype=float))
    pos = np.unravel_index(arr.argmax(), arr.shape)
    result = dict(max=float(arr[pos]), at=list(map(int, pos)), tolerance=tol, n=arr.size)
    require(result["max"] <= tol, (label, result))
    return result


def gate(seal):
    token = read(seal/"opening.json")
    frozen = read(seal/"freeze.json")
    require(sha(seal/"freeze.json") == token["sha256"] and token["utc"] > frozen["utc"]
            and frozen["batch"] == token["batch"] == seal.parents[3].name
            and token["generation"] == seal.name and frozen["plan"]["version"] == 2, seal)
    return frozen


def win(gain):
    a = np.asarray(gain)
    return [int((a>TIE).sum()), int((abs(a)<=TIE).sum()), int((a < -TIE).sum())]


def pairs(mae):
    """[frequency,day,draw,method,continuous/floor]. All comparisons share equal support."""
    left, right = np.moveaxis(mae[:,:,:,np.array(PAIR_ID),:], 4, 0)
    gain = left-right
    daily = gain.mean((0,2))
    draws = gain.mean((0,1))
    result = dict(left=left, right=right, gain=gain, mean=gain.mean((0,1,2)),
                  relative=gain.mean((0,1,2))/left.mean((0,1,2)), daily=daily, draws=draws,
                  synchronized=gain.mean(0), omit_day=(daily.sum(0)-daily)/(len(daily)-1))
    if len(mae)>1:
        freq = gain.mean((1,2))
        result["omit_freq"] = (freq.sum(0)-freq)/(len(freq)-1)
    return result
