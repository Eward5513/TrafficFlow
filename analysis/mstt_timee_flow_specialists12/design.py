"""Road assignment, distinct calibration domains and comparisons, before any data access."""
from MSTT.frozen.protocol import DAYS, SEEDS, require

DIRECT = ("E", "END", "EQ", "FIX")
CORRECTED = ("BK", "END-K", "EQ-K", "transfer", "recal")
RULES = DIRECT + CORRECTED
TIE = 1e-10
PARTS = ("C0:Y0", "C0:miss", "C0:X+", "C1:Y0", "C1:miss", "C1:X+",
         "C2:X<5", "C2:X>=5", "C3:X<5", "C3:X>=5")
FOUR = ("LS", "LS4", "Q2", "Q4")
FOLDS = ("full", *DAYS["validation"])


def design(freq):
    # Each group lists the unique pure endpoint on each covered class.
    groups = dict(A=["A","A",None,None], L=["L","L",None,None],
                  S=[None,None,"S","S"], F=[None,None,"F","F"], Aold=["A"]*4)
    methods = dict(E=[None]*4, A=["A"]*2+[None]*2, L=["L"]*2+[None]*2,
                   S=[None]*2+["S"]*2, F=[None]*2+["F"]*2, AS=["A"]*2+["S"]*2,
                   LS=["L"]*2+["S"]*2, LF=["L"]*2+["F"]*2,
                   Aold=["Aold"]*2+[None]*2, AoldS=["Aold"]*2+["S"]*2)
    pairs = ["A-L", "S-F", "S-AS", "S-LS", "AS-LS", "LS-LF", "Aold-A", "AoldS-AS"]
    if freq == "30min":
        for name, letters, n in (("LS4", ["L","L","S","S"], 4), ("Q2", [f"Q{i}" for i in range(4)], 2),
                                 ("Q4", [f"Q{i}" for i in range(4)], 4), ("B", ["B"]*4, 2), ("C", ["C"]*4, 4)):
            methods[name] = [f"{name}_{i*n//4}" for i in range(4)]
            for group in sorted(set(methods[name])):
                groups[group] = [v if k == group else None for k, v in zip(methods[name], letters)]
        pairs += ["LS-Q4", "LS-Q2", "LS4-Q4", "LS-LS4", "Q2-Q4", "B-LS", "C-Q4", "B-Q2", "C-LS4", "LF-Q4"]
    require(len(groups) == (21 if freq=="30min" else 5)
            and {k for m in methods.values() for k in m if k} == set(groups), "calibration coverage")
    return dict(groups=groups, methods=methods, pairs=["E-"+k for k in methods if k!="E"]+pairs,
                rules=list(RULES), parts=list(PARTS), tie=TIE, dates=DAYS, seeds=SEEDS, folds=list(FOLDS),
                coefficients=[f"{freq}/{target}/{k}/{fold}" for target in ("I","K") for k in groups for fold in FOLDS],
                reference="E or BK, with same floor", primary="FIX and transfer, deployment by transfer",
                weight="pooled points by class size; equal draws, equal frequencies", independent="sorted weighted CDF",
                robustness="every day x draw, synchronous day and frequency omissions; fixed coefficients")
