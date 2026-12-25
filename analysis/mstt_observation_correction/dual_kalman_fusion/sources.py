"""Traverse the pinned CPU2 delivery. Never discover inputs by mtime."""
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, require, sha
from ..kalman_io_bounds import ARMS as ORIGINAL
from ..kalman_io_bounds.science import digest
from ..kalman_io_bounds.sources import HISTORY, old
from . import BASE, DATES, FREQ, NAME, N, PARENT, REVIEW, SEEDS, SIGNATURE


def parents():
    delivery = dr.tmp_root()/"trafficflow/tasks"/PARENT/"delivery.json"
    prior = read(delivery)
    path = old.verify(prior["archive"])
    root = dr.xuancheng26_training_results_3s_root()/"audits"/NAME/PARENT/"products/report/all"
    audit = read(path/"acceptance.json")
    require(path == root/REVIEW and prior["commit"] == BASE and prior["index_verified"]
            and prior["scientific"] and prior["archived"] and audit["scientific"] and audit["archived"]
            and prior["matrix"] == audit["matrix"] and audit["checked_days"] == 180
            and audit["signature"] == SIGNATURE and audit["review_generation"] == REVIEW
            and audit["code"]["science.py"] == sha(Path(__file__).parent.parent/"kalman_io_bounds/science.py"), path)
    index = idx.blob_at(BASE, idx.INDEX).decode()
    line, = [r for r in index.splitlines() if " / "+REVIEW+" |" in r and PARENT in r]
    require(len(prior["reports"]) == 5 and prior["archive"]["receipt"] in line, path)
    for name, h in prior["reports"].items():
        doc = path/name.split("/"+REVIEW+"/")[1]
        require(name.removeprefix("analysis/") in line and h == sha(dr.code_root()/name) == sha(doc)
                and doc.read_bytes() == idx.blob_at(BASE, name), name)
    for obj in (audit["input"], *audit["points"].values(), *audit["summaries"].values()):
        require(all(obj[k] in index for k in ("path", "receipt", "sha256")), obj)
    info = read(old.verify(audit["input"])/"inputs.json")["frequencies"]
    require(set(info) == set(audit["points"]) == set(FREQ) and set(audit["summaries"]) == {*FREQ, "all"}, root)
    return dict(delivery=prior, delivery_sha=sha(delivery), acceptance=sha(path/"acceptance.json"),
                parent_input=audit["input"], points=audit["points"], summaries=audit["summaries"],
                parent_head=audit["head"], frequencies=info, days={}, proof={})


def training(f, a, info):
    pin = info["models"][a]
    e0 = a == "E0"
    run = f"20261208T170949_{old.E_IDS[FREQ.index(f)]}_e" if e0 else f"{HISTORY}_A_{f}"
    exp = "state_aux_gate_tod8_jointhour8_projected_all" if e0 else "timee_history_prior_v1"
    root = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(), "all_sp_c", "all",
                "p5_p15", 42, dataset_id=f"variable_{f}_p5_p15", physical_version="independent_fcd_v1",
                model_name="MSTT", experiment_id=exp, run_id=run)
    require(dr.parse_canonical_run(root)["run_id"] == run == pin["run"] and pin["experiment"] == exp
            and [p for p in dr.training_candidates(root) if p.is_dir()] == [root]
            and pin["path"] == pin["archive"]["path"] == str(root.relative_to(dr.output_root())), root)
    if not e0:
        hist = Path("analysis")/NAME/"report/gpu4"/HISTORY
        manifest = ar.evidence(hist/"manifest.json")
        panels = ar.evidence(hist/f/"isolation.json")
        rows = read(panels)
        checks = [v for p in rows for v in p["checks"] if v["field"].startswith("A.x")]
        require(pin["manifest"] == sha(manifest) and read(manifest)[f+"/isolation.json"] ==
                [panels.stat().st_size, sha(panels)] and len(rows) == 20 and checks
                and {(p["date"], p["seed"]) for p in rows} == {(d, s) for d in DATES["validation"] for s in SEEDS}
                and all(c["changed"] > 0 and c["maximum"] <= 1e-6 for c in checks)
                and pin["isolation"] == dict(sha=identifier(rows), panels=20, checks=len(checks),
                                             max_change=max(c["maximum"] for c in checks))
                and read(root/"resolved_config.json")["observation_mode"] == "prior", f)
    result = old.original(f, a, info)
    require(all(pin[k] == v for k, v in result.items()), (f, a))
    return dict(files=pin["archive"]["files"], bytes=pin["archive"]["bytes"], weight=result["sha"])


def frozen(f, info):
    lock_file = old.verify(info["fit"]["archive"])/"lock.json"
    lock = read(lock_file)
    train_file = old.verify(info["split"]["validation"]["keys"])/"train42.json"
    train = read(train_file)
    y, x = train["Y"], train["X"]
    c = (y-x)/y
    cell = lock["cells"]["E0"]
    alpha, beta = cell["alpha"], cell["beta"]
    freeze = read(old.verify(info["freeze"])/"models.json")
    require(lock["frequency"] == f and lock["dtype"] == "float64" and lock["fixed"] == "E0"
            and train == info["train"] and train["train_sha"] == info["train_sha"] == freeze["train_sha"]
            and 0 <= x <= y and y > 0 and train["n"] == 20*N and train["seed"] == 42
            and lock["train_totals_Y_X"] == [y, x] and lock["training"] == info["training"] == sha(train_file)
            and lock["validation"]["keys"] == info["split"]["validation"]["keys"]
            and lock["timestamp"] == info["locked"] and lock["c"] == info["c"] == c
            and sha(lock_file) == info["fit"]["sha"] and cell == info["cell"] and 0 <= cell["gap"] <= 1e-9
            and 0 < alpha <= 1 and 0 <= beta <= 8*alpha and abs(beta-alpha*cell["K"]) <= 1e-14, f)
    for a in ("E0", "H"):
        pin = info["models"][a]
        require(pin["sha"] == lock["models"][a] == freeze["models"][a]["sha"]
                and pin["archive"] == freeze["models"][a]["archive"], f)
    require(len(set(info["edges"])) == len(info["edges"]) == 1406 and
            all(isinstance(e, str) and e for e in info["edges"]) and info["schedule_seed"] == 42
            and info["dataset"] == f"variable_{f}_p5_p15", f)
    return dict(c=c, p=1-c, alpha=alpha, beta=beta, training=sha(train_file), old_lock=sha(lock_file),
                edges=identifier(info["edges"]), models={a:v["sha"] for a,v in info["models"].items()})


def inventory(plan, f):
    obj = plan["points"][f]
    path = old.verify(obj)  # byte checks only, including sealed test files
    proof = read(path/"proof.json")
    require(path.name == f"points_{f}_{SIGNATURE[:20]}" and proof["frequency"] == f
            and proof["input"] == plan["parent_input"] and proof["signature"] == SIGNATURE
            and len(proof["days"]) == 45, f)
    files = read(dr.output_root()/obj["receipt"])["files"]
    days = {}
    for row in proof["days"]:
        freq, s, seed, date = row["key"]
        rel = f"{s}/{seed}/{date}"
        require(freq == f and seed in SEEDS and date in DATES[s] and rel not in days
                and row["outputs"] == list(ORIGINAL) and row["signature"] == SIGNATURE
                and row["day"] == files[rel+"/done.json"]["sha256"], rel)
        done = read(path/rel/"done.json")
        require(done["key"] == row["key"] and done["signature"] == SIGNATURE
                and done["head"] == plan["parent_head"] and set(done["files"]) ==
                {"statistics.json", "points.npz", "tails.f64"}
                and all(files[rel+"/"+k] == v for k,v in done["files"].items()), rel)
        days[rel] = dict(key=row["key"], path=str((path/rel).relative_to(dr.output_root())),
                         done=row["day"], files=done["files"])
    require(len(days) == 45 and len(files) == 45*4+1, path)
    return days, sha(path/"proof.json")


def summary(plan, f):
    path = old.verify(plan["summaries"][f])
    require(read(path/"parents.json") == {v: plan["points"][v] for v in (FREQ if f=="all" else [f])}, path)
    return sha(path/"summary.json")


def arrays(entry):
    path = ar.safe(dr.output_root(), entry["path"])
    require(sha(path/"done.json") == entry["done"], path)
    for k in ("points.npz", "statistics.json"):
        ref = entry["files"][k]
        require((path/k).stat().st_size == ref["bytes"] and sha(path/k) == ref["sha256"], path/k)
    row = read(path/"statistics.json")
    with np.load(path/"points.npz", allow_pickle=False) as data:
        values = [data[k] for k in ("U", "H", "X", "y", "F", "delta")]
    require(row["key"] == entry["key"] and row["n"] == N and digest(*values) == row["hashes"]["inputs"]
            and all(v.dtype == np.float64 and np.isfinite(v).all()
                    and v.shape == ((4,N) if j < 4 else (N,)) for j,v in enumerate(values)), path)
    return values, row


def terms(u, h, x, p):
    return h[0]-u[0], x[0]-p*h[0], h[1]-u[1], x[1]-p*h[1]
