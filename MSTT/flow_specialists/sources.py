"""Read-only receipt authentication. Hash test members as opaque bytes in preflight."""
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar
from MSTT.data.road_flow_classes import resolve_softmix_classes
from MSTT.frozen.protocol import inspect, control as frozen_control
from MSTT.high703.protocol import control as high_control
from .protocol import (BEST, COUNTS_G, DAYS, FREQ, SEEDS, configuration, control, digest, read,
                       require, sha, stable)

A = [(90,"37747f7d014f"), (90,"daf86bcf3094"), (85,"6f201b7fa255"), (44,"65f85ec243ea")]


def receipt(plan, family, name):
    directory = high_control() if family == "S" else frozen_control()
    ticket = read(directory/"receipts"/(name+".json"))
    require(plan["sources"][family] in ticket["path"] and
            ticket["sha256"] == plan["receipt_sha256"][family][name], (name, family))
    marker = ar.safe(ar.cpu_root(), ticket["receipt"])
    require(sha(marker) == ticket["sha256"] and read(marker)["path"] == ticket["path"], marker)
    return ticket


def authenticate(state, freq):
    plan = state["plan"]
    subset = [j for j in state["jobs"].values() if j["freq"] == freq]
    job = next(j for j in subset if j["arm"] == "L")
    ident = inspect(job, plan, defer_test=True)
    table = resolve_softmix_classes(configuration(job).copy())
    ids = table["road_class_id"]
    require(np.bincount(ids).tolist() == list(COUNTS_G) and (ids < 2).sum() == (ids >= 2).sum() == 703
            and digest(ids >= 2) == ident["high_mask"], freq)
    masks = {}
    for j in subset:
        mask = np.isin(ids, j["groups"])
        require(mask.sum() == j["roads"], j)
        masks[j["arm"]] = dict(mask=digest(mask), index_sha=digest(np.flatnonzero(mask)))
    legacy = {}
    for arm in ("SABC" if freq == "30min" else "SA"):
        family = "S" if arm == "S" else "frozen"
        key = ("High703" if arm=="S" else arm)+"-"+freq
        refs = {k: receipt(plan, family, key+"_"+k)
                for k in (("training","validation","replay") if arm=="S" else ("training","replay"))}
        roots = {k: ar.verify(ticket) for k,ticket in refs.items()}
        base = roots["training"]
        if arm == "S":
            sel = read(base/"selection.json")
            cfg = read(base/"resolved_config.json")
            init = read(base/"initialization.json")
            old = sel["job"]
            epoch, h = sel["epochs"]["I"]+1, sel["winners"]["I"]
            rows = read(base/"training_history.json")
            require(old["experiment_id"] == "timee_high703_full_v1" and cfg["learning_rate"] == .001
                    and cfg["high703"]["mask"] == ident["high_mask"] and init["from_scratch"]
                    and init["supervised"] == np.flatnonzero(ids>=2).tolist()
                    and sel["initial"] == sha(base/"initialization.json")
                    and sha(base/BEST["I"]) == h and sel["history"] == sha(base/"training_history.json")
                    and min(rows, key=lambda r:r["selection_value"])["epoch"]+1 == epoch
                    and old["validation_rel"] == refs["validation"]["path"], key)
            extra = dict(initial={k:v["initial"] for k,v in init["parameters"].items()},
                         order=[r["order_sha"] for r in rows])
        else:
            accepted = read(base/"expert/accepted.json")
            win = accepted["winners"]["I"]
            old = accepted["identity"]["job"]
            epoch, h = win["epoch"], win["sha256"]
            rows = read(base/"expert/training_history.json")
            require(old["group"] == arm and accepted["identity"]["dependency"] == ident["checkpoint"]
                    and accepted["frozen"] == accepted["frozen_after"]
                    and sha(base/"expert"/BEST["I"]) == h and min(rows, key=lambda r:r["I"])["epoch"] == epoch
                    and accepted["history"] == sha(base/"expert/training_history.json"), key)
            if arm == "A":
                require((epoch,h[:12]) == A[FREQ.index(freq)], key)
            else:
                require(epoch == {"B":1,"C":54}[arm], key)
            extra = dict(accepted=sha(base/"expert/accepted.json"))
        require(old["key"] == key and old["freq"] == freq and old["dataset_id"] == job["dataset_id"]
                and old["result_rel"] == refs["training"]["path"] and old["audit_rel"] == refs["replay"]["path"]
                and dr.parse_canonical_run(base)["run_id"] == old["run_id"] and len(rows)==100, key)
        with np.load(roots.get("validation", roots["replay"])/"network.npz") as n:
            require(n["road_id"].dtype.kind == "U" and n["road_id"].tolist() == table["road_ids"]
                    and np.array_equal(n["cls"], ids) and np.array_equal(n["decile"], table["flow_decile"])
                    and (np.array_equal(n["high"], ids>=2) if arm=="S" else
                         np.array_equal(n["owner"], ids*old["experts"]//4)), key)
        for split in ("validation","test"):
            folder = roots.get(split, roots["replay"])
            for seed in SEEDS:
                for day in DAYS[split]:
                    require((folder/split/str(seed)/(day+".npz")).is_file(), (key, split, day, seed))
                if arm != "S":
                    require((base/"expert/predictions/I"/split/f"seed_{seed}.npz").is_file(), key)
        legacy[arm] = dict(job=old, epoch=epoch, sha256=h, refs=refs, **extra)
    # Historical E predates registry publication. Bind all available per-draw archives by SHA.
    parent = Path(ident["file"]).parent
    files = {str(p.relative_to(parent)):dict(bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted((parent/"predictions").glob("seed_*/*.npz"))}
    require(all(v["bytes"]>0 for v in files.values()), parent)
    ident.update(legacy=legacy, masks=masks, parent_predictions=files)
    stable(control()/"inputs"/(freq+".json"), ident)
