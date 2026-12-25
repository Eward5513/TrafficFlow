"""Report-stage attribution of retained label and floating-point exceptions."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np
import torch

import data_root as dr
from MSTT.model.conservation import STATE_ORDER, project_joint_lower_bound
from MSTT.timee_bounds import DAYS, OUT, SEEDS, SPLITS, evidence, read, require, sha, windows, write
from .statistics import coordinates, csv_table, residual


def review_training(path, batch, winners):
    """Reconcile the published checkpoints and live records without constructing a model."""
    require(evidence(path, batch) == winners, "published training evidence changed")
    if winners["main"]["epoch"] == winners["loss"]["epoch"]:
        states = [torch.load(path/name, map_location="cpu", weights_only=False)["model_state_dict"]
                  for name in ("best_checkpoint.pt", "best_by_loss_checkpoint.pt")]
        a, b = states
        require(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), "same-epoch weights differ")


def stability(root, replay, analysis, batch, verify, qc):
    """Fill missing per-date and per-draw counts from the frozen blocks. No new projections."""
    rows, summary = [], {}
    for split in SPLITS:
        groups = {}
        for seed in SEEDS:
            for day in DAYS[split]:
                path = replay/f"{split}_{seed}_{day}.npz"
                block = verify["blocks"][path.name]
                with np.load(path, allow_pickle=False) as data:
                    require(int(data["seed"]) == seed and str(data["date"]) == day
                            and str(data["split"]) == split and data["edges"].tolist() == batch["data"]["edges"]
                            and np.array_equal(data["slots"], np.arange(11, 288)), path)
                    y = data["y"].astype("f8")
                    high = y[..., 0] >= 20
                    require(high.size == block["points"] == 277*1406, path)
                    counts = Counter(n=high.size, high=int(high.sum()))
                    for arm in ("E0", "M"):
                        j = data[arm+"_J"].astype("f8")
                        low = (j[..., :2] < y[..., :2]).all(axis=-1)
                        counts[arm+"_both_low"] = int((high & low).sum())
                        for other in ("R", "E", "QJ"):
                            delta = abs(j - data[arm+"_"+other]).max(axis=-1)
                            counts[arm+"_J_"+other] = int((delta > .1).sum())
                for key in ((seed, day), (seed, "all"), ("all", day), ("all", "all")):
                    groups.setdefault(key, Counter()).update(counts)
        for (seed, day), counts in groups.items():
            ratios = {k+"_fraction": v/counts["high" if k.endswith("_both_low") else "n"]
                      for k,v in counts.items() if k not in ("n","high")}
            rows.append(dict(split=split, seed=seed, date=day, **counts, **ratios))
        all_points = groups["all","all"]
        movement = read(analysis/split/"movement.json")
        for arm in ("E0", "M"):
            for other in ("R", "E", "QJ"):
                key = arm+"_J-"+arm+"_"+other
                require(all_points[arm+"_J_"+other]/all_points["n"] == movement[key]["max4"]["gt0.1"], key)
        summary[split] = [v for v in rows if v["split"] == split and (v["seed"] == "all" or v["date"] == "all")]
        for rec in qc[split]["underestimate"]:
            if rec["series"] in ("E0_J","M_J"):
                arm = rec["series"].split("_")[0]
                require((rec["n_high"], rec["both_low"]) == (all_points["high"], all_points[arm+"_both_low"]),
                        (split,arm,"high flow"))
    csv_table(root/"stability.csv",rows)
    return summary


def training_exceptions(root, batch):
    """Compare every training target with the upstream CSVs, without inferring stock from flow."""
    cfg, data = batch["config"], batch["data"]
    package = Path(cfg["sampling_root"]).parent
    meta = package / "dataset_manifest.json"
    require(sha(meta) == data["files"][meta.name], meta)
    definition = read(meta)["definition_sha256"]
    # The GPU4 window mirror omits upstream CSVs. Use the same relative package on CPU2.
    source = OUT / dr.xuancheng26_training_3s_root().relative_to(dr.data_root()) / "full_flow/r-level"
    require(source == source.resolve() and source.stat().st_dev == OUT.stat().st_dev, source)
    mapped = windows(cfg, "train", 42)
    edges = data["edges"]
    checks, rows = {}, []
    for j, day in enumerate(DAYS["train"]):
        folder = source / day
        event_file = folder / "event_breakdown.json"
        event = read(event_file)
        require(event["date"] == day and event["samples"] == 86400 and event["definition_sha256"] == definition
                and event["physical_definition_version"] == cfg["physical_definition_version"], day)
        files = {event_file.name: sha(event_file)}
        full = np.empty((288, len(edges), 4), dtype=np.int64)
        for c, channel in enumerate(STATE_ORDER):
            path = folder / (channel+".csv")
            files[path.name] = sha(path)
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                require(next(reader) == ["time_bin","start_time",*edges], path)
                for i in range(288):
                    row = next(reader)
                    require(row[:2] == [str(i),str(i*300)] and len(row) == 2+len(edges), (path,i))
                    full[i,:,c] = row[2:]
                require(next(reader,None) is None, path)
        sl = slice(277*j, 277*(j+1))
        require(np.array_equal(full[11:], mapped.y_raw[sl,0]), day)
        r = residual(full.reshape(-1,4)).reshape(288,-1)
        expected = event["full_residual"]
        require(np.count_nonzero(r) == expected["nonzero_cells"] and (r>0).sum() == expected["positive_cells"]
                and (r<0).sum() == expected["negative_cells"] and abs(r).max() == expected["max_abs"], day)
        checks[day] = dict(files=files, residual=expected, observation_gaps=event["counts"]["observation_gaps"],
                           target_cells=277*len(edges), mismatches=0)
        for i, k in np.argwhere(r[11:] != 0):
            slot = int(i)+11
            rows.append(dict(date=day,slot=slot,road=edges[k],r=int(r[slot,k]),y=full[slot,k].tolist(),
                             x=mapped.x_raw[277*j+i,-1,k,:4].tolist(),sample_index=int(277*j+i),
                             start_matches_previous=bool(full[slot,k,2] == full[slot-1,k,3]),
                             end_matches_next=bool(full[slot,k,3] == full[slot+1,k,2]) if slot<287 else None))
    require(len(rows) == data["qc"]["train_42"]["unbalanced"], "training exception count")
    write(root/"training_source.json",dict(path=str(source.relative_to(OUT)), definition=definition,
                                         sampling_seed=42, split="train", days=checks, exceptions=rows))
    return dict(count=len(rows), days=dict(Counter(row["date"] for row in rows)),
                positive=sum(row["r"]>0 for row in rows), negative=sum(row["r"]<0 for row in rows),
                max_abs=max((abs(row["r"]) for row in rows), default=0),
                adjacent_failures=sum(False in (v["start_matches_previous"],v["end_matches_next"]) for v in rows))


def roundoff(root, analysis, batch, qc):
    """Identify cast and standardization errors on all screened coordinates. No model evaluation."""
    data = batch["data"]
    mean, std = (torch.tensor(a, dtype=torch.float32) for a in data["scales"][-2:])
    rows, results = [], {}
    for split in SPLITS:
        for name in ("E0_QJ","M_QJ"):
            checks = qc[split]["checks"][name]
            if not checks["above"]:
                continue
            with np.load(analysis/split/(name+"_exceptions.npz")) as saved:
                z, x, y = (torch.from_numpy(saved[k]) for k in ("z","x","y"))
                trace = {}
                v, _ = project_joint_lower_bound(z.float(), torch.full_like(z.float(),.25), x.float(),
                                                 caller="QJ rounding review", trace=trace)
                final = ((v-mean)/std)*std+mean
                require(np.array_equal(final.double().numpy(),saved["qj"]), (name,split))
                def excess(values):
                    return ((values.double()-y).square()-(z-y).square()).sum(1).numpy()
                exact, cast, end = (excess(a) for a in (trace["projected64"],v,final))
                require(len(end) == checks["above"] and np.allclose(exact,saved["excess64"],rtol=0,atol=1e-10)
                        and np.allclose(end,saved["excess"],rtol=0,atol=1e-10), (split,name))
                results[split+"_"+name] = dict(n=len(end), above64=int((exact>1e-6).sum()),
                                                above_cast=int((cast>1e-4).sum()), above_end=int((end>1e-4).sum()),
                                                worst=checks["worst"], max64=checks["max64"], max32=checks["max32"])
                for i, index in enumerate(saved["indices"]):
                    rows.append(dict(**coordinates(split,data["edges"],index), model=name, index=int(index),
                                     mask=int(trace["choice"][i]), excess64=exact[i], excess_cast=cast[i],
                                     excess_final=end[i], cast_change=cast[i]-exact[i], roundtrip_change=end[i]-cast[i]))
    if rows:
        csv_table(root/"qj_roundoff.csv",rows)
    return results
