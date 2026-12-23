"""Trace the locked independent FCD targets from the four original CSVs to training."""
import csv
import json
from pathlib import Path

import numpy as np

import data_root as dr
import experiment_archive as ar


MANIFEST = "4a91c6f934ca05464d4cf6d67fba17a695efe4d79f0c3f288e8c17e5d766d3e7"
CHANNELS = ["inflow", "outflow", "accumulation_start", "accumulation_end"]


def verify(condition, source):
    if not condition:
        raise ValueError(f"unverified independent FCD target: {source}")


def source_manifest(root):
    file = root/"sequence_manifest.json"
    verify(ar.sha(file) == MANIFEST, file)
    m = json.loads(file.read_text(encoding="utf-8"))
    verify(m["complete"] and m["channels"] == CHANNELS
           and m["physical_definition_version"] == "independent_fcd_v1", file)
    return m["dates"]


def residual(y):
    return y[...,3] - y[...,2] - y[...,0] + y[...,1]


def training_reference(days):
    """The training worker only opens the 20 train days, for exact equality checks."""
    root = dr.sequence_targets_dir()
    entries = source_manifest(root)
    values, weekdays = [], []
    for day in days:
        item = entries[day]
        path = root/"train"/(day+".npz")
        verify(item["split"] == "train" and ar.sha(path) == item["sha256"], path)
        with np.load(path) as z:
            values.append(z["full_raw"][11:,None])
            weekdays.extend([int(z["day_index"])]*277)
    y = np.concatenate(values)
    verify(y.shape == (5540,1,1406,4) and np.count_nonzero(residual(y)) == 14, days)
    return y, np.asarray(weekdays, dtype=np.int64)


def trace_targets(batch):
    """Match the archived source, the released labels, the mirror and every used mapped split."""
    mirror = dr.xuancheng26_training_3s_root()
    original = ar.safe(ar.cpu_root(), mirror.relative_to(dr.data_root()))
    seq = dr.sequence_targets_dir(original)
    entries = source_manifest(seq)
    verify(entries == source_manifest(dr.sequence_targets_dir()), seq)
    data = batch["data"]["30min"]
    slots = np.arange(288)
    targets, exceptions, counts = {}, [], {}
    for split, days in data["days"].items():
        for day in days:
            item = entries[day]
            name = Path(split)/(day+".npz")
            folder = original/"full_flow/r-level"/day
            verify(item["split"] == split and ar.sha(seq/name) == item["sha256"]
                   == ar.sha(dr.sequence_targets_dir()/name), name)
            with np.load(seq/name) as z:
                y = z["full_raw"]
                verify(str(z["date"]) == day and str(z["split"]) == split and y.shape == (288,1406,4)
                       and z["edge_ids"].tolist() == data["edges"] and z["channels"].tolist() == CHANNELS
                       and np.array_equal(z["time_bin"],slots) and np.array_equal(z["start_time"],slots*300)
                       and int(z["day_index"]) == item["day_index"], name)
            for i, channel in enumerate(CHANNELS):
                path = folder/(channel+".csv")
                verify(ar.sha(path) == item["source_csv_sha256"][channel], path)
                with path.open(encoding="utf-8-sig") as stream:
                    verify(next(csv.reader(stream)) == ["time_bin","start_time",*data["edges"]], path)
                    a = np.loadtxt(stream, delimiter=",")
                    verify(np.array_equal(a[:,0],slots) and np.array_equal(a[:,1],slots*300)
                           and np.array_equal(a[:,2:],y[...,i]), path)
            r = residual(y)
            n = int(np.count_nonzero(r))
            stats = json.loads((folder/"event_breakdown.json").read_text(encoding="utf-8"))["full_residual"]
            verify(np.isfinite(y).all() and (y>=0).all() and np.array_equal(y,np.rint(y))
                   and np.array_equal(y[:-1,:,3],y[1:,:,2]) and not y[0,:,2].any()
                   and n == item["checks"]["residual_nonzero_cells"] == stats["nonzero_cells"]
                   and (not n or split == "train"), day)
            for t,j in np.argwhere(r):
                verify(t>=11 and abs(r[t,j])==1 and ((r[t,j]<0 and t<287 and r[t+1,j]==1)
                       or (r[t,j]>0 and r[t-1,j]==-1)), (day,t,j))
                exceptions.append(dict(day=day,slot=int(t),road=data["edges"][j],index=int(j),
                                       target=y[t,j].tolist(),residual=int(r[t,j])))
            targets[day] = y[11:,None]
            counts[day] = n
    verify(len(counts) == 29 and len(exceptions) == 14, counts)
    compared = {}
    for f,cache in batch["windows"].items():
        verify(cache["readonly"] and len(cache["manifests"]) == 11, f)
        compared[f] = 0
        for key,sha in cache["manifests"].items():
            root = Path(cache["path"])/key
            file = root/"manifest.json"
            verify(ar.sha(file) == sha, file)
            m = json.loads(file.read_text(encoding="utf-8"))
            fields = ("y_raw","day_index","window_start_slot","target_slot")
            arrays = {k:np.load(root/(k+".npy"),mmap_mode="r") for k in fields}
            verify(m["days"] == data["days"][m["split"]] and
                   all(len(a) == len(m["days"])*277 for a in arrays.values()), file)
            for i,day in enumerate(m["days"]):
                source = Path(m["data_root"])/m["rate"]/m["split"]/day/"all.npz"
                expected = dict(y_raw=targets[day],day_index=np.full(277,entries[day]["day_index"]),
                                window_start_slot=slots[:277],target_slot=slots[11:])
                with np.load(source) as raw:
                    for k,truth in expected.items():
                        verify(np.array_equal(raw[k].reshape(truth.shape),truth)
                               and np.array_equal(arrays[k][277*i:277*(i+1)],truth), (source,k))
                compared[f] += 1
        verify(compared[f] == 65, f)
    return dict(manifest=MANIFEST, source=str(original), days=counts, exceptions=exceptions,
                mapped_days=compared, units="vehicles per 300 s, stocks at independent boundaries")
