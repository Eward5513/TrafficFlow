"""Deterministic files, with completion markers outside the checkout."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np

from MSTT.run_contract import sha256_file
from MSTT.run_time_decomposition import write_json
from analysis.mstt_timee_loo_ffn_softmix.common import arrays, read, require

LIMIT = 90_000_000
# Every writer registers the exact bytes it produced, including verified resume hits.
PRODUCED = {}
ROUTERS = ("Joint","R","S2")
MODELS = ("Joint","R","S1","S2")
STATIC = ("equal","class","road","schedule")
ACTIONS = ("remove","boost10","boost25")


def emit(path, data):
    require(0 < len(data) <= LIMIT and path.resolve()==path, path)
    PRODUCED[str(path)] = hashlib.sha256(data).hexdigest()
    if path.exists():
        require(path.read_bytes() == data, f"artifact conflict at {path}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name("."+path.name+".partial")
    tmp.write_bytes(data)
    os.replace(tmp,path)


def write(path, obj):
    def scalar(x):
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x))
    emit(path,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=scalar,sort_keys=True).encode())


def table(path, rows):
    rows = list(rows)
    require(rows, path)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    parts = 0
    for i,r in enumerate(rows):
        if i == 0 or buffer.tell() >= 20_000_000:
            if i:
                emit(dest,buffer.getvalue().encode())
            dest = path if not parts else path.with_name(f"{path.stem}_{parts:03d}.csv")
            parts += 1
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
        writer.writerow(r)
    emit(dest,buffer.getvalue().encode())


def save(path, data, *, compressed=True):
    buf = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(buf,**data)
    emit(path,buf.getvalue())
    with np.load(path,allow_pickle=False) as check:
        require(check.files == list(data) and all(np.array_equal(check[k],v) for k,v in data.items()),path)


def parts(root, data):
    n = len(data["sample"])
    require(n and all(len(x) == n and np.isfinite(x).all() for x in data.values()),root)
    width = max(1, (LIMIT-1_000_000)//sum(x[0].nbytes for x in data.values()))
    for i in range(0,n,width):
        chunk = {k:x[i:i+width] for k,x in data.items()}
        save(root/f"points_{i:03d}.npz",chunk,compressed=True)


def day(root, start):
    blocks = [arrays(p) for p in sorted(root.glob("points_*.npz"))]
    require(blocks and all(b.keys() == blocks[0].keys() for b in blocks),root)
    data = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    require(np.array_equal(data["sample"],np.arange(start,start+277)) and
            np.array_equal(data["slot"],np.arange(11,288)) and data["y"].shape == (277,1406,4),root)
    return data


def marker(state,ticket, *, completed=None):
    root = Path(state["scratch"])/"markers"/(ticket["key"]+".json")
    if completed is not None:
        inventory = {str(p):PRODUCED[str(p)] for folder in completed for p in sorted(folder.rglob("*")) if p.is_file()}
        require(inventory and not root.exists(),root)
        write_json(root,dict(code=state["revision"],files=inventory))
    if not root.exists():
        return False
    info = read(root)
    require(info["code"] == state["revision"] and info["files"] and
            all(sha256_file(Path(k)) == v for k,v in info["files"].items()),root)
    PRODUCED.update(info["files"])
    return True
