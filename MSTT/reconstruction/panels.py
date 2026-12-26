"""Bound, resumable day blocks. Labels enter only after predictions have been written."""
from __future__ import annotations

import time

import numpy as np

from experiment_archive import identifier, read, require, sha
from reimplementation.common.utils.atomic_io import atomic_write_npz
from MSTT.model.reconstruction import close
from . import bundle, calibration, data, metrics
from .protocol import check_fields, immutable, product


def area(plan, case, split):
    return product(plan,split)/case["key"]


def metadata(plan, case):
    return read(area(plan,case,"validation")/"data.json")


def closed(plan):
    require(not (product(plan,"test")/"opening.json").exists(), "no fitting or validation after exposure")


def identity(plan, case, info, key, mode):
    folder = bundle.package(plan,case)
    return dict(plan=identifier(plan), key=key, mode=mode, fit_id=info["fit_id"],
                source=info["files"][key["name"]], roles={r:sha(folder/(r+".json")) for r in case["jobs"]},
                manifest=None if mode=="base" else sha(folder/"manifest.json"),
                edges=info["groups"]["road_id_order_sha256"], channels=info["outputs"],
                units=info["unit"], primary=True, raw_suffix="_raw", projected=True,
                shape=[info["windows"],len(info["edges"]),4])


def _path(plan, case, key, mode):
    return area(plan,case,key["split"])/mode/(key["name"]+".npz")


def verify_panel(plan, case, mode):
    """Check durable receipts before skipping a finished stage. Never decode a test array."""
    split = "test" if mode == "predictions" else "validation"
    if split == "test":
        bundle.verify_opening(plan)
    info = metadata(plan, case)
    path = area(plan, case, split)/(mode+".json")
    entries = read(path)["blocks"]
    keys = list(data.panel(case, info, split))
    require(set(entries) == {key["name"] for key in keys}, "incomplete panel receipt")
    for key in keys:
        block = _path(plan, case, key, mode)
        marker = block.with_suffix(".json")
        require(sha(marker) == entries[key["name"]], marker)
        check_fields(read(marker), dict(identity=identity(plan,case,info,key,mode), sha256=sha(block)), key)
    return sha(path)


def accepted_validation(plan, case):
    root = area(plan,case,"validation")
    folder = bundle.package(plan,case)
    marker = root/"verified.json"
    if not marker.exists():
        return False
    manifest = read(folder/"manifest.json")
    check_fields(manifest, dict(plan=identifier(plan), case=case, files=bundle.contents(folder,case),
                 calibration=sha(root/"calibration.json"), validation=verify_panel(plan,case,"base")), folder)
    fit = read(root/"calibration.json")
    check_fields(fit["inputs"], dict(data=sha(root/"data.json"), isolation=sha(root/"isolation.json"),
                 validation=manifest["validation"], plan=identifier(plan)), "validation provenance")
    require(fit["params"] == manifest["params"], "changed calibration")
    check_fields(read(marker), dict(passed=True, manifest=sha(folder/"manifest.json"),
                 replay=verify_panel(plan,case,"replay"), scores=sha(root/"scores.json")), marker)
    return True


def load_block(plan, case, info, key, mode, access=None):
    if key["split"] == "test":
        bundle.require_access(access,case,info)
    path = _path(plan,case,key,mode)
    body = read(path.with_suffix(".json"))
    expected = identity(plan,case,info,key,mode)
    check_fields(body, dict(identity=expected, sha256=sha(path)), path)
    with np.load(path,allow_pickle=False) as z:
        starts = np.arange(info["windows"])
        require(np.array_equal(z["sample_index"], starts+key["offset"]) and
                np.array_equal(z["target_slot"], starts+info["history"]-1) and
                z["binding"].item() == identifier(expected), path)
        block = {name:z[name] for name in z.files if name not in ("binding","target_slot","sample_index")}
    names = {"X", *case["jobs"], *(r+"_raw" for r in case["jobs"])}
    if mode != "base":
        names.update(case["variants"])
        for v in case["variants"]:
            names.update(v.split("_")[0]+s for s in ("_P","_single","_Q","_delta"))
    require(names == set(block), (path, names ^ set(block)))
    for name, value in block.items():
        shape = expected["shape"][:2]+[2 if name.endswith("_delta") else 4]
        require(list(value.shape) == shape and np.isfinite(value).all(), (path,name))
    require(data.digest(block["X"]) == body["observations"], key)
    return block


def _independent(block, method):
    # Use weighted sums and the two linear coefficients instead of the production expression.
    classes, p = method.classes, method.params
    index = slice(None,None,19)
    t, r, x = (block[k][index].astype("f8") for k in "TRX")
    for v in method.case["variants"]:
        name = v.split("_")[0]
        weights = np.where(classes>=2,p["alpha_H"],p.get("alpha_L",0.) if name=="four" else 0.)
        expert = np.where((classes>=2)[:,None],block["H"][index],block.get("L",block["T"])[index])
        base = (1-weights[:,None])*t + weights[:,None]*expert
        delta = (p["lambda"]*(r-base)+p["b"]*(x-p["p"]*r))[...,:2]
        close(base, block[name+"_P"][index], "P disk")
        close(delta, block[name+"_delta"][index], "delta disk")
        base[...,:2] += .5*delta.sum(axis=-1,keepdims=True)
        close(base, block[name+"_Q"][index], "Q disk")
        if v.endswith("_r2"):
            for j, retention in enumerate(p["retention"]):
                base[...,0][(classes==j) & (x[...,0]==0)] *= retention
        close(base, block[v][index], "endpoint disk")


def generate(plan, case, mode, device):
    info = metadata(plan,case)
    folder = bundle.package(plan,case)
    split = "test" if mode=="predictions" else "validation"
    access = None
    if split == "test":
        access = bundle._Access(plan,case,info)
        method = bundle.Method.load(folder,device=device)
    else:
        closed(plan)
        manifest = read(folder/"manifest.json") if mode=="replay" else None
        method = bundle.Method._restore(folder,case,device,manifest)
    root = area(plan,case,split)
    references = {}
    errors = {}
    for i,key in enumerate(data.panel(case,info,split)):
        start = time.monotonic()
        path = _path(plan,case,key,mode)
        marker = path.with_suffix(".json")
        if not marker.exists():
            raw = data.observations(case,info,key,access)
            slots = np.arange(info["windows"])+info["history"]-1
            if not i and mode == "base":
                immutable(root/"isolation.json", method.isolate(raw[:4],key["date"],slots[:4]))
            arrays = method.predict(raw, date=key["date"], target_slot=slots,
                                    edge_ids=info["edges"], channels=info["inputs"], dataset_id=case["dataset_id"])
            expected = identity(plan,case,info,key,mode)
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic_write_npz(path, **arrays, target_slot=slots, sample_index=np.arange(len(slots))+key["offset"],
                             binding=np.asarray(identifier(expected)))
            immutable(marker, dict(identity=expected, sha256=sha(path), observations=data.digest(raw[:,-1,:,:4]),
                                   seconds=time.monotonic()-start))
            del raw, arrays
        block = load_block(plan,case,info,key,mode,access)
        if mode != "base":
            _independent(block,method)
        if mode == "replay":
            original = load_block(plan,case,info,key,"base")
            errors[key["name"]] = {k:close(v,block[k],k,0. if k=="X" else 2e-4) for k,v in original.items()}
        references[key["name"]] = sha(marker)
        print(mode,key["name"],len(references),flush=True)
    immutable(root/(mode+".json"),dict(blocks=references, errors=errors))
    if mode == "base":
        require(read(root/"isolation.json")["exact_prior"], "prior isolation missing")


def _scored(plan, case, info, mode, access):
    split = "test" if mode=="predictions" else "validation"
    if split == "test":
        bundle.require_access(access, case, info)
    root = area(plan,case,split)
    entries = read(root/(mode+".json"))["blocks"]
    keys = list(data.panel(case,info,split))
    require(len(entries) == len(keys) == len({k["name"] for k in keys}), "panel coverage")
    for key in keys:
        path = _path(plan,case,key,mode)
        require(sha(path.with_suffix(".json")) == entries[key["name"]], key)
        block = load_block(plan,case,info,key,mode,access)
        observed = data.observations(case,info,key,access)[:,-1,:,:4]
        require(np.array_equal(block["X"],observed), f"observation mismatch {key}")
        del observed
        truth = data.targets(case,info,key,access)
        label = root/"targets"/(key["name"]+".npz")
        if not label.is_file():
            label.parent.mkdir(parents=True,exist_ok=True)
            atomic_write_npz(label,Y=truth, sample_index=np.arange(len(truth))+key["offset"],
                             target_slot=np.arange(len(truth))+info["history"]-1)
        with np.load(label,allow_pickle=False) as saved:
            require(np.array_equal(truth,saved["Y"])
                    and np.array_equal(saved["sample_index"], np.arange(len(truth))+key["offset"])
                    and np.array_equal(saved["target_slot"], np.arange(len(truth))+info["history"]-1), key)
        digest = data.digest(truth)
        immutable(label.with_suffix(".json"),dict(key=key,source=info["files"][key["name"]]["all"],
                  sha256=sha(label),Y=digest))
        if split == "validation":
            require(digest == info["validation_truth"][key["date"]], key)
        yield key,block,truth,digest


def calibrate(plan, case):
    closed(plan)
    info = metadata(plan,case)
    root = area(plan,case,"validation")
    def source():
        for key,block,truth,_ in _scored(plan,case,info,"base",None):
            yield dict(**block, Y=truth, split=key["split"])
    params, proof = calibration.fit(source(),np.asarray(info["groups"]["values"]),info["training"],case["variants"])
    scope = dict(data=sha(root/"data.json"), validation=sha(root/"base.json"),
                 isolation=sha(root/"isolation.json"), plan=identifier(plan))
    proof_sha = immutable(root/"calibration.json", dict(params=params, proof=proof, inputs=scope))
    bundle.seal(plan,case,params,proof_sha,scope["validation"])


def evaluate(plan, case, split):
    info = metadata(plan,case)
    root = area(plan,case,split)
    folder = bundle.package(plan,case)
    if split == "validation":
        closed(plan)
        access, mode = None, "replay"
    else:
        require(split == "test", split)
        access, mode = bundle._Access(plan,case,info), "predictions"
    scores = metrics.score(case,info,split,_scored(plan,case,info,mode,access))
    score_sha = immutable(root/"scores.json",scores)
    if split == "validation":
        selection = {r:metrics.replay_selection(scores,r,read(folder/(r+".json"))["selection"])
                     for r in case["jobs"]}
        manifest = read(folder/"manifest.json")
        check_fields(manifest,dict(calibration=sha(root/"calibration.json"),validation=sha(root/"base.json"),
                     params=read(root/"calibration.json")["params"]), "sealed calibration")
        immutable(root/"verified.json",dict(manifest=sha(folder/"manifest.json"),passed=True,
                  selection=selection, replay=sha(root/"replay.json"), scores=score_sha))
