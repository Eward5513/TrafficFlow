"""Bound, resumable day blocks. Labels enter only after predictions have been written."""
from __future__ import annotations

import time

import numpy as np

from experiment_archive import identifier, read, require, sha
from reimplementation.common.utils.atomic_io import atomic_write_npz
from MSTT.model.reconstruction import close
from . import bundle, calibration, data, metrics
from .protocol import VERSION, check_fields, control, immutable, product


def area(plan, case, split):
    return product(plan,split)/case["key"]


def metadata(plan, case):
    return read(area(plan,case,"validation")/"data.json")


def closed(plan):
    require(not (product(plan,"test")/"opening.json").exists()
            and not (control(plan["batch"])/"exposed.json").exists(), "no fitting or validation after exposure")


def identity(plan, case, info, key, mode):
    folder = bundle.package(plan,case)
    return dict(plan=identifier(plan), key=key, mode=mode, fit_id=info["fit_id"], **bundle.setting_fields(case),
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
        bundle.verify_opening(plan,case)
    info = metadata(plan, case)
    path = area(plan, case, split)/(mode+".json")
    panel = read(path)
    entries = panel["blocks"]
    keys = list(data.panel(case, info, split))
    require(len(entries) == len(keys) and set(entries) == {key["name"] for key in keys},
            f"incomplete panel receipt {path}")
    if mode == "replay":
        errors = panel["errors"]
        require(errors.keys() == entries.keys(), f"incomplete replay comparison {path}")
        expected = {"X", *case["jobs"], *(r+"_raw" for r in case["jobs"])}
        for name, row in errors.items():
            require(set(row) == expected and all(0 <= v <= (0 if k=="X" else 2e-4)
                    for k,v in row.items()), f"invalid replay comparison {name}")
    for key in keys:
        block = _path(plan, case, key, mode)
        marker = block.with_suffix(".json")
        require(sha(marker) == entries[key["name"]], marker)
        check_fields(read(marker), dict(identity=identity(plan,case,info,key,mode), sha256=sha(block)), key)
    return sha(path)


def verify_isolation(plan, case, info):
    path = area(plan,case,"validation")/"isolation.json"
    proof = read(path)
    slots = list(range(info["history"]-1,info["history"]-1+min(4,info["windows"])))
    check_fields(proof, dict(exact_prior=True, tolerance=1e-7, date=info["days"]["validation"][0],
                             slots=slots), path)
    require(proof["results"].keys() == case["jobs"].keys(), path)
    for role, probes in proof["results"].items():
        widths = {"raw_pred":4,"final_pred":4}
        if role == "R":
            widths["hidden"] = 96
        for sample in ("last","past"):
            require(probes[sample].keys() == widths.keys(), (role,sample))
            for name, width in widths.items():
                row = probes[sample][name]
                maximum, changed = row["max_abs"], row["changed"]
                total = len(slots)*len(info["edges"])*width
                isolated = role == "R" and sample == "last"
                require(row["total"] == total and np.isfinite(maximum) and
                        ((maximum == 0 and changed == 0) if isolated else
                         (maximum > proof["tolerance"] and 0 < changed <= total)), (role,sample,name))
    return sha(path)


def _target_binding(info, key):
    starts = np.arange(info["windows"], dtype="<i8")
    return dict(key=key, dataset=info["dataset_id"], **bundle.setting_fields(info),
                source=info["files"][key["name"]]["all"],
                identity=info["identities"][key["name"]], edges=info["groups"]["road_id_order_sha256"],
                channels=info["outputs"], units=info["unit"], windows=len(starts),
                sample_index=data.digest(starts+key["offset"]), target_slot=data.digest(starts+info["history"]-1))


def verify_targets(plan, case, split):
    """Rebuild the ordered list of scoring originals from the declared panel, not a directory scan."""
    if split == "test":
        bundle.verify_opening(plan,case)
    root = area(plan,case,split)
    info = metadata(plan,case)
    entries, truth = [], {}
    for key in data.panel(case,info,split):
        label = root/"targets"/(key["name"]+".npz")
        sidecar = label.with_suffix(".json")
        record = read(sidecar)
        check_fields(record, dict(binding=_target_binding(info,key), sha256=sha(label)), label)
        require(truth.setdefault(key["date"], record["Y"]) == record["Y"], key)
        entries.append(dict(**record, sidecar=sha(sidecar)))
    if split == "validation":
        require(truth == info["validation_truth"], "validation truth differs from prepared sources")
    path = root/"targets.json"
    require(entries and read(path) == dict(plan=identifier(plan), split=split, blocks=entries), path)
    return sha(path)


def _fit_inputs(plan, case):
    root = area(plan,case,"validation")
    return dict(data=sha(root/"data.json"), validation=verify_panel(plan,case,"base"),
                isolation=verify_isolation(plan,case,metadata(plan,case)),
                targets=verify_targets(plan,case,"validation"), plan=identifier(plan))


def _checked_fit(path, info, case, inputs):
    fit = read(path)
    points = info["counts"]["validation"] * len(case["validation_sampling_seeds"]) * len(info["edges"])
    require(fit["inputs"] == inputs and fit["params"] == calibration.parameters(
            fit["proof"], info["training"], case["variants"], points), f"changed fit evidence {path}")
    return fit["params"]


def score_receipt(plan, case, split):
    root = area(plan,case,split)
    folder = bundle.package(plan,case)
    mode = "replay" if split == "validation" else "predictions"
    manifest = read(folder/"manifest.json")
    predictions = verify_panel(plan,case,mode)
    targets = verify_targets(plan,case,split)
    scores = read(root/"scores.json")
    check_fields(scores, dict(case=case["key"], split=split, predictions=predictions, targets=targets,
                              inference_sha256=manifest["inference_sha256"]), root)
    return dict(scores=sha(root/"scores.json"), predictions=predictions, targets=targets,
                manifest=sha(folder/"manifest.json"), inference_sha256=manifest["inference_sha256"])


def _validation_receipt(plan, case):
    root = area(plan,case,"validation")
    folder = bundle.package(plan,case)
    inputs = _fit_inputs(plan,case)
    params = _checked_fit(root/"calibration.json", metadata(plan,case), case, inputs)
    check_fields(read(folder/"manifest.json"), dict(plan=identifier(plan), version=VERSION, case=case,
                 files=bundle.contents(folder,case), inference_sha256=bundle.inference_id(),
                 calibration=sha(root/"calibration.json"), validation=inputs["validation"],
                 params=params), folder)
    receipt = score_receipt(plan,case,"validation")
    scores = read(root/"scores.json")
    selection = {r:metrics.replay_selection(scores,r,read(folder/(r+".json"))["selection"])
                 for r in case["jobs"]}
    return dict(**receipt, passed=True, selection=selection, inputs=inputs, replay=receipt["predictions"])


def accepted_validation(plan, case):
    marker = area(plan,case,"validation")/"verified.json"
    if not marker.is_file():
        return False
    require(read(marker) == _validation_receipt(plan, case), f"validation receipt mismatch {marker}")
    if "storage" in plan:
        info = metadata(plan,case)
        current = metrics.score(case,info,"validation",_scored(plan,case,info,"replay",None))
        saved = read(marker.parent/"scores.json")
        require(all(saved[k]==v for k,v in current.items()),f"validation rescore mismatch {marker}")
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
    index = slice(None)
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
                                    edge_ids=info["edges"], channels=info["inputs"], dataset_id=case["dataset_id"],
                                    **bundle.setting_fields(case))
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
    labels = []
    native = {}
    locked = (root/"targets.json").exists()
    for key in keys:
        path = _path(plan,case,key,mode)
        require(sha(path.with_suffix(".json")) == entries[key["name"]], key)
        block = load_block(plan,case,info,key,mode,access)
        observed = data.observations(case,info,key,access)[:,-1,:,:4]
        require(np.array_equal(block["X"],observed), f"observation mismatch {key}")
        del observed
        truth = data.targets(case,info,key,access)
        if split=="test" and "storage" in plan:
            if not key["offset"]:
                native = _native_predictions(plan,case,info,key["seed"])
            start = key["offset"]
            take = slice(start,start+info["windows"])
            for role,arrays in native.items():
                require(np.array_equal(arrays["y_raw"][take],truth), f"native truth {role} {key}")
                close(arrays["pred_raw"][take],block[role],role,2e-4)
                close(arrays["raw_pred_physical"][take],block[role+"_raw"],role+" raw",2e-4)
        label = root/"targets"/(key["name"]+".npz")
        sidecar = label.with_suffix(".json")
        if not locked and not label.is_file() and not sidecar.exists():
            label.parent.mkdir(parents=True,exist_ok=True)
            starts = np.arange(len(truth), dtype="<i8")
            atomic_write_npz(label,Y=truth, sample_index=starts+key["offset"],
                             target_slot=starts+info["history"]-1)
        binding = _target_binding(info,key)
        with np.load(label,allow_pickle=False) as saved:
            require(np.array_equal(truth,saved["Y"])
                    and data.digest(saved["sample_index"]) == binding["sample_index"]
                    and data.digest(saved["target_slot"]) == binding["target_slot"], key)
        digest = data.digest(truth)
        record = dict(binding=binding, sha256=sha(label), Y=digest)
        if locked:
            require(read(sidecar) == record, sidecar)
        else:
            immutable(sidecar,record)
        labels.append(dict(**record, sidecar=sha(sidecar)))
        if split == "validation":
            require(digest == info["validation_truth"][key["date"]], key)
        yield key,block,truth,digest
    immutable(root/"targets.json",dict(plan=identifier(plan), split=split, blocks=labels))


def _native_predictions(plan,case,info,seed):
    import data_root as dr
    count = info["counts"]["test"]
    starts = np.arange(count)%info["windows"]
    days = np.repeat([info["calendar"][d]["dow"] for d in info["days"]["test"]],info["windows"])
    result = {}
    for role,job in case["jobs"].items():
        receipt = read(control(plan["batch"])/"published"/f"finish_{case['key']}_{role}.json")
        folder = dr.output_root()/job["result_rel"]
        member = f"predictions/seed_{seed}/test.npz"
        path = folder/member
        marker = dr.output_root()/receipt["receipt"]
        require(receipt["path"]==job["result_rel"] and sha(marker)==receipt["sha256"]
                and sha(path)==read(marker)["files"][member]["sha256"],path)
        primary = read(bundle.package(plan,case)/(role+".json"))["checkpoint"]
        check_fields(read(path.with_suffix(".identity.json")),dict(checkpoint_sha256=primary,checkpoint_role="inflow",
                     seed=seed,run_id=job["run_id"],split="test",sample_count=count),path)
        with np.load(path,allow_pickle=False) as z:
            for name,expected in (("sample_index",np.arange(count)),("window_start_slot",starts),
                                  ("target_slot",starts+11),("day_index",days)):
                require(np.array_equal(z[name].reshape(-1),expected), (name,path))
            result[role] = {}
            for name in ("y_raw","pred_raw","raw_pred_physical"):
                a = z[name]
                require(a.shape==(count,1,len(info["edges"]),4) and np.isfinite(a).all(),(name,path))
                result[role][name] = a[:,0]
    return result


def calibrate(plan, case):
    closed(plan)
    info = metadata(plan,case)
    root = area(plan,case,"validation")
    def source():
        for key,block,truth,_ in _scored(plan,case,info,"base",None):
            yield dict(**block, Y=truth, split=key["split"])
    path = root/"calibration.json"
    if not path.exists():
        require(not (bundle.package(plan,case)/"manifest.json").exists(), "sealed calibration missing")
        verify_isolation(plan,case,info)
        params, proof = calibration.fit(source(),np.asarray(info["groups"]["values"]),info["training"],case["variants"])
        scope = _fit_inputs(plan,case)
        immutable(path, dict(params=params, proof=proof, inputs=scope))
    else:
        scope = _fit_inputs(plan,case)
    params = _checked_fit(path, info, case, scope)
    bundle.seal(plan,case,params,sha(path),scope["validation"])


def evaluate(plan, case, split):
    info = metadata(plan,case)
    root = area(plan,case,split)
    folder = bundle.package(plan,case)
    if split == "validation":
        closed(plan)
        require(verify_targets(plan,case,split) == read(root/"calibration.json")["inputs"]["targets"],
                "validation labels changed after fit")
        access, mode = None, "replay"
    else:
        require(split == "test", split)
        access, mode = bundle._Access(plan,case,info), "predictions"
    receipt = root/("verified.json" if split=="validation" else "scored.json")
    if not receipt.exists():
        # A score file without its commit receipt cannot attest to its own contents.
        if (root/"scores.json").exists():
            verify_targets(plan,case,split)
        scores = metrics.score(case,info,split,_scored(plan,case,info,mode,access))
        if "storage" in plan and split=="test":
            import data_root as dr
            for role,job in case["jobs"].items():
                native = read(dr.output_root()/job["result_rel"]/"test_sampling_metrics.json")
                require(native["per_seed"].keys()==scores["per_seed"].keys(),role)
                for seed,values in native["per_seed"].items():
                    row = scores["per_seed"][seed]
                    final = row[role+"_supervised"]
                    check = final["all_mae"]+.5*row[role+"_raw_supervised"]["all_mae"]
                    require(abs(check-values["objective_loss"])<=2e-5 and
                            abs(final["I_mae"]-values["inflow_mae"])<=2e-5,(role,seed))
            scores["native_primary_checked"] = True
        scores.update(predictions=sha(root/(mode+".json")),targets=sha(root/"targets.json"),
                      inference_sha256=read(folder/"manifest.json")["inference_sha256"])
        immutable(root/"scores.json",scores)
    if split == "validation":
        immutable(root/"verified.json",_validation_receipt(plan, case))
    else:
        immutable(root/"scored.json",score_receipt(plan,case,split))
