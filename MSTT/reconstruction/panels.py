"""Bound, resumable day blocks. Labels enter only after predictions have been written."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from experiment_archive import identifier, read, require, sha
from reimplementation.common.utils.atomic_io import atomic_write_npz
from MSTT.model.reconstruction import close
from . import bundle, calibration, data, metrics
from .plan import parent_file
from .protocol import NEW, OLD, ARMS, PRIORS, PANEL, check_fields, control, immutable, product


def area(plan, case, split):
    return product(plan,split)/case["key"]


def metadata(plan, case):
    return read(area(plan,case,"validation")/"data.json")


def closed(plan):
    require(not (product(plan,"test")/"opening.json").exists()
            and not (control(plan["batch"])/"exposed.json").exists(), "no fitting or validation after exposure")



def selection(mode, case):
    return {"reuse":OLD,"new":NEW}.get(mode, tuple(case["jobs"]))


def identity(plan, case, info, key, mode):
    folder = bundle.package(plan,case)
    return dict(plan=identifier(plan), key=key, mode=mode, fit_id=info["fit_id"],
                source=info["files"][key["name"]], roles={r:sha(folder/(r+".json")) for r in selection(mode,case)},
                inference=bundle.inference_id(), manifest=None if mode in ("reuse","new") else sha(folder/"manifest.json"),
                edges=info["groups"]["road_id_order_sha256"], channels=info["outputs"],
                units=info["unit"], primary=True, raw_suffix="_raw", projected=True,
                shape=[info["windows"],len(info["edges"]),4])


def _path(plan, case, key, mode):
    return area(plan,case,key["split"])/mode/(key["name"]+".npz")


def _target_binding(info, key):
    starts = np.arange(info["windows"], dtype="<i8")
    return dict(key=key, dataset=info["dataset_id"], source=info["files"][key["name"]]["all"],
                identity=info["identities"][key["name"]], edges=info["groups"]["road_id_order_sha256"],
                channels=info["outputs"], units=info["unit"], windows=len(starts),
                sample_index=data.digest(starts+key["offset"]), target_slot=data.digest(starts+info["history"]-1))


def _native_predictions(plan,case,info,seed):
    import data_root as dr
    count = info["counts"]["test"]
    starts = np.arange(count)%info["windows"]
    days = np.repeat([info["calendar"][d]["dow"] for d in info["days"]["test"]],info["windows"])
    result = {}
    for role,job in case["jobs"].items():
        receipt = job["origin"]["archive"] if role in OLD else read(control(plan["batch"])/"published"/f"finish_{case['key']}_{role}.json")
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



def check(left, right, tolerance, label):
    require(left.shape==right.shape, label)
    d = np.abs(left.astype("f8")-right)
    i = np.unravel_index(d.argmax(),d.shape)
    error = float(d[i])
    result = dict(max_abs=error, index=list(map(int,i)), tolerance=tolerance, left=float(left[i]), right=float(right[i]))
    require(error <= tolerance, (label,result))
    return result


def independent(block, info, params):
    classes = np.asarray(info["groups"]["values"])
    t, x = (block[k].astype("f8") for k in ("T","X"))
    high = classes>=2
    w = np.where(high,params["alpha_H"],params["alpha_L"])[:,None]
    expert = np.where(high[:,None],block["H"],block["L"]).astype("f8")
    base = (1.-w)*t+w*expert
    split = np.empty_like(t)
    for mask,role in ((high,"RH"),(~high,"RL")):
        split[:,mask] = block[role][:,mask]
    proof = dict(P=check(base,block["P"],1e-10,"P"), U=check(split,block["U"],0.,"U"))
    for arm in ARMS:
        u = block["R"].astype("f8") if arm in ("A","B") else split
        pairs = params["pairs"][arm]
        selected = [pairs["all" if "all" in pairs else ("H" if h else "L")] for h in high]
        a = np.array([s["lambda"] for s in selected])[:,None]
        b = np.array([s["b"] for s in selected])[:,None]
        delta = (a*(u-base)+b*(x-params["p"]*u))[...,:2]
        shift = delta.sum(axis=-1,keepdims=True)*.5
        q = base.copy()
        q[...,:2] += shift
        for suffix,expected in (("_delta",delta),("_shift",shift),("",q)):
            proof[arm+suffix] = check(expected,block[arm+suffix],1e-10,arm+suffix)
    return proof


def generate(plan, case, mode, device):
    """The prediction worker never receives Y. A committed day is reusable by SHA."""
    info = metadata(plan,case)
    folder = bundle.package(plan,case)
    split = "test" if mode == "predictions" else "validation"
    access = None
    if split == "test":
        access = bundle._Access(plan,case,info)
        method = bundle.Method.load(folder,device=device)
    else:
        closed(plan)
        manifest = read(folder/"manifest.json") if mode=="replay" else None
        method = bundle.Method._restore(folder,case,device,manifest,selection(mode,case))
    root = area(plan,case,split)
    references = {}
    for i,key in enumerate(data.panel(case,info,split)):
        path = _path(plan,case,key,mode)
        marker = path.with_suffix(".json")
        expected = identity(plan,case,info,key,mode)
        if not marker.exists():
            raw = data.observations(case,info,key,access)
            slots = np.arange(info["windows"])+info["history"]-1
            if not i and split=="validation":
                proof = method.isolate(raw[:4],key["date"],slots[:4])
                immutable(root/(mode+"_isolation.json"),proof)
            arrays = method.predict(raw, date=key["date"], target_slot=slots,
                                    edge_ids=info["edges"], channels=info["inputs"], dataset_id=case["dataset_id"])
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic_write_npz(path, **arrays, target_slot=slots, sample_index=np.arange(len(slots))+key["offset"],
                             binding=np.asarray(identifier(expected)))
            immutable(marker,dict(identity=expected, sha256=sha(path), observations=data.digest(raw[:,-1,:,:4])))
            del raw,arrays
        check_fields(read(marker),dict(identity=expected,sha256=sha(path)),key)
        references[key["name"]] = sha(marker)
        print(mode,key["name"],len(references),flush=True)
    immutable(root/(mode+".json"),dict(blocks=references))


def load_block(plan,case,info,key,mode,access):
    if key["split"]=="test":
        bundle.require_access(access,case,info)
    path = _path(plan,case,key,mode)
    marker = path.with_suffix(".json")
    body = read(marker)
    index = read(path.parent.with_suffix(".json"))["blocks"]
    require(index[key["name"]] == sha(marker),marker)
    expected = identity(plan,case,info,key,mode)
    check_fields(body,dict(identity=expected,sha256=sha(path)),path)
    with np.load(path,allow_pickle=False) as z:
        starts = np.arange(info["windows"])
        require(np.array_equal(z["sample_index"],starts+key["offset"]) and
                np.array_equal(z["target_slot"],starts+11) and z["binding"].item()==identifier(expected), path)
        block = {name:z[name] for name in z.files if name not in ("binding","target_slot","sample_index")}
    roles = selection(mode,case)
    names = {"X", *roles, *(r+"_raw" for r in roles)}
    if mode in ("predictions","replay"):
        names.update(("P","U",*ARMS,*(a+s for a in ARMS for s in ("_delta","_shift"))))
    require(names==set(block) and data.digest(block["X"])==body["observations"],path)
    for name,value in block.items():
        width = 2 if name.endswith("_delta") else 1 if name.endswith("_shift") else 4
        require(value.shape==(277,1406,width) and np.isfinite(value).all(), (path,name))
    return block


def isolation(plan,case,mode):
    path = area(plan,case,"validation")/(mode+"_isolation.json")
    proof = read(path)
    require(proof["exact_prior"] and proof["slots"]==[11,12,13,14]
            and set(proof["results"])==set(PRIORS).intersection(selection(mode,case)),path)
    for role,rows in proof["results"].items():
        for axis in ("last","past"):
            require(set(rows[axis])=={"hidden","raw_pred","final_pred"},role)
            for name,v in rows[axis].items():
                require(v["total"]==4*1406*(96 if name=="hidden" else 4) and (
                        v["max_abs"]==v["changed"]==0 if axis=="last" else v["max_abs"]>1e-7 and v["changed"]>0),
                        (role,axis,name))
    return sha(path)


def reference(plan,case,info,key,block,mode):
    split = key["split"]
    prefix = "base" if mode=="reuse" else mode
    stem = Path(case["key"])/prefix/key["name"]
    path = parent_file(plan,split,stem.with_suffix(".npz"))
    meta = read(parent_file(plan,split,stem.with_suffix(".json")))
    check_fields(meta["identity"],dict(key=key,fit_id=info["fit_id"],plan=plan["config"]["parent"]["plan_id"],
                 edges=info["groups"]["road_id_order_sha256"],channels=info["outputs"]),path)
    require(meta["sha256"]==sha(path),path)
    with np.load(path,allow_pickle=False) as z:
        require(z["binding"].item()==identifier(meta["identity"]) and
                np.array_equal(z["target_slot"],np.arange(277)+11) and
                np.array_equal(z["sample_index"],np.arange(277)+key["offset"]),key)
        names = {r:r for r in ("X",*OLD,*(r+"_raw" for r in OLD))}
        if mode!="reuse":
            names.update(P="four_P",A="four")
        return {k:check(block[k],z[v],0. if k=="X" else plan["config"]["tolerance"]["point"],(key,k))
                for k,v in names.items()}


def blocks(plan,case,info,mode,proof):
    split = "test" if mode=="predictions" else "validation"
    root = area(plan,case,split)
    keys = list(data.panel(case,info,split))
    access = bundle._Access(plan,case,info) if split=="test" else None
    modes = ("reuse","new") if mode=="fit" else (mode,)
    for part in modes:
        require(set(read(root/(part+".json"))["blocks"])=={k["name"] for k in keys},part)
    labels = []
    for key in keys:
        row = proof[key["name"]] = {}
        block = {}
        for part in modes:
            loaded = load_block(plan,case,info,key,part,access)
            require("X" not in block or np.array_equal(loaded["X"],block["X"]),key)
            block.update(loaded)
        if mode in ("reuse","replay","predictions"):
            row["parent"] = reference(plan,case,info,key,block,mode)
        if mode in ("predictions","replay"):
            params = read(bundle.package(plan,case)/"manifest.json")["params"]
            row["formula"] = independent(block,info,params)
        if mode=="replay":
            original = {k:v for m in ("reuse","new") for k,v in load_block(plan,case,info,key,m,None).items()}
            from MSTT.model.reconstruction import reconstruct
            original.update(reconstruct({r:original[r] for r in case["jobs"]},original["X"],
                            np.asarray(info["groups"]["values"]),params,ARMS))
            row["reload"] = {k:check(v,block[k],0. if k=="X" else 2e-4,k) for k,v in original.items()}
        observed = data.observations(case,info,key,access)[:,-1,:,:4]
        require(np.array_equal(block["X"],observed),key)
        del observed
        truth = data.targets(case,info,key,access)
        if split=="test":
            if not key["offset"]:
                native = _native_predictions(plan,case,info,key["seed"])
            take = slice(key["offset"],key["offset"]+277)
            row["native"] = {}
            for role,arrays in native.items():
                require(np.array_equal(arrays["y_raw"][take],truth), (role,key))
                for name,suffix in (("pred_raw",""),("raw_pred_physical","_raw")):
                    row["native"][role+suffix] = check(arrays[name][take], block[role+suffix],2e-4,role+suffix)
        label = root/"targets"/(key["name"]+".npz")
        sidecar = label.with_suffix(".json")
        if not label.is_file() and not sidecar.exists() and not (root/"targets.json").exists():
            label.parent.mkdir(parents=True,exist_ok=True)
            starts = np.arange(len(truth), dtype="<i8")
            atomic_write_npz(label,Y=truth,sample_index=starts+key["offset"],target_slot=starts+11)
        binding = _target_binding(info,key)
        with np.load(label,allow_pickle=False) as saved:
            require(np.array_equal(truth,saved["Y"]) and data.digest(saved["sample_index"])==binding["sample_index"]
                    and data.digest(saved["target_slot"])==binding["target_slot"],key)
        digest = data.digest(truth)
        record = dict(binding=binding,sha256=sha(label),Y=digest)
        immutable(sidecar,record)
        labels.append(dict(**record,sidecar=sha(sidecar)))
        if split=="validation":
            require(digest==info["validation_truth"][key["date"]],key)
        yield key,block,truth,digest
    immutable(root/"targets.json",dict(plan=identifier(plan),split=split,blocks=labels))


def calibrate(plan,case):
    closed(plan)
    info = metadata(plan,case)
    root = area(plan,case,"validation")
    inputs = {k:sha(root/(k+".json")) for k in ("data","reuse","new","targets","reuse_verified")}
    inputs.update({k+"_isolation":isolation(plan,case,k) for k in ("reuse","new")})
    path = root/"calibration.json"
    if not path.exists():
        require(not (bundle.package(plan,case)/"manifest.json").exists(), "sealed parameters missing")
        source = (dict(**b,Y=y,split=k["split"]) for k,b,y,_ in blocks(plan,case,info,"fit",{}))
        params,proof = calibration.fit(source,np.asarray(info["groups"]["values"]),info["training"])
        immutable(path,dict(params=params,proof=proof,inputs=inputs))
    fit = read(path)
    params = calibration.parameters(fit["proof"],info["training"])
    require(params == fit["params"] and inputs==fit["inputs"],path)
    original = read(parent_file(plan,"validation",Path(case["key"])/"calibration.json"))
    manifest = read(parent_file(plan,"seal",Path(case["key"])/"manifest.json"))
    require(original["params"]==manifest["params"] and original["proof"]["training"]==info["training"]
            and manifest["plan"]==plan["config"]["parent"]["plan_id"],"parent fit")
    gaps = {}
    for key,value in original["params"].items():
        actual = params.get(key,params["pairs"]["A"]["all"].get(key))
        require((actual is None)==(value is None),key)
        gaps[key] = abs((actual or 0.)-(value or 0.))
        require(gaps[key] <= (0. if key in ("p","c") else plan["config"]["tolerance"]["parameters"]),
                ("A",key,value,actual))
    immutable(root/"parent_parameters.json",dict(reference=original["params"],gaps=gaps))
    bundle.seal(plan,case,params,sha(path),identifier(inputs))


def evaluate(plan,case,mode):
    info = metadata(plan,case)
    split = "test" if mode=="predictions" else "validation"
    if split=="validation":
        closed(plan)
        isolation(plan,case,mode)
    root = area(plan,case,split)
    folder = bundle.package(plan,case)
    proof = {}
    selected = selection(mode,case)
    scores = metrics.score(case,info,split,blocks(plan,case,info,mode,proof),selected)
    if split=="validation":
        scores["selection"] = {role:metrics.replay_selection(scores,role,read(folder/(role+".json"))["selection"])
                               for role in selected}
        for role in selected:
            if role in NEW:
                from .protocol import snapshot
                history = read(snapshot(plan,case["jobs"][role])/"training_history.json")
                index = read(folder/(role+".json"))["selection"]["winners"]["I"]["index"]
                for seed,row in scores["per_seed"].items():
                    final,raw = row[role],row[role+"_raw"]
                    expected = history[index]
                    require(abs(final["I_mae"]-expected[f"validation_seed_{seed}_full_inflow_mae"])<=2e-5 and
                            abs(final["all_mae"]+.5*raw["all_mae"]-expected[f"validation_seed_{seed}_full_objective"])<=2e-5,
                            (role,seed,"full network diagnostics"))
    else:
        import data_root as dr
        for role,job in case["jobs"].items():
            native = read(dr.output_root()/job["result_rel"]/"test_sampling_metrics.json")
            require(native["per_seed"].keys()==scores["per_seed"].keys(),role)
            for seed,values in native["per_seed"].items():
                row = scores["per_seed"][seed]
                final = row[role+"_supervised"]
                objective = final["all_mae"]+.5*row[role+"_raw_supervised"]["all_mae"]
                require(abs(objective-values["objective_loss"])<=2e-5 and
                        abs(final["I_mae"]-values["inflow_mae"])<=2e-5,(role,seed))
        scores["native_primary_checked"] = True
    if mode!="reuse":
        original = read(parent_file(plan,split,Path(case["key"])/"scores.json"))
        gaps = {}
        if split=="test":
            full = read(parent_file(plan,split,"generalization.json"))
            condition = full["conditions"][case["key"]]
            require(condition["s"]==42 and condition["dataset"]==case["dataset_id"] and
                    condition["manifest"]==sha(parent_file(plan,"seal",Path(case["key"])/"manifest.json")),condition["key"])
            parent = full["cells"]["test"][case["dataset_id"]]["42"]
        for seed,row in scores["per_seed"].items():
            gaps[seed] = {}
            for name,source in (("T","T"),("P","four_P"),("A","four")):
                expected = original["per_seed"][seed][source]["I_mae"]
                gap = abs(row[name]["I_mae"]-expected)
                require(gap<=plan["config"]["tolerance"]["mae"] and
                        (split!="test" or parent[seed]["Q" if name=="A" else name]==expected),(name,seed,gap))
                gaps[seed][name] = dict(expected=expected, gap=gap)
        scores["parent_s42"] = gaps
    scores.update(predictions=sha(root/(mode+".json")),targets=sha(root/"targets.json"),
                  qc=immutable(root/(mode+"_qc.json"),proof),inference_sha256=bundle.inference_id())
    name = "reuse_scores" if mode=="reuse" else "scores"
    score_sha = immutable(root/(name+".json"),scores)
    marker = {"reuse":"reuse_verified","replay":"verified","predictions":"scored"}[mode]
    immutable(root/(marker+".json"),dict(passed=True,scores=score_sha, identity=identifier(plan),
              manifest=None if mode=="reuse" else sha(folder/"manifest.json"), qc=scores["qc"]))
