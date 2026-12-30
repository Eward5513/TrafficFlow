"""Portable model and opening protocol. Neither inference nor loading needs dataset roots."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch

import experiment_archive as ar
from experiment_archive import identifier, read, require, sha
from MSTT.model.graph import build_spatial_graph
from MSTT.model.mstt import MSTT, MSTTConfig
from MSTT.model.reconstruction import reconstruct
from .preprocessing import digest, zscore
from .protocol import VERSION, check_fields, control, immutable, mark_forward, product


def package(plan, case):
    return product(plan, "seal")/case["key"]


def _inference_files():
    """Hash relative names and code bytes only. No Git, site roots or training package."""
    root = Path(__file__).resolve().parents[1]
    paths = [root/"time_tables.py", root/"reconstruction/bundle.py", root/"reconstruction/preprocessing.py",
             *(root/"model").glob("*.py")]
    return {p.relative_to(root).as_posix():sha(p) for p in paths}


def inference_id():
    return identifier(_inference_files())


def snapshots(plan, case, info, *, verify_only=False):
    from . import roles
    folder = package(plan, case)
    require(not (product(plan,"test")/"opening.json").exists(), "exposed")
    from .data import parent
    verify_only = verify_only or (folder/"manifest.json").exists()
    if verify_only:
        require(contents(folder,case) == read(folder/"manifest.json")["files"], f"changed package {folder}")
    graph = Path(parent(case)["graph_path"])
    require(sha(graph) == info["graph_sha"], graph)
    if not verify_only and not (folder/"graph.npz").exists():
        ar.atomic(folder/"graph.npz", graph.read_bytes())
    require(sha(folder/"graph.npz") == info["graph_sha"], graph)
    for role in case["jobs"]:
        provenance, state = roles.qualify(case, info, role, plan=plan)
        if not case["jobs"][role]["train"]:
            source = product(plan,"validation")/case["key"]/"sources"/(role+".json")
            require(read(source) == provenance, f"changed reuse source {source}")
        path = folder/(role+".pt")
        if not verify_only and not path.exists():
            handle = io.BytesIO()
            torch.save(state, handle)
            ar.atomic(path, handle.getvalue())
        copy = torch.load(path, map_location="cpu", weights_only=True)
        require(copy.keys() == state.keys() and all(torch.equal(v, copy[k]) for k,v in state.items()),
                f"{role} snapshot differs from selected primary")
        body = dict(provenance, weights=sha(path))
        if verify_only:
            require(read(folder/(role+".json")) == body, f"changed role provenance {folder} {role}")
        else:
            immutable(folder/(role+".json"), body)
    # Only static metadata is carried into the deployment bundle.
    meta = {k:v for k,v in info.items() if k not in ("files","identities","training","validation_truth","groups")}
    meta["groups"] = {k:v for k,v in info["groups"].items() if k not in ("means","sources")}
    if verify_only:
        require(read(folder/"inputs.json") == meta, f"changed portable inputs {folder}")
    else:
        immutable(folder/"inputs.json", meta)


def seal(plan, case, params, proof_sha, validation_sha):
    folder = package(plan, case)
    manifest = dict(version=VERSION, batch=plan["batch"], generation=plan["generation"],
                    code=plan["code"], source=plan["source"], inference_sha256=inference_id(),
                    plan=identifier(plan), case=case,
                    main="four" if "four" in case["variants"] else None, params=params,
                    calibration=proof_sha, validation=validation_sha,
                    bounds=dict(alpha=[0,1], K=[0,8], **{"lambda":[0,1],"retention":[0,1]}),
                    files=contents(folder, case))
    immutable(folder/"manifest.json", manifest)


def contents(folder, case):
    names = ["inputs.json","graph.npz"] + [r+suffix for r in case["jobs"] for suffix in (".json",".pt")]
    return {n:sha(folder/n) for n in names}


def verified_graph(graph_path, meta):
    require(sha(graph_path) == meta["graph_sha"], "graph digest")
    with np.load(graph_path, allow_pickle=False) as z:
        require([str(v) for v in z["edge_ids"].tolist()] == meta["edges"], "graph order")
        return build_spatial_graph(z["adjacency"], "bidirectional")


def restore_model(role, spec, graph, meta, state):
    """Use the same strict CPU load for candidate checkpoints and sealed weights."""
    cfg = MSTTConfig(**spec)
    require(cfg.observation_mode == ("prior" if role == "R" else "full")
            and cfg.time_layout == "tod_jointhour" and cfg.d_model == 96, role)
    mean, std = meta["target_scaler"]
    model = MSTT(cfg, graph, target_mean=mean, target_std=std)
    require(model.parameter_count() == 699464, role)
    for name, tensor in model.state_dict().items():
        value = state[name]
        require(value.dtype == tensor.dtype and value.shape == tensor.shape and bool(value.isfinite().all()), name)
        if name.startswith("projection.target_"):
            require(torch.equal(tensor, value), f"{role} target scaler mismatch")
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def setting_fields(case):
    if "setting" not in case:
        return {}
    return {k: case[k] for k in ("kind","setting","observation_key","frequency")}


def _models(folder, case, meta, device):
    graph = verified_graph(folder/"graph.npz", meta)
    models = {}
    for role, job in case["jobs"].items():
        body = read(folder/(role+".json"))
        check_fields(body, dict(role=role, job=job, fit_id=meta["fit_id"]), role)
        if "setting" in case:
            check_fields(body["resolved"], dict(penetration=case["observation_key"], dataset_id=case["dataset_id"],
                         run_id=job["run_id"]), job["run_id"])
            require(job["run_id"].endswith("_"+case["key"]+"_"+role), job)
        path = folder/(role+".pt")
        require(sha(path) == body["weights"], role)
        state = torch.load(path, map_location="cpu", weights_only=True)
        models[role] = restore_model(role, body["spec"], graph, meta, state).to(device)
    return models


class Method:
    """Physical observations in, physical states out. Public load requires the batch opening."""

    @classmethod
    def load(cls, path, *, opening=None, device="cpu"):
        folder = Path(path)
        if folder.is_file():
            folder = folder.parent
        manifest = read(folder/"manifest.json")
        if opening is None:
            opening = folder.parent.parent/(manifest["generation"]+"_test")/"opening.json"
        record = read(Path(opening))
        _match(record, manifest, folder)
        return cls._restore(folder, manifest["case"], device, manifest)

    @classmethod
    def _restore(cls, folder, case, device, manifest=None):
        obj = cls()
        obj.case = case
        obj.device = torch.device(device)
        obj.meta = read(folder/"inputs.json")
        check_fields(obj.meta, dict(dataset_id=case["dataset_id"], **setting_fields(case)), "sealed input")
        obj.classes = np.asarray(obj.meta["groups"]["values"], dtype=np.int16)
        require(digest(obj.classes) == obj.meta["groups"]["class_array_sha256"], "class order")
        obj.inference_sha256 = inference_id()
        if manifest:
            check_fields(manifest, dict(version=VERSION, case=case, files=contents(folder, case)), "bundle")
            if manifest["inference_sha256"] != obj.inference_sha256:
                # The sole migration is the additional identity check for multi-rate packages.
                # Pin both exact readers. Keep the executable digest on prediction receipts.
                from .protocol import LEGACY_READER, SETTING_READER
                files = _inference_files()
                name = "reconstruction/bundle.py"
                require("setting" not in case and "setting" not in obj.meta and files[name] == SETTING_READER
                        and identifier({**files, name:LEGACY_READER}) == manifest["inference_sha256"],
                        "unrecognized portable reader or changed inference model")
        obj.params = manifest["params"] if manifest else None
        obj.models = _models(folder, case, obj.meta, obj.device)
        return obj

    def _forward(self, model, raw, slots, calendar):
        b, history, n, _ = raw.shape
        def tensor(x):
            return torch.as_tensor(x, device=self.device)
        tod = tensor(slots[:,None] - np.arange(history-1,-1,-1))
        out = model.forward_with_aux(tensor(zscore(raw, self.meta)), tod,
            torch.full_like(tod, calendar["dow"]), observed_raw=tensor(raw),
            day_type=torch.full_like(tod, calendar["arranged_rest"]))
        mark_forward(self.device)
        result = {}
        for kind in ("raw_pred", "final_pred"):
            z = out[kind]
            require(z.shape == (b,n,4) and z.dtype == torch.float32, (kind, z.shape))
            physical = z * model.projection.target_std + model.projection.target_mean
            result[kind] = physical.cpu().numpy()
        if model.config.observation_mode == "prior":
            require(out["hidden"].shape == (b,n,model.config.d_model), "prior last hidden state")
            result["hidden"] = out["hidden"].cpu().numpy()
        return result

    @torch.inference_mode()
    def isolate(self, raw, date, slots):
        proof = {}
        for role, model in self.models.items():
            ref = self._forward(model, raw, slots, self.meta["calendar"][date])
            proof[role] = {}
            for label, axis in (("last",slice(-1,None)),("past",slice(None,-1))):
                x = raw.copy()
                x[:,axis] += np.arange(1,7,dtype=np.float32)
                changed = self._forward(model, x, slots, self.meta["calendar"][date])
                row = {}
                for name, value in ref.items():
                    diff = np.abs(value-changed[name])
                    maximum = float(diff.max())
                    points = int((diff > 1e-7).sum())
                    require(np.isfinite(maximum) and (maximum == 0 if role == "R" and label == "last"
                                                      else points > 0), (role,label,name,maximum))
                    row[name] = dict(max_abs=maximum, changed=points, total=diff.size)
                proof[role][label] = row
        return dict(date=date, slots=slots.tolist(), tolerance=1e-7, exact_prior=True, results=proof)

    @torch.inference_mode()
    def predict(self, x_raw, *, date, target_slot, edge_ids, channels, dataset_id, **setting):
        """One natural day per call. Keys may be any increasing subset of legal target slots."""
        meta = self.meta
        require(setting == setting_fields(self.case), "missing or wrong observation setting")
        slots = np.asarray(target_slot)
        n, h = len(meta["edges"]), meta["history"]
        x = np.asarray(x_raw)
        require(list(edge_ids) == meta["edges"] and list(channels) == meta["inputs"]
                and dataset_id == meta["dataset_id"] and date in meta["calendar"], "input identity")
        require(slots.ndim == 1 and slots.dtype.kind in "iu" and len(slots)
                and np.all(slots[1:] > slots[:-1]) and slots.min() >= h-1
                and slots.max() < meta["windows"]+h-1, "target slots")
        require(x.shape == (len(slots),h,n,6) and x.dtype == np.float32 and np.isfinite(x).all()
                and np.all(x[..., :4] >= 0) and np.all(x[..., 5] >= 0)
                and np.all(x[..., 4][x[..., 5] == 0] == 0), "physical observations")
        states = {}
        result = {"X":x[:,-1,:,:4].copy()}
        for role, model in self.models.items():
            chunks = [self._forward(model, x[i:i+32], slots[i:i+32].astype("i8"), meta["calendar"][date])
                      for i in range(0,len(x),32)]
            result[role+"_raw"] = np.concatenate([c["raw_pred"] for c in chunks])
            states[role] = result[role] = np.concatenate([c["final_pred"] for c in chunks])
        if self.params is not None:
            result.update(reconstruct(states, result["X"], self.classes, self.params, self.case["variants"]))
        require(all(np.isfinite(v).all() for v in result.values()), "non-finite prediction")
        return result


def opening_records(plan, selected=None):
    records = {}
    cases = plan["cases"] if selected is None else {selected["key"]:selected}
    for key, case in cases.items():
        folder = package(plan, case)
        manifest = read(folder/"manifest.json")
        check_fields(manifest, dict(plan=identifier(plan), version=VERSION, case=case,
                                   files=contents(folder,case)), key)
        replay_path = product(plan,"validation")/key/"verified.json"
        replay = read(replay_path)
        check_fields(replay, dict(manifest=sha(folder/"manifest.json"), passed=True), key)
        records[key] = dict(manifest=replay["manifest"], replay=sha(replay_path),
                            inference_sha256=manifest["inference_sha256"],
                            inputs=sha(product(plan,"validation")/key/"data.json"))
    return records


def opening_body(plan):
    body = dict(plan=identifier(plan), version=VERSION, batch=plan["batch"], cases=opening_records(plan),
                receipts={s:read(control(plan["batch"])/(s+"_archive.json")) for s in ("seal","validation")})
    return dict(**body, digest=identifier(body))


def _match(record, manifest, folder):
    case = manifest["case"]
    row = record["cases"][case["key"]]
    require(identifier({k:v for k,v in record.items() if k!="digest"}) == record["digest"], "opening integrity")
    require(record["version"] == manifest["version"] == VERSION and record["plan"] == manifest["plan"]
            and record["batch"] == manifest["batch"] and row["manifest"] == sha(folder/"manifest.json")
            and row["inference_sha256"] == manifest["inference_sha256"]
            and len(row["replay"]) == 64 and len(row["inputs"]) == 64
            and set(record["receipts"]) == {"seal","validation"} and all(
                len(v["sha256"])==64 and v["files"]>0 and v["bytes"]>0 and
                Path(v["path"]).name == manifest["generation"]+"_"+s for s,v in record["receipts"].items()),
            "invalid opening")


def verify_opening(plan, case=None):
    path = product(plan,"test")/"opening.json"
    body = read(path)
    if case is None or "storage" not in plan:
        require(body == opening_body(plan), "batch opening differs from verified inputs")
    else:
        # The controller rehashes every case at the stage barrier. Workers rebind
        # the whole opening to that decision and rehash their own current bytes.
        require(body==read(control(plan["batch"])/"exposed.json") and body["plan"]==identifier(plan)
                and body["cases"].keys()==plan["cases"].keys() and plan["cases"][case["key"]]==case
                and body["cases"][case["key"]]==opening_records(plan,case)[case["key"]], "stale opening")
        folder = package(plan,case)
        _match(body,read(folder/"manifest.json"),folder)
    for stage, receipt in body["receipts"].items():
        require(ar.cpu_root()/receipt["path"] == product(plan,stage)
                and sha(ar.safe(ar.cpu_root(), receipt["receipt"])) == receipt["sha256"], stage)
    return sha(path)


class _Access:
    def __init__(self, plan, case, info):
        self.path = product(plan,"test")/"opening.json"
        self.sha = verify_opening(plan,case)
        self.case = plan["cases"][case["key"]]
        self.info = read(product(plan,"validation")/case["key"]/"data.json")
        require_access(self, case, info)


def require_access(access, case, info):
    require(isinstance(access, _Access) and access.case == case and access.info == info
            and sha(access.path) == access.sha, "test read outside verified opening")
