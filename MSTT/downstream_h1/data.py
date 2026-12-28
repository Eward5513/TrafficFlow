"""Verify physical days once per frequency, then reuse compact overlapping input sequences."""
import numpy as np
import torch

import data_root as dr
import experiment_archive as ar
from experiment_archive import identifier, read, require, sha
from MSTT.data import base_h1 as base, four_h1 as q
from MSTT.forecast_fusion import AXES, save_prediction
from MSTT.h1_same_window import BASE, INPUTS, KEY, PHYSICAL, SEEDS, dataset
from MSTT.reconstruction.preprocessing import digest
from MSTT.reconstruction.protocol import check_fields, immutable
from .plan import flag, joint, work

FIELDS = (*AXES, "base_sample_index", "date")


def rows(info, split, seed):
    selected = [r for r in info["rows"] if (r["seed"],r["split"]) == (seed,split)]
    require([r["date"] for r in selected] == base.DAYS[split] and
            seed in ([42] if split == "train" else SEEDS), (split,seed))
    return selected


def day(info, row):
    split,date = row["split"], row["date"]
    original = base.read_day(base.root(BASE),info,row)
    mapping = q.axes(info,split,date)
    keep = mapping["base_row"]
    require(np.array_equal(keep,np.arange(11,276))
            and np.array_equal(original["sample_index"][keep],mapping["base_sample_index"])
            and np.array_equal(original["input_row"][keep],mapping["window_start_slot"])
            and all(np.array_equal(original[k][keep],mapping[k]) for k in AXES if k!="sample_index"), date)
    u = mapping["target_slot"]
    start = mapping["window_start_slot"]
    require(np.array_equal(u,np.arange(23,288)) and np.array_equal(start,u-12)
            and np.array_equal(mapping["history_end_slot"],u-1)
            and np.array_equal(mapping["first_q_row"],u-23)
            and np.array_equal(mapping["last_q_row"],u-12), date)
    y = original["y"][keep]
    truth = original["y_raw"][keep]
    mean,std = np.asarray(info["target_scaler"],np.float32)
    require(np.isfinite(truth).all() and np.array_equal((truth-mean)/std,y), date)
    return dict(**{k:mapping[k] for k in FIELDS if k!="date"},date=np.full(265,date),y=y,y_raw=truth)


def axes(info, split, seed):
    days = [day(info,r) for r in rows(info,split,seed)]
    merged = {k:np.concatenate([d[k] for d in days]) for k in days[0]}
    require(np.array_equal(merged["sample_index"],np.arange(q.COUNTS[split])),split)
    return merged


def compact(plan,f,split,seed,date):
    return work(plan["batch"])/"partial"/f/split/f"{seed}_{date}.npz"


def scales(info):
    ds = info["dataset_id"]
    root = dr.xuancheng26_training_3s_root()
    for rel, checksum in info["metadata"].items():
        require(sha(root/rel) == checksum, rel)
    main = dr.sampling_window_root(root/"datasets"/ds/"sampling_seeds",42)/"state_normalization.json"
    extra = dr.all_sp_c_normalization_path(root,ds)
    require(sha(main)==info["normalization_sha"] and sha(extra)==info["extra_sha"],ds)
    for path in (main,extra):
        check_fields(read(path),dict(fit_split="train",fit_sampling_seed=42,dataset_id=ds,
                     observation_key=KEY,training_days=base.DAYS["train"]),path)
    values = {**read(main)["input"][KEY],**read(extra)["input"]}
    require([[values[k][name] for k in INPUTS] for name in ("mean","std")]==info["input_scaler"], ds)


def partial(plan,f,info,row,a):
    root = dr.xuancheng26_training_3s_root()
    seed,date,split = row["seed"],row["date"],row["split"]
    folder = dr.sampling_window_root(root/"datasets"/dataset(f)/"sampling_seeds",seed)/KEY/split/date
    paths = {name:base.checked_path(root,row[name]) for name in ("identity","source","reference","daily","vehicle")}
    require(paths["source"]==folder/"all_sp_c.npz" and paths["reference"]==folder/"all.npz"
            and paths["identity"]==folder/"day_identity.json", folder)
    common = dict(dataset_id=dataset(f),sampling_seed=seed,observation_key=KEY,date=date,
                  node_order_sha256=info["node_sha"],vehicle_list_sha256=row["vehicle"]["sha256"])
    check_fields(read(paths["identity"]),dict(**common, split=split,schedule_sha256=info["schedule_sha"],
                 physical_definition_version=PHYSICAL,definition_sha256=info["definition_sha"],
                 scaler_sha256=info["scaler_sha"]),folder)
    with np.load(paths["source"],allow_pickle=False) as obs, np.load(paths["reference"],allow_pickle=False) as ref:
        fields = dict(**common,scaler_sha256=info["extra_sha"],definition_version=info["feature_version"],
                      daily_feature_sha256=row["daily"]["sha256"],source_all_sha256=row["reference"]["sha256"])
        require(all(obs[k].item()==v for k,v in fields.items()) and obs["channels"].tolist()==INPUTS, folder)
        for z in (obs,ref):
            require(np.array_equal(z["window_start_slot"],np.arange(277))
                    and np.array_equal(z["target_slot"],np.arange(11,288))
                    and np.array_equal(z["day_index"],np.full(277,a["day_index"][0])),folder)
        require(np.array_equal(ref["y_raw"][12:],a["y_raw"]) and np.array_equal(ref["y"][12:],a["y"]),folder)
        raw, norm = obs["x_raw"],obs["x"]
        require(raw.dtype==norm.dtype==np.float32 and raw.shape==norm.shape==(277,12,1406,6)
                and np.isfinite(raw).all() and np.isfinite(norm).all()
                and np.array_equal(ref["x_raw"],raw[..., :4]) and np.array_equal(ref["x"],norm[..., :4]), folder)
    mean,std = np.asarray(info["input_scaler"],np.float32)
    for i in range(0,277,32):
        require(np.array_equal((raw[i:i+32]-mean)/std,norm[i:i+32]),(folder,i))
    # The original rows start at 0. Only slots 11..286 enter the 265 histories.
    data = np.concatenate([raw[11],raw[12:276,-1]])
    histories = np.moveaxis(np.lib.stride_tricks.sliding_window_view(data,12,axis=0),-1,1)
    require(data.shape==(276,1406,6) and np.array_equal(histories,raw[11:276]),folder)
    cache = compact(plan,f,split,seed,date)
    sha256 = save_prediction(cache,raw=data,source=row["source"]["sha256"])
    return dict(raw=digest(data), four=digest(data[...,:4]), sha256=sha256, reference=row["reference"],
                six=row["source"],vehicle=row["vehicle"],raw_mismatch=0,zscore_mismatch=0)


def release(plan,f,split):
    case = plan["cases"][f]
    info = base.manifest(case["base"])
    require(identifier(info)==case["info_sha"], f)
    binding = case["binding"]
    receipt = case["test"] if split=="test" else binding["learning"][split]
    gate = case["historical_opening"] if split=="test" else None
    return q.published(dict(info,four=binding["four"]),split,receipt,gate)


def read_q(info,row,folder,ready):
    split,seed,date = row["split"],row["seed"],row["date"]
    name = f"{split}_{seed}_{date}"
    key = dict(name=name,seed=seed,date=date,split=split,observation=row["source"],
               index=row["index"],label=info["targets"][date]["file"])
    item = ready["days"][name]
    require(item==read(folder/(name+".json")),name)
    values,_ = q.load_day(folder/(name+".npz"),item,ready["source"],info,key)
    mean,std = np.asarray(info["target_scaler"],np.float64)
    normalized = ((values-mean)/std).astype("f4")
    gap = np.abs(normalized.astype("f8")*std+mean-values)
    require(np.allclose(normalized.astype("f8")*std+mean,values,rtol=1e-6,atol=1e-5),name)
    return values, normalized, dict(content=item["content"],sha256=item["sha256"],negative=int((values<0).sum()),
                       max_gap=float(gap.max()),position=list(map(int,np.unravel_index(gap.argmax(),gap.shape))),
                       normalized=digest(normalized))


def prepare(plan,f,split,kind,permission=None):
    """An existing test release never grants access by itself."""
    if split=="test":
        require(permission and permission["passed"] and permission["frequency"]==f
                and permission["source"]==kind, "test not authorized")
    label = f+"_"+kind+"_"+split
    folder = joint(plan)/"data"
    case = plan["cases"][f]
    info = base.manifest(case["base"])
    require(identifier(info)==case["info_sha"],f)
    scales(info)
    if kind=="Q":
        root, ready = release(plan,f,split)
        receipt = case["test"] if split=="test" else case["binding"]["learning"][split]
        require(ar.verify(receipt)==root,root)
    records = {}
    for seed in ([42] if split=="train" else SEEDS):
        for row in rows(info,split,seed):
            date = row["date"]
            name = f"{seed}_{date}"
            a = day(info,row)
            if kind=="Q":
                _,_,proof = read_q(info,row,root,ready)
            else:
                proof = partial(plan,f,info,row,a)
            records[name] = dict(**proof,date=date,seed=seed,index=row["index"],label=digest(a["y_raw"]),
                                 mapping={k:digest(a[k]) for k in FIELDS})
            print("accepted",label,name,flush=True)
    expected = 25 if split=="test" else 20
    for k in (("content",) if kind=="Q" else ("four","raw")):
        require(len({r[k] for r in records.values()})==len(records)==expected,label)
    path = folder/(label+".json")
    value = dict(split=split,kind=kind,frequency=f,info=case["info_sha"],records=records,
                 release=receipt if kind=="Q" else case["base_receipt"], permission=permission)
    if not path.exists():
        immutable(path,value)
    prior = read(path)
    require({**prior,"permission":permission}==value,label)
    immutable(flag(plan,label,"data"),dict(sha256=sha(path),count=expected))


def evidence(plan,f,split,kind):
    name = f+"_"+kind+"_"+split
    path = joint(plan)/"data"/(name+".json")
    require(sha(path)==read(flag(plan,name,"data"))["sha256"],name)
    return read(path)


class Panel:
    """Compact signed histories in RAM. Materialize a window only when the loader asks for it."""
    def __init__(self,plan,job,split,seed,opened=None):
        self.split,self.seed = split,seed
        f, source = job["frequency"],job["source"]
        kind = "Q" if source=="Q" else "O"
        if split=="test":
            require(opened and opened["run_id"]==job["run_id"] and opened["passed"],"model test gate")
        info = base.manifest(plan["cases"][f]["base"])
        qc = evidence(plan,f,split,kind)
        require(qc["info"]==identifier(info), f)
        self.info = info
        if kind=="Q":
            root,ready = release(plan,f,split)
        self.raw,self.normal = [],[]
        self.axes = axes(info,split,seed)
        self.proofs = []
        for r in rows(info,split,seed):
            date = r["date"]
            proof = qc["records"][f"{seed}_{date}"]
            if kind=="Q":
                raw,norm,current = read_q(info,r,root,ready)
                require(current["content"]==proof["content"] and current["normalized"]==proof["normalized"],date)
            else:
                path = compact(plan,f,split,seed,date)
                require(sha(path)==proof["sha256"],path)
                with np.load(path,allow_pickle=False) as z:
                    raw = z["raw"]
                    require(z["source"].item()==r["source"]["sha256"] and digest(raw)==proof["raw"],path)
                mean,std = np.asarray(info["input_scaler"],np.float32)
                norm = (raw-mean)/std
            self.raw.append(raw[...,:job["width"]])
            self.normal.append(norm[...,:job["width"]])
            self.proofs.append(identifier(proof))

    def __len__(self):
        return len(self.axes["sample_index"])

    def __getitem__(self,i):
        d,j = divmod(i,265)
        return dict(x=torch.from_numpy(self.normal[d][j:j+12]),
                    y_raw=torch.from_numpy(self.axes["y_raw"][i]),
                    **{k:torch.tensor(int(self.axes[k][i])) for k in AXES})
