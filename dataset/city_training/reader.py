"""Read a single city, observation key, sampling seed and day. No scratch or model dependency."""
import argparse
from pathlib import Path

import numpy as np

from MSTT.config import task_spec
from .contract import (SOURCES, DATES, SEEDS, FILES, TASKS, SETTINGS, GROUPS, CHANNELS, EXTRA, SPEED,
                       official, paths, require, load, sha, weekday, split_of, physical, digest, encode)
from .windows import scales


def resolve(city, dataset_id, key, seed, split, day, *, root=None):
    require(city in SOURCES and seed in SEEDS and day in DATES[city][split], (city,seed,split,day))
    (i,) = [i for i,setting in enumerate(SETTINGS) if setting[:2]==(dataset_id,key)]
    g = GROUPS.index((i,seed))
    t = official(city) if root is None else Path(root)
    base = t/"datasets"/dataset_id
    manifest = load(base/"dataset_manifest.json")
    ready = load(base/"all_sp_c_ready.json")
    shared = load(t/"shared/identity.json")
    require(shared["city"]==city and shared["source_version"]==SOURCES[city]["version"]
            and shared["source_manifest_sha256"]==SOURCES[city]["manifest"]
            and shared["definition_sha256"]==physical.definition_sha256(), city)
    for doc in (manifest,ready):
        require(doc["identity"]==shared and doc["dataset_id"]==dataset_id and doc["by_key"][key]["ready"]
                and seed in doc["by_key"][key]["sampling_seeds"],(dataset_id,key))
    vehicle,partial,feature,folder = paths(t,city,day,g)
    win = folder.parents[2]
    identity = load(win/"state_window_manifest.json")
    calendar = load(t/"shared/calendar.json")
    require(sha(win/"node_mapping.csv")==shared["node_order_sha256"] and
            sha(win/"split_manifest.json")==shared["split_sha256"] and
            sha(t/"shared/calendar.json")==shared["calendar_sha256"] and
            identity[split]==DATES[city][split] and key in identity["rates"] and
            calendar[day]["day_index"]==weekday(day) and calendar[day]["split"]==split and
            load(win/"validation_summary.json")["by_key"][key]["ready"],folder)
    sx,sy,hashes = scales(t,dataset_id,key)
    require(sha(win/"state_normalization.json")==hashes["state_scaler_sha256"] and
            sha(base/"shared/target_normalization.json")==hashes["target_scaler_sha256"] and
            ready["by_key"][key]["input_parameters_sha256"]==hashes["input_parameters_sha256"], key)
    schedule_path = base/(f"sampling_{key}.json" if dataset_id=="fixed_uniform" else "penetration_schedule.json")
    require(digest(encode(load(schedule_path)))==hashes["sampling_spec_sha256"],schedule_path)
    return dict(city=city,day=day,split=split,g=g,root=t,vehicle=vehicle,partial=partial,feature=feature,
                folder=folder,sx=sx,sy=sy,n=identity["num_nodes"],calendar=calendar[day],
                metadata=dict(**shared,**hashes,dataset_id=dataset_id,observation_key=key,
                              date=day,split=split,sampling_seed=seed))


def read_file(ctx, name):
    require(name in FILES,name)
    directory = ctx["folder"]
    path = directory/f"{name}.npz"
    with np.load(path,allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    for key,value in ctx["metadata"].items():
        require(np.array_equal(data[key],value),(path,key))
    a,b = {"all":(4,4),"inflow":(1,1),"all_sp_c":(6,4)}[name]
    require(tuple(data["channels"])==(CHANNELS+EXTRA)[:a] and tuple(data["target_channels"])==CHANNELS[:b],path)
    if name=="all_sp_c":
        require(data["definition_version"]==SPEED and data["target_source"]=="all.npz"
                and data["source_all_sha256"]==sha(directory/"all.npz"),path)
    for field,steps,width in (("x",12,a),("y",1,b)):
        for suffix in ("","_raw"):
            arr = data[field+suffix]
            require(arr.shape==(277,steps,ctx["n"],width) and arr.dtype==np.float32,(path,field))
    for k,expected in (("window_start_slot",np.arange(277)),("target_slot",np.arange(11,288)),
                       ("day_index",np.full(277,ctx["calendar"]["day_index"]))):
        require(np.array_equal(data[k],expected) and data[k].dtype==np.int32,(path,k))
    return data


def task_arrays(ctx,task,cache=None):
    """Use exactly the two named NPZ roles used by StateWindowDataset."""
    require(task in TASKS,task)
    spec = task_spec(task)
    cache = {} if cache is None else cache
    for name in (spec.input_type,spec.target_type):
        if name not in cache:
            cache[name] = read_file(ctx,name)
    obs,full = cache[spec.input_type],cache[spec.target_type]
    for k in ("day_index","window_start_slot","target_slot","vehicle_list_sha256"):
        require(np.array_equal(obs[k],full[k]),k)
    return dict(x=obs["x"],x_raw=obs["x_raw"],y=full["y"],y_raw=full["y_raw"],
                day_index=full["day_index"],window_start_slot=full["window_start_slot"],
                target_slot=full["target_slot"],input_scaler=tuple(a[:spec.in_channels] for a in ctx["sx"]),
                target_scaler=tuple(a[:spec.out_channels] for a in ctx["sy"]),calendar=ctx["calendar"])


def read_day(city,dataset_id,key,seed,split,day,task):
    """Public CPU interface. All arrays preserve the node and channel axes."""
    return task_arrays(resolve(city,dataset_id,key,seed,split,day),task)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for name in ("city","dataset_id","key","seed","split","day","task"):
        parser.add_argument(name,type=int if name=="seed" else str)
    args = vars(parser.parse_args())
    data = read_day(**args)
    print(args,{name:data[name].shape for name in ("x_raw","x","y_raw","y")},data["calendar"])
    for j in (0,138,276):
        print(j,int(data["target_slot"][j]),float(data["x_raw"][j,-1,:,0].sum()),float(data["y_raw"][j,0,:,0].sum()))
