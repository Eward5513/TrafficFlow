"""Train-only normalization, explicit current-slot windows, and exact array QC."""
import math
import os

import numpy as np

from .contract import (DATES, SETTINGS, GROUPS, SEEDS, CHANNELS, EXTRA, FILES, SPEED, TASKS, TOL,
                       step, split_of, weekday, paths, load, save, sha, schedule, require, digest, encode)
from .matrices import npz, full_day, axis


def fitted(arrays, names, weights=None):
    sums = np.zeros((len(names),3), np.float64)
    for arr in arrays:
        for i in range(len(names)):
            v = np.asarray(arr[:,:,i], np.float64)
            if weights is None:
                sums[i] += (v.sum(),np.square(v).sum(),v.size)
            else:
                sums[i] += ((v*weights).sum(),(np.square(v)*weights).sum(),v.shape[1]*weights.sum())
    params = {}
    for name,(total,sq,n) in zip(names,sums):
        mean = total/n
        variance = sq/n - mean*mean
        if -1e-8 < variance < 0:
            variance = 0.
        require(n>0 and math.isfinite(mean+variance) and variance>0,name)
        params[name] = dict(mean=float(mean),std=math.sqrt(variance),count=int(n))
    return params


def daily_input(city,day,g):
    return np.load(step(city,"observations",day)/f"{g:02}.npy",mmap_mode="r")


def fit(city,key,out):
    base = step(city,"shared")/"T/shared"
    source = load(base/"identity.json")
    splits = load(base/"split_manifest.json")
    days = DATES[city]["train"]
    meta = dict(**source, fit_split="train", training_days=days, ddof=0,
                formula="(value - mean) / std", scope="global_scalar_per_variable", channels=CHANNELS,
                git_commit=os.environ["CITY_CODE"])
    target = fitted((full_day(city,d)[11:] for d in days),CHANNELS)
    ypath = out/"T/shared/target_normalization.json"
    save(ypath,dict(**meta,target=target,slots=[11,287]))
    weights = np.convolve(np.ones(277),np.ones(12))[:,None]
    labels = {}
    for i,(ds,k,mode,lo,hi) in enumerate(SETTINGS):
        g = GROUPS.index((i,42))
        state = fitted((daily_input(city,d,g)[:,:,:4] for d in days), CHANNELS, weights)
        extra = fitted((daily_input(city,d,g)[:,:,4:] for d in days), EXTRA)
        sc = schedule(city,i)
        labels[ds,k] = dict(state=state,extra=extra,
                            schedule_sha256=sc.get("schedule_sha256"), sampling=digest(encode(sc)))
    for ds in sorted({s[0] for s in SETTINGS}):
        root = out/"T/datasets"/ds
        keys = [k for name,k in labels if name==ds]
        sc = {k:labels[ds,k]["sampling"] for k in keys}
        sched = labels[ds,keys[0]]["schedule_sha256"]
        common = dict(**meta, dataset_id=ds, fit_sampling_seed=42, sampling_spec_sha256=sc,
                      schedule_sha256=sched, observation_keys=keys)
        save(root/"shared/state_normalization.json",dict(**common, target=target,
             target_source="shared/target_normalization.json",target_source_sha256=sha(ypath),
             input_source="train sampling seed 42, all 277 x 12 overlapping slots",
             input={k:labels[ds,k]["state"] for k in keys}))
        extra = dict(common,channels=EXTRA, definition_version=SPEED,
                     aggregation="train sampling seed 42, each of 288 slots once, zeros included",
                     std_zero_policy="reject")
        by_key = {k:dict(observation_key=k,input=labels[ds,k]["extra"],
                         cell_count={name:labels[ds,k]["extra"][name]["count"] for name in EXTRA}) for k in keys}
        if len(keys)==1:
            extra.update(by_key[keys[0]])
        else:
            extra["by_key"] = by_key
        save(root/"all_sp_c_normalization.json", extra)
        save(root/"shared/state_window_manifest.json",dict(splits,**{k:v for k,v in common.items() if k not in splits},
             rates=keys,sampling_seeds=SEEDS,state_files=FILES,layout="{rate}/{split}/{date}/{state}.npz",
             split_directory_name="validation",normalization_file="state_normalization.json",tasks=TASKS))
    return dict(target=target,sets=len(labels),training_days=days)


def scales(t,ds,k):
    folder = t/"datasets"/ds
    p, q = folder/"shared/state_normalization.json",folder/"all_sp_c_normalization.json"
    doc, ext = load(p),load(q)
    if "by_key" in ext:
        ext = ext["by_key"][k]
    require(ext["observation_key"]==k and doc["fit_sampling_seed"]==42 and doc["fit_split"]=="train", k)
    params = {**doc["input"][k],**ext["input"]}
    def vectors(data,names):
        return tuple(np.asarray([data[name][stat] for name in names],np.float32) for stat in ("mean","std"))
    return (vectors(params,CHANNELS+EXTRA),vectors(doc["target"],CHANNELS),
            dict(state_scaler_sha256=sha(p),scaler_sha256=sha(q),target_scaler_sha256=doc["target_source_sha256"],
                 sampling_spec_sha256=doc["sampling_spec_sha256"][k],input_parameters_sha256=digest(encode(params))))


def normalize(x,scale):
    return (x-scale[0])/scale[1]


def verify_arrays(payload,x,y,scales_xy,day,width,outputs):
    # Rebuild history in start order, in blocks, from the daily arrays.
    starts = np.arange(277,dtype=np.int32)
    for name,expected in (("day_index",np.full(277,weekday(day),np.int32)),
                          ("window_start_slot",starts),("target_slot",starts+11)):
        require(payload[name].dtype==np.int32 and np.array_equal(payload[name],expected),name)
    maximum = {}
    for name,source,k,steps,scale in (("x",x,width,12,scales_xy[0]),("y",y,outputs,1,scales_xy[1])):
        raw, value = payload[name+"_raw"],payload[name]
        require(raw.shape==value.shape==(277,steps,len(source[0]),k)
                and value.dtype==raw.dtype==np.float32, (day,name,raw.shape))
        mean,std = (arr[:k] for arr in scale)
        origin = source[:,:,:k]
        require(np.isfinite(origin).all(),name)
        norm = (origin-mean)/std
        require(np.isfinite(norm).all(),name)
        # Equality to all daily slices also proves the same inverse error bound
        # on every repetition of the same cell in the overlapping windows.
        first = 0 if name=="x" else 11
        inverse = norm[first:]*std+mean
        maximum[name] = float(np.abs(inverse-origin[first:]).max())
        require(np.allclose(inverse,origin[first:],rtol=TOL["inverse_rtol"],atol=TOL["inverse_atol"]),name)
        for t in range(steps):
            section = slice(first+t,first+t+277)
            require(np.array_equal(raw[:,t],origin[section]) and np.array_equal(value[:,t],norm[section]),
                    (day,t,name))
    return maximum


def windows(city,key,out):
    day,suffix = key.split("-")
    g = int(suffix)
    i,seed = GROUPS[g]
    ds,k = SETTINGS[i][:2]
    split = split_of(city,day)
    shared = step(city,"shared")/"T/shared"
    state,xtra,hashes = scales(step(city,"fit")/"T",ds,k)
    vehicle = paths(step(city,"scan",day)/"T",city,day,g)[0]
    _,folder,features,_ = paths(step(city,"observations",day)/"T",city,day,g)
    dst = paths(out/"T",city,day,g)[3]
    x = daily_input(city,day,g)
    y = full_day(city,day)
    starts = np.arange(277,dtype=np.int32)
    cols = starts[:,None]+np.arange(12,dtype=np.int32)
    meta = dict(**load(shared/"identity.json"), **hashes, date=day, split=split, sampling_seed=np.int16(seed),
                dataset_id=ds, observation_key=k,day_index=np.full(277,weekday(day),np.int32),
                window_start_slot=starts, target_slot=starts+11, vehicle_list_sha256=sha(vehicle),
                daily_feature_sha256=sha(features), partial_sha256=[sha(folder/f"{name}.csv") for name in CHANNELS],
                generator=os.environ["CITY_CODE"])
    xnorm,ynorm = normalize(x,state),normalize(y,xtra)
    stats = {}
    for name,nx,ny in (("all",4,4),("inflow",1,1),("all_sp_c",6,4)):
        dest = dst/f"{name}.npz"
        kwargs = dict(channels=(CHANNELS+EXTRA)[:nx],target_channels=CHANNELS[:ny])
        if name=="all_sp_c":
            kwargs.update(source_all_sha256=sha(dst/"all.npz"),target_source="all.npz",definition_version=SPEED)
        npz(dest,x=xnorm[cols,:,:nx],x_raw=x[cols,:,:nx],y=ynorm[11:,None,:,:ny],y_raw=y[11:,None,:,:ny],
            **meta,**kwargs)
        with np.load(dest) as f:
            stats[name] = verify_arrays(f,x,y,(state,xtra),day,nx,ny)
            for field,value in {**meta,**kwargs}.items():
                require(np.array_equal(f[field],value), (dest,field))
    return dict(units=1,inverse_max=stats,windows=277)
