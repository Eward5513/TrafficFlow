"""Final readback uses only public paths. Control paths receive evidence, never model inputs."""
import numpy as np

from .contract import (GROUPS, SETTINGS, TASKS, CHANNELS, FILES, official, require, save, sha,
                       split_of, physical)
from .reader import resolve, task_arrays
from .quality import audit
from .release import publish, archive
from .windows import verify_arrays
from .matrices import read_states


def readback(city,key,out):
    day,suffix=key.split("-")
    g=int(suffix)
    i,seed=GROUPS[g]
    ds,k=SETTINGS[i][:2]
    split=split_of(city,day)
    root=official(city)
    ctx=resolve(city,ds,k,seed,split,day)
    with np.load(root/f"shared/sequence_targets_12step/{split}/{day}.npz") as f:
        y=f["full_raw"]
        ids=f["edge_ids"].tolist()
        require(f["split"]==split and f["date"]==day and tuple(f["channels"])==CHANNELS and
                f["day_index"]==ctx["calendar"]["day_index"] and f["city"]==city and
                np.array_equal(f["time_bin"],np.arange(288)) and np.array_equal(f["start_time"],np.arange(288)*300),day)
    partial=read_states(ctx["partial"],ids)
    with np.load(ctx["feature"]) as f:
        require(f["edge_ids"].tolist()==ids and f["sampling_seed"]==seed and f["observation_key"]==k and
                f["city"]==city and f["date"]==day and f["dataset_id"]==ds and f["split"]==split and
                f["vehicle_list_sha256"]==sha(ctx["vehicle"]) and root/str(f["vehicle_list"])==ctx["vehicle"],day)
        x=np.concatenate((partial.astype(np.float32),f["average_speed_raw"][:,:,None],
                          f["speed_observation_count"][:,:,None].astype(np.float32)),axis=2)
    cache={}
    views={name:task_arrays(ctx,name,cache) for name in TASKS}
    require(set(cache)==set(FILES),key)
    errors={}
    for name,p in cache.items():
        require(p["vehicle_list_sha256"]==sha(ctx["vehicle"]) and p["daily_feature_sha256"]==sha(ctx["feature"])
                and p["partial_sha256"].tolist()==[sha(ctx["partial"]/(c+".csv")) for c in CHANNELS],key)
        errors[name]=verify_arrays(p,x,y,(ctx["sx"],ctx["sy"]),day,p["x"].shape[-1],p["y"].shape[-1])
    for field in ("x","y","x_raw","y_raw"):
        a,b,c = (cache[name][field] for name in ("all_sp_c","all","inflow"))
        require(np.array_equal(a[...,:4],b) and np.array_equal(b[...,:1],c), (key,field))
    examples = []
    for task,view in views.items():
        for j in (0,138,276):
            nx,ny=view["x"].shape[-1],view["y"].shape[-1]
            require(np.array_equal(view["x_raw"][j],x[j:j+12,:,:nx]) and
                    np.array_equal(view["y_raw"][j],y[j+11:j+12,:,:ny]),(task,key,j))
            examples.append(dict(task=task,start=j,target=j+11,
                                 observed=int(view["x_raw"][j,-1,:,0].sum(dtype=np.float64)),
                                 truth=int(view["y_raw"][j,0,:,0].sum(dtype=np.float64))))
    return dict(day=day,group=g,split=split,units=1,windows=277,files=3,paired=True,examples=examples,
                y_source_sha256=sha(root/f"shared/sequence_targets_12step/{split}/{day}.npz"),inverse_max=errors)


handlers={"audit":audit,"publish":publish,"readback":readback,"archive":archive}
