"""Freeze the training-only axis and generate daily data in physical and model order."""
import csv
import os
import zipfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from MSTT.data import inflow_statistics as stats, road_flow_classes as classes
from .contract import (SOURCES, DATES, SPLITS, SETTINGS, GROUPS, SEEDS, CHANNELS, EXTRA, SPEED,
                       batch, step, dates, split_of, weekday, paths, load, save, table, sha,
                       digest, physical, require)
from .extract import cells


def npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, value in arrays.items():
            with archive.open(name+".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asarray(value), allow_pickle=False)


def csv_states(folder, states, ids):
    folder.mkdir(parents=True)
    for i, name in enumerate(CHANNELS):
        with (folder / (name+".csv")).open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["time_bin", "start_time", *ids])
            for t, row in enumerate(states[:, :, i]):
                writer.writerow([t, 300*t, *row.tolist()])


def read_states(folder, ids):
    result = np.empty((288, len(ids), 4), np.int32)
    for i, name in enumerate(CHANNELS):
        with (folder / (name+".csv")).open(encoding="utf-8") as f:
            require(next(csv.reader([f.readline()])) == ["time_bin","start_time",*ids], folder)
            data = np.loadtxt(f, delimiter=",", dtype=np.int32)
        require(data.shape == (288,len(ids)+2) and np.array_equal(data[:,0], np.arange(288))
                and np.array_equal(data[:,1], np.arange(288)*300), folder)
        result[:,:,i] = data[:,2:]
    return result


def class_table(shared, ids, values, city):
    # Reuse only shape-independent MSTT calculations. The old loaders pin 1406 and 20.
    raw = stats.compute_raw_statistics(values)
    norm = stats.normalize_statistics(raw["daily_raw"], raw["hourly_raw"])
    path = shared / "inflow_statistics" / stats.NPZ_NAME
    npz(path, road_ids=ids, **{k:v.astype(np.float32) for k,v in raw.items() if k.endswith("_raw")},
        **{k:v for k,v in norm.items() if k.endswith(("_normalized","_center","_scale"))})
    meta = dict(city=city, source_split="train", train_dates=DATES[city]["train"],
                validation_dates_excluded=DATES[city]["validation"], test_dates_excluded=DATES[city]["test"],
                daily_sample_count=len(values)*288, hourly_sample_count=len(values)*12,
                ddof=0, num_nodes=len(ids), road_id_sha256=digest(("\n".join(ids)+"\n").encode()))
    save(path.with_name(stats.MANIFEST_NAME), dict(**meta, schema_version=stats.SCHEMA_VERSION,
         npz_sha256=sha(path), npz_path=path.name))
    means = raw["daily_raw"][:,0]
    dec = classes.flow_deciles(means)
    labels = classes.class_ids_from_deciles(dec)
    counts = np.bincount(labels, minlength=4)
    dest = shared / "road_classes" / classes.NPZ_NAME
    npz(dest, road_ids=ids, road_indices=np.arange(len(ids), dtype=np.int32), train_mean_inflow=means,
        flow_decile=dec, road_class_id=labels, class_counts=counts.astype(np.int32),
        class_names=classes.CLASS_NAMES, low_half=dec<=5, high_half=dec>5)
    save(dest.with_name(classes.MANIFEST_NAME), dict(**meta, definition=classes.DEFINITION,
         npz_sha256=sha(dest), source_sha256=sha(path), class_counts=counts.tolist(),
         class_array_sha256=digest(labels.tobytes()), low=int((dec<=5).sum()), high=int((dec>5).sum())))
    table(dest.with_name(classes.SUMMARY_NAME), [dict(road_id=k, mean=means[i], decile=dec[i],
          road_class_id=labels[i], half="low" if dec[i]<=5 else "high") for i,k in enumerate(ids)])
    return counts.tolist()


def shared(city, key, out):
    src = SOURCES[city]
    scan = {d:load(step(city,"scan",d)/"seal.json") for d in dates(city)}
    daily = {d:r["result"] for d,r in scan.items()}
    for field in ("inserted","arrived","running","frames","empty_frames","records","external","internal",
                  "boundaries","multiple_exits_extra"):
        require(sum(x[field] for x in daily.values()) == src[field], (city,field))
    require([sum(daily[d]["inserted"] for d in DATES[city][s]) for s in SPLITS] == src["trip_split"], city)
    train = np.stack([cells(city,d)["inflow"][:,:,70] for d in DATES[city]["train"]])
    totals = train.sum(axis=(0,1))
    cols = np.flatnonzero(totals>0)
    net = load(step(city,"network")/"A/network/network.json")
    t, s = out / "T", out / "T/shared"
    all_ids = [r["edge_id"] for r in net["nodes"]]
    ids = [all_ids[i] for i in cols]
    n = len(ids)
    idx = {k:i for i,k in enumerate(ids)}
    mapped = [dict(net["nodes"][i], node_index=j, full_col=i) for j,i in enumerate(cols)]
    table(s/"node_mapping.csv", mapped)
    table(s/"road_selection.csv", [dict(row, full_col=i, model_col=idx.get(row["edge_id"],""),
          train_inflow=totals[i], reason="positive_train_inflow" if totals[i] else "no_train_inflow")
          for i,row in enumerate(net["nodes"])])
    graph = np.zeros((n,n),np.uint8)
    for a,b in net["links"]:
        if a in idx and b in idx:
            graph[idx[a],idx[b]]=1
    npz(t/"graph/r_graph.npz", edge_ids=ids, adjacency=graph, num_nodes=np.int64(n),
        num_graph_edges=graph.sum(dtype=np.int64), network_sha256=src["network"], city=city)
    indeg, outdeg = graph.sum(0), graph.sum(1)
    sparse = csr_matrix(graph)
    components = {}
    for kind in ("weak","strong"):
        num, label = connected_components(sparse, directed=True, connection=kind)
        components[kind] = dict(count=int(num), sizes=sorted(np.bincount(label).tolist(),reverse=True))
        for i,row in enumerate(mapped):
            row[kind] = label[i]
    for i,row in enumerate(mapped):
        row.update(in_degree=indeg[i], out_degree=outdeg[i])
    table(t/"graph/r_nodes.csv",mapped)
    table(t/"graph/r_edges.csv",[dict(source=ids[i],target=ids[j],from_col=i,to_col=j)
                                  for i,j in zip(*graph.nonzero())])
    graph_stats = dict(nodes=n, links=int(graph.sum()), components=components, loops=int(graph.trace()),
                       zero_in=int((indeg==0).sum()), zero_out=int((outdeg==0).sum()),
                       isolated=int((indeg+outdeg==0).sum()), max_in=int(indeg.max()), max_out=int(outdeg.max()))
    save(t/"graph/summary.json", graph_stats)
    counts = class_table(s, ids, train[:,:,cols], city)
    save(s/"physical_definition.json", physical.definition_document())
    save(s/"calendar.json", {d:dict(date=d, split=split_of(city,d),day_index=weekday(d),
         weekend=weekday(d)>=5,day_type=int(weekday(d)>=5)) for d in dates(city)})
    save(s/"split_manifest.json", dict(**DATES[city], city=city, num_nodes=n, samples_per_day=277,
         n_his=12, output_steps=1, target_mode="last-observed-step",
         actual_sample_counts={k:277*len(v) for k,v in DATES[city].items()},
         **{k+"_samples_per_rate":277*len(v) for k,v in DATES[city].items()}))
    identity = dict(city=city,batch=batch(),source_version=src["version"],network_sha256=src["network"],
                    source_manifest_sha256=src["manifest"],source_receipt_sha256=src["receipt"],
                    physical_definition_version=physical.PHYSICAL_VERSION,definition_sha256=physical.definition_sha256(),
                    node_order_sha256=sha(s/"node_mapping.csv"),split_sha256=sha(s/"split_manifest.json"),
                    calendar_sha256=sha(s/"calendar.json"),selection_sha256=sha(s/"road_selection.csv"),
                    generation_commit=os.environ["CITY_CODE"])
    save(s/"identity.json", identity)
    save(s/"source.json", dict(**identity, daily={d:dict(code=r["code"],
        fcd_sha256=load(step(city,"scan",d)/f"A/sources/{d}/input.json")["files"][f"fcd_data/{d}/fcd_{d}.xml"]["sha256"])
        for d,r in scan.items()}))
    npz(out/"axis.npz",cols=cols,ids=ids)
    estimate = n * len(daily)*70 * 277 * (12*11+9) * 8
    return dict(**graph_stats, classes=counts, uncompressed_window_bytes=estimate, **identity)


def axis(city):
    with np.load(step(city,"shared")/"axis.npz") as a:
        return a["cols"], a["ids"].tolist()


def states(c):
    start, end = physical.assemble_accumulation(c["end"])
    return np.stack((c["inflow"], c["outflow"], start, end), axis=-1).astype(np.int32)


def residual(x):
    require(x.dtype.kind == "i" and x.min()>=0 and not x[0,:,2].any() and
            np.array_equal(x[1:,:,2],x[:-1,:,3]), "invalid stocks")
    r = x[:,:,3]-x[:,:,2]-x[:,:,0]+x[:,:,1]
    row = dict(cells=r.size, nonzero=int(np.count_nonzero(r)), fraction=float((r!=0).mean()),
               absolute=int(np.abs(r).sum()), maximum=int(np.abs(r).max()))
    # Sparse coordinates retain both the road and slot distributions, including all signs.
    row["nonzero_by_slot_road"] = [[int(t),int(i),int(r[t,i])] for t,i in zip(*r.nonzero())]
    require(not row["nonzero"],row)
    return row


def observations(city, day, out):
    src = step(city, "scan", day)
    base = step(city, "shared") / "T/shared"
    cols, ids = axis(city)
    identity = load(base/"identity.json")
    c = cells(city,day)
    n = c.shape[1]
    # Visit durations are a separate per-ID census. Retain the full and selected
    # totals so that even a high membership bit lost in C would be detected.
    keep = np.zeros(n,bool)
    keep[cols] = True
    external = np.fromfile(src/"external.bin",np.int32)
    visits = np.memmap(src/"visits.bin",mode="r",dtype=np.int32).reshape(-1,3)
    by_trip = np.bincount(visits[:,0], weights=visits[:,2], minlength=len(external))
    require(np.array_equal(by_trip,external),day)
    selected_seconds = np.bincount(visits[:,0], weights=visits[:,2]*keep[visits[:,1]],
                                   minlength=len(external)).astype(np.int64)
    with (src/"roster.tsv").open("rb") as f:
        mask = np.frombuffer(b"".join(x.rstrip().rsplit(b"\t",1)[1] for x in f),np.uint8).reshape(-1,70) == 49
    require(len(mask)==len(external),day)
    sampling = load(src/f"A/sampling/{day}.json")
    source = load(src/f"A/sources/{day}/input.json")["files"]
    fcd = f"fcd_data/{day}/fcd_{day}.xml"
    split = split_of(city,day)
    t, a = out/"T", out/"A/physical"/day
    frame = np.loadtxt(src/"frames.tsv", skiprows=1, dtype=np.int64)
    route = np.fromfile(src/"route.bin",np.int32).reshape(288,n)
    # Copy once in group order to avoid striding through a large mmap 70 times.
    grouped = np.ascontiguousarray(c.transpose(2,0,1))
    full = states(grouped[70])
    total = grouped[70]["count"]
    require(total.sum()==external.sum() and np.array_equal(full[:,:,3].sum(1),frame[299::300,3]), day)
    meta = dict(date=day,split=split,**identity)
    npz(a/"full.npz", states=full, count=total, speed_sum_ms=grouped[70]["sum"],
        route_inflow=route, channels=CHANNELS, network_sha256=identity["network_sha256"], date=day)
    model = np.ascontiguousarray(full[:,cols])
    require(model.max() < 2**24,day)
    csv_states(t/"full_flow/r-level"/day,model,ids)
    slots = np.arange(288,dtype=np.int32)
    seq = t/f"shared/sequence_targets_12step/{split}/{day}.npz"
    npz(seq,full_raw=model.astype(np.float32),edge_ids=ids,channels=CHANNELS,time_bin=slots,
        start_time=slots*300,day_index=np.int32(weekday(day)),**meta)
    require(np.array_equal(read_states(t/"full_flow/r-level"/day,ids),model),day)
    rows = [dict(group=70, full=residual(full), model=residual(model), external=int(total.sum()),
                 modeled=int(total[:,cols].sum()), flow=int(full[:,:,0].sum()), model_flow=int(model[:,:,0].sum()))]
    for g,(i,seed) in enumerate(GROUPS):
        ds,k = SETTINGS[i][:2]
        current = grouped[g]
        partial = states(current)
        count = current["count"]
        require((partial<=full).all() and count.min()>=0 and count.max()<2**24 and (count<=total).all(),(g,day))
        if i==1:
            require((partial>=states(grouped[g-5])).all() and (count>=grouped[g-5]["count"]).all(),g)
        speed = np.zeros(count.shape,np.float64)
        np.divide(current["sum"]*3.6,count,out=speed,where=count>0)
        speed = speed.astype(np.float32)
        require(np.isfinite(speed).all() and speed.min()>=0 and not speed[count==0].any(),g)
        picked = mask[:,g]
        report = sampling["groups"][g]
        require(picked.sum()==report["selected"] and external[picked].sum()==count.sum()
                and selected_seconds[picked].sum()==count[:,cols].sum(),(day,g))
        npz(a/f"group_{g:02}.npz",states=partial,count=count,speed_sum_ms=current["sum"],
            group=g,sampling_seed=seed,dataset_id=ds,observation_key=k,date=day,vehicle_list_sha256=report["sha256"])
        x = np.ascontiguousarray(partial[:,cols])
        v, hits = speed[:,cols],count[:,cols]
        vehicle,folder,features,_ = paths(t,city,day,g)
        csv_states(folder,x,ids)
        npz(features, average_speed_raw=v, speed_observation_count=hits, edge_ids=ids,
            time_bins=slots.astype(np.int16), hour=(slots//12).astype(np.int16), weekday=np.int16(weekday(day)),
            complete_day=np.int8(1),dataset_id=ds,sampling_seed=np.int16(seed),observation_key=k,
            vehicle_list=str(vehicle.relative_to(t)),vehicle_list_sha256=report["sha256"],channels=EXTRA,
            source_fcd=fcd,fcd_size=source[fcd]["bytes"],fcd_sha256=source[fcd]["sha256"],definition_version=SPEED,
            speed_unit="km/h",count_unit="fcd_snapshot",used_record_count=hits.sum(),
            empty_bin_count=np.int64((hits==0).sum()),zero_mean_positive_count=np.int64(((hits>0)&(v==0)).sum()),
            **meta)
        with np.load(features) as data:
            require(np.array_equal(data["average_speed_raw"],v) and np.array_equal(data["speed_observation_count"],hits),features)
        # Exact model cube for the window writers. CSV and NPZ are independently read in QC.
        cube = np.concatenate((x.astype(np.float32),v[:,:,None],hits[:,:,None].astype(np.float32)),axis=2)
        np.save(out/f"{g:02}.npy",cube,allow_pickle=False)
        rows.append(dict(group=g, full=residual(partial), model=residual(x), external=int(count.sum()),
                         modeled=int(hits.sum()), flow=int(partial[:,:,0].sum()), model_flow=int(x[:,:,0].sum()),
                         selected=int(picked.sum()), with_external=int(np.count_nonzero(external[picked])),
                         with_model=int(np.count_nonzero(selected_seconds[picked])), unmatched_id=0,
                         stopped_only=int(((hits>0)&(v==0)).sum()), empty=int((hits==0).sum())))
        if g%10==9:
            print(day,"daily groups",g+1,flush=True)
    save(a/"cells.json",rows)
    return dict(units=70, seq_sha256=sha(seq), **rows[0])


def full_day(city,day,root=None):
    if root is None:
        root = step(city,"observations",day)/"T"
    with np.load(root/f"shared/sequence_targets_12step/{split_of(city,day)}/{day}.npz") as f:
        return f["full_raw"]
