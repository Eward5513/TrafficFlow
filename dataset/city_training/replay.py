"""Independent replay: fresh tripinfo, network, roster CSVs and raw FCD slices."""
import csv
import hashlib
import itertools
import math
import random
from collections import Counter
from xml.parsers import expat

import numpy as np

from .contract import (SOURCES, SETTINGS, GROUPS, SEEDS, SPOTS, TOL, source, paths,
                       step, load, save, table, sha, require, variable)


def population(city,day):
    path = source(city)/f"fcd_data/{day}/tripinfo_{day}.xml"
    rows = {}

    def record(name,r):
        if name != "tripinfo":
            return
        k = r["id"]
        d,a,delay = [int(float(r[key])) for key in ("depart","arrival","departDelay")]
        require(k not in rows and 0<=d<86400 and (a==-1 or d<a<86400), (k,d,a))
        rows[k] = (d,86400 if a<0 else a,delay)

    p = expat.ParserCreate()
    p.StartElementHandler = record
    with path.open("rb") as f:
        p.ParseFile(f)
    ids = sorted(rows)
    return ids, np.asarray([rows[k] for k in ids],np.int32)


def replay(city,day,out):
    base = step(city,"scan",day)
    receipts = load(base/f"A/sampling/{day}.json")
    ids,life = population(city,day)
    n = len(ids)
    require(n == receipts["population"],day)
    lookup = {k:i for i,k in enumerate(ids)}
    with (base/"roster.tsv").open() as f:
        for i,line in enumerate(f):
            k,d,a,p,m = line.strip().split("\t")
            require(k==ids[i] and (int(d),86400 if a=="-1" else int(a),int(d)-int(p)) == tuple(life[i]),k)
        require(i+1==n,day)
    dep,until,delay = life.T
    orders = {}
    for seed in SEEDS:
        derived = int(hashlib.sha256(f"{seed}_{day}".encode()).hexdigest()[:16],16)
        perm = ids.copy()
        random.Random(derived).shuffle(perm)
        orders[seed] = (derived,np.fromiter(map(lookup.__getitem__,perm),np.int32,count=n))
    picked = np.zeros((71,n),bool)
    picked[70] = True
    checks, overlaps, edges = [], [], []
    for mode,width in [("fixed",86400),("30min",1800),("1h",3600),("2h",7200),("day",86400)]:
        boundaries = np.arange(0,86401,width)
        seg = np.searchsorted(boundaries,dep,side="right")-1
        size = np.bincount(seg,minlength=86400//width)
        edges.append(dict(mode=mode, start_zero=int((dep==0).sum()), at_boundary=int(((dep%width==0)&(dep>0)).sum()),
             late=int((dep>=86100).sum()),empty=int((size==0).sum()),delayed=int((delay>0).sum()),
             shifted=int(((dep-delay)//width!=seg).sum()),crossed=int(((until-1)//width>seg).sum())))
        related = [i for i,s in enumerate(SETTINGS) if s[2]==mode]
        for seed in SEEDS:
            derived,order = orders[seed]
            # Bin independently by walking the shuffled IDs. Do not call the generator's sort/split code.
            bins = [[] for _ in size]
            for j in order:
                bins[seg[j]].append(j)
            curves = []
            for i in related:
                ds,k,_,lo,hi = SETTINGS[i]
                g = GROUPS.index((i,seed))
                receipt = receipts["groups"][g]
                require((receipt["derived_seed"],receipt["sampling_seed"],receipt["dataset_id"],receipt["observation_key"],
                         receipt["population"]) == (derived,seed,ds,k,n),g)
                schedule_file = f"sampling_{k}.json" if mode=="fixed" else "penetration_schedule.json"
                doc = load(step(city,"network")/"T/datasets"/ds/schedule_file)
                if mode!="fixed":
                    require(variable.schedule_sha256(doc)==doc["schedule_sha256"] and doc["schedule_seed"]==42,ds)
                    expected = [s for s in doc["segments"] if s["date"]==day]
                    require(len(expected)==len(bins),ds)
                else:
                    require(doc["probability"]==lo and doc["schedule_seed"] is None,ds)
                sizes = []
                for j,(group,r) in enumerate(zip(bins,receipt["segments"],strict=True)):
                    p = lo
                    if mode!="fixed":
                        message = "\0".join(("xuancheng26_variable_penetration_v1","42",mode,day,str(j)))
                        u = int(hashlib.sha256(message.encode()).hexdigest()[:16],16)/(2**64)
                        p = lo+(hi-lo)*u
                        require(r["u"]==u and expected[j]==dict(date=day,u=u,p=p,segment_index=j,
                                start_s=j*width,end_s=(j+1)*width), (day,g,j))
                    take = math.floor(len(group)*p)
                    require((r["start_s"],r["end_s"],r["segment_index"],r["p"],r["population"],r["selected"],r["realized"])
                            ==(j*width,(j+1)*width,j,p,len(group),take,take/len(group) if group else None), (day,g,j))
                    picked[g,group[:take]]=True
                    sizes.append(take)
                curves.append(sizes)
                path = paths(base/"T",city,day,g)[0]
                with path.open(encoding="utf-8") as f:
                    actual = [line.rstrip("\n") for line in f]
                require(actual==["vehicle_id"]+[ids[j] for j in np.flatnonzero(picked[g])]
                        and sha(path)==receipt["sha256"] and receipt["selected"]==len(actual)-1
                        and receipt["realized"]==(len(actual)-1)/n,(day,g))
                checks.append(dict(group=g,seed=seed,selected=len(actual)-1,segments=len(sizes),
                                   derived_seed=derived,sha256=receipt["sha256"]))
            gs = [GROUPS.index((i,seed)) for i in related]
            require(not (picked[gs[0]] & ~picked[gs[1]]).any(), (day,gs))
            if mode!="fixed":
                require(not (picked[gs[0]] & ~picked[gs[2]]).any(),gs)
                # The last two ranges change containment direction at u=0.5.
                small = np.asarray(curves[1]) <= np.asarray(curves[2])
                diff = picked[gs[1]] & ~picked[gs[2]]
                rev = picked[gs[2]] & ~picked[gs[1]]
                require(not (diff&small[seg]).any() and not (rev&~small[seg]).any(),gs)
        for i in related:
            for a,b in itertools.combinations(SEEDS,2):
                ga,gb = GROUPS.index((i,a)),GROUPS.index((i,b))
                ma,mb = picked[ga],picked[gb]
                common = ma & mb
                counts = np.bincount(seg[ma],minlength=len(size))
                require(np.array_equal(counts,np.bincount(seg[mb],minlength=len(size))) and
                        not np.array_equal(ma,mb),(day,i,a,b))
                same = np.bincount(seg[common],minlength=len(size))==counts
                overlaps.append(dict(setting=i,a=a,b=b,intersection=int(common.sum()),union=int((ma|mb).sum()),
                     jaccard=float(common.sum()/(ma|mb).sum()),same_empty=int((same&(size==0)).sum()),
                     same_zero_prefix=int((same&(size>0)&(counts==0)).sum()),
                     same_nonempty_segments=np.flatnonzero(same&(counts>0)).tolist()))
    with (base/"roster.tsv").open("rb") as f:
        m = np.frombuffer(b"".join(row.rstrip().split(b"\t")[-1] for row in f),np.uint8).reshape(n,70)
        require(np.array_equal(m,picked[:70].T.astype(np.uint8)+48),day)
    save(out/"replay.json",dict(population=n, checks=checks, boundaries=edges, seed_pairs=overlaps,
                                membership_columns=70,unexpected_daily_duplicates=0))
    return ids,lookup,life,picked


def road_map(city):
    edges,lanes,links = [],{},set()
    col = -1
    def read(name,r):
        nonlocal col
        if name=="edge":
            col = -1
            if r.get("function")!="internal" and not r["id"].startswith(":"):
                col = len(edges)
                edges.append(r["id"])
        elif name=="lane":
            lanes[r["id"]] = col
        elif name=="connection":
            links.add((r["from"],r["to"]))
    p = expat.ParserCreate()
    p.StartElementHandler=read
    with (source(city)/"network/osm.net.xml").open("rb") as f:
        p.ParseFile(f)
    return edges,lanes,links


def spot(city,day,out,ids,lookup,life,picked):
    raw = step(city,"scan",day)
    details = load(raw/f"A/sources/{day}/counts.json")
    edges,lanes,links = road_map(city)
    require(edges==(raw/"roads.txt").read_text().splitlines(),day)
    with (raw/"cases.tsv").open() as f:
        examples = list(csv.DictReader(f,delimiter="\t"))
    slots = sorted(set(SPOTS) | {int(v["second"])//300 for v in examples}
                   | {int(sec)//300 for sec in details["empty_seconds"]})
    offsets = np.loadtxt(raw/"frames.tsv",skiprows=1,usecols=(1,),dtype=np.int64)
    rows, special = [], Counter()
    n = len(edges)
    path = source(city)/f"fcd_data/{day}/fcd_{day}.xml"
    # The scanner is per-vehicle, online. Here we difference independent frame sets.
    # Previous frame is fetched explicitly even for nonconsecutive audit slots.
    from .extract import cells
    original = cells(city,day)
    with path.open("rb") as f:
        for slot in slots:
            begin,end = slot*300,(slot+1)*300
            low = max(0,begin-1)
            f.seek(int(offsets[low]))
            now,enter,leave,start,finish = {},[],[],[],[]
            seen = set()
            samples = {}
            time = low-1
            def handle(name,r):
                nonlocal time,now,seen
                if name=="timestep":
                    time+=1
                    require(float(r["time"])==time,time)
                    now={}
                    seen=set()
                elif name=="vehicle":
                    j = lookup[r["id"]]
                    require(life[j,0]<=time<life[j,1] and j not in seen,(j,time))
                    seen.add(j)
                    lane=r["lane"]
                    i=lanes[lane]
                    if i<0:
                        special["internal"]+=1
                        return
                    now[j]=(i,lane)
                    if time>=begin:
                        v=float(r["speed"])
                        if v==0:
                            special["zero_speed"]+=1
                        if (j,i) not in samples:
                            samples[j,i]=[0.,0]
                        pair=samples[j,i]
                        pair[0]+=v
                        pair[1]+=1

            previous={}
            def close(name):
                nonlocal previous
                if name!="timestep":
                    return
                if not seen:
                    special["empty"]+=1
                if time==begin-1:
                    start.extend((j,i) for j,(i,_) in now.items())
                if time>=begin:
                    for j,(i,lane) in previous.items():
                        if j not in now or now[j][0]!=i:
                            leave.append((j,i))
                            if j not in seen:
                                require(life[j,1]==time,(time,j))
                                special["arrival"]+=1
                        elif lane!=now[j][1]:
                            special["lane_change"]+=1
                    enter.extend((j,i) for j,(i,_) in now.items() if j not in previous or previous[j][0]!=i)
                if time==end-1:
                    finish.extend((j,i) for j,(i,_) in now.items())
                    if time==86399:
                        special["unfinished"]+=len(seen)
                previous=now
            parser=expat.ParserCreate()
            parser.StartElementHandler=handle
            parser.EndElementHandler=close
            parser.Parse(b"<slice>",False)
            limit = int(offsets[end]) if end<86400 else path.stat().st_size
            while f.tell()<limit:
                buf=f.read(min(4<<20,limit-f.tell()))
                require(buf,"short FCD")
                if end==86400 and f.tell()==limit:
                    buf=buf.split(b"</fcd-export>")[0]
                parser.Parse(buf,False)
            parser.Parse(b"</slice>",True)
            require(time==end-1,(day,slot,time))
            def project(entries,weights=None):
                a=np.asarray(entries,dtype=np.int32).reshape(-1,2)
                return np.stack([np.bincount(a[:,1],weights=row[a[:,0]] if weights is None else
                                 row[a[:,0]]*weights,minlength=n) for row in picked],axis=1)
            obs = original[slot]
            before = original[slot-1]["end"] if slot else np.zeros((n,71),np.int32)
            for records,expected in zip((enter,leave,start,finish),(obs["inflow"],obs["outflow"],before,obs["end"])):
                require(np.array_equal(project(records),expected),(day,slot,"events"))
            values=np.asarray(list(samples.values())).reshape(-1,2)
            hits=project(list(samples),values[:,1])
            sums=project(list(samples),values[:,0])
            require(np.array_equal(hits,obs["count"]), (day,slot,"speed count"))
            diff=np.abs(3.6*sums/np.maximum(hits,1)-3.6*obs["sum"]/np.maximum(hits,1))
            require(diff.max()<=TOL["speed_float32_atol"], (day,slot,diff.max()))
            rows.append(dict(slot=slot,first_second=begin,last_second=end-1,source_offset=int(offsets[low]),
                 inflow=len(enter),outflow=len(leave),start=len(start),end=len(finish),
                 speed_snapshots=int(hits[:,70].sum()),top_group_hits=int(hits[:,69].sum()),
                 speed_max_abs=float(diff.max()),integer_max_abs=0,groups=71,roads=n,
                 window_start=max(0,slot-11),target=max(11,slot)))
            print(day,"spot",slot,rows[-1]["speed_snapshots"],flush=True)
    require(special["unfinished"]==details["running"] and special["empty"]>=details["empty_frames"], day)
    with (raw/"multiple.tsv").open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if int(r["second"])//300 in slots:
                require((r["from"],r["intermediate"]) in links and (r["intermediate"],r["to"]) in links,r)
                special["multiple"]+=1
    require(all(special[k] for k in ("internal","lane_change","multiple","zero_speed","unfinished")),special)
    save(out/"spot.json",dict(date=day,slots=rows,cases=special,examples=examples,source=path.name))
    return rows
