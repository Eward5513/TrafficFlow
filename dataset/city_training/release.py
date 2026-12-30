"""Assemble immutable CPU2 packages from verified steps, then verify the final locations."""
import ctypes
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .contract import (SOURCES, DATES, SETTINGS, GROUPS, SEEDS, FILES, TASKS, STAGES, step, unit, dates,
                       split_of, paths, load, save, table, sha, info, encode, digest, official, batch,
                       spec, require, utc, work)
from .summary import summarize
from .windows import scales


def check_matrix(city,t):
    # Enumerate independently of dataset manifests and ready flags, including all filenames.
    contract = spec(city)
    expected = {tuple(r) for r in contract["units"]}
    actual,rows = set(),[]
    for p in (t/"datasets").rglob("*.npz"):
        parts = p.relative_to(t).parts
        if "window_data" not in parts:
            continue
        top,ds,sub,seed,flow,win,k,split,day,name = parts
        require((top,sub,flow,win)==("datasets","sampling_seeds","flow","window_data")
                and seed.startswith("seed_") and name.endswith(".npz"),p)
        item = (ds,k,int(seed.removeprefix("seed_")),split,day,name[:-4])
        require(item not in actual,p)
        actual.add(item)
    wanted = {r+(name,) for r in expected for name in FILES}
    require(actual==wanted, (list(wanted-actual)[:4],list(actual-wanted)[:4]))
    for g,(i,s) in enumerate(GROUPS):
        ds,k = SETTINGS[i][:2]
        for day in dates(city):
            vehicle,partial,extra,win = paths(t,city,day,g)
            require(vehicle.is_file() and extra.is_file() and win.is_dir() and len(list(partial.glob("*.csv")))==4,win)
            rows.append(dict(city=city,dataset_id=ds,observation_key=k,sampling_seed=s,split=split_of(city,day),
                date=day,group=g,folder=str(win.relative_to(t)),vehicles=str(vehicle.relative_to(t)),
                partial=str(partial.relative_to(t)),features=str(extra.relative_to(t)),samples=277))
    require(len(rows)==len(expected) and not (t/"sampling_seeds").exists(),city)
    return rows


def contents(folder):
    def entry(p):
        if p.is_symlink():
            target = os.readlink(p)
            require(not os.path.isabs(target) and p.resolve(strict=True).is_relative_to(folder.resolve()),p)
            return dict(bytes=len(target.encode()),sha256=digest(target.encode()),symlink=target)
        return info(p)
    members = [p for p in sorted(folder.rglob("*")) if (p.is_file() or p.is_symlink())
               and p not in (folder/"manifest.json",folder/"receipt.json")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return {str(p.relative_to(folder)):row for p,row in zip(members,pool.map(entry,members),strict=True)}


def verify(city, audit=False, *, issue=False):
    base = official(city,audit)
    doc = load(base/"manifest.json")
    require(doc["identity"]==spec(city) or encode(doc["identity"])==encode(spec(city)),base)
    require(doc["kind"]==("audit" if audit else "training_data") and not base.is_symlink(),base)
    seen = contents(base)
    require(seen==doc["files"],f"inventory mismatch: {base}")
    receipt = dict(city=city,batch=batch(),generation="g01",host="cpu2",kind=doc["kind"],
                   path=str(base.relative_to(base.parents[4] if audit else base.parents[1])),
                   files=len(seen),bytes=sum(r["bytes"] for r in seen.values()),manifest="manifest.json",
                   sha256=sha(base/"manifest.json"),status="verified")
    path = base/"receipt.json"
    if issue and not path.exists():
        save(path,dict(**receipt,verified=utc()))
    stored = load(path)
    require(all(stored[k]==v for k,v in receipt.items()),path)
    if audit:
        training_path = official(city)/"receipt.json"
        require(load(base/"training_receipt.json")==dict(load(training_path),
                                                       receipt_sha256=sha(training_path)),base)
    else:
        require(load(base/"shared/units.json")==check_matrix(city,base),base)
    return dict(**stored,receipt_sha256=sha(path))


def install(city,folder,audit,known):
    target = official(city,audit)
    target.parent.mkdir(parents=True,exist_ok=True)
    members = contents(folder)
    require(all(members[name]==value for name,value in known.items()),"staged artifacts changed")
    kind = "audit" if audit else "training_data"
    save(folder/"manifest.json",dict(identity=spec(city),kind=kind,files=members,created=utc(),
         publisher=os.environ["CITY_CODE"],link_rule="relative symlink: byte size and SHA-256 of UTF-8 link text"))
    if target.exists():
        doc=load(target/"manifest.json")
        require(encode(doc["identity"])==encode(spec(city)) and doc["files"]==members, target)
    else:
        # Same-filesystem, no replace. No writes to the original simulations.
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.renameat2(-100,os.fsencode(folder),-100,os.fsencode(target),1):
            raise OSError(ctypes.get_errno(),str(target))
    return verify(city,audit,issue=True)


def collect(city,folder,kind,stages):
    from .run import keys
    known = {}
    folder.mkdir()
    for stage in stages:
        for key in keys(city,stage):
            base = step(city,stage,key)
            seal = load(base/"seal.json")
            for name,record in seal["files"].items():
                if not name.startswith(kind+"/"):
                    continue
                rel = name[2:]
                dest = folder/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                os.link(base/name,dest)
                known[rel]=record
    return known


def attach(directory,source):
    directory.mkdir(exist_ok=True,parents=True)
    (directory/source.name).symlink_to(os.path.relpath(source,directory))


def acceptance(city,t,rows):
    s=t/"shared"
    identity=load(s/"identity.json")
    save(s/"units.json",rows)
    table(s/"units.csv",rows)
    seqroot=s/"sequence_targets_12step"
    refs = {d:info(seqroot/split_of(city,d)/(d+".npz")) for d in dates(city)}
    save(seqroot/"manifest.json",dict(identity=identity,days=refs,layout="{split}/{date}.npz",slots=288))
    save(s/"validation_summary.json",dict(identity=identity,overall_validation_passed=True,
         units=len(rows),label_days=len(refs),graph=info(t/"graph/r_graph.npz")))
    for name,leaf in TASKS.items():
        source,target = leaf[3:].split("__out_")
        save(s/f"{name}.json",dict(task=name,leaf=leaf,input=source+".npz",target=target+".npz",
             units="units.json",units_sha256=sha(s/"units.json"),identity=identity))
    for ds in sorted({s[0] for s in SETTINGS}):
        base = t/"datasets"/ds
        keys = [k for name,k,*_ in SETTINGS if name==ds]
        by_key={}
        for k in keys:
            units = [r for r in rows if r["dataset_id"]==ds and r["observation_key"]==k]
            require(len(units)==5*len(dates(city)), k)
            by_key[k]=dict(ready=True,sampling_seeds=SEEDS,units=len(units),samples_per_format=len(units)*277,
                           **scales(t,ds,k)[2])
        common=dict(identity=identity,dataset_id=ds,observation_keys=keys,by_key=by_key,
                    fit_sampling_seed=42,sampling_seeds=SEEDS,dataset_status="ready",tasks=TASKS)
        save(base/"dataset_manifest.json",dict(**common,kind="fixed_uniform" if ds=="fixed_uniform" else "variable",
             unit_catalog="shared/units.json",catalog_base="training_data"))
        save(base/"all_sp_c_ready.json",dict(**common,definition_version="all_sp_c_raw_mean_v1"))
        save(base/"shared/validation_summary.json",dict(**common,overall_validation_passed=True))
        for filename in ("split_manifest.json","node_mapping.csv","physical_definition.json",
                         "calendar.json","target_normalization.json","sequence_targets_12step"):
            attach(base/"shared",s/filename)
        for seed in SEEDS:
            seedroot=base/"sampling_seeds"/f"seed_{seed}"
            attach(seedroot,t/"graph")
            for file in ("node_mapping.csv","split_manifest.json","state_normalization.json",
                         "state_window_manifest.json","validation_summary.json"):
                attach(seedroot/"flow/window_data",base/"shared"/file)


def publish(city,key,out):
    summary = summarize(city,out/"A/summary")
    t = out/"staging"
    known = collect(city,t,"T",("network","scan","shared","observations","fit","windows"))
    rows = check_matrix(city,t)
    acceptance(city,t,rows)
    # Check every path and cross-reference before renaming the whole city at once.
    from .reader import resolve
    for row in rows:
        resolve(city,row["dataset_id"],row["observation_key"],row["sampling_seed"],row["split"],row["date"],root=t)
    receipt = install(city,t,False,known)
    save(out/"A/training_receipt.json",receipt)
    return dict(receipt=receipt,nodes=summary["graph"]["nodes"],units=len(rows),missing=[],unexpected=[])


def archive(city,key,out):
    from .run import keys
    training = verify(city)
    if official(city,True).exists():
        return dict(training=training,audit=verify(city,True,issue=True))
    a = out/"staging"
    known = collect(city,a,"A",STAGES[:STAGES.index("archive")])
    require(load(a/"training_receipt.json")==training,city)
    save(a/"expected.json",spec(city))
    logs=a/"execution"
    logs.mkdir()
    # Freeze one consistent event prefix; later controller events remain in control storage.
    history = work()/"events.jsonl"
    with history.open("rb") as f:
        (logs/"events.jsonl").write_bytes(f.read(history.stat().st_size))
    for p in sorted((work()/"attempts"/city).glob("*/*.log")):
        if p.parent.name=="archive":
            continue
        dest=logs/p.parent.name/p.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(p.read_bytes())
    for stage in STAGES[:STAGES.index("archive")]:
        records={k:load(step(city,stage,k)/"seal.json") for k in keys(city,stage)}
        save(logs/(stage+".json"),records)
    receipt=install(city,a,True,known)
    return dict(training=training,audit=receipt)
