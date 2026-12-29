"""Install the selected CPU2 FCD tree with a no-replace rename and two independent seals."""
import ctypes
import os
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

from .batch import (A, BATCH, DAYS, FIRST, NET, P, PIN, SOURCE, context, digest, lock,
                    now, preflight, read, require, seal, sha, sources, verify, write)
from .deliver import CHECKS, MODEL
from .demand import names
from .simulate import options, settings
from .summarize import statistics, target
from .topology import Graph


def install(src,dest):
    require(src.stat().st_dev==dest.parent.stat().st_dev,"Different mounts")
    libc = ctypes.CDLL(None,use_errno=True)
    if libc.renameat2(-100,os.fsencode(src),-100,os.fsencode(dest),1):
        err = ctypes.get_errno()
        raise OSError(err,os.strerror(err),str(dest))
    for folder in (dest.parent,src.parent):
        fd = os.open(folder,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def dependency(ref):
    path = A/ref["path"]
    require(path.is_relative_to(A) and path.resolve()==path and sha(path/"manifest.json")==ref["manifest"]
            and read(path/"receipt.json")["manifest"]==digest(path/"manifest.json"),"Invalid source "+str(path))
    return path,read(path/"manifest.json")["files"]


def products(bundle):
    # All links point *from* sealed originals. Never open a linked target for writing.
    files = {}
    def include(src,rel,info):
        require(rel not in files and src.is_file() and not src.is_symlink() and
                src.stat().st_size==info["bytes"] and not Path(rel).is_absolute() and ".." not in Path(rel).parts,
                "Invalid or duplicate product "+rel)
        files[rel] = (src,info)
    net = A/bundle["network"]
    include(net/NET,NET,read(net/"manifest.json")["files"][NET])
    include(net/"programs.json","network/programs.json",read(net/"manifest.json")["files"]["programs.json"])
    for day in DAYS:
        bound = {k:dependency(ref) for k,ref in bundle["days"][day].items()}
        nameset = names(day)
        p,meta = bound["demand"]
        rel = nameset["ids"]
        include(p/rel,rel,meta[rel])
        run,meta = bound["run"]
        for rel in (nameset["route"],nameset["cfg"]):
            include(run/rel,rel,meta[rel])
        for rel in ("execution.json","exit.json","request.json","sumo.json"):
            include(run/rel,"fcd_configs/"+day+"."+rel,meta[rel])
        prefix = f"fcd_data/{day}/"
        for rel,info in meta.items():
            if rel.startswith(prefix):
                include(run/rel,rel,info)
        for k in ("compressed","balance","acceptance"):
            src,meta = bound[k]
            for rel,info in meta.items():
                if (k=="compressed" and rel.endswith(".gz")) or rel.startswith("files/"):
                    include(src/rel,prefix+Path(rel).name,info)
    return files


def reopen(root,final,identity,geo,expected):
    meta = verify(root,identity)
    require(meta["location"]==str(final)==read(root/"receipt.json")["location"] and
            meta["files"]==expected and read(root/"receipt.json")["release"]==identity["release"],
            "Delivery manifest")
    g = Graph(root/NET,geo,True)
    require(len(g.sites)==34 and not g.stats["short"] and g.stats["controlled"]>0,"Release network")
    network = sha(root/NET)
    require(network==identity["release"]["network"],"Published network")
    frames = 0
    defaults = None
    for day in DAYS:
        paths = names(day)
        cfg = root/paths["cfg"]
        out = root/"fcd_data"/day
        accepted = read(out/"acceptance.json")
        result = read(out/"day_result.json")
        quality = read(out/"quality.json")
        execinfo = read(root/"fcd_configs"/(day+".execution.json"))
        cmd = execinfo["command"]
        binding = accepted["binding"]
        exit_record = read(root/"fcd_configs"/(day+".exit.json"))
        require(exit_record["code"]==0 and exit_record["last"]==86399 and
                execinfo["code"]==identity["release"]["execution"] and
                accepted["status"]=="accepted" and not accepted["review"] and
                binding==read(root/"fcd_configs"/(day+".request.json"))["identity"] and
                accepted["date"]==day and accepted["hard"] and accepted["revision"]==identity["release"]["revision"]
                and accepted["network"]==binding["network"]==network and
                accepted["fcd"]==quality["fcd"]["frames"] and quality["traffic"]==result
                and result["planned"]==result["loaded"]==result["inserted"] and
                result["inserted"]==result["arrived"]+result["on_road"]+result["in_buffer"] and
                accepted["fcd"]["frames"]==86400 and accepted["fcd"]["boundaries"]==288 and
                accepted["fcd"]["records"]==result["expected"] and
                all(accepted["fcd"][item] for item in ("crc","xml_closed","byte_equal")) and
                result["waiting"]==result["unexplained"]==result["reroutes"]==accepted["fcd"]["errors"]==0 and
                not read(out/"undeparted.json")["waiting"] and len(read(out/"events.json"))==result["teleports"],
                "Day acceptance "+day)
        opts = settings(cfg)
        require(cmd[1:]==["-c",paths["cfg"]] and sha(cfg)==execinfo["config"] and
                opts==binding["options"]==options(day,True) and
                (cfg.parent/opts["input"]["route-files"]).resolve()==root/paths["route"] and
                (cfg.parent/opts["input"]["net-file"]).resolve()==root/NET and
                sha(root/paths["route"])==binding["route"] and sha(root/paths["ids"])==binding["id_map"] and
                sha(Path(shutil.which("sumo")))==binding["binary"],"Configuration "+day)
        for group in ("output","report"):
            for value in opts[group].values():
                if "/" in value:
                    dest = (cfg.parent/value).resolve()
                    require(dest.parent==out and dest.is_file(),"Relative output "+value)
        for name in ("fcd","tripinfo","vehroute","summary_full","summary","statistics"):
            for suffix in (".xml",".xml.gz"):
                file = out/(name+"_"+day+suffix)
                info = expected[str(file.relative_to(root))]
                require(info["bytes"]>0 and (name!="fcd" or
                        info==quality["fcd"]["gzip" if suffix.endswith("gz") else "xml"]),str(file))
        for name in ("console.log","sumo.log","error.log","events.json","undeparted.json",
                     "day_result.json","quality.json","acceptance.json"):
            require((out/name).is_file() and (out/(name+".gz")).is_file(),name)
        defaults = defaults or result["classes"]
        require(result["classes"]==defaults,"Varying types")
        frames += accepted["fcd"]["frames"]
    require(frames==1728000,"Frames")
    return dict(frames=frames,network=network,count=len(expected),days=DAYS,short=0,utc=now())


def check_stages(meta):
    """Reconcile the fresh full-tree hashes with the original seals of each attempt."""
    inventory = meta["files"]
    roots = {Path(p).parent for p in inventory if p.endswith("/manifest.json")}
    require(roots and roots=={Path(p).parent for p in inventory if p.endswith("/receipt.json")},
            "Missing stage seals")
    for path in sorted(roots):
        manifest = read(A/path/"manifest.json")
        proof = read(A/path/"receipt.json")
        files = manifest["files"]
        require(proof["location"]==manifest["location"]==str(A/path) and
                proof["manifest"]==inventory[str(path/"manifest.json")] and proof["status"]=="verified" and
                len(files)==proof["count"] and sum(v["bytes"] for v in files.values())==proof["bytes"]
                and all(inventory.get(str(path/k))==v for k,v in files.items()),str(path))
    print("Rechecked",len(roots),"stage receipts",flush=True)


def publish(arg):
    bundle_path,bundle = target(arg)
    require(bundle["rules"]==sources(*MODEL,*CHECKS),"Code fingerprint changed")
    for key in ("network","streets","admission"):
        verify(A/bundle[key])
    require(bundle["gate"]==sha(A/bundle["admission"]/"manifest.json"),"First-day admission")
    primary = A/bundle["days"][FIRST]["run"]["path"]
    code = read(primary/"execution.json")["code"]
    rev = bundle["revision"]
    version = "_".join((BATCH,rev,code[:12],bundle["network_hash"][:12]))
    base = P/"simulation_data"
    final = base/"versions"/version
    files = products(bundle)
    expected = {k:v[1] for k,v in files.items()}
    release = dict(version=version,revision=rev,network=bundle["network_hash"],batch=BATCH,source=SOURCE,
                   execution=code,dates=DAYS,status="accepted",first=bundle["gate"],frames=1728000)
    identity = dict(release=release,bundle=sha(bundle_path/"manifest.json"),source_manifest=PIN,
                    rules=bundle["rules"],checks={day:d["acceptance"]["manifest"] for day,d in bundle["days"].items()})
    geo = read(A/bundle["streets"]/"geometry.json")
    if not (A/"manifest.json").exists():
        preflight()
        totals = statistics(bundle_path,bundle)
        summary = read(totals/"totals.json")
        require(not summary["review"] and summary["totals"]["rate"]<=.5,"Requires traffic review")
        final.parent.mkdir(parents=True,exist_ok=True)
        require(final.parent.resolve()==final.parent and not final.is_symlink(),"Version root")
        if not final.exists():
            tmp = base/(".stage_"+version)
            tmp.mkdir(exist_ok=True)
            require(tmp.resolve()==tmp and tmp.stat().st_dev==A.stat().st_dev,"Staging volume")
            for rel,(src,info) in files.items():
                dst = tmp/rel
                dst.parent.mkdir(exist_ok=True,parents=True)
                if dst.exists():
                    require(dst.samefile(src) and not dst.is_symlink(),"Staging collision "+rel)
                else:
                    require(not (tmp/"manifest.json").exists(),"Incomplete sealed tree")
                    os.link(src,dst)
            seal(tmp,identity,location=final)
            reopen(tmp,final,identity,geo,expected)
            install(tmp,final)
        check = reopen(final,final,identity,geo,expected)
        if not (A/"published.json").exists():
            write(A/"published.json",dict(**context(),path=str(final),check=check,
                  manifest=digest(final/"manifest.json"),receipt=digest(final/"receipt.json"),
                  bundle=str(bundle_path.relative_to(A)),totals=str(totals.relative_to(A))))
    else:
        reopen(final,final,identity,geo,expected)
    result = read(A/"published.json")
    require(result["path"]==str(final) and result["manifest"]==digest(final/"manifest.json") and
            result["receipt"]==digest(final/"receipt.json"),"Publication record")
    audit = dict(release=release,source=PIN,publication=digest(A/"published.json"),bundle=identity["bundle"])
    if not (A/"receipt.json").exists():
        seal(A,audit)
    check_stages(verify(A,audit))
    print(final,read(final/"receipt.json"),read(A/"receipt.json"),flush=True)


if __name__=="__main__":
    with ExitStack() as stack:
        for name in ["controller","builder","screen_checks","construction","compiler","publish",*DAYS]:
            stack.enter_context(lock(name))
        publish(sys.argv[1])
