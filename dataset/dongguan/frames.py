"""Lossless CPU2 packaging and complete XML, geometry, identity and lifecycle checks."""
import gzip
import shutil
import subprocess as sp
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .batch import (A, FIRST, SRC, context, digest, execute, lock, log, now, process, read, require,
                    sha, sources, stage, write)
from .demand import dist_stats


def compile_checker():
    with lock("compiler") as fd:
        cpp = SRC/"check_fcd.cpp"
        cmd = ["g++","-std=c++17","-O3","-Wall","-Wextra",str(cpp),"-o","check_fcd","-lexpat","-lz"]
        return stage(A/"tools"/sha(cpp)[:12],dict(source=digest(cpp),command=cmd,
                     compiler=digest(Path(shutil.which(cmd[0])).resolve())),
                     lambda root:execute(cmd,root,"compile",(fd,)))/"check_fcd"


def compress(src,dest,n,check=True):
    # Ordered concatenated gzip members, bounded to two chunks per worker.
    pending = deque()
    size = 8*1024*1024
    with src.open("rb") as f, dest.open("xb") as out, ThreadPoolExecutor(n) as pool:
        while chunk := f.read(size):
            pending.append(pool.submit(gzip.compress,chunk,compresslevel=2,mtime=0))
            if len(pending)>=2*n:
                out.write(pending.popleft().result())
        while pending:
            out.write(pending.popleft().result())
        if not out.tell():
            out.write(gzip.compress(b"",mtime=0))
    if check:
        with src.open("rb") as f, gzip.open(dest) as g:
            while chunk := f.read(size):
                require(chunk==g.read(len(chunk)),"gzip readback "+str(src))
            require(not g.read(1),"Trailing data "+str(src))


def pack_xml(rev,day,run):
    impl = sources("frames.py")
    identity = dict(run=sha(run/"manifest.json"),codec="gzip -2, ordered members",implementation=impl)
    def work(root):
        out = run/"fcd_data"/day
        for src in sorted(out.iterdir()):
            large = src.name.startswith("fcd_")
            log("gzip",stage=rev+"/"+day,detail=src.name)
            compress(src,root/(src.name+".gz"),(12 if day==FIRST else 3) if large else 2,not large)
    return stage(A/rev/day/"compressed"/impl["frames.py"][:12],identity,work)


def frames(rev,day,run,balance,packed,binary,fds):
    key = sha(binary)
    identity = dict(run=sha(run/"manifest.json"),balance=sha(balance/"manifest.json"),
                    packed=sha(packed/"manifest.json"),checker=key)
    def work(root):
        xml = run/"fcd_data"/day/f"fcd_{day}.xml"
        gz = packed/(xml.name+".gz")
        cmd = list(map(str,[binary,xml,balance,gz,"anomalies.tsv","lanes_report.tsv"]))
        write(root/"execution.json",dict(**context(),command=cmd,cwd=str(root)))
        with (root/"counts.json").open("xb") as f, (root/"check.log").open("xb") as e:
            p = sp.Popen(cmd,cwd=root,stdout=f,stderr=e,pass_fds=fds)
            worker = process(p.pid)
            write(root/"worker.json",dict(**worker,utc=now()))
            while p.poll() is None:
                log("frames",stage=rev+"/"+day,worker=worker,
                    detail=(root/"check.log").read_text().splitlines()[-1:] or "opening")
                try:
                    p.wait(timeout=30)
                except sp.TimeoutExpired:
                    pass
        write(root/"exit.json",dict(code=p.returncode,utc=now()))
        require(p.returncode==0,"FCD checker "+str(root))
        c = read(root/"counts.json")
        stats = read(balance/"files/day_result.json")
        require(c["frames"]==86400 and c["errors"]==0 and c["records"]==stats["expected"] and
                c["end"]==86399 and c["inserted"]==stats["inserted"] and c["window_ends"]==288 and
                c["boundaries"]==288 and c["last_count"]==stats["on_road"] and
                c["crc"] and c["byte_equal"] and c["xml_closed"],"Frame census")
        b = pd.read_csv(root/"boundaries.tsv",sep="\t")
        require(list(b.instant)==list(range(-1,86400,300)) and b.vehicles.iloc[0]==0,"Boundary clock")
        lanes = pd.read_csv(root/"lanes_report.tsv",sep="\t",keep_default_na=False)
        external = lanes.loc[~lanes.edge.str.startswith(":") & lanes.records.gt(0)]
        require(int(lanes.records.sum())==c["records"] and int(external.records.sum())==c["external"],
                "Lane census")
        info = read(run/"manifest.json")["files"][str(xml.relative_to(run))]
        z = read(packed/"manifest.json")["files"][gz.name]
        write(root/"verified.json",dict(xml=info,gzip=z,frames=c,external=sorted(external.edge.unique()),
              halted_seconds=int(lanes.halted.sum()),worst=lanes.nlargest(30,"longest").to_dict("records"),
              stopped_per_lane=dist_stats(lanes.loc[lanes.records>0,"longest"])))
    return stage(A/rev/day/"frames"/key[:12]/identity["balance"][:12]/identity["packed"][:12],identity,work)


def accept(rev,day,run,balance,fit,checked):
    items = dict(run=run,balance=balance,comparison=fit,frames=checked)
    identity = {k:sha(p/"manifest.json") for k,p in items.items()}
    identity["implementation"] = sources("frames.py")
    def work(root):
        out = root/"files"
        out.mkdir()
        result = read(balance/"files/day_result.json")
        telemetry = read(checked/"verified.json")
        measures = read(fit/"comparison.json")
        events = read(balance/"files/events.json")
        bad = Counter((e["lane"],e["reason"]) for e in events)
        quality = dict(date=day,revision=rev,traffic=result,observations=measures,fcd=telemetry,
                       most_frequent=[[*k,v] for k,v in bad.most_common(50)])
        write(out/"quality.json",quality)
        hard = result["waiting"]==result["unexplained"]==result["reroutes"]==0 and (
            result["planned"]==result["loaded"]==result["inserted"] and
            result["arrived"]+result["on_road"]+result["in_buffer"]==result["inserted"])
        # Conservative automatic admission. Keep a problematic generation for diagnosis.
        reasons = []
        if not hard:
            reasons.append("incomplete")
        if result["rate"]>1 or result["collisions"] or result["emergency"]:
            reasons.append("event review")
        if max(bad.values(),default=0)>=5 or result["metrics"]["departDelay"]["p99"]>600:
            reasons.append("queue review")
        if measures["matched"]<.98*measures["visits"] or result["tail"]["unfinished_over_hour"]:
            reasons.append("coverage or unfinished review")
        write(out/"acceptance.json",dict(utc=now(),revision=rev,date=day,hard=hard,review=reasons,
              status="review" if reasons else "accepted",network=result["network"],identity=identity,
              paths={k:str(p.relative_to(A)) for k,p in items.items()},fcd=telemetry["frames"],
              binding=read(run/"request.json")["identity"]))
        for src in [*sorted((balance/"files").iterdir()),*sorted(out.iterdir())]:
            if src.suffix==".json":
                compress(src,out/(src.name+".gz"),1)
            elif src.name.endswith(".xml.gz"):
                with gzip.open(src) as f, (out/src.stem).open("xb") as dest:
                    shutil.copyfileobj(f,dest)
    return stage(A/rev/day/"acceptance"/identity["implementation"]["frames.py"][:12]/
                 identity["comparison"][:12]/identity["frames"][:12],identity,work)
