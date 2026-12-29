"""CPU2 Dongguan simulation. Static source and simulation identities are independent."""
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess as sp
import sys
import time
import traceback
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from data_root import data_root, runtime_roots, assert_not_code_root_output

SOURCE = "20261229T1122Z"
PIN = "07a723408a3098b93ca53d18c4ddecf9cdf4725907a83ead92ff9e8e82ee6269"
PBF = "23c17ef18d23038358fdbfe18df596be15e8146717e5858dd2c7179d3c06659a"
BATCH = os.environ["TRAFFICFLOW_BATCH_ID"]
if not re.fullmatch(r"[a-zA-Z0-9_-]+", BATCH) or BATCH == SOURCE:
    raise ValueError("Choose a separate simulation batch")
P = data_root() / "dongguan"
S = P / f"prepared/cef5cd428eaf_{SOURCE}"
A0 = P / "audits/source_preparation" / SOURCE
A = P / "audits/sumo_fcd" / BATCH
LPR = S / "UrbanLPR-Dataset"
SRC = Path(__file__).parent
DAYS = [f"2023_03_{n:02}" for n in range(1, 21)]
FIRST = DAYS[5]
NET = "network/osm.net.xml"
BRANCH = "exp/mstt-observation-model"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args):
    return sp.check_output(["git", *args], text=True).strip()


def process(pid):
    return dict(pid=pid, ticks=Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def context():
    return dict(utc=now(), batch=BATCH, code=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
                host=socket.gethostname(), argv=sys.argv, process=process(os.getpid()))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return data


def log(action, **kw):
    event = dict(utc=now(), pid=os.getpid(), action=action, **kw)
    with (A / "progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(event["utc"], action, kw.get("stage", ""), kw.get("detail", ""), flush=True)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources(*files):
    return {f: sha(SRC / f) for f in files}


def digest(path):
    require(path.is_file() and not path.is_symlink(), str(path))
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def csvrows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def inventory(root):
    unique = {}
    files = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(), str(p))
        if p.is_dir() or p in (root/"manifest.json", root/"receipt.json"):
            continue
        st = p.stat()
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        unique.setdefault(key,p)
        files[str(p.relative_to(root))] = key
    # One physical read per inode per pass. The second pass has a fresh cache.
    # Limit per-day concurrency, parallelize the two full archives across dates.
    width = 16 if root==A or root.is_relative_to(P/"simulation_data") else 2
    with ThreadPoolExecutor(width) as pool:
        cache = dict(zip(unique,pool.map(digest,unique.values()),strict=True))
    return {path:cache[key] for path,key in files.items()}


def seal(root, identity, location=None):
    files = inventory(root)
    m = root/"manifest.json"
    if not m.exists():
        write(m, dict(**context(), identity=identity, files=files, location=str(location or root)))
    require(read(m)["identity"] == identity and read(m)["files"] == files, "Manifest mismatch")
    check = inventory(root)
    require(check == files, f"Changing content at {root}")
    receipt = dict(manifest=digest(m), count=len(files), bytes=sum(v["bytes"] for v in files.values()),
                   status="verified", host="cpu2", location=str(location or root))
    if "release" in identity:
        receipt["release"] = identity["release"]
    if not (root/"receipt.json").exists():
        write(root/"receipt.json", dict(**receipt, verified=now()))
    require(all(read(root/"receipt.json")[k] == v for k, v in receipt.items()), "Receipt")
    return receipt


def verify(root, identity=None):
    receipt = read(root/"receipt.json")
    m = root/"manifest.json"
    require(receipt["status"] == "verified" and receipt["manifest"] == digest(m), str(m))
    meta = read(m)
    require(meta["batch"] == BATCH and meta["branch"] == BRANCH and
            (identity is None or identity == meta["identity"]), f"Changed dependencies at {root}")
    files = inventory(root)
    require(meta["files"] == files and len(files) == receipt["count"] and
            sum(x["bytes"] for x in files.values()) == receipt["bytes"], f"Archive mismatch at {root}")
    return meta


@contextmanager
def lock(key):
    folder = P/".locks"/("fcd_"+BATCH)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/key).open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f.fileno()


def preflight():
    os.umask(0o027)
    ctx = context()
    roots = runtime_roots()
    require(ctx["branch"] == BRANCH and ctx["host"] == "cpu2" and
            roots["data_root"] == roots["output_root"] and A.resolve() == A and
            P.stat().st_dev == A0.stat().st_dev != Path("/").stat().st_dev and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "" and Path(os.environ["TMPDIR"]) == A,
            "CPU2 simulation environment")
    assert_not_code_root_output(A)
    require(not git("status", "--porcelain", "--", "dataset/dongguan", "data_root.py"), "Uncommitted source")
    require(not (A/"manifest.json").exists(), "Batch already closed")
    A.mkdir(parents=True, exist_ok=True)
    return ctx


def stage(base, identity, work):
    """Call only under the batch (or delegated date) lock. Never mutate old attempts."""
    label = str(base.relative_to(A))
    base.mkdir(exist_ok=True, parents=True)
    for folder in sorted(base.glob("try_*"), reverse=True):
        if (folder/"receipt.json").exists():
            verify(folder, identity)
            log("reuse", stage=label, path=str(folder))
            return folder
    folder = base/f"try_{len(list(base.glob('try_*')))+1:03}"
    folder.mkdir()
    write(folder/"request.json", dict(**context(), identity=identity))
    log("begin", stage=label, path=str(folder), worker=process(os.getpid()))
    try:
        work(folder)
        r = seal(folder, identity)
        log("sealed", stage=label, path=str(folder), receipt=r)
        return folder
    except BaseException:
        failure = traceback.format_exc()
        if not (folder/"manifest.json").exists():
            (folder/"failure.txt").write_text(failure)
        log("failure", stage=label, detail=failure[-600:], path=str(folder))
        raise


def execute(cmd, folder, name, fds=()):
    args = list(map(str, cmd))
    write(folder/(name+".json"), dict(command=args, cwd=str(folder), **context()))
    with (folder/(name+".log")).open("xb") as f:
        p = sp.run(args, cwd=folder, stdout=f, stderr=sp.STDOUT, pass_fds=fds)
    write(folder/(name+"_exit.json"), dict(code=p.returncode, utc=now()))
    p.check_returncode()


def tools():
    import pyarrow
    import sumolib
    import numpy
    import pandas
    result = {}
    for tool in ("sumo", "netconvert", "duarouter", "osmium", "python", "g++", "gzip"):
        path = Path(shutil.which(tool)).resolve()
        version = sp.check_output([path, "--version"], text=True).splitlines()[0]
        if tool in ("sumo", "netconvert", "duarouter"):
            require("Version 1.4.0" in version, version)
        result[tool] = dict(path=str(path), sha256=sha(path), version=version)
    for mod in (pyarrow, numpy, pandas, sumolib):
        path = Path(mod.__file__).resolve()
        result[mod.__name__] = dict(path=str(path), sha256=sha(path),
                                    version=getattr(mod, "__version__", "SUMO 1.4.0 tools"))
    return result


def inputs():
    manifest = A0/"manifest.json"
    receipt = read(A0/"receipt.json")
    require(sha(manifest) == PIN and receipt["manifest_digest"] == digest(manifest)
            and receipt["status"] == "static_files_verified" and receipt["count"] == 126
            and sha(S/"dongguan_buffer.osm.pbf") == PBF, "Source pins")
    meta = read(manifest)
    require(len(meta["files"]) == 126 and meta["base"] == str(data_root().parent), "Source root")
    for item in meta["files"]:
        path = data_root().parent/item["path"]
        require(path.resolve() == path and path.is_relative_to(data_root().parent)
                and all(item[k] == v for k,v in digest(path).items()), f"Source {path}")
    return dict(manifest=PIN, source=SOURCE, receipt=digest(A0/"receipt.json"), pbf=PBF,
                environment=runtime_roots(), sumo_home=os.environ["SUMO_HOME"], tools=tools())


def initialize():
    identity = inputs()

    def save(folder):
        write(folder/"tasks.json", dict(source=str(S), audit=str(A0), dates=DAYS, first=FIRST,
              stages=["PBF + plain network, turn and signal checks", "first-day reconstruction, screen",
                      "first-day native simulation, QC, all frames + byte comparison, admission",
                      "remaining days reconstructed independently after admission, same checks",
                      "review, stage, re-open, publish, verify both archives, report and index"],
              resources=dict(affinity=sorted(os.sched_getaffinity(0)), free=shutil.disk_usage(A).free,
                             mount=sp.check_output(["findmnt", "-T", str(A)], text=True),
                             memory=Path("/proc/meminfo").read_text().splitlines()[:5],
                             load=os.getloadavg(), md=[x for x in Path("/proc/diskstats").read_text().splitlines()
                                                      if " md" in x]),
              resume="Keep batch, revision and environment. Repeat command in request.json."))
    return stage(A/"inputs", identity, save)


if __name__ == "__main__":
    with lock("controller"):
        preflight()
        initialize()
