"""Storage and input identities shared by Tartu SUMO jobs on CPU2."""
import ctypes
import fcntl
import os
import shutil
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path

from data_root import result_component
from experiment_archive import read, safe, sha, snapshot
from .common import context, layout, now, write_json
from .scan import EXPECTED, require

DAYS = [d.replace("-", "_") for d in EXPECTED]
HOT = {"330036700", "8538627061"}


def locations():
    raw, project, static = layout()
    root = safe(project, "audits/sumo_fcd/" + static.name)
    require(socket.gethostname().split(".")[0] == "cpu2" and
            os.path.ismount(project.parents[2]) and
            project.stat().st_dev == raw.stat().st_dev == project.parents[2].stat().st_dev,
            "Check CPU2 mount")
    require(Path(os.environ["TMPDIR"]) == root, "Use batch scratch")
    return raw, project, root


def process(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, start_ticks=int(fields[19]),
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


@contextmanager
def mutex(key):
    _, project, root = locations()
    root.mkdir(exist_ok=True, parents=True)
    file = safe(project / ".locks", result_component(root.name+"_"+key))
    with file.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle.fileno()


def publish_dir(src, dest):
    """Linux RENAME_NOREPLACE, with staging on the same filesystem."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dest), 1):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), dest)
    fd = os.open(dest.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal(folder, **extra):
    files = snapshot(folder)
    path = folder / "manifest.json"
    write_json(path, dict(**context(), files=files, **extra))
    check = snapshot(folder)
    digest = check.pop("manifest.json")["sha256"]
    require(check == files and sha(path) == digest, "Stage readback")
    return write_json(folder / "receipt.json", dict(status="verified", verified=now(), sha256=digest,
                      files=len(files), bytes=sum(f["bytes"] for f in files.values())))


def verify(folder):
    receipt = read(folder / "receipt.json")
    path = folder / "manifest.json"
    require(receipt["status"] == "verified" and sha(path) == receipt["sha256"], "Stage receipt")
    manifest = read(path)
    files = snapshot(folder)
    files.pop("manifest.json")
    files.pop("receipt.json")
    require(manifest["batch"] == locations()[2].name and manifest["files"] == files,
            "Stage file list or digest")
    return manifest


def initialize():
    raw, project, root = locations()
    meta = context()
    require(meta["branch"] == "exp/mstt-observation-model", "Wrong branch")
    catalog = project / "source.json"
    source = read(catalog)
    audit = safe(project, "audits/network_match/" + source["batch"])
    rec = read(audit/"receipt.json")
    require(rec["status"] == "verified" and rec["path"] == str(audit) == source["audit"]
            and sha(audit/"manifest.json") == rec["sha256"] and sha(catalog) == rec["source_sha256"]
            and rec["checks"]["metrics"]["trips_passenger"]["passed"] == 908150,
            "Check active static audit")
    raw_hashes = snapshot(raw)
    require(raw_hashes == read(audit/"manifest.json")["groups"][str(raw)], "Raw files changed")
    net = Path(source["network"])
    require(net.is_relative_to(raw) and sha(net) == source["network_sha256"] ==
            "f3a9b48db01f12fb37512ad70caacc1c42bc2bd4a0f995708e6c2969bd0a42bc", "Network")
    tools = {}
    for tool in ("sumo", "netconvert"):
        binary = Path(shutil.which(tool)).resolve()
        tools[tool] = dict(path=str(binary), sha256=sha(binary),
                           version=subprocess.check_output([binary, "--version"], text=True).strip())
    identity = dict(catalog=str(catalog), source_sha256=sha(catalog), static_manifest=rec["sha256"],
                    prior=str(audit), net=str(net), originals=raw_hashes, tools=tools, dates=DAYS)
    file = root/"batch.json"
    if not file.exists():
        write_json(file, dict(**meta, **identity, controller=process(os.getpid()),
                              cpu_affinity=sorted(os.sched_getaffinity(0)), sumo_home=os.getenv("SUMO_HOME"),
                              free_bytes=shutil.disk_usage(root).free,
                              plan=["calibrate on archived June 1 only", "freeze ten daily inputs",
                                    "B0 x10", "diagnose and compare local variants if warranted",
                                    "one common revision x10 with FCD", "full QC, archive, report, index"]))
    require(all(read(file)[k] == v for k, v in identity.items()), "Batch source drift")
    return net


def vid(day, index):
    return f"veh_{day.replace('_','')}_{index:09d}"


def vindex(day, vehicle):
    index = int(vehicle.rsplit("_", 1)[-1])
    require(0 <= index < EXPECTED[day.replace("_", "-")][0] and vid(day, index) == vehicle,
            "Date or vehicle suffix mismatch")
    return index


def filenames(day):
    return dict(mapping=f"trip_data/id_map/{day}.csv.gz", plan=f"trip_data/estimates/{day}.csv.gz",
                route=f"trip_data/refined/refined_routes_{day}.rou.xml")
