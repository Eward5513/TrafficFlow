"""CPU2 evidence storage. No project entry points or filesystem work at import."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import subprocess
import tempfile

import data_root as dr

RESULTS = Path("xuancheng26/training_results_3s")
REGISTRY = RESULTS / "registry" / "experiment_delivery"
component = dr.result_component


def require(test, message):
    if not test:
        raise dr.PathLayoutError(str(message))


def safe(root, relative):
    root, relative = Path(root), Path(relative)
    require(relative.parts and not relative.is_absolute(), relative)
    for part in relative.parts:
        component(part)
    path = root / relative
    require(path.resolve() == path and not path.is_symlink(), f"unsafe path {path}")
    return path


def cpu_root():
    """On clients require a verified NFS export. Never write into an empty mountpoint."""
    host = socket.gethostname().split(".")[0].lower()
    official = dr.output_root()
    configured = os.environ.get("TRAFFICFLOW_CPU2_OUTPUT_ROOT")
    root = Path(configured) if configured else official
    require(root.is_absolute() and root.is_dir() and root.resolve() == root, root)
    require((root / RESULTS).is_dir() and (root / RESULTS).resolve() == root / RESULTS, root / RESULTS)
    require(not root.is_relative_to(dr.code_root()), root)
    if host == "cpu2":
        require(root == official, "CPU2 must use its configured output root")
    else:
        fields = subprocess.check_output(
            ["findmnt", "-n", "-T", str(root), "-o", "SOURCE,FSTYPE,TARGET"], text=True
        ).split()
        require(len(fields) == 3 and fields[1] in {"nfs", "nfs4"}, "CPU2 NFS mount required")
        source, _, mount = fields
        expected = os.environ.get("TRAFFICFLOW_CPU2_MOUNT_SOURCE")
        if expected:
            require(source == expected, "CPU2 export changed")
        else:
            server = source.split(":", 1)[0]
            require(server.split(".")[0].lower() == "cpu2" or
                    socket.gethostbyname(server) == socket.gethostbyname("cpu2"),
                    "verify TRAFFICFLOW_CPU2_MOUNT_SOURCE with the operator")
        require(root.stat().st_dev == Path(mount).stat().st_dev, "CPU2 device mismatch")
    require(os.access(root, os.R_OK | os.X_OK), root)
    return root


def identifier(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, data):
    require(not path.is_symlink() and path == path.resolve(), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def record(path, body):
    atomic(path, (json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n").encode())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink() and path.resolve() == path, path)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def snapshot(source):
    source = Path(source)
    require(source.is_dir() and source == source.resolve(), source)
    result = {}
    def abort(exc):
        raise exc
    for folder, dirs, files in os.walk(source, onerror=abort):
        for name in dirs:
            require(not (Path(folder) / component(name)).is_symlink(), folder)
        for name in files:
            p = Path(folder) / component(name)
            require(not p.is_symlink(), p)
            require(p.is_file(), p)
            before = p.stat()
            digest = sha(p)
            after = p.stat()
            require((before.st_ino, before.st_size, before.st_mtime_ns) ==
                    (after.st_ino, after.st_size, after.st_mtime_ns), f"changed during read: {p}")
            result[p.relative_to(source).as_posix()] = dict(bytes=after.st_size, sha256=digest)
    require(result, f"empty archive: {source}")
    return result


def results_prefix(relative):
    parts = Path(relative).parts
    if parts[:3] == ("shrp2", "audits", "last_slot_reconstruction"):
        return Path("shrp2/training_results")
    if parts and parts[0] in dr.CITY_VERSIONS:
        require(parts[1:2] == ("training_results",) and parts[2:3] in
                (("datasets",), ("audits",)), relative)
        return Path(*parts[:2])
    return RESULTS


def receipt_path(relative):
    registry = results_prefix(relative) / "registry/experiment_delivery"
    return registry / "objects" / identifier(str(relative)) / "verified.json"


def archive(source, relative, identity):
    """Copy an entire immutable generation. The receipt is external to the payload."""
    root = cpu_root()
    dest = safe(root, relative)
    source = Path(source).absolute()
    require(not source.is_relative_to(dr.code_root()) and not dest.is_relative_to(dr.code_root()), source)
    require(source == dest or not (source.is_relative_to(dest) or dest.is_relative_to(source)), dest)
    require(os.access(root, os.W_OK), root)
    key = identifier(str(relative))
    prefix = results_prefix(relative)
    if prefix != RESULTS:
        city = prefix.parts[0]
        require(identity.get("city") == city and identity.get("revision") == dr.CITY_VERSIONS[city]
                and identity.get("physical_definition_version") == dr.city_physical(city), relative)
    registry = safe(root, receipt_path(relative).parent)
    marker = registry / "verified.json"
    with locked(registry / "archive.lock"):
        files = snapshot(source)
        details = dict(path=str(relative), identity=identity, files=files)
        if marker.exists():
            require(read(marker) == details, f"immutable archive conflict: {relative}")
        if not dest.exists():
            stage = safe(root, prefix / ".archive-staging" / key)
            stage.mkdir(parents=True, exist_ok=True)
            dest.parent.mkdir(parents=True, exist_ok=True)
            require(root.stat().st_dev == stage.stat().st_dev == dest.parent.stat().st_dev, dest)
            for name, entry in files.items():
                target = safe(stage, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.stat().st_size == entry["bytes"] and sha(target) == entry["sha256"]:
                    continue
                require(shutil.disk_usage(stage).free > entry["bytes"], "CPU2 space exhausted")
                with tempfile.NamedTemporaryFile(dir=registry, delete=False) as part:
                    with (source / name).open("rb") as src:
                        shutil.copyfileobj(src, part, 4 << 20)
                    part.flush()
                    os.fsync(part.fileno())
                os.replace(part.name, target)
            require(snapshot(stage) == files == snapshot(source), f"archive changed: {relative}")
            require(cpu_root() == root and not dest.exists(), dest)
            stage.rename(dest)
        require(dest.stat().st_dev == root.stat().st_dev and snapshot(dest) == files, f"conflict: {dest}")
        require(cpu_root() == root, "mount changed")
        if not marker.exists():
            record(marker, details)
        return dict(path=str(relative), files=len(files), bytes=sum(a["bytes"] for a in files.values()),
                    receipt=str(marker.relative_to(root)), sha256=sha(marker))


def verify(receipt):
    root = cpu_root()
    marker = safe(root, receipt["receipt"])
    require(marker == safe(root, receipt_path(receipt["path"])) and
            sha(marker) == receipt["sha256"], marker)
    details = read(marker)
    folder = safe(root, receipt["path"])
    if results_prefix(receipt["path"]) != RESULTS:
        require(receipt["files"] == len(details["files"]) and
                receipt["bytes"] == sum(x["bytes"] for x in details["files"].values()), marker)
    require(folder.stat().st_dev == root.stat().st_dev and details["path"] == receipt["path"] and
            snapshot(folder) == details["files"] and cpu_root() == root, folder)
    return folder


def scratch(module, batch=None, generation=None):
    module = component(module)
    batch = component(batch or os.environ.get("TRAFFICFLOW_BATCH_ID") or module)
    generation = component(generation or os.environ.get("TRAFFICFLOW_AUDIT_GENERATION") or "work")
    root = cpu_root()
    key = identifier(str(dr.code_root()))[:16]
    folder = safe(root, RESULTS / ".audit-work" / key / module / batch / generation)
    folder.mkdir(parents=True, exist_ok=True)
    require(folder.stat().st_dev == root.stat().st_dev, folder)
    return folder


def historical(batch, path, *, origin=None):
    """Pin selection to this branch's documented pre-cleanup snapshot."""
    text = (dr.code_root() / "analysis/AUDIT_REPORTS.md").read_text(encoding="utf-8")
    pin = re.search(r"对应 .(main|exp/[\w-]+). 的旧提交 .([0-9a-f]{40})", text)
    db = re.search(r"xuancheng26/training_results_3s/audits/git_history_cleanup/[\w-]+(?=.。)", text)
    require(pin and db, f"missing snapshot for {batch}: {path}")
    branch, revision = origin or pin.groups()
    require(re.fullmatch(r"main|exp/[\w-]+", branch) and re.fullmatch("[a-f0-9]{40}", revision)
            and str(path).startswith(str(batch)+"/"), (branch, revision, batch, path))
    root = cpu_root()
    index = safe(root, Path(db.group()) / "records/archive.sqlite")
    with contextlib.closing(sqlite3.connect(index.as_uri()+"?mode=ro&immutable=1", uri=True)) as conn:
        rows = conn.execute("SELECT location,bytes,sha256 FROM restore WHERE branch=? AND old_commit=? "
                            "AND batch=? AND path=?", (branch, revision, str(batch), str(path))).fetchall()
    require(len(rows) == 1, f"missing or ambiguous evidence {branch}@{revision} {batch}: {path}")
    location, size, digest = rows[0]
    source = safe(root, location)
    require(source.is_file() and source.stat().st_size == size and sha(source) == digest,
            f"bad archived evidence {batch}: {path}")
    return source


def evidence(path):
    """Resolve an exact old path, including the two later deliveries. Never search by date."""
    rel = Path(path)
    if rel.is_absolute():
        rel = rel.relative_to(dr.code_root())
    root = cpu_root()
    name = rel.as_posix()
    selected = os.environ.get("TRAFFICFLOW_EVIDENCE_MAP")
    if selected:
        # Explicit, per-file pins. Never infer a generation from directory order.
        pin = read(Path(selected)).get(name)
        if pin:
            folder = verify(pin)
            member = safe(folder, pin["member"])
            require(member.is_file() and pin["member"] in read(safe(root, pin["receipt"]))["files"], member)
            return member
    loo = "analysis/mstt_timee_loo_decoupled/report/20261221T193721_67f2d743/"
    signal = "analysis/mstt_observation_correction/report/cpu2/timee_signal_bounds_cpu2_v1/20261221T145745_afb5bdfd/"
    if name.startswith(loo):
        meta = safe(root, "analysis/mstt_timee_loo_decoupled/archive_meta/20261221T193721_67f2d743/receipt.json")
        receipt = read(meta)
        shards = safe(root, loo + "shards.json")
        require(receipt["status"] == "verified" and receipt["batch"] == Path(loo).name and
                sha(shards) == receipt["shards_sha256"], meta)
        if name == loo+"shards.json":
            return shards
        entry = read(shards)["files"].get(name[len(loo):])
        result = safe(root, name)
    elif name.startswith(signal):
        ledger = safe(root, RESULTS / "audits/git_history_cleanup/20261222T132711Z_report_transplant/signal-files.json")
        require(sha(ledger) == read(ledger.with_name("signal.json"))["lookup_sha256"], ledger)
        matches = [row for row in read(ledger) if row["path"] == name]
        require(len(matches) == 1, name)
        entry = matches[0]
        result = safe(root, entry["location"])
    else:
        text = (dr.code_root() / "analysis/AUDIT_REPORTS.md").read_text(encoding="utf-8")
        batches = [b for b in re.findall(r"^\| .([^|]+?). \| ", text, re.M) if name.startswith(b+"/")]
        require(batches, f"no historical batch for {name}")
        return historical(max(batches, key=len), name)
    require(entry and result.stat().st_size == entry["bytes"] and sha(result) == entry["sha256"], name)
    return result
