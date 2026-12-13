"""Stream original audit files from CPU2, verify a staged checkout tree and swap reports."""
import csv
import gzip
import hashlib
import os
import shutil
import time

from data_root import code_root
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, read, sha, write

LIMIT = 90_000_000


def export(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = source.stat().st_size
    entry = dict(bytes=total, sha256=sha(source))
    if total <= LIMIT:
        shutil.copyfile(source, dest)
        check(sha(dest) == entry["sha256"], dest)
        return entry
    parts = []
    with source.open("rb") as stream:
        while chunk := stream.read(LIMIT):
            part = dest.with_name(dest.name+f".part{len(parts)+1:05}")
            check(not part.exists(), part)
            part.write_bytes(chunk)
            parts.append(dict(name=part.name, bytes=len(chunk), sha256=sha(part)))
    combined = hashlib.sha256()
    for part in parts:
        with (dest.parent / part["name"]).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024**2), b""):
                combined.update(chunk)
    check(sum(p["bytes"] for p in parts) == total and combined.hexdigest() == entry["sha256"], dest)
    return dict(entry, parts=parts)


def deliver(study, out):
    files = sorted(p for p in out.rglob("*") if p.is_file())
    parent = study.report.parent
    check(parent.resolve() == parent and parent.is_relative_to(code_root()), parent)
    parent.mkdir(parents=True, exist_ok=True)
    stats = os.statvfs(parent)
    size = sum(p.stat().st_size for p in files)
    check(stats.f_bavail*stats.f_frsize > size + 2**30 and stats.f_favail > len(files)*2+500, "checkout capacity")
    stage = parent / f".{study.name}-{time.time_ns()}"
    manifest = {}
    index = {}
    csv.field_size_limit(LIMIT)
    for path in files:
        name = str(path.relative_to(out))
        manifest[name] = export(path, stage/name)
        if name.endswith((".csv", ".csv.gz")):
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8", newline="") as stream:
                reader = csv.reader(stream)
                index[name] = dict(columns=next(reader), rows=sum(1 for _ in reader), sha256=manifest[name]["sha256"])
    write(stage/"tables/index.json", dict(encoding="UTF-8", missing="empty / NA", files=index))
    manifest["tables/index.json"] = dict(sha256=sha(stage/"tables/index.json"),
                                         bytes=(stage/"tables/index.json").stat().st_size)
    write(stage/"delivery.json", dict(files=manifest, maximum_part_bytes=LIMIT,
          reconstruction="Concatenate parts by listed order in the original directory. Verify size and SHA-256."))
    check(all(p.stat().st_size <= LIMIT for p in stage.rglob("*") if p.is_file()), "oversize delivery")
    previous = parent / f".previous-{time.time_ns()}"
    if study.report.exists():
        from . import BATCH
        check(not study.report.is_symlink() and read(study.report/"coverage.json")["batch"] == BATCH,
              "unrelated report")
        previous_files = read(study.report/"delivery.json")["files"]
        expected = {}
        for name, info in previous_files.items():
            if "parts" in info:
                for part in info["parts"]:
                    expected[(study.report/name).with_name(part["name"])] = part["sha256"]
            else:
                expected[study.report/name] = info["sha256"]
        actual = {p: sha(p) for p in study.report.rglob("*") if p.is_file() and p != study.report/"delivery.json"}
        check(actual == expected, "previous report contains modified or unrelated files")
        study.report.rename(previous)
    try:
        stage.rename(study.report)
    except BaseException:
        if previous.exists():
            previous.rename(study.report)
        raise
    if previous.exists():
        preserve(study, previous)


def preserve(study, previous):
    folder = study.root/"previous_reports"
    folder.mkdir(exist_ok=True)
    shutil.move(str(previous), str(folder/previous.name))
