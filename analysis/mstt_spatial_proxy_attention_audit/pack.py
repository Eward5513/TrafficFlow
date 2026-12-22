"""Lossless delivery. The only commit-sized files are independently verified parts."""
from __future__ import annotations

import hashlib
import os
import shutil
import time
import zipfile
from pathlib import Path

from .protocol import FREQS, REPORT, atomic, freeze, match_files, read, require, sha, write

from experiment_archive import scratch


def sources(base):
    for folder in ("arrays", "tables", "manifests", "receipts"):
        for path in sorted((base / folder).rglob("*")):
            if path.is_file() and not path.name.endswith(".partial"):
                require(not path.is_symlink(), path)
                yield path
    yield base / "coverage.json"


def seal(base):
    from .acceptance import coverage

    require(not (base / "sealed.json").exists(), f"{base} already sealed")
    freeze(base / "coverage.json", coverage(base))
    files = {str(f.relative_to(base)): sha(f) for f in sources(base)}
    freeze(base / "sealed.json", files)


def verify(base):
    from .acceptance import coverage

    files = read(base / "sealed.json")
    match_files(base, files, {str(f.relative_to(base)): sha(f) for f in sources(base)})
    actual = coverage(base)
    match_files(base / "coverage.json", read(base / "coverage.json"), actual)
    return actual


def schema(path):
    if path.suffix != ".npz":
        return {}
    import numpy as np
    result = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as f:
                version = np.lib.format.read_magic(f)
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = reader(f)
                result[name[:-4]] = [shape, str(dtype)]
    return result


def pack(root, generated, name):
    target = scratch("mstt_spatial_proxy_attention_audit", name) / generated.name
    require(not target.exists(), f"refusing to overwrite {target}")
    items = []
    sealed = {}
    for freq in FREQS:
        base = root / freq
        files = read(base / "sealed.json")
        require({str(p.relative_to(base)) for p in sources(base)} == set(files), f"{base} sealed set changed")
        for path in sources(base):
            rel = path.relative_to(base)
            items.append((path, Path(freq) / rel))
            sealed[path] = files[str(rel)]
        items.append((base / "sealed.json", Path(freq) / "sealed.json"))
    items.extend((p, p.relative_to(generated)) for p in sorted(generated.rglob("*")) if p.is_file())
    needed = sum(p.stat().st_size for p, _ in items)
    require(shutil.disk_usage(target.parent).free >
            needed + 500_000_000, f"BLOCKED: {target} needs {needed} bytes on CPU2")
    staging = target.parent / f".{name}.{time.time_ns()}.partial"
    staging.mkdir(parents=True)
    records, formats = [], {}
    for path, rel in items:
        size = path.stat().st_size
        layout = schema(path)
        key = hashlib.sha256(str(layout).encode()).hexdigest()
        formats[key] = layout
        dest = staging / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        digest = sha(dest)
        require(digest == sha(path) and dest.stat().st_size == size, str(rel))
        if path in sealed:
            require(digest == sealed[path], f"{path} changed after verification")
        parts = [dict(path=str(rel), index=0, size=size, sha256=digest)]
        records.append(dict(path=str(rel), size=size, sha256=digest, parts=parts, schema=key, row_key=path.stem))
    write(staging / "ARTIFACT_MANIFEST.json", dict(files=records, schemas=formats, bytes=needed,
          rebuild="Unsplit files. Verify size and SHA256 against PLAN and the sealed manifests."))
    write(staging / "COMPLETE", dict(manifest=sha(staging / "ARTIFACT_MANIFEST.json"), files=len(records)))
    require(not target.exists(), "delivery collision")
    os.rename(staging, target)
    return target
