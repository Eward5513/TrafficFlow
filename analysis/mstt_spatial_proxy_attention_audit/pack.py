"""Lossless delivery. The only commit-sized files are independently verified parts."""
from __future__ import annotations

import hashlib
import os
import shutil
import time
import zipfile
from pathlib import Path

from .protocol import FREQS, REPORT, atomic, read, require, sha, write

LIMIT = 89_000_000


def sources(base):
    for folder in ("arrays", "tables", "manifests", "receipts"):
        for path in sorted((base / folder).rglob("*")):
            if path.is_file() and not path.name.endswith(".partial"):
                require(not path.is_symlink(), path)
                yield path
    yield base / "coverage.json"


def seal(base):
    files = {str(f.relative_to(base)): sha(f) for f in sources(base)}
    write(base / "sealed.json", files)


def verify(base):
    from MSTT.run_contract import assess_run
    files = read(base / "sealed.json")
    require(files == {str(f.relative_to(base)): sha(f) for f in sources(base)}, "altered audit evidence")
    archive = read(base / "manifests/archive.json")
    final = Path(archive["official"])
    require(assess_run(final, run_id=archive["run_id"])["phase"] == "complete", "publication incomplete")
    for name, info in archive["files"].items():
        require(sha(final / name) == info["sha256"], f"archive changed: {name}")
    identity = read(base / "manifests/identity.json")
    for info in identity["models"].values():
        require(sha(Path(info["path"]) / "best_checkpoint.pt") == info["checkpoint"], "winner changed")
    for row in identity["rows"]:
        uid = row["uid"]
        hashes = read(base / f"receipts/{uid}.json")["files"]
        require(sha(base / f"cache/{uid}.npz") == hashes[f"cache/{uid}.npz"], uid)
    return read(base / "coverage.json")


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
    target = REPORT / name
    require(not target.exists(), f"refusing to overwrite {target}")
    items = [(p, Path(freq) / p.relative_to(root / freq)) for freq in FREQS for p in sources(root / freq)]
    items.extend((p, p.relative_to(generated)) for p in sorted(generated.rglob("*")) if p.is_file())
    needed = sum(p.stat().st_size for p, _ in items)
    require(shutil.disk_usage(REPORT.parents[1]).free >
            needed * 2 + 500_000_000, f"BLOCKED: {target} needs {needed} bytes plus Git space")
    staging = REPORT / f".{name}.{time.time_ns()}.partial"
    staging.mkdir(parents=True)
    records, formats = [], {}
    for path, rel in items:
        size = path.stat().st_size
        parts = []
        combined = hashlib.sha256()
        layout = schema(path)
        key = hashlib.sha256(str(layout).encode()).hexdigest()
        formats[key] = layout
        with path.open("rb") as stream:
            for index in range(max(1, (size+LIMIT-1)//LIMIT)):
                part = rel if size <= LIMIT else Path(f"{rel}.part{index:05d}")
                data = stream.read(LIMIT)
                dest = staging / part
                atomic(dest, lambda f: f.write(data))
                actual = dest.read_bytes()
                require(actual == data and len(actual) < 90_000_000, f"bad shard {part}")
                combined.update(actual)
                parts.append(dict(path=str(part), index=index, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        require(combined.hexdigest() == sha(path) and sum(p["size"] for p in parts) == size, str(rel))
        records.append(dict(path=str(rel), size=size, sha256=combined.hexdigest(), parts=parts, schema=key,
                            row_key=path.stem))
    write(staging / "ARTIFACT_MANIFEST.json", dict(files=records, schemas=formats, bytes=needed,
          rebuild="Concatenate parts as bytes by ascending index, then check original size and SHA256 before opening. "
                  "Use UID/name, keys and strata arrays with PLAN and manifests/identity.json."))
    require(all(p.stat().st_size < 90_000_000 for p in staging.rglob("*") if p.is_file()), "oversize blob")
    write(staging / "COMPLETE", dict(manifest=sha(staging / "ARTIFACT_MANIFEST.json"), files=len(records)))
    require(not target.exists(), "delivery collision")
    os.rename(staging, target)
