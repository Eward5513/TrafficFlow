"""Keep originals on CPU2. Stage a verified, lossless tree before the final rename."""
import hashlib
from pathlib import Path
import shutil
from uuid import uuid4

from .protocol import read, require, sha, write

PART = 89_999_999


def verify_archive(folder, entries):
    names = {"artifact_manifest.json"}
    for record in entries:
        h = hashlib.sha256()
        total = 0
        for item in record.get("parts", [record]):
            file = folder / item["path"]
            names.add(item["path"])
            require(file.stat().st_size == item["bytes"] <= PART and sha(file) == item["sha256"], file)
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    total += len(block)
                    h.update(block)
        require(total == record["bytes"] and h.hexdigest() == record["sha256"], record["path"])
    require((folder/"artifact_manifest.json").stat().st_size <= PART and
            {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} == names, "archive inventory")


def deliver(source, destination):
    manifest = read(source/"artifact_manifest.json")
    if destination.exists():
        previous = read(destination/"artifact_manifest.json")
        originals = [{k: v for k, v in entry.items() if k != "parts"} for entry in previous["files"]]
        require(dict(previous, files=originals) == manifest, f"archive occupied or changed {destination}")
        verify_archive(destination, previous["files"])
        return
    total = sum(v["bytes"] for v in manifest["files"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(destination.parent).free > total*2+(1 << 30), "checkout space")
    stage = destination.with_name("."+destination.name+"-"+uuid4().hex)
    stage.mkdir()
    for entry in manifest["files"]:
        path = Path(entry["path"])
        require(not path.is_absolute() and ".." not in path.parts, path)
        dst = stage/path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if entry["bytes"] <= PART:
            shutil.copyfile(source/path, dst)
            continue
        parts = entry["parts"] = []
        with (source/path).open("rb") as file:
            while chunk := file.read(PART):
                piece = dst.with_name(dst.name+f".part{len(parts):04d}")
                piece.write_bytes(chunk)
                parts.append(dict(path=str(piece.relative_to(stage)), bytes=len(chunk), sha256=sha(piece)))
    write(stage/"artifact_manifest.json", manifest)
    verify_archive(stage, manifest["files"])
    stage.rename(destination)
