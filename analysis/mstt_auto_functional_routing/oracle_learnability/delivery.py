"""Keep originals on CPU2. Stage a verified, lossless tree before the final rename."""
import hashlib
from pathlib import Path
from experiment_archive import safe, verify
from experiment_delivery import handoff

from .protocol import read, require, sha, write

PART = 89_999_999


def verify_archive(folder, entries):
    names = {"artifact_manifest.json"}
    for record in entries:
        h = hashlib.sha256()
        total = 0
        for item in record.get("parts", [record]):
            file = safe(folder, item["path"])
            require(item["path"] not in names, "duplicate archive member")
            names.add(item["path"])
            require(file.stat().st_size == item["bytes"] and sha(file) == item["sha256"], file)
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    total += len(block)
                    h.update(block)
        require(total == record["bytes"] and h.hexdigest() == record["sha256"], record["path"])
    require((folder/"artifact_manifest.json").is_file() and
            {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} == names, "archive inventory")


def deliver(source, destination):
    manifest = read(source/"artifact_manifest.json")
    verify_archive(source, manifest["files"])
    generation = str(manifest.get("generation") or destination.name)
    batch = str(manifest.get("batch") or next((p for p in destination.parts if p.startswith("timee_")), destination.parent.name))
    item = handoff(source, destination, generation=generation, batch=batch,
                   scope=str(manifest.get("status") or "科学验收见 QC"))
    folder = verify(item["archive"])
    verify_archive(folder, read(folder/"artifact_manifest.json")["files"])
    return folder
