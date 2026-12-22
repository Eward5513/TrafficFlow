"""Stream CPU2 originals and retain the reader for legacy split files."""
import hashlib
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, read
from ..delivery import LIMIT


def verify_delivery(directory):
    receipt = directory/"delivery.json"
    check(not directory.is_symlink() and receipt.resolve() == receipt and receipt.is_file(), receipt)
    expected = {receipt}
    for name, entry in read(receipt)["files"].items():
        combined = hashlib.sha256()
        length = 0
        base = directory/name
        for part in entry.get("parts", [entry]):
            path = base.with_name(part["name"]) if "name" in part else base
            check(path not in expected and path.resolve() == path and path.is_relative_to(directory), path)
            expected.add(path)
            state = hashlib.sha256()
            size = path.stat().st_size
            check(size == part["bytes"] and ("parts" not in entry or size <= LIMIT), path)
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    state.update(chunk)
                    combined.update(chunk)
                    length += len(chunk)
            check(state.hexdigest() == part["sha256"], path)
        check(length == entry["bytes"] and combined.hexdigest() == entry["sha256"], base)
    check(expected == {p for p in directory.rglob("*") if p.is_file()}, "untracked delivery contents")
