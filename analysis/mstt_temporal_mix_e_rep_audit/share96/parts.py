"""Hash-bound receipts. A failed or interrupted calculation has no readable output."""
import os
import time

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write


def inventory(folder):
    files = {}
    for p in sorted(folder.rglob("*")):
        check(not p.is_symlink(), p)
        if p.is_file() and p != folder/"done.json":
            files[str(p.relative_to(folder))] = sha(p)
    return files


def verify(folder, signature, *, full=True):
    done = read(folder/"done.json")
    check(done["signature"] == signature and done["qc"] and done["checksum"] == digest(
        {k: v for k, v in done.items() if k != "checksum"}), f"invalid receipt {folder}")
    if full:
        check(done["files"] == inventory(folder), f"inventory changed {folder}")
    return done


def seal(folder, signature, result):
    rec = dict(signature=signature, files=inventory(folder), result=result, qc=True)
    write(folder/"done.json", dict(rec, checksum=digest(rec)))
    return verify(folder, signature)


def block(study, folder, identity, calculate):
    from .runtime import persist
    sig = digest([study.signature, identity])
    if not (folder/"done.json").exists():
        if folder.exists():
            destination = study.root/"interrupted"/str(time.time_ns())
            destination.parent.mkdir(exist_ok=True)
            folder.rename(destination)
        folder.mkdir(parents=True)
        result = calculate(folder)
        seal(folder, sig, result)
    result = verify(folder, sig)["result"]
    persist(study.progress, dict(block=identity, checked=time.time(), pid=os.getpid()))
    return result
