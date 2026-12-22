"""Build an unsplit manifest on CPU2 and publish only the analysis and index."""
import csv
import gzip
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, read, sha, write, finish_report
from experiment_archive import snapshot, verify

LIMIT = 90_000_000  # Only used to check historical split formats.


def deliver(study, out):
    index = {}
    csv.field_size_limit(LIMIT)
    for path in sorted(out.rglob("*")):
        if not path.is_file() or not path.name.endswith((".csv", ".csv.gz")):
            continue
        name = str(path.relative_to(out))
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            index[name] = dict(columns=next(reader), rows=sum(1 for _ in reader), sha256=sha(path))
    write(out/"tables/index.json", dict(encoding="UTF-8", missing="empty / NA", files=index))
    coverage = read(out/"coverage.json")
    check(coverage["batch"] == study.name, "report batch mismatch")
    complete = coverage.get("overall_complete", coverage.get("complete", False))
    # Capture raw stage receipts before computing the immutable delivery inventory.
    def manifest():
        check(not (out/"delivery.json").exists(), "sealed generation")
        write(out/"delivery.json", dict(batch=study.name, generation=out.name, files=snapshot(out)))
    item = finish_report(study, out, "完整" if complete else "部分或阻断结果，详见覆盖范围", finalize=manifest)
    folder = verify(item["archive"])
    inventory = snapshot(folder)
    del inventory["delivery.json"]
    check(read(folder/"delivery.json")["files"] == inventory, "original file inventory")
    return item
