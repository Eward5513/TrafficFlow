"""One verified worker per source or preparation frequency."""
import json
import os
import sys
import tempfile
import time

from analysis.mstt_temporal_mix_e_stage2_audit.worker import execute
from . import Study


if __name__ == "__main__":
    tempfile.tempdir = os.environ["TMPDIR"]
    batch, stage, key, fingerprint, refs = sys.argv[1:]
    study = Study(batch).load()
    if stage == "prepare":
        from analysis.mstt_temporal_mix_e_stage2_audit.common import digest, read, sha
        traffic = study.cache / "traffic.npz"
        if traffic.exists():
            current = sha(traffic)
            for path in (study.cache/"prepare").glob("*/done.json"):
                try:
                    saved = read(path)
                    if (saved["summary_sha256"] == digest(saved["summary"])
                            and saved["summary"]["traffic_sha256"] == current):
                        break
                except (KeyError, OSError, TypeError, ValueError):
                    continue
            else:
                traffic.rename(study.root/f"invalid-traffic-{time.time_ns()}.npz")
    path = study.shard(stage, key)
    if path.exists() and stage != "gpu":
        # A failed or corrupt shard must not contribute stale files to a later inventory.
        path.rename(study.root / f"invalid-{stage}-{time.time_ns()}")
    sys.exit(execute(study, stage, key, fingerprint, json.loads(refs)))
