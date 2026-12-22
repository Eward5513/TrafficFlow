#!/usr/bin/env python3
"""Audit the four finished independent speed/count auxiliary-gate runs.

One process per frequency, and each frequency scans training days with a
process pool. The script only reads the data disk. Tables land in this
directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
EXTRACT = PROJECT / "analysis" / "mstt_level4_diagnostics_20261202" / "extract_level4.py"
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment_archive import scratch
OUT = scratch("mstt_independent_gate_diagnostics_20261203")
EXPERIMENT = "state_aux_gate_independent_mlp_d128_projected_all"
RUNS = (
    ("30min", "20261202T204743_fa540a72"),
    ("1h", "20261202T204745_bf462428"),
    ("2h", "20261202T204746_9314d6a8"),
    ("day", "20261202T204747_745c5e04"),
)
PERIODS = tuple(period for period, _run_id in RUNS)


def _concat_csv(paths: list[Path], destination: Path) -> None:
    rows: list[dict[str, str]] = []
    fields: list[str] = []
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for name in reader.fieldnames or []:
                if name not in fields:
                    fields.append(name)
            rows.extend(reader)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parts = OUT / "_parts"
    parts.mkdir(parents=True, exist_ok=True)
    runs = ",".join(f"{period}={run_id}" for period, run_id in RUNS)
    day_workers = os.environ.get("MSTT_AUDIT_DAY_WORKERS", "16")
    processes = []
    for period, _run_id in RUNS:
        part = parts / period
        part.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["MSTT_AUDIT_EXPERIMENT"] = EXPERIMENT
        env["MSTT_AUDIT_RUNS"] = runs
        env["MSTT_AUDIT_ONLY"] = period
        env["MSTT_AUDIT_OUT"] = str(part)
        env["MSTT_AUDIT_DAY_WORKERS"] = day_workers
        env["MSTT_AUDIT_TRAIN_SEED"] = "42"
        env["MSTT_AUDIT_GATE"] = "independent"
        env["PYTHONUNBUFFERED"] = "1"
        log = part / "extract.log"
        handle = log.open("w", encoding="utf-8")
        process = subprocess.Popen(
            [sys.executable, str(EXTRACT)],
            cwd=str(PROJECT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        processes.append((period, process, handle, log))
        print(f"[start] {period} pid={process.pid} workers={day_workers}", flush=True)
    failed = []
    for period, process, handle, log in processes:
        code = process.wait()
        handle.close()
        print(f"[done] {period} exit={code} log={log}", flush=True)
        if code != 0:
            failed.append(period)
    names = [
        "coverage_audit.csv",
        "qc_checks.csv",
        "input_scale_audit.csv",
        "gradient_health.csv",
        "parameter_dynamics.csv",
        "module_dynamics.csv",
        "channel_variance_summary.csv",
        "channel_variance_values.csv",
        "activation_and_gate_diagnostics.csv",
        "attention_diagnostics.csv",
        "task_gradient_cosines.csv",
        "conservation_projection_diagnostics.csv",
        "full_prediction_associations.csv",
        "probe_replay_associations.csv",
    ]
    for name in names:
        _concat_csv([parts / period / name for period in PERIODS], OUT / name)
    identities = []
    headlines = {"runs": {}}
    evidence = []
    for period in PERIODS:
        identity_path = parts / period / "run_identity.json"
        if identity_path.is_file():
            identities.extend(json.loads(identity_path.read_text(encoding="utf-8")))
        headline_path = parts / period / "headline_numbers.json"
        if headline_path.is_file():
            headlines["runs"].update(json.loads(headline_path.read_text(encoding="utf-8")).get("runs") or {})
        evidence_path = parts / period / "evidence_index.csv"
        if evidence_path.is_file():
            with evidence_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    if row.get("topic") == "official_test":
                        evidence.append(row)
    (OUT / "run_identity.json").write_text(json.dumps(identities, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "headline_numbers.json").write_text(json.dumps(headlines, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if evidence:
        fields = list(evidence[0])
        with (OUT / "evidence_index.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(evidence)
    schema = parts / PERIODS[0] / "tensor_flow_schema.csv"
    if schema.is_file():
        (OUT / "tensor_flow_schema.csv").write_text(schema.read_text(encoding="utf-8"), encoding="utf-8")
    checksum_rows = []
    for path in sorted(OUT.iterdir()):
        if not path.is_file() or path.name in {"checksums.csv", "run_audit.py"} or path.suffix == ".md":
            continue
        checksum_rows.append({
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    with (OUT / "checksums.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "bytes", "sha256"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(checksum_rows)
    print(json.dumps({"failed_periods": failed, "output": str(OUT)}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
