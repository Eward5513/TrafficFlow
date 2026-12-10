"""Short subprocess checks for the three CPU audit batches.

The synthetic child stays on the standard library. Importing the audit module,
which imports Torch, happens only when this file is the test runner.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def _append_event(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _wait_peers(directory: Path, peers: int) -> bool:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if len(list(directory.glob("*.ready"))) >= peers:
            return True
        time.sleep(0.01)
    return False


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _synthetic(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--frequency", required=True)
    parser.add_argument("--ops", required=True)
    parser.add_argument("--intra-threads", required=True, type=int)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--arrived", required=True)
    parser.add_argument("--peers", required=True, type=int)
    parser.add_argument("--fail", action="store_true")
    args = parser.parse_args(argv)
    events = Path(args.events)
    _append_event(events, {
        "stage": args.stage,
        "key": args.key,
        "event": "arrive",
        "pid": os.getpid(),
    })
    arrived = Path(args.arrived)
    arrived.mkdir(parents=True, exist_ok=True)
    (arrived / f"{args.group}_{args.frequency}.ready").write_text(str(os.getpid()), encoding="utf-8")
    if args.fail:
        return 3
    if not _wait_peers(arrived, args.peers):
        return 4
    _append_event(events, {
        "stage": args.stage,
        "key": args.key,
        "event": "finish",
        "pid": os.getpid(),
    })
    destination = Path(args.ops) / "audit" / args.stage / f"{args.group}_{args.frequency}.json"
    _write_json(destination, {"key": args.key, "stage": args.stage, "pid": os.getpid()})
    _write_json(Path(args.receipt), {
        "stage": args.stage,
        "key": args.key,
        "group": args.group,
        "frequency": args.frequency,
        "pid": os.getpid(),
        "torch_intra_threads": args.intra_threads,
        "torch_interop_threads": 1,
    })
    return 0


def _records() -> list[dict]:
    return [
        {"key": "A|30min", "group": "A", "frequency": "30min"},
        {"key": "B|1h", "group": "B", "frequency": "1h"},
    ]


def _builder(events: Path, arrived: Path, *, peers: int, fail_key: str | None):
    def build(stage, record, ops, intra_threads, task_path, receipt_path) -> list[str]:
        del task_path
        argv = [
            sys.executable,
            "-u",
            "-m",
            "analysis.mstt_time_decomposition.test_cpu_batch",
            "--synthetic",
            "--stage",
            str(stage),
            "--key",
            str(record["key"]),
            "--group",
            str(record["group"]),
            "--frequency",
            str(record["frequency"]),
            "--ops",
            str(ops),
            "--intra-threads",
            str(intra_threads),
            "--receipt",
            str(receipt_path),
            "--events",
            str(events),
            "--arrived",
            str(arrived / str(stage)),
            "--peers",
            str(peers),
        ]
        if fail_key is not None and record["key"] == fail_key and stage == "light":
            argv.append("--fail")
        return argv

    return build


def _event_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _assert_batch_order(rows: list[dict], stages: list[str]) -> None:
    def indexes(stage: str, event: str) -> list[int]:
        return [i for i, row in enumerate(rows) if row.get("stage") == stage and row.get("event") == event]

    previous_finish = -1
    for stage in stages:
        arrives = indexes(stage, "arrive")
        finishes = indexes(stage, "finish")
        if len(arrives) != 2 or len(finishes) != 2:
            raise AssertionError(f"{stage} events are {arrives} {finishes}")
        if max(arrives) >= min(finishes):
            raise AssertionError(f"{stage} did not overlap: {rows}")
        if min(arrives) <= previous_finish:
            raise AssertionError(f"{stage} started before the previous batch finished: {rows}")
        previous_finish = max(finishes)
    reports = [i for i, row in enumerate(rows) if row.get("event") == "report"]
    if reports != [len(rows) - 1] or reports[0] <= previous_finish:
        raise AssertionError(f"report is not last: {rows}")


def test_formal_shape(cpu) -> None:
    import inspect

    pools = cpu.STAGE_POOLS
    if [pools[name]["tasks"] for name in ("light", "decompose", "deep")] != [24, 24, 8]:
        raise AssertionError(pools)
    if [pools[name]["workers"] for name in ("light", "decompose", "deep")] != [24, 24, 8]:
        raise AssertionError(pools)
    if [pools[name]["intra_threads"] for name in ("light", "decompose", "deep")] != [5, 5, 15]:
        raise AssertionError(pools)
    if {spec["intra_threads"] for spec in pools.values()} != {5, 15}:
        raise AssertionError(pools)
    for function in (cpu.run_batch, cpu.run_formal_stage, cpu._require_formal_coverage):
        if "120" in inspect.getsource(function):
            raise AssertionError(function.__name__)
    light = []
    for group in ("A", "B", "C", "D", "E", "Control"):
        for frequency in ("30min", "1h", "2h", "day"):
            light.append({"key": f"{group}|{frequency}", "group": group, "frequency": frequency})
    cpu._require_formal_coverage("light", light)
    cpu._require_formal_coverage("decompose", list(light))
    deep = [row for row in light if row["group"] in {"C", "E"}]
    cpu._require_formal_coverage("deep", deep)
    try:
        cpu._require_formal_coverage("light", light + [dict(light[0])])
    except cpu.AuditStop as exc:
        if "duplicate" not in exc.detail:
            raise AssertionError(exc.detail) from exc
    else:
        raise AssertionError("duplicate keys were accepted")
    argv = cpu.default_worker_argv(
        "light", light[0], Path("/tmp/ops"), 5, Path("/tmp/task.json"), Path("/tmp/receipt.json"),
    )
    if argv[:4] != [sys.executable, "-u", "-m", "analysis.mstt_time_decomposition.cpu_audit_worker"]:
        raise AssertionError(argv)


def test_audit_id(cpu) -> None:
    for bad in ("", ".", "..", "a/b", "a\\b", ".hidden", " has space"):
        try:
            cpu.validate_audit_id(bad)
        except cpu.AuditStop:
            continue
        raise AssertionError(bad)
    if cpu.validate_audit_id("cpu2-time-decomposition-20261210-01") != "cpu2-time-decomposition-20261210-01":
        raise AssertionError("ordinary audit id was rejected")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        taken = root / "analysis" / "mstt_time_decomposition" / "report" / "cpu2" / "cpu2-time-decomposition-20261210-01"
        taken.mkdir(parents=True)
        fresh = cpu.fresh_audit_id(root, today="20261210")
        if fresh != "cpu2-time-decomposition-20261210-02":
            raise AssertionError(fresh)
        dest = cpu.audit_directory(fresh, root=root)
        if dest != root / "analysis" / "mstt_time_decomposition" / "report" / "cpu2" / fresh:
            raise AssertionError(dest)


def test_leftover_report(cpu) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ops = cpu.audit_directory("kept-id", root=root)
        ops.mkdir(parents=True)
        (ops / "REPORT.md").write_text("# 旧报告\n", encoding="utf-8")
        if cpu.round_is_complete(ops) or cpu._receipt_body(ops) is not None:
            raise AssertionError("a leftover report was treated as success")


def test_duplicate_does_not_launch(cpu) -> None:
    called = []

    def builder(*args):
        called.append(args)
        return ["false"]

    records = [
        {"key": "A|30min", "group": "A", "frequency": "30min"},
        {"key": "A|30min", "group": "A", "frequency": "30min"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        try:
            cpu.run_batch(
                "light",
                records,
                Path(tmp) / "ops",
                intra_threads=5,
                work_root=Path(tmp) / "work",
                argv_builder=builder,
            )
        except cpu.AuditStop as exc:
            if "duplicate" not in exc.detail:
                raise AssertionError(exc.detail) from exc
        else:
            raise AssertionError("duplicate keys launched a batch")
        if called:
            raise AssertionError(called)


def test_failure_stops(cpu) -> None:
    records = _records()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "code"
        ops = cpu.audit_directory("fail-test", root=root)
        events = Path(tmp) / "events.jsonl"
        calls = []
        base = _builder(events, Path(tmp) / "arrived", peers=1, fail_key="B|1h")

        def builder(stage, record, ops_path, intra_threads, task_path, receipt_path):
            calls.append(stage)
            return base(stage, record, ops_path, intra_threads, task_path, receipt_path)

        plans = [
            {"stage": "light", "intra_threads": 5, "records": records},
            {"stage": "decompose", "intra_threads": 5, "records": records},
        ]

        def forbid_finalize(_assignments) -> None:
            raise AssertionError("finalize ran after a failure")

        try:
            cpu.drive_batches(
                plans,
                ops,
                work_root=Path(tmp) / "work",
                argv_builder=builder,
                finalize=forbid_finalize,
            )
        except cpu.AuditStop as exc:
            cpu.record_failure(ops, exc, audit_id=ops.name)
            failure = exc
        else:
            raise AssertionError("the failing task did not stop the driver")
        if calls != ["light", "light"]:
            raise AssertionError(calls)
        body = json.loads((ops / "audit" / "failure.json").read_text(encoding="utf-8"))
        if body.get("key") != "B|1h":
            raise AssertionError(body)
        if not Path(str(body.get("path") or "")).is_file():
            raise AssertionError(body)
        outcomes = {row["key"]: row for row in body.get("outcomes") or []}
        if set(outcomes) != {"A|30min", "B|1h"}:
            raise AssertionError(outcomes)
        if outcomes["B|1h"]["exit_code"] == 0 or outcomes["A|30min"]["exit_code"] != 0:
            raise AssertionError(outcomes)
        if failure.key != "B|1h":
            raise AssertionError(failure)
        if (ops / "audit" / "success.json").exists() or cpu.round_is_complete(ops):
            raise AssertionError("failure wrote a success receipt")
        if (ops / "audit" / "decompose").exists():
            raise AssertionError("the next batch wrote output")


def test_three_batches(cpu) -> None:
    records = _records()
    stages = ["light", "decompose", "deep"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "code"
        ops = cpu.audit_directory("batch-test", root=root)
        events = Path(tmp) / "events.jsonl"
        builder = _builder(events, Path(tmp) / "arrived", peers=2, fail_key=None)

        def finalize(assignments) -> None:
            if len(assignments) != 6:
                raise AssertionError(len(assignments))
            _append_event(events, {"event": "report", "stage": "report"})
            (ops / "REPORT.md").write_text("# 合成报告\n\n两条任务各自落盘。\n", encoding="utf-8")
            (ops / "selection.json").write_text("{}\n", encoding="utf-8")
            cpu.seal_round(ops, audit_id=ops.name, root=root, code_head="test")

        plans = [
            {"stage": "light", "intra_threads": 5, "records": records},
            {"stage": "decompose", "intra_threads": 5, "records": records},
            {"stage": "deep", "intra_threads": 15, "records": records},
        ]
        assignments = cpu.drive_batches(
            plans,
            ops,
            work_root=Path(tmp) / "work",
            argv_builder=builder,
            finalize=finalize,
        )
        if [row["stage"] for row in assignments] != ["light", "light", "decompose", "decompose", "deep", "deep"]:
            raise AssertionError(assignments)
        by_stage: dict[str, list[dict]] = {}
        for row in assignments:
            by_stage.setdefault(row["stage"], []).append(row)
        for stage, rows in by_stage.items():
            expected = 15 if stage == "deep" else 5
            pids = [row["pid"] for row in rows]
            if len(pids) != 2 or len(set(pids)) != 2 or os.getpid() in pids:
                raise AssertionError(rows)
            if any(row["exit_code"] != 0 or row["torch_intra_threads"] != expected or row["torch_interop_threads"] != 1 for row in rows):
                raise AssertionError(rows)
        for stage in stages:
            seen = set()
            for record in records:
                path = ops / "audit" / stage / f"{record['group']}_{record['frequency']}.json"
                body = json.loads(path.read_text(encoding="utf-8"))
                if body.get("key") != record["key"] or body.get("stage") != stage:
                    raise AssertionError(body)
                seen.add(body["key"])
            if seen != {record["key"] for record in records}:
                raise AssertionError(seen)
        rows = _event_rows(events)
        _assert_batch_order(rows, stages)
        if not cpu.round_is_complete(ops):
            raise AssertionError("round was not sealed")
        manifest = json.loads((ops / "COMMIT_MANIFEST.json").read_text(encoding="utf-8"))
        if manifest["file_count"] != len(manifest["files"]) or manifest["file_count"] < 1:
            raise AssertionError(manifest)
        report_row = [row for row in manifest["files"] if row["round_path"] == "REPORT.md"]
        if len(report_row) != 1 or report_row[0]["stage"] != "report":
            raise AssertionError(manifest)
        prefix = "analysis/mstt_time_decomposition/report/cpu2/batch-test/"
        for row in manifest["files"]:
            if not str(row["path"]).startswith(prefix) or not row.get("stage"):
                raise AssertionError(row)
            path = root / row["path"]
            if not path.is_file() or path.stat().st_size != row["bytes"]:
                raise AssertionError(row)
            if "failure.json" in row["round_path"] or row["round_path"] == "audit/success.json":
                raise AssertionError(row)
        receipt = json.loads((ops / "audit" / "success.json").read_text(encoding="utf-8"))
        if receipt.get("status") != "passed" or receipt.get("file_count") != manifest["file_count"]:
            raise AssertionError(receipt)
        if (ops / "audit" / "failure.json").exists():
            raise AssertionError("success left a failure record")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--synthetic":
        return _synthetic(argv[1:])
    from analysis.mstt_time_decomposition import cpu_audit

    test_formal_shape(cpu_audit)
    test_audit_id(cpu_audit)
    test_leftover_report(cpu_audit)
    test_duplicate_does_not_launch(cpu_audit)
    test_failure_stops(cpu_audit)
    test_three_batches(cpu_audit)
    print("cpu batch checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
