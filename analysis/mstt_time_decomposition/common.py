"""Shared paths and atomic writes for the time-decomposition audit."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

GROUPS = ("A", "B", "C", "D", "E")
FREQS = ("30min", "1h", "2h", "day")
STATE_NAMES = ("inflow", "outflow", "accumulation_start", "accumulation_end")


def marker(ops: Path, kind: str, group: str, frequency: str) -> Path:
    return Path(ops) / "audit" / "markers" / f"{kind}_{group}_{frequency}.json"


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def named_marker(ops: Path, name: str) -> Path:
    return Path(ops) / "audit" / "markers" / f"{name}.json"


def mark_named(ops: Path, name: str, payload: dict) -> None:
    """Atomically record one queue-level completion. Publish reads this file."""
    body = dict(payload)
    body["status"] = "completed"
    write_json(named_marker(ops, name), body)


def done(ops: Path, kind: str, group: str, frequency: str, payload: dict) -> None:
    body = dict(payload)
    body["status"] = "completed"
    write_json(marker(ops, kind, group, frequency), body)


def already(ops: Path, kind: str, group: str, frequency: str) -> bool:
    path = marker(ops, kind, group, frequency)
    if not path.is_file():
        return False
    try:
        return read_json(path).get("status") == "completed"
    except json.JSONDecodeError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha(tensor) -> str:
    import numpy as np

    array = tensor.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()
