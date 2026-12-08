"""Per-seed prediction archives for chunked evaluation.

The optional ``{split}_predictions.npz`` is separate from the per-seed files
full monitoring reads. A capture is installed only when its sidecar names the
run, checkpoint, split and seed. An empty array dict must not become an archive.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np

ARCHIVE_PROTOCOL = "chunked_monitor_v1"
REQUIRED_FIELDS = (
    "pred_raw",
    "y_raw",
    "sample_index",
    "day_index",
    "window_start_slot",
    "target_slot",
)
PROJECTED_FIELDS = ("raw_pred_physical", "correction_weights", "y_pred_normalized")


class ArchiveError(RuntimeError):
    """A seed archive is missing, empty, or belongs to another checkpoint."""


def capture_path(root: Path, role: str, checkpoint_sha: str, split: str, seed: int) -> Path:
    return Path(root) / role / checkpoint_sha / split / f"seed_{int(seed)}" / f"{split}.npz"


def write_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    np.savez(temporary, **{key: np.asarray(value) for key, value in arrays.items()})
    os.replace(temporary, path)


def write_identity(path: Path, identity: Mapping) -> None:
    sidecar = Path(path).with_suffix(".identity.json")
    temporary = sidecar.with_name(f"{sidecar.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(identity), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, sidecar)


def _copy_replace(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    with Path(source).open("rb") as incoming, temporary.open("wb") as outgoing:
        while True:
            chunk = incoming.read(1 << 20)
            if not chunk:
                break
            outgoing.write(chunk)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    os.replace(temporary, destination)


def install_capture(source: Path, destination: Path, *, seed: int, checkpoint_sha: str, split: str) -> None:
    """Install one seed archive. The sidecar must name this checkpoint and seed."""
    source = Path(source)
    identity_path = source.with_suffix(".identity.json")
    if not source.is_file() or source.stat().st_size == 0:
        raise ArchiveError(f"{split} seed {seed} capture is missing or empty: {source}")
    if not identity_path.is_file():
        raise ArchiveError(f"{split} seed {seed} capture has no checkpoint identity: {source}")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if str(identity.get("checkpoint_sha256")) != str(checkpoint_sha):
        raise ArchiveError(
            f"{split} seed {seed} capture belongs to checkpoint {identity.get('checkpoint_sha256')}, not {checkpoint_sha}"
        )
    if int(identity.get("seed")) != int(seed) or str(identity.get("split")) != str(split):
        raise ArchiveError(f"{split} seed {seed} capture identity is {identity.get('split')} seed {identity.get('seed')}")
    verify_npz(source, seed=seed, count=int(identity["sample_count"]))
    _copy_replace(source, destination)
    _copy_replace(identity_path, Path(destination).with_suffix(".identity.json"))


def verify_npz(path: Path, *, seed: int, count: int, day_index: np.ndarray | None = None) -> None:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise ArchiveError(f"seed {seed} archive is missing or empty: {path}")
    with np.load(path) as payload:
        missing = [key for key in REQUIRED_FIELDS if key not in payload.files]
        if missing:
            raise ArchiveError(f"seed {seed} archive {path.name} is missing {missing}")
        pred = np.asarray(payload["pred_raw"])
        if int(pred.shape[0]) != int(count):
            raise ArchiveError(f"seed {seed} archive has {pred.shape[0]} rows, expected {count}")
        sample_index = np.asarray(payload["sample_index"]).reshape(-1)
        if int(sample_index.shape[0]) != int(count) or len(set(sample_index.tolist())) != int(count):
            raise ArchiveError(f"seed {seed} sample_index values are not unique")
        if day_index is not None and not np.array_equal(np.asarray(payload["day_index"]).reshape(-1), np.asarray(day_index).reshape(-1)):
            raise ArchiveError(f"seed {seed} day_index does not match the manifest")


def verify_seed_coverage(root: Path, *, seeds: list[int], splits: tuple[str, ...], checkpoint_sha: str, counts: Mapping[str, int]) -> None:
    root = Path(root)
    for split in splits:
        count = int(counts[split])
        for seed in seeds:
            path = root / "predictions" / f"seed_{int(seed)}" / f"{split}.npz"
            try:
                verify_npz(path, seed=seed, count=count)
            except ArchiveError as exc:
                raise ArchiveError(f"{split} seed {seed}: {exc}") from exc
            identity_path = path.with_suffix(".identity.json")
            if not identity_path.is_file():
                raise ArchiveError(f"{split} seed {seed} installed archive has no checkpoint identity")
            identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if str(identity.get("checkpoint_sha256")) != str(checkpoint_sha):
                raise ArchiveError(f"{split} seed {seed} archive is from checkpoint {identity.get('checkpoint_sha256')}")


def has_memory_arrays(packed: Mapping) -> bool:
    bodies = []
    report = packed.get("sampling_predictions") if isinstance(packed, Mapping) else None
    if isinstance(report, Mapping):
        bodies.extend(value for value in report.values() if isinstance(value, Mapping))
    if isinstance(packed, Mapping):
        bodies.append(packed)
    return any(isinstance(value, np.ndarray) for body in bodies for value in body.values())


def plan_finish(run_dir: Path, *, seeds: list[int], count: int, checkpoint_sha: str | None) -> dict:
    """Decide how a stopped run can be finished. This does not read datasets or launch training."""
    run_dir = Path(run_dir)
    meta_path = run_dir / "run_metadata.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("status") == "completed" and meta.get("archive_protocol") != ARCHIVE_PROTOCOL:
        return {"action": "accept_historical", "reason": "completed before the chunked archive protocol"}
    acceptance = run_dir / "archive_acceptance.json"
    if acceptance.is_file():
        body = json.loads(acceptance.read_text(encoding="utf-8"))
        if body.get("status") == "ok" and body.get("checkpoint_sha256") == checkpoint_sha:
            return {"action": "accept_verified", "reason": "archive acceptance matches the checkpoint"}
    if checkpoint_sha:
        try:
            verify_seed_coverage(
                run_dir, seeds=seeds, splits=("validation", "test"), checkpoint_sha=checkpoint_sha,
                counts={"validation": count, "test": count},
            )
        except ArchiveError:
            pass
        else:
            return {"action": "accept_verified", "reason": "installed archives match the checkpoint"}
        capture_root = run_dir / "_capture" / "inflow" / checkpoint_sha
        captures = list(capture_root.glob("*/seed_*/*.npz")) if capture_root.is_dir() else []
        identified = []
        for path in captures:
            sidecar = path.with_suffix(".identity.json")
            if not sidecar.is_file():
                continue
            identity = json.loads(sidecar.read_text(encoding="utf-8"))
            if str(identity.get("checkpoint_sha256")) == str(checkpoint_sha):
                identified.append(path.as_posix())
        if identified:
            return {"action": "install_capture", "captures": identified, "reason": "captures name this checkpoint"}
    if (run_dir / "best_checkpoint.pt").is_file():
        return {
            "action": "replay_from_best",
            "checkpoint": (run_dir / "best_checkpoint.pt").as_posix(),
            "reason": "weights exist but no capture identifies this checkpoint",
        }
    return {"action": "incomplete", "reason": "no historical completion and no best checkpoint"}
