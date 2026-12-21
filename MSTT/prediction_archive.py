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


def _row_count(array) -> int:
    values = np.asarray(array)
    if values.ndim == 0:
        return 0
    return int(values.shape[0])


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
        for key in ("day_index", "window_start_slot", "target_slot"):
            rows = _row_count(payload[key])
            if rows != int(count):
                raise ArchiveError(f"seed {seed} {key} has {rows} rows, expected {count}")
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


def monitor_archives_ok(
    run_dir: Path,
    *,
    seeds: list[int],
    checkpoint_sha: str,
    counts: Mapping[str, int] | None = None,
    allow_legacy: bool = False,
) -> tuple[bool, str]:
    """True only when validation and test each have every seed, with fields, counts, and this checkpoint.

    ``allow_legacy`` accepts a complete archive that predates the identity sidecar. Fields, row counts,
    and window indexes are still checked; only the checkpoint identity is unavailable.
    """
    run_dir = Path(run_dir)
    try:
        for split in ("validation", "test"):
            found: list[int] = []
            for seed in seeds:
                path = run_dir / "predictions" / f"seed_{int(seed)}" / f"{split}.npz"
                if not path.is_file() or path.stat().st_size == 0:
                    return False, f"{split} seed {seed} archive is missing or empty"
                identity_path = path.with_suffix(".identity.json")
                if not identity_path.is_file():
                    if not allow_legacy:
                        return False, f"{split} seed {seed} archive has no checkpoint identity"
                    if counts is not None and split in counts:
                        count = int(counts[split])
                    else:
                        with np.load(path) as payload:
                            count = _row_count(payload["pred_raw"]) if "pred_raw" in payload.files else 0
                    verify_npz(path, seed=int(seed), count=count)
                    found.append(count)
                    continue
                identity = json.loads(identity_path.read_text(encoding="utf-8"))
                if str(identity.get("checkpoint_sha256")) != str(checkpoint_sha):
                    return False, f"{split} seed {seed} archive is from checkpoint {identity.get('checkpoint_sha256')}"
                if int(identity.get("seed")) != int(seed) or str(identity.get("split")) != str(split):
                    return False, f"{split} seed {seed} identity is {identity.get('split')} seed {identity.get('seed')}"
                count = int(identity["sample_count"])
                verify_npz(path, seed=int(seed), count=count)
                found.append(count)
            if len(set(found)) != 1:
                return False, f"{split} sample counts differ across seeds"
            if counts is not None and int(counts[split]) != found[0]:
                return False, f"{split} archive count {found[0]} != metadata {int(counts[split])}"
    except (ArchiveError, OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return False, str(exc)
    return True, "installed archives match the checkpoint"


def verify_loo(directory, config, rows, status):
    """Re-score installed predictions, including the unfused S1 winners."""
    from MSTT.run_contract import read_object, sha256_file

    def check(ok, reason):
        if not ok:
            raise ArchiveError(str(reason))

    def score(post, raw, target):
        err = np.abs(post-target)
        return np.array([err[..., 0].mean(dtype=np.float64),
                         err.mean(dtype=np.float64)+.5*np.abs(raw-target).mean(dtype=np.float64)])

    identity = config["loo_identity"]
    independent = config["loo_role"] == "S1"
    check(all(r["loo_identity"] == identity for r in rows), "wrong epoch evidence")
    check(read_object(directory/"run_metadata.json").get("loo_identity") == identity,
          f"{directory}/run_metadata.json: loo_identity mismatch")
    for role, base, epoch in (("inflow",directory,status["inflow_epoch"]),
                              ("by_loss",directory/"by_loss",status["loss_epoch"])):
        for split in ("validation", "test"):
            metrics_path = base/f"{split}_sampling_metrics.json"
            report = read_object(metrics_path)
            n = status["counts"][split]
            check(read_object(base/f"{split}_metrics.json").get("sample_count") == n,
                  f"{base}/{split}_metrics.json: sample_count must match {n}")
            check(report["mean"].get("sample_count") == n, f"{metrics_path}: mean.sample_count must match {n}")
            estimates = []
            for seed in status["seeds"]:
                shared = role == "by_loss" and status["same_epoch"]
                path = (directory if shared else base)/"predictions"/f"seed_{seed}"/f"{split}.npz"
                tag = read_object(path.with_suffix(".identity.json"))
                check(tag["loo_identity"] == identity and tag["run_id"] == config["run_id"]
                      and tag["checkpoint_role"] == ("inflow" if shared else role)
                      and tag["sha256"] == sha256_file(path), path)
                m = report["per_seed"][str(seed)]
                with np.load(path) as data:
                    y, post, raw = data["y_raw"], data["pred_raw"], data["raw_pred_physical"]
                    check(m.get("sample_count") == n, f"{metrics_path}: per_seed.{seed}.sample_count must match {n}")
                    check(y.shape == post.shape == raw.shape == (n,1,1406,4)
                          and np.array_equal(data["sample_index"].reshape(-1),np.arange(n))
                          and m["effective_count"] == n*(4218 if independent else 1406), path)
                    result = score(post, raw, y)
                    if independent:
                        check(tag["prediction"] == m["prediction"] == "equal_reference"
                              and np.max(abs(result-[m["equal_reference_inflow_mae"],
                                                      m["equal_reference_objective_loss"]])) <= 2e-5, path)
                        f, p = data["candidate_final"], data["candidate_raw"]
                        check(f.shape == p.shape == (n,1,1406,3,4)
                              and np.max(abs(f.mean(-2)-post)) <= 2e-4
                              and np.max(abs(p.mean(-2)-raw)) <= 2e-4, path)
                        result = score(f,p,y[...,None,:])
                    else:
                        w = data["router_weights"]
                        check(w.shape == (n,1406,4) and np.max(abs(w.sum(-1)-1)) <= 1e-6, path)
                check(np.max(abs(result-[m["inflow_mae"],m["objective_loss"]])) <= 2e-5, path)
                if split == "validation":
                    check(np.max(abs(result-[rows[epoch][f"validation_seed_{seed}_{k}"]
                                              for k in ("inflow_mae","objective_loss")])) <= 2e-5, path)
                estimates.append(result)
            for key, values in (("mean",np.mean(estimates,0)), ("std",np.std(estimates,0,ddof=1))):
                check(np.max(abs(values-[report[key]["inflow_mae"],report[key]["objective_loss"]])) <= 2e-5, base)
            if split == "validation":
                check(np.max(abs(np.mean(estimates,0)-[rows[epoch]["selection_value"],
                                                       rows[epoch]["val_objective_loss"]])) <= 2e-5, base)


def plan_finish(
    run_dir: Path,
    *,
    seeds: list[int],
    count: int | None = None,
    counts: Mapping[str, int] | None = None,
    checkpoint_sha: str | None = None,
    require_monitor: bool = False,
) -> dict:
    """Decide how a stopped run can be finished. This does not read datasets or launch training."""
    run_dir = Path(run_dir)
    meta_path = run_dir / "run_metadata.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if counts is None and count is not None:
        counts = {"validation": int(count), "test": int(count)}
    if meta.get("status") == "completed" and meta.get("archive_protocol") != ARCHIVE_PROTOCOL and not require_monitor:
        return {"action": "accept_historical", "reason": "completed before the chunked archive protocol"}
    if checkpoint_sha:
        ok, reason = monitor_archives_ok(run_dir, seeds=seeds, checkpoint_sha=checkpoint_sha, counts=counts)
        if ok:
            return {"action": "accept_verified", "reason": reason}
        capture_root = run_dir / "_capture" / "inflow" / checkpoint_sha
        captures = list(capture_root.glob("*/seed_*/*.npz")) if capture_root.is_dir() else []
        needed = {(split, int(seed)) for split in ("validation", "test") for seed in seeds}
        found: dict[tuple[str, int], str] = {}
        for path in captures:
            sidecar = path.with_suffix(".identity.json")
            if not sidecar.is_file():
                continue
            identity = json.loads(sidecar.read_text(encoding="utf-8"))
            if str(identity.get("checkpoint_sha256")) != str(checkpoint_sha):
                continue
            key = (str(identity.get("split")), int(identity.get("seed")))
            if key in needed:
                found[key] = path.as_posix()
        if set(found) == needed:
            return {
                "action": "install_capture",
                "captures": [found[key] for key in sorted(needed)],
                "reason": "captures name this checkpoint",
            }
    if (run_dir / "best_checkpoint.pt").is_file():
        return {
            "action": "replay_from_best",
            "checkpoint": (run_dir / "best_checkpoint.pt").as_posix(),
            "reason": "weights exist but the ten seed archives do not identify this checkpoint",
        }
    return {"action": "incomplete", "reason": "no monitored archives and no best checkpoint"}
