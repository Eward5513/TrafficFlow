"""Run one TrafficFlow task in a private temp directory and publish it when it is done.

A task directory is ``$TRAFFICFLOW_TMP_ROOT/trafficflow/tasks/<task-id>``. The
trainer writes the canonical result relative path under that directory. The
published copy is the same relative path under ``$TRAFFICFLOW_OUTPUT_ROOT``.

Scheduler queues, PID files, STOP files, and the shared GPU lock live under
``$TRAFFICFLOW_TMP_ROOT/trafficflow/control``. Publishing never removes that
control directory or another task's directory.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from data_root import (
    ENV_CODE_ROOT,
    ENV_DATA_ROOT,
    ENV_OUTPUT_ROOT,
    ENV_TMP_ROOT,
    PathLayoutError,
    code_root,
    data_root,
    output_root,
    tmp_root,
)

Contract = Callable[[Path], None]
_TASK_ID = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,200}$")
_MIRRORS: set[str] = set()
_ATEXIT_INSTALLED = False


class LazyPath:
    """Delay root validation until a scheduler actually uses the path."""

    def __init__(self, factory: Callable[[], Path]) -> None:
        object.__setattr__(self, "_factory", factory)
        object.__setattr__(self, "_value", None)

    def path(self) -> Path:
        value = object.__getattribute__(self, "_value")
        if value is None:
            value = Path(object.__getattribute__(self, "_factory")())
            object.__setattr__(self, "_value", value)
        return value

    def __truediv__(self, other: object) -> "LazyPath":
        factory = object.__getattribute__(self, "_factory")

        def combined(part: object = other) -> Path:
            return Path(factory()) / str(part)

        return LazyPath(combined)

    def __fspath__(self) -> str:
        return os.fspath(self.path())

    def __str__(self) -> str:
        return str(self.path())

    def __repr__(self) -> str:
        return f"LazyPath({self.path()!r})"

    def __getattr__(self, name: str) -> object:
        return getattr(self.path(), name)


def validate_task_id(task_id: str) -> str:
    text = str(task_id).strip()
    if _TASK_ID.fullmatch(text) is None or text in {".", ".."}:
        raise PathLayoutError(f"task id escapes the temp root: {task_id!r}")
    return text


def _contained(path: Path, root: Path, *, what: str) -> Path:
    resolved = Path(path).resolve()
    base = Path(root).resolve()
    if resolved != base and base not in resolved.parents:
        raise PathLayoutError(f"{what} is outside {base}: {resolved}")
    return resolved


def _result_rel(result_rel: Path | str) -> Path:
    rel = Path(result_rel)
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise PathLayoutError(f"result path escapes the task directory: {result_rel}")
    return rel


def control_dir() -> Path:
    path = tmp_root() / "trafficflow" / "control"
    path.mkdir(parents=True, exist_ok=True)
    return _contained(path, tmp_root(), what="control directory")


def scheduler_dir(name: str) -> Path:
    path = control_dir() / validate_task_id(name)
    path.mkdir(parents=True, exist_ok=True)
    return _contained(path, control_dir(), what="scheduler directory")


def gpu_lock_dir() -> Path:
    """One GPU lock directory per machine, shared by every scheduler."""
    path = control_dir() / "gpu_uuid_locks"
    path.mkdir(parents=True, exist_ok=True)
    return _contained(path, control_dir(), what="GPU lock directory")


def tasks_root() -> Path:
    import socket
    if socket.gethostname().split(".")[0].lower() == "gpu4":
        from experiment_archive import cpu_root
        return cpu_root() / ".trafficflow-scratch" / "gpu4" / "tasks"
    if private_batch() is not None:
        return private_batch() / "tasks"
    return tmp_root() / "trafficflow" / "tasks"


def private_batch() -> Path | None:
    """Opt-in process-local working area. Control and UUID locks never use it."""
    raw = os.environ.get("MSTT_RECONSTRUCTION_WORK")
    if not raw:
        return None
    base = Path(raw)
    if (not base.is_absolute() or base.resolve() != base or not base.is_dir()
            or base.name != validate_task_id(os.environ["TRAFFICFLOW_BATCH_ID"])
            or base.stat().st_uid != os.getuid() or base.is_relative_to(code_root())
            or base.is_relative_to(output_root()) or base.is_relative_to(data_root())):
        raise PathLayoutError(f"invalid private batch workspace {base}")
    return base


def task_dir(task_id: str) -> Path:
    work = tasks_root() / validate_task_id(task_id)
    return _contained(work, tasks_root(), what="task directory")


def task_cache_dir(task_id: str) -> Path:
    path = task_dir(task_id) / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return _contained(path, task_dir(task_id), what="task cache")


def begin_task(task_id: str) -> Path:
    """Create the task directory and point this process's temp files at its cache."""
    work = task_dir(task_id)
    work.mkdir(parents=True, exist_ok=True)
    cache = task_cache_dir(task_id)
    for key in ("TMPDIR", "TEMP", "TMP"):
        os.environ[key] = str(cache)
    tempfile.tempdir = None
    return work


def runtime_env(base: dict[str, str] | None = None, *, task_id: str | None = None) -> dict[str, str]:
    """Child environment. The four roots are explicit. Python is ``sys.executable``."""
    env = dict(os.environ if base is None else base)
    env[ENV_DATA_ROOT] = str(data_root())
    env[ENV_OUTPUT_ROOT] = str(output_root())
    env[ENV_TMP_ROOT] = str(tmp_root())
    env[ENV_CODE_ROOT] = str(code_root())
    env.pop("TRAFFICFLOW_PYTHON", None)
    if task_id is not None:
        cache = task_cache_dir(task_id)
        for key in ("TMPDIR", "TEMP", "TMP"):
            env[key] = str(cache)
    return env


def working_result(task_id: str, result_rel: Path | str) -> Path:
    rel = _result_rel(result_rel)
    path = task_dir(task_id) / rel
    return _contained(path, task_dir(task_id), what="temporary result")


def official_result(result_rel: Path | str) -> Path:
    rel = _result_rel(result_rel)
    path = output_root() / rel
    return _contained(path, output_root(), what="published result")


def _status_path(task_id: str) -> Path:
    directory = (private_batch() or control_dir()) / "publish-status"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{validate_task_id(task_id)}.json"


def _write_status(task_id: str, payload: dict) -> None:
    path = _status_path(task_id)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_publish_status(task_id: str) -> dict | None:
    path = _status_path(task_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _files(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not root.exists():
        return found
    for path in sorted(root.rglob("*")):
        if path.is_file():
            found[path.relative_to(root).as_posix()] = path
    return found


def _same_tree(left: Path, right: Path) -> bool:
    left_files = _files(left)
    right_files = _files(right)
    if set(left_files) != set(right_files):
        return False
    for name, source in left_files.items():
        target = right_files[name]
        if source.stat().st_size != target.stat().st_size:
            return False
        if source.read_bytes() != target.read_bytes():
            return False
    return True


def _relocate_json_paths(source: Path, task_id: str) -> None:
    """Point archived JSON at the output root before the temp directory is removed."""
    work = str(task_dir(task_id))
    official = str(output_root())
    if work == official:
        return
    for path in source.rglob("*.json"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if work not in text:
            continue
        path.write_text(text.replace(work, official), encoding="utf-8")


def _copy_tree(source: Path, staging: Path) -> None:
    if staging.exists():
        raise PathLayoutError(f"publish staging already exists: {staging}")
    staging.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, staging, symlinks=False, copy_function=shutil.copy2)
    if not _same_tree(source, staging):
        raise PathLayoutError(f"publish copy does not match {source}: {staging}")


def cleanup_task(task_id: str) -> None:
    """Remove one finished task directory. Never the temp root or another task."""
    work = task_dir(task_id)
    if not work.exists():
        return
    resolved = _contained(work, tasks_root(), what="task cleanup")
    if resolved.name != validate_task_id(task_id):
        raise PathLayoutError(f"refusing to clean a directory that is not task {task_id}: {resolved}")
    control = (tmp_root() / "trafficflow" / "control").resolve()
    if resolved == control or control in resolved.parents or resolved in control.parents:
        raise PathLayoutError(f"refusing to clean scheduler control state: {resolved}")
    shutil.rmtree(resolved)


def publish_result(task_id: str, result_rel: Path | str, *, contract: Contract, cleanup: bool = True,
                   mounted_source: Path | None = None) -> Path:
    """Copy one completed result onto the output disk and then remove its temp directory.

    The copy lands in a unique staging directory on the output filesystem. The
    final name is created only after the file list, sizes, bytes, and ``contract``
    agree. An identical final directory is already published. Different contents
    are kept beside it and reported.
    """
    task_id = validate_task_id(task_id)
    rel = _result_rel(result_rel)
    source = working_result(task_id, rel)
    final = official_result(rel)
    if mounted_source is not None:
        from experiment_archive import cpu_root, safe, require
        cpu = cpu_root()
        require(private_batch() and not cleanup and cpu == output_root() and task_id == rel.name,
                "invalid mounted publication")
        source = safe(cpu, Path(".trafficflow-finalize") / private_batch().name / rel)
        require(source == mounted_source and not source.is_symlink(), "foreign publication source")
    status = read_publish_status(task_id) or {}
    if mounted_source is None and not source.exists():
        if final.exists():
            contract(final)
            from experiment_delivery import register_training
            delivery = register_training(final)
            if delivery:
                status.update(training_archive=delivery["archive"], experiment_index=delivery["index"],
                              delivery_key=delivery["key"])
                status.pop("delivery_error", None)
            if cleanup and task_dir(task_id).exists() and status.get("cleanup") != "done":
                try:
                    cleanup_task(task_id)
                except OSError as exc:
                    _write_status(task_id, {**status, "phase": "published", "cleanup": "pending", "cleanup_error": str(exc)})
                    raise PathLayoutError(
                        f"published {final} but cleanup of {task_dir(task_id)} is still pending: {exc}"
                    ) from exc
            _write_status(
                task_id,
                {**status, "phase": "published", "result_rel": rel.as_posix(), "official": str(final), "cleanup": "done"},
            )
            return final
        raise PathLayoutError(f"temporary result is missing and {final} is not a finished publish: {source}")
    output_root().mkdir(parents=True, exist_ok=True)
    lock_dir = output_root() / ".publish-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(rel.as_posix().encode()).hexdigest()
    lock_path = lock_dir / digest
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            if mounted_source is not None:
                # The verified CPU2 finalization tree already is the private staging copy.
                # Never relocate sealed JSON or touch the read-only training snapshot.
                require(cpu_root() == cpu and (source.exists() != final.exists()), "publication collision")
                if source.exists():
                    contract(source)
                    final.parent.mkdir(parents=True, exist_ok=True)
                    require(source.stat().st_dev == cpu_root().stat().st_dev == final.parent.stat().st_dev
                            and not final.exists(), "publication mount changed")
                    os.rename(source, final)
                contract(final)
                _finish_cleanup(task_id, rel, final, cleanup=False)
                status = read_publish_status(task_id)
                status.update(cleanup="snapshot_released", mounted_publication=True)
                _write_status(task_id, status)
                return final
            return _publish_locked(task_id, rel, source, final, contract, cleanup=cleanup)
        except Exception as exc:
            status = read_publish_status(task_id) or {}
            if status.get("phase") == "published" and status.get("result_rel") == str(rel):
                _write_status(task_id, {**status, "delivery_error": str(exc)})
            elif not isinstance(exc, PathLayoutError) or "cleanup" not in str(exc):
                _write_status(
                    task_id,
                    {
                        "phase": "publish_failed",
                        "task_id": task_id,
                        "result_rel": rel.as_posix(),
                        "source": str(source),
                        "official": str(final),
                        "reason": str(exc),
                    },
                )
            raise


def _publish_locked(
    task_id: str, rel: Path, source: Path, final: Path, contract: Contract, *, cleanup: bool
) -> Path:
    _relocate_json_paths(source, task_id)
    if final.exists():
        if _same_tree(source, final):
            contract(final)
            _finish_cleanup(task_id, rel, final, cleanup=cleanup)
            return final
        conflict = _keep_conflict(task_id, rel, source)
        raise PathLayoutError(
            f"published result already exists with different contents: {final}; kept the new copy at {conflict}"
        )
    staging_root = output_root() / ".publish-staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    token = f"{task_id}-{os.getpid()}-{hashlib.sha256(os.urandom(16)).hexdigest()[:8]}"
    staging = staging_root / token
    try:
        _copy_tree(source, staging)
        contract(staging)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, final)
    except Exception:
        if staging.exists() and not final.exists():
            pass
        raise
    if not final.exists():
        raise PathLayoutError(f"publish did not create {final}")
    contract(final)
    _finish_cleanup(task_id, rel, final, cleanup=cleanup)
    return final


def _finish_cleanup(task_id: str, rel: Path, final: Path, *, cleanup: bool) -> None:
    payload = {
        "phase": "published",
        "task_id": task_id,
        "result_rel": rel.as_posix(),
        "official": str(final),
        "cleanup": "pending",
    }
    _write_status(task_id, payload)
    from experiment_delivery import register_training
    delivery = register_training(final)
    if delivery:
        payload.update(training_archive=delivery["archive"], experiment_index=delivery["index"],
                       delivery_key=delivery["key"])
        _write_status(task_id, payload)
    if not cleanup:
        return
    try:
        cleanup_task(task_id)
    except OSError as exc:
        payload["cleanup_error"] = str(exc)
        _write_status(task_id, payload)
        raise PathLayoutError(f"published {final} but cleanup of task {task_id} is still pending: {exc}") from exc
    payload["cleanup"] = "done"
    _write_status(task_id, payload)


def _keep_conflict(task_id: str, rel: Path, source: Path) -> Path:
    token = hashlib.sha256(os.urandom(16)).hexdigest()[:8]
    conflict = output_root() / ".publish-conflicts" / f"{task_id}-{token}" / rel
    conflict.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, conflict, symlinks=False, copy_function=shutil.copy2)
    return conflict


def metadata_complete(run_dir: Path) -> None:
    path = Path(run_dir) / "run_metadata.json"
    if not path.is_file():
        raise PathLayoutError(f"missing run_metadata.json: {run_dir}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PathLayoutError(f"unreadable run_metadata.json: {path}") from exc
    if payload.get("status") != "completed":
        raise PathLayoutError(f"run_metadata status is {payload.get('status')!r}: {run_dir}")


def mirror_task_id(official: Path) -> str:
    root = output_root().resolve()
    resolved = Path(official).expanduser().resolve()
    rel = resolved.relative_to(root)
    digest = hashlib.sha256(rel.as_posix().encode()).hexdigest()[:20]
    return validate_task_id("mirror-" + digest)


def mirror_official_output(official: Path, *, publish: bool = True) -> Path:
    """Return the temp directory that mirrors one official output directory."""
    root = output_root().resolve()
    resolved = Path(official).expanduser().resolve()
    rel = resolved.relative_to(root)
    task_id = mirror_task_id(resolved)
    work = begin_task(task_id)
    dest = work / rel
    dest.mkdir(parents=True, exist_ok=True)
    _contained(dest, work, what="mirrored output")
    if publish:
        _MIRRORS.add(task_id)
        _install_atexit()
    record = work / "mirror.json"
    if not record.exists():
        record.write_text(
            json.dumps({"task_id": task_id, "official_rel": rel.as_posix()}, indent=2) + "\n",
            encoding="utf-8",
        )
    return dest


def publish_task_outputs(task_id: str, *, contract: Contract = metadata_complete) -> list[Path]:
    """Publish every completed run still stored under one task directory."""
    work = task_dir(task_id)
    if not work.is_dir():
        status = read_publish_status(task_id)
        if status and status.get("phase") == "published":
            official = official_result(status["result_rel"])
            if official.exists():
                from experiment_delivery import register_training
                contract(official)
                register_training(official)
                if status.get("cleanup") != "done":
                    cleanup_task(task_id)
                    _write_status(task_id, {**status, "cleanup": "done"})
                return [official]
        return []
    published: list[Path] = []
    runs = [path.parent for path in sorted(work.rglob("run_metadata.json")) if path.is_file()]
    complete = [run for run in runs if _metadata_ok(run)]
    for run in complete:
        rel = run.resolve().relative_to(work.resolve())
        published.append(publish_result(task_id, rel, contract=contract, cleanup=False))
        subtree = work / rel
        if subtree.exists():
            shutil.rmtree(_contained(subtree, work, what="published task subtree"))
    if work.exists() and not any(work.rglob("run_metadata.json")):
        cleanup_task(task_id)
        status = read_publish_status(task_id) or {}
        if status:
            _write_status(task_id, {**status, "cleanup": "done"})
    return published


def _metadata_ok(run: Path) -> bool:
    try:
        metadata_complete(run)
    except PathLayoutError:
        return False
    return True


def publish_mirror_of(official: Path, *, contract: Contract = metadata_complete) -> list[Path]:
    """Retry publishing the temp mirror of an official directory. Training is not repeated."""
    try:
        task_id = mirror_task_id(official)
    except ValueError as exc:
        raise PathLayoutError(f"official path is outside {output_root()}: {official}") from exc
    return publish_task_outputs(task_id, contract=contract)


def _install_atexit() -> None:
    global _ATEXIT_INSTALLED
    if _ATEXIT_INSTALLED:
        return
    import atexit

    atexit.register(_publish_mirrors_at_exit)
    _ATEXIT_INSTALLED = True


def _publish_mirrors_at_exit() -> None:
    errors: list[str] = []
    for task_id in list(_MIRRORS):
        try:
            publish_task_outputs(task_id)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{task_id}: {exc}")
    if errors:
        print("TrafficFlow publish left results in the temp root: " + "; ".join(errors), flush=True)
