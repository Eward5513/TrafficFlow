"""Single-writer experiment register and exact, local-only report commits."""
from __future__ import annotations

import datetime
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote

from experiment_archive import atomic, dr, identifier, locked, read, record, require, safe, sha

INDEX = "analysis/EXPERIMENT_INDEX.md"
NARRATIVES = {"comparison_report.md", "report.md", "full_report.md", "report_auto.md", "conclusion.md", "validation.md",
              "extraction_report.md", "normalization_audit_report.md", "monitoring_limitations.md",
              "blockers.md", "export_notes.md"}


def git(*args, data=None, index=None):
    env = os.environ.copy()
    env.pop("GIT_INDEX_FILE", None)
    env["GIT_LITERAL_PATHSPECS"] = "1"
    if index:
        env["GIT_INDEX_FILE"] = str(index)
    return subprocess.check_output(["git", *args], cwd=dr.code_root(), input=data, env=env)


def ref():
    return git("symbolic-ref", "--short", "HEAD").decode().strip()


def head():
    return git("rev-parse", "HEAD").decode().strip()


def control():
    return safe(dr.tmp_root(), Path("trafficflow/control/delivery") / identifier(str(dr.code_root())))


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def event(kind, key, batch):
    token = identifier([ref(), kind, key, batch])
    state = control() / (token + ".json")
    if state.exists():
        item = read(state)
        require(item["branch"] == ref() and item["key"] == token, "delivery branch mismatch")
        return item
    return dict(key=token, kind=kind, batch=batch, branch=ref(), code=head(),
                time=timestamp(),
                index="pending", commit="not requested", reports={})


def save(item):
    record(control() / (item["key"]+".json"), item)


def cell(value):
    return str(value).replace("|", "&#124;").replace("\r", " ").replace("\n", " ").replace("<", "&lt;")


def archive_cell(loc):
    return f"已核验 {loc['path']}（{loc['files']} 件） · {loc['receipt']}"


def describe(item):
    loc = item.get("archive")
    path = archive_cell(loc) if loc else item.get("failure", "待归档")
    training = item["kind"] == "training"
    audit = item.get("audit_archive")
    linked = archive_cell(audit) if audit else "尚未执行（补审计另行登记）"
    reports = [f"[{Path(p).name}]({quote(os.path.relpath(p, 'analysis'))})" for p in item["reports"]]
    details = " ".join([*reports, item.get("scope", ""), item.get("failure", "")])
    fields = [f"{item['batch']} · {item.get('identity', '')}", item.get("conditions", "待核对"),
              f"{item['branch']} {item['code']} {item['time']}",
              path if training else item.get("runs", "待核对"),
              linked if training else path, details]
    return "| " + " | ".join(map(cell, fields))


def merge(text, key, row):
    marker = "<!-- experiment-" + key + ":"
    found = [line for line in text.splitlines() if marker in line]
    require(len(found) <= 1 and "<<<<<<<" not in text, "resolve experiment index conflict")
    new = row + " " + marker + identifier(row) + " --> |"
    if not found:
        lines = text.splitlines(keepends=True)
        header = "|---|---|---|---|---|---|"
        where = [i for i, line in enumerate(lines) if line.strip() == header]
        require(len(where) == 1, "experiment index table missing or ambiguous")
        pos = where[0] + 1
        while pos < len(lines) and lines[pos].startswith("|"):
            pos += 1
        before = "".join(lines[:pos])
        return before.rstrip("\n") + "\n" + new + "\n" + "".join(lines[pos:])
    old, tag = found[0].rsplit(" " + marker, 1)
    require(tag == identifier(old)+" --> |", "manual change to managed row, merge required")
    return text.replace(found[0], new, 1)


def blob_at(commit, name):
    if not git("ls-tree", "-z", commit, "--", name):
        return b""
    return git("cat-file", "blob", commit+":"+name)


def report_bytes(data):
    require(0 < len(data) < 4_000_000 and b"\0" not in data, "invalid report size or NUL")
    text = data.decode("utf-8")
    require(text.strip() and not re.search(
        r"(?i)data:\S+;base64|<script|[A-Za-z0-9+/]{512,}={0,2}|(?:-?\d+(?:\.\d+)?[, \t]+){100}", text),
        "raw data in Markdown")
    return text


def local_commit(item, row):
    """Only the current row is merged into HEAD. Refuse staged edits on managed paths."""
    root = dr.code_root()
    before = head()
    require(ref() == item["branch"], "branch changed during delivery")
    changed = git("diff", "--name-only", "-z", item["code"], before).decode().split("\0")
    git("merge-base", "--is-ancestor", item["code"], before)
    require(all(not p or p == INDEX or (p.startswith("analysis/") and Path(p).name.lower() in NARRATIVES)
                for p in changed), "execution code changed")
    payload = {INDEX: merge(blob_at(before, INDEX).decode(), item["key"], row).encode()}
    for name, digest in item["reports"].items():
        path = safe(root, name)
        require(name.startswith("analysis/") and path.name.lower() in NARRATIVES
                and path.is_file() and sha(path) == digest, name)
        data = path.read_bytes()
        report_bytes(data)
        require(hashlib.sha256(data).hexdigest() == digest, name)
        payload[name] = data
    payload = {p:b for p,b in payload.items() if b != blob_at(before, p)}
    if not payload:
        # A crash may have occurred after advancing HEAD but before saving the receipt.
        for candidate in git("log", "--format=%H", "--fixed-strings", "--grep="+item["key"],
                             before, "--", INDEX).decode().splitlines():
            if (all(blob_at(candidate, p) == (root/p).read_bytes() for p in item["reports"])
                    and (row + " <!-- experiment-" + item["key"] + ":") in blob_at(candidate, INDEX).decode()):
                return candidate
        return before
    require(sum(map(len, payload.values())) <= 2_000_000_000 and len(payload.get(INDEX, b"")) < 90_000_000,
            "delivery size limit")
    real = Path(git("rev-parse", "--path-format=absolute", "--git-path", "index").decode().strip())
    lock = real.with_name(real.name+".lock")
    with lock.open("xb") as stream:
        try:
            git("diff", "--cached", "--quiet", before, "--", *payload)
            with tempfile.TemporaryDirectory(dir=real.parent) as folder:
                isolated = Path(folder) / "staged"
                prepared = Path(folder) / "prepared"
                shutil.copyfile(real, prepared)
                git("read-tree", before, index=isolated)
                for name, data in payload.items():
                    oid = git("hash-object", "-w", "--stdin", data=data).decode().strip()
                    for index in (isolated, prepared):
                        git("update-index", "--add", "--cacheinfo", "100644", oid, name, index=index)
                tree = git("write-tree", index=isolated).decode().strip()
                require(set(git("diff", "--name-only", "-z", before, tree).decode().split("\0")[:-1])
                        == set(payload), "unexpected staged files")
                require(all(blob_at(tree, p) == b for p,b in payload.items()), "staged bytes changed")
                for role in ("AUTHOR", "COMMITTER"):
                    for field in ("NAME", "EMAIL"):
                        require(os.environ.get("GIT_"+role+"_"+field), "missing Git identity")
                commit = git("commit-tree", tree, "-p", before, "-m",
                             "Record audit reports " + item["key"]).decode().strip()
                require(ref() == item["branch"] and head() == before, "HEAD changed")
                with prepared.open("rb") as f:
                    shutil.copyfileobj(f, stream)
                stream.flush()
                os.fsync(stream.fileno())
                require(all(sha(safe(root, p)) == h for p,h in item["reports"].items()), "report changed")
                git("update-ref", "refs/heads/"+item["branch"], commit, before)
                os.replace(lock, real)
                require(git("rev-parse", commit+"^").decode().strip() == before and
                        git("rev-parse", commit+"^{tree}").decode().strip() == tree, commit)
                return commit
        finally:
            if lock.exists() and lock.stat().st_ino == os.fstat(stream.fileno()).st_ino:
                lock.unlink()


def previous_report_matches(item, name, path):
    destination = item.get("destination")
    if not destination:
        return False
    pointer = control()/"reports"/(identifier([ref(), destination])+".json")
    if not pointer.exists():
        return False
    old = read(pointer)
    return (old["branch"] == ref() and old["destination"] == destination and old["batch"] == item["batch"]
            and old["module"] == item["module"] and old.get("index") == "written"
            and old["reports"].get(name) == sha(path))


def update(item, reports=None, commit=False):
    """Keep an external retry record even if the checkout becomes read-only."""
    root = dr.code_root()
    item["index"] = "pending"
    if commit:
        item["commit"] = "pending"
    save(item)
    require(item["branch"] == ref(), "delivery belongs to another branch")
    with locked(Path(git("rev-parse", "--absolute-git-dir").decode().strip()) / "experiments.lock"):
        for name, data in (reports or {}).items():
            path = safe(root, name)
            require(path.name.lower() in NARRATIVES and name.startswith("analysis/"), name)
            report_bytes(data)
            if path.exists() and path.read_bytes() != data:
                require(path.is_file() and (path.read_bytes() == blob_at(head(), name) or
                        item["reports"].get(name) == sha(path) or
                        previous_report_matches(item, name, path)), f"uncommitted report: {name}")
            atomic(path, data)
            item["reports"][name] = hashlib.sha256(data).hexdigest()
            save(item)
        idx = safe(root, INDEX)
        require(idx.is_file(), idx)
        require(all(safe(root, p).is_file() and sha(safe(root, p)) == h
                    for p,h in item["reports"].items()), "foreign report changes")
        row = describe(item)
        body = merge(idx.read_text(encoding="utf-8"), item["key"], row)
        atomic(idx, body.encode())
        item["index"] = "written"
        save(item)
        if commit:
            require(item.get("archive") and item["reports"], "verified reports required")
            item["commit"] = local_commit(item, row)
            save(item)
    return item
