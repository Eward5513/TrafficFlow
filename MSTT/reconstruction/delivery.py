"""Bind the reviewed narrative to the frozen tables and every event of this batch."""
import hashlib

import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
from experiment_archive import identifier, read, require, sha

from . import dispatch, report, transfer
from .protocol import BATCH, MODULE, OLD, control, immutable, product


def events(plan, test):
    def audit(key):
        return idx.event("audit", [MODULE, plan["generation"], key], BATCH)

    progress = audit("progress")
    progress["archive"] = test
    yield progress, test
    for stage in ("validation", "seal", "test"):
        yield audit(stage), read(control() / (stage + "_archive.json"))
    for case in plan["cases"].values():
        for role, job in case["jobs"].items():
            run = job["run_id"]
            if role in OLD:
                source = product(plan, "validation") / case["key"] / "sources" / (role + ".json")
                proof = read(source)["receipt"]
                require(proof["sha256"] == job["receipt_pin"] and proof["path"] == job["result_rel"], run)
                yield audit("reuse_" + run), proof
            else:
                yield audit(run), read(control() / "ready" / (run + ".json"))["receipt"]
                item = delivery.training_event(job["result_rel"], BATCH)
                item["linked_audit_status"] = f'联合审计已通过 · {test["path"]} · {test["receipt"]}'
                yield item, read(transfer.published(plan, case, role))


def review(plan):
    """Only prose may be edited after the controller has delivered its tables."""
    journal = control()
    ready = read(journal / "delivery.json")
    test = read(journal / "test_archive.json")
    require(ready["plan"] == identifier(plan) and ready["test"] == test
            and ready["dispatch"] == dispatch.audit(plan)
            and ar.verify(test) == product(plan, "test"), "incomplete delivery")
    base = read(journal / "stages/archive.json")["code"]
    idx.git("merge-base", "--is-ancestor", base, "HEAD")
    idx.git("diff", "--quiet", "HEAD", "--", "MSTT")
    changes = idx.git("diff", "--name-only", base, "HEAD").decode().splitlines()
    require(set(changes) <= {"MSTT/reconstruction/delivery.py", "MSTT/split_prior.py", "MSTT/README.md"},
            ("changes outside delivery", changes))
    generated = report.render(plan).encode()
    name = transfer.report_path(plan)
    reviewed = ar.safe(dr.code_root(), name).read_bytes()
    digest = hashlib.sha256(reviewed).hexdigest()

    def tables(data):
        return [line for line in idx.report_bytes(data).splitlines() if line.startswith("|")]

    require(hashlib.sha256(generated).hexdigest() == ready["report"]
            and tables(generated) == tables(reviewed), "changed scientific tables")
    items = list(events(plan, test))
    rows = {}
    for item, receipt in items:
        require(item["batch"] == BATCH and item["code"] == plan["code"] and not item.get("failure")
                and item.get("archive") == receipt and item.get("reports") in
                ({}, {name: ready["report"]}, {name: digest}), item["key"])
        item["reports"] = {name: digest}
        rows[item["key"]] = identifier(idx.describe(item))
    require(len(items) == len(rows) == 36, "incomplete batch index")
    proof = dict(plan=identifier(plan), delivery=sha(journal / "delivery.json"), test=test,
                 base=base, implementation=idx.head(), changes=changes, generated=ready["report"],
                 report=digest, rows=rows)
    for filename, data in (("generated.md", generated), ("reviewed.md", reviewed)):
        path = journal / filename
        if not path.exists():
            ar.atomic(path, data)
        require(path.read_bytes() == data, path)
    for item, _ in items:
        idx.update(item)
    text = (dr.code_root() / idx.INDEX).read_text(encoding="utf-8")
    require(all(idx.merge(text, item["key"], idx.describe(item)) == text for item, _ in items), "index")
    immutable(journal / "reviewed.json", proof)
    print("reviewed", name, digest, len(rows), "rows", flush=True)


def committed(plan, commit):
    """Check the exact local commit and pin it in the external delivery records."""
    journal = control()
    proof = read(journal / "reviewed.json")
    name = transfer.report_path(plan)
    base = idx.git("rev-parse", commit + "^").decode().strip()
    require(proof["plan"] == identifier(plan) and proof["implementation"] == base
            and proof["delivery"] == sha(journal / "delivery.json")
            and proof["test"] == read(journal / "test_archive.json")
            and proof["generated"] == read(journal / "delivery.json")["report"] == sha(journal / "generated.md")
            and proof["report"] == sha(journal / "reviewed.md") == sha(dr.code_root() / name)
            and idx.blob_at(commit, name) == (journal / "reviewed.md").read_bytes(), "review binding")
    changed = set(idx.git("diff", "--name-only", base, commit).decode().splitlines())
    require(changed == {idx.INDEX, name}, changed)
    text = idx.blob_at(commit, idx.INDEX).decode()
    items = list(events(plan, proof["test"]))
    require(len(items) == len(proof["rows"]) == 36, "batch cardinality")
    for item, receipt in items:
        row = idx.describe(item)
        require(item["index"] == "written" and item["reports"] == {name: proof["report"]}
                and item["archive"] == receipt and proof["rows"][item["key"]] == identifier(row)
                and idx.merge(text, item["key"], row) == text, item["key"])
    lines = idx.git("diff", "--unified=0", base, commit, "--", idx.INDEX).decode().splitlines()
    edits = [s for s in lines if s.startswith(("+", "-")) and not s.startswith(("+++ ", "--- "))]
    require(len(edits) == len(items) and all(s.startswith("+| " + BATCH + " · ") for s in edits),
            "foreign index edits")
    for item, _ in items:
        item["commit"] = commit
        idx.save(item)
        require(read(idx.control() / (item["key"] + ".json")) == item, item["key"])
