"""Stage-independent training and audit delivery, also used for repair without recomputation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

import experiment_archive as ar
import experiment_index as idx
import data_root as dr


def _error(item, exc):
    message = f"{type(exc).__name__}: {exc}"
    item["failure"] = public(message)[:360]
    item["detail"] = message
    idx.update(item)


def public(text):
    for key, value in sorted(os.environ.items(), key=lambda kv: -len(kv[1])):
        if key.startswith("TRAFFICFLOW_") and value.startswith("/") and len(value) > 1:
            text = text.replace(value, "$"+key)
    return re.sub(r"(?<!\w)/(?:home|mnt|data[0-9]*|scratch|tmp|storage|export)/[^\s，。)]+", "$ARCHIVE", text)


def training_info(path):
    info = dr.parse_canonical_run(path)
    ar.require(info and path.is_dir(), path)
    cfg = {}
    for name in ("run_metadata.json", "resolved_config.json"):
        record = path / name
        if record.is_file():
            obj = ar.read(record)
            if isinstance(obj.get("config"), dict):
                cfg.update(obj["config"])
            cfg.update(obj)
    info.pop("results_root")
    if "city" in info:
        for field in ("city", "revision", "physical_definition_version", "model_name",
                      "observation_key", "input_type", "target_type", "experiment_id", "dataset_id",
                      "model_seed", "run_id"):
            ar.require(str(cfg.get(field)) == info[field], f"{field} mismatch: {path}")
        for field in ("task", "schedule_seed", "fit_sampling_seed", "package_sha256", "source_version"):
            info[field] = cfg[field]
        for field in ("feature_version", "release", "schedule_sha256", "test_schedule_sha256",
                      "test_schedule_seed", "observation_receipt_sha256"):
            if field in cfg:
                info[field] = cfg[field]
    ds = info["dataset_id"]
    info.update(frequency=ds.split("_")[1] if ds.startswith("variable_") else ds,
                train_sampling_seed=cfg.get("train_sampling_seed", cfg.get("sampling_seed", "未记录")),
                eval_sampling_seeds=cfg.get("evaluation_sampling_seeds", cfg.get("eval_sampling_seeds", "未记录")))
    for field in ("experiment_id", "dataset_id", "model_seed", "run_id"):
        if cfg.get(field) is not None:
            ar.require(str(cfg[field]) == info[field], f"{field} mismatch: {path}")
    return info


def conditions(info):
    return " ".join(f"{k}={v}" for k, v in info.items() if k not in ("experiment_id", "layout"))


def training_event(rel, batch=None):
    rel = Path(rel)
    parsed = dr.parse_canonical_run(rel)
    if not parsed:
        return None
    prefix = ar.results_prefix(rel)
    if not rel.is_relative_to(prefix / "datasets"):
        return None
    batch = ar.component(batch or os.environ.get("TRAFFICFLOW_BATCH_ID") or rel.name)
    item = idx.event("training", str(rel), batch)
    label = str(rel.relative_to(prefix / "datasets"))
    if "city" in parsed:
        label = f"{parsed['city']} {parsed['revision']} · {label}"
    item.update(identity=label, result_rel=str(rel))
    return item


def remember_run(rel):
    """Pin the actual code/batch before execution, without indexing a fictitious result."""
    item = training_event(rel)
    if item:
        with ar.locked(idx.control() / (item["key"] + ".lock")):
            state = idx.control() / (item["key"] + ".json")
            if not state.exists():
                item["scope"] = "已创建，尚未发布"
                idx.save(item)


def training_failure(rel, exc):
    item = training_event(rel)
    if item and not item.get("archive") and not item.get("failure"):
        item["scope"] = "训练或发布未完成"
        _error(item, exc)


def register_training(final, batch=None):
    final = Path(final).absolute()
    if not dr.parse_canonical_run(final) or not final.is_relative_to(dr.output_root()):
        return
    rel = final.relative_to(dr.output_root())
    item = training_event(rel, batch)
    if not item:
        return
    with ar.locked(idx.control() / (item["key"] + ".lock")):
        item = training_event(rel, item["batch"])
        if not item.get("archive"):
            item["time"] = idx.timestamp()
        item["scope"] = "正式发布已验收"
        item.pop("failure", None)
        idx.save(item)
        try:
            info = training_info(final)
            if "city" in info:
                meta = ar.read(final / "run_metadata.json")
                ar.require(meta["batch"] == item["batch"] and meta["result_rel"] == str(rel), final)
                item["code"] = ", ".join(meta["execution_commits"])
                item["scope"] = f"训练、主轮回载及两划分复算通过 · {meta['epochs']} 轮"
            item["conditions"] = conditions(info)
            item["archive"] = ar.archive(final, rel, info)
        except Exception as exc:
            item.pop("archive", None)
            _error(item, exc)
            raise
        return idx.update(item)


def run_sources(source, runs=()):
    """Extract canonical leaves only. An explicit source list covers protocols using opaque run keys."""
    leaves = set()

    def add(raw, required=False):
        parts = Path(str(raw)).parts
        if "training_results_3s" not in parts:
            ar.require(not required, f"expected complete training path: {raw}")
            return
        start = parts.index("training_results_3s") - 1
        ar.require(start >= 0, raw)
        for length in (12, 11):
            rel = Path(*parts[start:start+length])
            if rel.is_relative_to(ar.RESULTS / "datasets") and dr.parse_canonical_run(rel):
                leaves.add(rel)
                return
        ar.require(not required, f"invalid source run: {raw}")
    for path in runs:
        add(path, required=True)
    supplied = os.environ.get("TRAFFICFLOW_AUDIT_SOURCES")
    if supplied:
        for path in ar.read(Path(supplied))["runs"]:
            add(path, required=True)
    pattern = re.compile(r"xuancheng26/training_results_3s/datasets/(?:[\w.-]+/){6}(?:training/)?seed_\d+/[\w.-]+")
    for file in source.rglob("*"):
        if file.is_file() and file.suffix in {".json", ".csv", ".jsonl"} and file.stat().st_size <= 4_000_000:
            for match in pattern.finditer(file.read_text(encoding="utf-8-sig")):
                add(match.group())
    records = {}
    for rel in sorted(leaves):
        root = ar.cpu_root()
        folder = ar.safe(root, rel)
        marker = ar.safe(root, ar.REGISTRY / "objects" / ar.identifier(str(rel)) / "verified.json")
        info = training_info(folder)
        if marker.exists():
            receipt = dict(path=str(rel), receipt=str(marker.relative_to(root)), sha256=ar.sha(marker))
            ar.verify(receipt)
            ar.require(ar.read(marker)["identity"] == info, rel)
        else:
            # Historical source: verify in place, keep the training directory read-only.
            ar.require((folder / "run_metadata.json").is_file() or (folder / "resolved_config.json").is_file(), rel)
            receipt = ar.archive(folder, rel, info)
        records[str(rel)] = dict(**info, receipt=receipt["receipt"], sha256=receipt["sha256"])
    return records


def report_target(path):
    path = Path(path).absolute()
    rel = path.relative_to(dr.code_root())
    ar.require(len(rel.parts) >= 2 and rel.parts[0] == "analysis", rel)
    ar.safe(dr.code_root(), rel)
    return rel


def audit_failure(module, exc, *, batch=None, key=""):
    batch = batch or os.environ.get("TRAFFICFLOW_BATCH_ID") or module
    item = idx.event("failure", [module, key], batch)
    item.update(identity=module, scope="未完成，保留仓外原件")
    _error(item, exc)


def deliver(source, destination, *, batch=None, generation=None, runs=(), commit=False,
            scope="覆盖与科学 QC 见报告和原件", module=None, reports=None, independent=False):
    """Seal one scientific product and refresh the index even without a commit request."""
    source = Path(source).absolute()
    ar.require(source.resolve() == source and not source.is_relative_to(dr.code_root()), source)
    runs = sorted({str(p) for p in runs})
    rel = report_target(destination)
    module = ar.component(module or rel.parts[1])
    batch = ar.component(batch or os.environ.get("TRAFFICFLOW_BATCH_ID") or
                         next((p for p in reversed(rel.parts) if re.match(r"\d{8}T", p)), module))
    generation = generation or os.environ.get("TRAFFICFLOW_AUDIT_GENERATION")
    if not generation:
        try:
            generation = ar.identifier(ar.snapshot(source))[:20]
        except Exception as exc:
            audit_failure(module, exc, batch=batch, key=str(rel))
            raise
    generation = ar.component(str(generation))
    records = {}
    identity = [module, batch, generation, str(rel), runs]
    item = idx.event("audit", identity, batch)
    item.update(identity=f"{module} / {generation}", source=str(source), destination=str(rel),
                generation=generation, scope=public(str(scope)), module=module, inputs=runs,
                expected=list(reports) if reports is not None else None, independent=independent)
    item.pop("failure", None)
    idx.save(item)
    try:
        records = run_sources(source, runs)
        ar.require(not independent or not records, "unexpected training reference in independent audit")
        parents = {dr.training_candidates(Path(path))[1].parents[1] for path in records}
        if len(parents) == 1:
            target = dr.audit_generation_dir(next(iter(parents)), module, batch, generation)
        else:
            target = ar.RESULTS / "audits" / module / batch / "products" / "report" / "all" / generation
            shared = ar.cpu_root() / ar.RESULTS / "audits"
            if source.is_relative_to(shared) and source.name == generation and batch in source.parts:
                target = source.relative_to(ar.cpu_root())
        item["runs"] = "训练不适用" if independent else "来源见原始协议，未解析运行"
        if records:
            item["runs"] = f"{len(records)} 条训练 · 见核验清单 identity.runs"
            item["conditions"] = " · ".join(sorted({v["dataset_id"]+"/"+v["observation_key"]+"/"+v["experiment_id"]
                                                    for v in records.values()}))[:680]
        item["archive"] = ar.archive(source, target, dict(module=module, batch=batch, generation=generation, runs=records))
    except Exception as exc:
        item.pop("archive", None)
        _error(item, exc)
        raise
    idx.save(item)
    try:
        return report_delivery(item, reports, commit)
    except Exception as exc:
        if item["index"] != "written":
            _error(item, exc)
        raise


def report_delivery(item, reports=None, commit=False):
    receipt = item["archive"]
    source = ar.verify(receipt)
    paths = list(reports) if reports is not None else [
        str(p.relative_to(source)) for p in sorted(source.rglob("*.md"))
        if p.name.lower() in idx.NARRATIVES and not {"raw", "tables", "shards"}.intersection(p.relative_to(source).parts)]
    item["expected"] = paths
    item.pop("failure", None)
    payload = {}
    for name in paths:
        report = ar.safe(source, name)
        ar.require(report.is_file() and report.name.lower() in idx.NARRATIVES, report)
        body = public(idx.report_bytes(report.read_bytes()))
        body += (f"\n\n## 归档交接\n\n批次 {item['batch']}，代次 {item['generation']}。"
                 f"来源 {item['branch']} @ {item['code']}。\n\n{item['scope']}。"
                 f"CPU2 已逐文件验收 {receipt['files']} 件。\n\n"
                 f"- 原件 " + chr(96) + receipt["path"] + chr(96) + "\n"
                 f"- 清单 " + chr(96) + receipt["receipt"] + chr(96) + "\n")
        payload[str(Path(item["destination"]) / name)] = body.encode()
    return idx.update(item, payload, commit)


def retry(key, *, commit=False):
    """Repair delivery only. Never launch a solver, training job or audit."""
    item = ar.read(ar.safe(idx.control(), ar.component(key)+".json"))
    ar.require(item["key"] == key and item["branch"] == idx.ref(), key)
    if item["kind"] == "failure":
        return idx.update(item)
    if item["kind"] == "training":
        ar.require(item.get("archive") or item.get("scope") == "正式发布已验收", "repeat publication acceptance first")
        return register_training(dr.output_root()/item["result_rel"], item["batch"])
    if not item.get("archive"):
        return deliver(item["source"], dr.code_root()/item["destination"], batch=item["batch"],
                       generation=item["generation"], scope=item["scope"], module=item["module"], commit=commit,
                       runs=item.get("inputs", ()), reports=item.get("expected"), independent=item.get("independent", False))
    return report_delivery(item, item.get("expected"), commit)


def accepted(item, *, committed=False):
    if not isinstance(item, dict) or item.get("index") != "written" or not item.get("archive") or item.get("failure"):
        return False
    if item.get("branch") != idx.ref():
        return False
    ar.verify(item["archive"])
    root = dr.code_root()
    text = (root/idx.INDEX).read_text(encoding="utf-8")
    if idx.merge(text, item["key"], idx.describe(item)) != text:
        return False
    if not all(ar.sha(ar.safe(root, p)) == h for p,h in item["reports"].items()):
        return False
    if committed:
        sha = item.get("commit", "")
        if not re.fullmatch("[a-f0-9]{40}", sha):
            return False
        idx.git("merge-base", "--is-ancestor", sha, idx.head())
        committed_index = idx.blob_at(sha, idx.INDEX).decode()
        return (idx.merge(committed_index, item["key"], idx.describe(item)) == committed_index
                and bool(item["reports"]) and all(idx.blob_at(sha, p) == (root/p).read_bytes() for p in item["reports"]))
    return True


def deliver_package(source, module, folder="", **options):
    return deliver(source, dr.code_root()/"analysis"/module/folder, module=module, **options)


def handoff(source, destination, **options):
    """Bind an exact logical report directory to a verified, external generation."""
    item = deliver(source, destination, **options)
    pointer = idx.control()/"reports"/(ar.identifier([idx.ref(), item["destination"]])+".json")
    ar.record(pointer, item)
    return item


def for_report(destination):
    rel = str(report_target(destination))
    pointer = idx.control()/"reports"/(ar.identifier([idx.ref(), rel])+".json")
    item = ar.read(pointer)
    ar.require(item["destination"] == rel and item["branch"] == idx.ref() and accepted(item), rel)
    return item


def originals(destination):
    return ar.verify(for_report(destination)["archive"])


def commit_report(destination, branch):
    ar.require(idx.ref() == branch, "experiment branch changed")
    item = for_report(destination)
    result = retry(item["key"], commit=True)
    ar.require(accepted(result, committed=True), "local report commit pending")
    return result["commit"]
