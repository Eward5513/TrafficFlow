"""Read-only acceptance against immutable registrations before CPU2 archival and local report delivery."""
from collections import Counter
from pathlib import Path
import shutil
import uuid

import numpy as np

from data_root import output_root
from MSTT.data.mapped_windows import FIELDS, cache_intact
from MSTT.model.representation import slot_check
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CHECKPOINTS, MAIN, PROTOCOL, QUOTAS, SEEDS, check, csv_table, digest, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_single_frequency.archive import inventory
from ..delivery import deliver
from . import BATCH, C, FREQ, OLD, REPORT, REUSABLE, SNAPS, SPEC, Study, control, matrix
from .parts import verify
from .runtime import checked, identity
from .scheduler import DONE, TERMINAL, check_intervals, signature, target

LIFECYCLE = ("bind", "train", "publish", "archive")


def copy_file(src, dest, expected):
    check(src.is_file() and not src.is_symlink() and not dest.exists(), src)
    dest.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src, dest)
    check(sha(dest) == expected, f"changed while exporting {src}")


def source(study, spec, folder, result):
    key, job = study.source_job(spec["arm"])
    path = study.run(key)
    check(path.resolve() == path and path.is_relative_to(study.source), path)
    if spec["stage"] == "history":
        files = read(folder/"inventory.json")
        check(digest(files) == job["inventory_sha256"] == result["digest"], key)
        check(files == read(OLD/"history"/(key+".json")), key)
        check(all(job[k] == v for k, v in read(OLD/"sources.json")[key].items()), "history rebound")
    else:
        receipt = folder/"receipt.json"
        check(sha(receipt) == result["receipt_sha256"] == job["inventory_sha256"], key)
        doc = read(receipt)
        check(doc["status"] == "archived_on_cpu2" and doc["relative_path"] == job["relative"] and
              doc["key"] == key and doc["run_id"] == job["run_id"], key)
        files = doc["files_sha256"]
        train = study.part(spec["arm"], "train")
        marker = read(train/"training.json")
        evaluation = read(train/"evaluation.json")
        check(marker["marker_sha256"] == files["training_finished.json"] and
              marker["history_sha256"] == files["training_history.json"], "changed training history")
        check(evaluation["checkpoints"] == job["checkpoints"] ==
              {role: files[name] for role, name in CHECKPOINTS.items()}, "changed evaluation checkpoints")
        check(evaluation["comparison"] == read(path/"checkpoint_comparison.json"), "changed comparison")
        official = output_root()/job["relative"]
        if official != path:
            check(inventory(official) == files, f"official changed {key}")
    check(inventory(path) == files, f"archive changed {key}")
    return job


def verify_job(study, spec, folder, result):
    stage, arm = spec["stage"], spec["arm"]
    if stage == "prepare":
        for rel, value in read(folder/"inputs.json").items():
            check(sha(study.input/rel) == value, rel)
        for p in (folder/"mapped").glob("*.json"):
            manifest = read(p)
            directory = Path(manifest["directory"])
            check(cache_intact(manifest) and read(directory/"manifest.json") == manifest, p)
            for field in FIELDS:
                check(sha(directory/(field+".npy")) == manifest["content_sha256"][field], p)
        check(sha(study.cache/"traffic.npz") == read(folder/"data.json")["traffic_sha256"], "traffic cache")
        training = study.training()
        for side in ("A", "B"):
            check(digest(training[side]) == training["hashes"][side], side)
    elif stage == "package":
        leaf = study.packages/result["package"]
        for p in (folder/"classification").rglob("*"):
            if p.is_file():
                check(sha(leaf/p.relative_to(folder/"classification")) == sha(p), p)
    elif stage == "bind":
        binding = read(folder/"binding.json")
        check(sha(folder/"config.json") == binding["config_sha256"], arm)
        check(binding["run_id"] == study.settings["runs"][study.freq+"/"+binding["owner"]], arm)
        if arm in C:
            lock = read(folder/"locked.json")
            slot_check(lock["mapping"])
            check(lock["mapping"] == binding["slots"] and digest(binding["slots"]) == lock["sha256"], arm)
            check(read(folder/"config.json")["representation"]["slots"] == binding["slots"], arm)
        if binding["owner"] != arm:
            check(arm in C and binding["owner"] in C[:C.index(arm)], "illegal reuse")
            original = read(study.part(binding["owner"], "bind")/"binding.json")
            for field in ("owner", "slots", "run_id", "structure", "input_identity"):
                check(original[field] == binding[field], (arm, field))
        return binding
    elif stage in ("history", "archive"):
        return source(study, spec, folder, result)
    elif stage == "train":
        check(result["epochs"] == 100 and result["evaluation"] == result["training"] == "complete", result)
        end = read(folder/"training.json")["end"]
        evaluation = read(folder/"evaluation.json")
        check(end["run_id"] == evaluation["run_id"] == result["run_id"] == study.settings["runs"][study.freq+"/"+arm]
              and end["committed_epoch"] == 99 and evaluation["seeds"] == list(SEEDS), "training evidence")
    elif stage == "prediction":
        check(result["seeds"] == list(SEEDS) and result["support"] > 0, folder)
        for s in SEEDS:
            check(read(folder/str(s)/"done.json")["result"]["windows"] == result["windows"], s)
    elif stage == "replay":
        rec = read(folder/"verification/done.json")["result"]
        check(rec["passed"] and [rec["role"], rec["split"], rec["seed"]] == spec["args"] and
              all(result[k] == v for k, v in rec.items()), folder)
    elif stage == "intervene":
        seed = spec["args"][-1]
        check(result["windows"] == QUOTAS[SEEDS.index(seed)] and result["seed"] == seed and
              result["conditions"] == ["baseline", *spec["conditions"]], folder)
    elif stage in ("directions", "graph"):
        check([result["side"], result["loss"]] == spec["args"][:2], folder)
        side = "A" if result["side"] == "A" else "B"
        check(result["probe"] == study.training()["hashes"][side], folder)
        if stage == "graph":
            check(result["edges"] > 0 and (folder/(result["loss"]+".npz")).is_file(), folder)
        else:
            check(result["epoch"] == spec["args"][2], folder)
    elif stage == "review":
        check(result["B"] == study.training()["hashes"]["B"] and result["loss"] == spec["args"][0] and
              set(result["groups"]) == {arm, C[C.index(arm)-1]} and
              all(v["roads"] == 984 for v in result["groups"].values()), folder)
    elif stage == "replacement":
        scores = read(folder/"replacement.json")
        check(result["B"] == study.training()["hashes"]["B"] and set(scores) == {arm, C[C.index(arm)-1]}
              and len({r["probe_batch"] for r in scores.values()}) == 1
              and all(r["count"] == len(study.training()["B"])*1406 and r["mapping"] == digest(study.mapping(k))
                      for k, r in scores.items()), folder)
    elif stage == "match":
        check(result["A"] == study.training()["hashes"]["A"] and result["epochs"] == SNAPS
              and all(result[a] == digest(study.mapping(a)) for a in ("C1", "C2")), folder)
    elif stage == "residual":
        check(result["available"] == (result["cells"] > 0) and result["source"] == "epoch100", folder)
    elif stage == "gradient":
        check([result["epoch"], result["side"]] == spec["args"] and
              result["probe"] == study.training()["hashes"][result["side"]], folder)
    elif stage == "cost":
        check(result["conditions"] == 4218, folder)


def collect(settings, tasks, state, out):
    jobs = state["jobs"]
    studies = {f: Study(settings, f) for f in FREQ}
    evidence, bindings, sources, compute = {}, {}, {}, []
    for key, spec in tasks.items():
        job = jobs[key]
        f, arm, stage = spec["freq"], spec["arm"], spec["stage"]
        study = studies[f]
        path = target(settings, spec)
        dest = out/"tables/details"/path.relative_to(Path(settings["root"])/"evidence")
        if job["status"] not in DONE:
            if job["status"] == "failed" and (path/"request.json").exists():
                check(read(path/"request.json")["signature"] == job["signature"], key)
                # Preserve completed subunits and both passes of unsuccessful replay as failed evidence.
                for p in path.rglob("*"):
                    if p.is_file() and not p.name.endswith(".tmp"):
                        dest = out/"failed"/key/p.relative_to(path)
                        # Interrupted gzip files may lack a trailer. Retain their exact bytes
                        # without asking the delivery table indexer to parse an incomplete CSV.
                        if p.name.endswith((".csv", ".csv.gz")) and not (p.parent/"done.json").exists():
                            dest = dest.with_name(dest.name+".partial")
                        copy_file(p, dest, sha(p))
            continue
        check(all(jobs[d]["status"] in DONE for d in spec["needs"]), key)
        if job["status"] == "reused":
            check(arm in C and stage in REUSABLE and jobs[f+"/"+arm+"/bind"]["status"] == "ok", key)
            alias = key.replace(f+"/"+arm+"/", f+"/"+study.owner(arm)+"/", 1)
            check(job["alias"] == alias and jobs[alias]["status"] == "ok"
                  and job["checksum"] == jobs[alias]["checksum"], key)
            continue
        inputs = {k: jobs[k]["checksum"] for k in spec["needs"]}
        sig = signature(settings, spec, inputs)
        check(job["signature"] == sig, key)
        done = verify(path, sig)
        check(job["checksum"] == done["checksum"], key)
        result = done["result"]
        record = verify_job(study, spec, path, result)
        if stage == "bind":
            bindings[f+"/"+arm] = record
        if stage in ("archive", "history"):
            sources[f+"/"+arm] = record
        compute.append(dict(job=key, gpu=spec["gpu"], stage=stage, elapsed=result["elapsed"],
                            peak_bytes=result.get("peak_allocated"), archive_bytes=result.get("bytes"),
                            failures=job["failures"], log=job["last"]["log"]))
        for name, value in done["files"].items():
            copy_file(path/name, dest/name, value)
        copy_file(path/"done.json", dest/"done.json", sha(path/"done.json"))
        evidence[key] = dest
    for key, job in jobs.items():
        if job["status"] == "reused":
            evidence[key] = evidence[job["alias"]]
    csv_table(out/"tables/resources.csv", compute)
    return evidence, bindings, sources, studies


def build(settings, tasks, state):
    from .summary import summarize, markdown
    ops = control()
    check(digest(tasks) == digest(matrix()) == settings["matrix"] and settings["batch"] == BATCH, "graph")
    check(all(settings[k] == v for k, v in checked(ops/"registration.json").items()), "registration")
    check(state["settings"] == digest(settings) and set(tasks) == set(state["jobs"]), "state")
    jobs = state["jobs"]
    check(all(j["status"] in TERMINAL for j in jobs.values()), "outstanding jobs")
    peak = check_intervals(state["leases"], final=True)
    check(peak == state["peak"], "peak")
    if peak:
        allowed = checked(ops/"allowed.json")
        check(state["allowed_sha"] == digest(allowed) and allowed["filters"] == settings["filters"] and
              all(e["uuid"] in allowed["upper"] for e in state["leases"]), "lease outside authorization")
    plan = checked(ops/"resource_plan.json")
    check(digest(plan) == settings["resource_sha"], "resource plan")
    root = Path(settings["root"])
    out = root/"reports"/uuid.uuid4().hex
    check(out.resolve() == out, out)
    out.mkdir(parents=True)
    evidence, bindings, sources, studies = collect(settings, tasks, state, out)
    from .effects import export
    interventions = export(out, settings, tasks, jobs, evidence)
    aliases = {k: v for k, v in bindings.items() if k.split("/")[1] != v["owner"]}
    def counts(stages):
        return Counter(jobs[k]["status"] for k, spec in tasks.items() if spec["stage"] in stages)
    training, publication, archives = (counts([s]) for s in LIFECYCLE[1:])
    # The official runner commits the training marker before its final evaluation.
    # A partial run can be counted here without accepting it for publication or reuse.
    evaluation = training.copy()
    for key, spec in tasks.items():
        if spec["stage"] != "train" or jobs[key]["status"] != "failed":
            continue
        from .sources import committed, locations
        _, _, run_id, _, temp, official = locations(studies[spec["freq"]], spec["arm"])
        marker = committed(official if official.exists() else temp, run_id)
        if marker:
            write(out/"failed"/key/"committed_training.json", marker)
            training["failed"] -= 1
            training["ok"] += 1
        else:
            evaluation["failed"] -= 1
            evaluation["blocked"] += 1
    audit = counts(set(t["stage"] for t in tasks.values())-set(LIFECYCLE))
    errors = {k: v for k, v in jobs.items() if v["status"] not in DONE}
    complete = not errors
    if complete:
        check(interventions["families"] == interventions["complete"] == 160, "incomplete intervention draws")
        check(len(evidence) == len(tasks) and len(bindings) == 32 and
              training["ok"] == archives["ok"] == publication["ok"] == 32-len(aliases), "incomplete training")
    phase = "complete" if complete else "partial" if evidence else "blocked"
    code = {"complete": 0, "partial": 3, "blocked": 4}[phase]
    attempted = sum("last" in jobs[k] for k, t in tasks.items() if t["stage"] == "train")
    coverage = dict(batch=BATCH, phase=phase, exit_code=code, complete=complete, logical_slots=32,
                    actual_started=attempted, actual_completed=training["ok"], equivalent=len(aliases),
                    accepted_reuse=archives["reused"], training=training, evaluation=evaluation,
                    publication=publication, archive=archives, audit=audit, interventions=interventions, errors=errors,
                    jobs=Counter(j["status"] for j in jobs.values()), peak_gpu=peak)
    summary = summarize(out, studies, evidence, bindings)
    manifest = dict(settings=settings, protocol=PROTOCOL, spec=SPEC, state=digest(state),
                    checked={k: j["checksum"] for k, j in jobs.items() if j["status"] in DONE},
                    sources=digest(sources), bindings=digest(bindings), coverage=digest(coverage))
    for name, doc in dict(manifest=manifest, coverage=coverage, summary=summary, sources=sources, aliases=aliases,
            mappings=bindings, plan=tasks, resource_plan=plan, leases=state["leases"], jobs=jobs,
            acceptance={k: j for k, j in jobs.items() if tasks[k]["stage"] in
                        ("static", "prediction", "intervene", "replay", "gradient", "update", "directions",
                         "graph", "replacement", "review", "match", "residual", "joint", "offline_graph")},
            QC=dict(complete=complete, peak_gpu=peak, verified_intervals=True, failures=errors, interventions=interventions,
                    signatures=len(evidence), inventory_checked=list(sources), paired=summary["paired"])).items():
        write(out/(name+".json"), doc)
    for name in ("resources.jsonl", "leases.jsonl", "allowed.json"):
        if (ops/name).exists():
            copy_file(ops/name, out/name, sha(ops/name))
    (out/"REPORT.md").write_text(markdown(coverage, summary, sources, aliases), encoding="utf-8")
    check(identity() == settings["identity"], "implementation drift during report")
    check(read(out/"manifest.json")["coverage"] == digest(read(out/"coverage.json")), "report consistency")
    from .verify_delivery import verify_delivery
    from experiment_delivery import for_report
    from experiment_archive import verify as verify_archive
    try:
        item = for_report(REPORT)
    except FileNotFoundError:
        item = None
    if item and read(verify_archive(item["archive"])/"coverage.json")["complete"]:
        original = verify_archive(item["archive"])
        check(read(original/"manifest.json") == read(out/"manifest.json") and
              read(original/"summary.json") == read(out/"summary.json"), "different accepted report")
    else:
        item = deliver(studies[FREQ[0]], out)
        original = verify_archive(item["archive"])
    verify_delivery(original)
    return dict(batch=BATCH, phase=phase, report=str(REPORT), cpu2=str(original), delivery=item, exit_code=code,
                delivery_sha256=sha(original/"delivery.json"), state=digest(state))


def query(args):
    from experiment_archive import verify as verify_archive, safe, scratch, identifier, locked
    from experiment_delivery import accepted as delivered
    from analysis.mstt_temporal_mix_e_stage2_audit.common import source_file
    accepted = checked(control()/"accepted.json") if (control()/"accepted.json").exists() else {}
    original = REPORT
    if accepted.get("delivery"):
        check(delivered(accepted["delivery"]), "report or index changed")
        original = verify_archive(accepted["delivery"]["archive"])
    receipt = source_file(original/"delivery.json")
    if accepted:
        check(sha(receipt) == accepted["delivery_sha256"], "delivery changed")
    files = read(receipt)["files"]

    def item(name):
        check(name in files, name)
        entry = files[name]
        logical = safe(original, name)
        if "parts" not in entry:
            p = source_file(logical)
        else:
            import shutil
            folder = scratch("share96_query", BATCH, identifier(entry))
            p = safe(folder, logical.name)
            with locked(folder/"rebuild.lock"):
                if not p.exists():
                    temp = safe(folder, "rebuild.tmp")
                    with temp.open("wb") as stream:
                        for part in entry["parts"]:
                            source = source_file(safe(logical.parent, part["name"]))
                            check(source.stat().st_size == part["bytes"] and sha(source) == part["sha256"], source)
                            with source.open("rb") as data:
                                shutil.copyfileobj(data, stream)
                    check(sha(temp) == entry["sha256"], name)
                    temp.replace(p)
        check(p.stat().st_size == entry["bytes"] and sha(p) == entry["sha256"], name)
        return p
    bindings = read(item("mappings.json"))
    sources = read(item("sources.json"))
    key = args.source
    if key not in sources and key not in bindings:
        key, = [k for k, v in sources.items() if v["run_id"] == key]
    f, arm = key.split("/")
    owner = bindings.get(key, {}).get("owner", arm)
    result = dict(source=key, owner=owner, run_id=sources.get(f+"/"+owner, {}).get("run_id"),
                  role=args.role, seed=args.seed, split=args.split)
    check(args.split != "train" or args.seed == 42, "training sampling seed")
    if args.node is not None or args.road_id is not None:
        record, = [r for r in rows(item(f"tables/roads/{f}.csv")) if
                   (r["road_id"] == args.road_id or int(r["node_index"]) == args.node)]
        result["road"] = record
    base = f"tables/details/{f}"
    if args.window is not None:
        window, = [r for r in rows(item(base+"/data/prepare/index.csv"))
                   if r["split"] == args.split and int(r["sampling_seed"]) == args.seed
                   and int(r["sample_index"]) == args.window]
        result["window"] = window
    if args.split != "train":
        folder = f"{base}/{owner}/prediction-{args.role}-{args.split}"
        if folder+"/moments.npz" in files:
            result["metrics"] = [r for r in rows(item(folder+"/metrics.csv"))
                                 if r["sampling_seed"] == str(args.seed) and r["axis"] == "all"]
            with np.load(item(folder+"/moments.npz")) as sums:
                for dim, index in (("road", int(result["road"]["node_index"]) if "road" in result else None),
                                   ("window", args.window)):
                    if index is not None:
                        result[dim+"_sums"] = {v: sums[v+"_"+dim][args.seed-42, index].tolist() for v in ("final", "raw")}
            if "window" in result and "road" in result:
                from .runtime import roots
                cpu2, _ = roots()
                job = sources[f+"/"+owner]
                path = Path("predictions")/f"seed_{args.seed}"/(args.split+".npz")
                if args.role != MAIN and not job["same_epoch"]:
                    path = Path("by_loss")/path
                loc = cpu2/job["relative"]/path
                check(loc == loc.resolve() and loc.is_relative_to(cpu2), loc)
                if job.get("share96"):
                    frozen = read(item(base+f"/{owner}/archive/receipt.json"))["files_sha256"]
                else:
                    frozen = read(item(base+f"/{owner}/history/inventory.json"))
                check(sha(loc) == frozen[str(path)], "query archive changed")
                i = int(result["road"]["node_index"])
                with np.load(loc) as pred:
                    check(pred["sample_index"][args.window] == args.window, "sample alignment")
                    result["values"] = {k: pred[k].reshape(-1, 1406, 4)[args.window, i].tolist()
                                        for k in ("y_raw", "pred_raw", "raw_pred_physical")}
    result["jobs"] = {k: j["status"] for k, j in read(item("jobs.json")).items() if k.startswith(key+"/")}
    return result
