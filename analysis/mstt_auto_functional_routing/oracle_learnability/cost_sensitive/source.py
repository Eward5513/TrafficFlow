"""Read-only provenance. Only the evaluation worker opens v2 test arrays."""
import json
from pathlib import Path
import subprocess

from data_root import code_root
from ..evidence import catalog, check, verify
from ..frozen.inventory import SCHEMA, SHARD, stamp
from ..frozen.plan import classifier_plan
from ..frozen.store import (KEYS, PROTOCOL, checked, layout, load, ref, same_identity, tag,
                            unseal, validate_manifest)
from ..protocol import SIZE, digest, paths, read, records, require, write
from .design import BA, FAILED, GEN, MAE, OLD, REPAIR, REVIEW, RUN, SIGNATURE, archive


def inventory():
    folder = archive()
    root = code_root()
    export = folder/"export_manifest.json"
    blob = subprocess.check_output(["git", "rev-parse", f"{REVIEW}:{export.relative_to(root)}"],
                                   cwd=root, text=True).strip()
    require(blob == subprocess.check_output(["git", "hash-object", str(export)], text=True).strip(),
            "review export manifest differs from pinned commit")
    manifest = read(export)
    same_identity(manifest, dict(batch=OLD, source_generation=GEN, source_signature=SIGNATURE, source_commit=RUN))
    for row in manifest["files"]:
        check(folder/row["archive_path"], row)
    original = folder/"source_evidence/artifact_manifest.json"
    artifact = read(original)
    same_identity(artifact, dict(signature=SIGNATURE, generation=GEN))
    for row in artifact["files"]:
        check(folder/row["path"], row)
    status = read(folder/"source_evidence/status_main.json")
    raw = paths(OLD)[0]/"reports/main"/SIGNATURE/GEN
    require(status["status"] == "partial" and status["generation"] == GEN and
            Path(status["raw"]) == raw and status["product"] == dict(ref(original), path=str(raw/original.name))
            and not read(folder/"QC.json")["passed"], "historical partial status")
    main = unseal(folder/"source_evidence/main/receipt.json", dict(signature=SIGNATURE, generation=GEN))
    require(main["product"] == status["product"], "historical report receipt")
    # In-process resume must see the same JSON types as workers reading request.json.
    info, items = json.loads(json.dumps(catalog(), ensure_ascii=False, allow_nan=False))
    inp = read(folder/"input_manifest.json")
    require(inp["commit"] == RUN and inp["batch"] == OLD and digest(inp["source"]) == digest(info),
            "original CPU/GPU sources")
    daily = Path(info["archive"])/"metrics_by_date.csv"
    require(checked(inp["daily_metrics"]) == daily, "daily control source")
    rows = list(records(daily))
    for item in items.values():
        item["daily"] = [r for r in rows if r["run_id"] == item["job"]["run_id"]]
    return dict(review_commit=REVIEW, execution_commit=RUN, generation=GEN, signature=SIGNATURE,
                export=ref(export), original=ref(original), gpu=info, daily=ref(daily),
                historical_qc="partial", upstream_code=inp["code"], stamps=inp["stamps"]), items


def controls(items, key):
    freq = key.split("_")[1]
    result = []
    def aligned(rows):
        return {(r["split"], int(r["seed"]), r["date"], r["target_sha"]) for r in rows
                if int(r["support"]) == SIZE}
    expected = aligned(items[key]["daily"])
    require(len(expected) == 45, "source dates")
    for name, group in (("Base", "Base"), ("random", "B" if key.startswith("C") else "D")):
        rows = items[group+"_"+freq]["daily"]
        require(len(rows) == 45 and aligned(rows) == expected, name)
        result.extend(dict(r, reference=name) for r in rows)
    return result


def receipt(stage, key, inp):
    r = inp["upstream"][stage][key]
    expected = dict(stage=stage, key=key, generation=GEN, status="complete")
    path = paths(OLD)[0]/"operations"/GEN/stage/key/"receipt.json"
    require(unseal(path, expected) == r and Path(r["attempt"]) == path.parent, path)
    return r


def historic_request(key, item, info):
    folder = paths(OLD)[0]/"operations"/GEN/"extract"/key
    req = read(folder/"request.json")
    inp = read(archive()/"input_manifest.json")
    original = dict(key=key, stage="extract", code=inp["code"]["extract"], protocol=PROTOCOL,
                    item=item, info=info, schema=SCHEMA, stamp=inp["stamps"][key],
                    environment={k: inp["versions"][k] for k in ("torch", "numpy", "python")})
    signature = digest(original)
    same_identity(req, dict(**original, generation=GEN, signature=signature, attempt=str(folder)))
    require(stamp(item) == req["stamp"] and
            Path(req["folder"]) == paths(OLD)[0]/"features"/key/signature, "historical input identity")
    require(item["identity"] == read(archive()/"checkpoint_manifest.json")["expected"][key],
            "archived best-by-inflow checkpoint identity")
    if key == REPAIR:
        failure = unseal(archive()/"failures/C_1h/receipt.json",
                         dict(key=key, status="blocked", signature=FAILED, generation=GEN))
        require(signature == FAILED and unseal(folder/"receipt.json", {}) == failure, "failed extraction")
    else:
        require(signature == receipt("extract", key, inp)["signature"], "historical signature")
    return req


def validate_arrays(x, block):
    import numpy as np
    from ..samples import array_sha, errors, near, winner
    require({k: [list(v.shape), str(v.dtype)] for k, v in x.items()} == SHARD and
            all(np.isfinite(v).all() for v in x.values()) and (x["fixed"] <= 1).all(), "daily schema")
    for field, h in (("x", "observed_sha"), ("y", "target_sha")):
        require(array_sha(x[field]) == block[h], f"{tag(block)} {field}")
    e = errors(x)
    loss = sum(w*np.abs(x[k]-x["y"][:, None, :]).mean(2) for k, w in (("final", 1.), ("raw", .5)))
    require(np.allclose(loss, x["loss"], atol=1e-5, rtol=1e-5), "physical production loss")
    exact = winner(x["loss"], x["fixed"])
    expected = dict(error=e, delta=e[:, 1]-e[:, 0], inflow=winner(e, x["fixed"]),
                    inflow_tie=e[:, 0] == e[:, 1], inflow_near=near(e), exact=exact,
                    task_tie=x["loss"][:, 0] == x["loss"][:, 1], task_near=near(x["loss"]),
                    production=np.where(near(x["loss"]), x["fixed"], exact), route=x["logits"].argmax(1))
    for field, v in expected.items():
        require(np.array_equal(v, x[field]), f"{tag(block)} {field}")


def validated(block):
    checked(block["file"])
    x = load(block)
    validate_arrays(x, block)
    return x


def validate_order(dataset, info):
    require(dataset["nodes"] == info["nodes"] and dataset["states"] == info["states"], "node/state order")
    days = {}
    for b, spec in zip(dataset["blocks"], layout(dataset["source"]["job"]), strict=True):
        same_identity(b, spec)
        require(b["daytype"] == info["daytypes"][b["date"]] and b["file"]["arrays"] == SHARD
                and days.setdefault(b["date"], b["target_sha"]) == b["target_sha"], tag(b))
    require(len(days) == 29, "split coverage")


def historical(req):
    key, item, info = req["key"], req["item"], req["info"]
    require(key in KEYS and key != REPAIR, key)
    old = historic_request(key, item, info)
    folder = archive()
    inp = read(folder/"input_manifest.json")
    result = receipt("extract", key, inp)
    source = verify(item, info)
    path = checked(result["product"])
    ds = validate_manifest(path)
    require(path == Path(old["folder"])/"generations"/GEN/"dataset_manifest.json" and
            read(folder/"dataset_manifest.json")[key] == dict(content=ds, manifest=result["product"])
            and ds["source"] == source and ds["schema"] == SCHEMA and ds["signature"] == old["signature"]
            and ds["key"] == key and ds["protocol"] == PROTOCOL, "historical dataset")
    validate_order(ds, info)
    train = read(checked(result["train_inputs"]))
    unseal(Path(old["folder"]).parent/"source.json", dict(key=key, stamp=old["stamp"],
           job=digest(item["job"]), train_sha=ds["train_sha"]))
    gate = read(checked(result["first_day"]))
    require(train["checkpoint_sha"] == train["computed_sha"] == ds["train_sha"] and
            gate["qc"]["issues"] == [] and tag(gate) == ds["first_block"] and
            len(ds["seed_replay"]) == 10 and not any(r["issues"] for r in ds["seed_replay"]), "v2 replay")
    view = read(checked(result["fit_view"]))
    require(Path(result["fit_view"]["path"]) == path.parent/"fit_view.json" and
            view == dict(signature=ds["signature"], dataset_sha=digest(ds),
                         blocks=[b for b in ds["blocks"] if b["split"] != "test"]), "v2 fit view")
    for b in ds["blocks"]:
        name = tag(b)
        expected = Path(old["folder"])/(name+"_"+b["generation"]+".npz")
        require(Path(b["file"]["path"]) == expected == expected.resolve() and
                expected.stat().st_size == b["file"]["bytes"] and
                unseal(Path(old["folder"])/(name+".json"), dict(signature=ds["signature"])) == b,
                f"sealed shard {name}")
        require(train["files"][name] == b["inputs"] if b["split"] == "train" else not b["qc"]["issues"], name)
    fit = receipt("fit", key, inp)
    lock = read(checked(fit["product"]))
    require(Path(fit["product"]["path"]) == Path(fit["attempt"])/"selection_lock.json" and
            lock == read(folder/"selection_lock.json")[key] and lock["dataset_sha"] == digest(ds)
            and lock["plan_sha"] == digest(classifier_plan()) and lock["generation"] == GEN and
            lock["signature"] == fit["signature"], "P_CE lock")
    slot = lock["methods"]["mlp96"]
    require(slot["status"] == "trained" and set(slot["best"]) == {BA, MAE}, "v2 MLP")
    classifier_path = paths(OLD)[0]/"classifiers"/key/lock["signature"]/"mlp96"
    for record in [slot["history"], *(b["file"] for b in slot["best"].values())]:
        p = Path(record["path"])
        require(p.parent == classifier_path and p.resolve() == p, "canonical P_CE path")
    history = read(checked(slot["history"]))
    for purpose, best in slot["best"].items():
        checked(best["file"])
        choose = min if purpose == MAE else max
        row = choose(history, key=lambda r: r["validation"][purpose.removeprefix("best_")])
        require(row["step"] == best["step"] and row["validation"] == best["validation"], purpose)
    ev = receipt("evaluate", key, inp)
    product = checked(ev["product"])
    require(product == paths(OLD)[0]/"evaluation"/key/ev["signature"]/GEN/"artifact_manifest.json",
            "historical decision directory")
    meta = read(product)
    same_identity(meta, dict(generation=GEN, signature=ev["signature"]))
    dp = product.parent/"decision_manifest.json"
    check(dp, next(r for r in meta["files"] if r["path"] == dp.name))
    decisions = read(dp)
    require(decisions == read(folder/dp.name)[key] and decisions["dataset_sha"] == digest(ds)
            and decisions["lock"] == fit["product"], "P_CE decisions")
    for entry, b in zip(decisions["files"], ds["blocks"], strict=True):
        p = product.parent/"decisions"/(tag(b)+".npz")
        require(entry["block"] == tag(b) and Path(entry["file"]["path"]) == p == p.resolve()
                and p.stat().st_size == entry["file"]["bytes"], p)
    return ds, dict(slot=dict(slot, origin="v2_mlp96"), constants=lock["constants"],
                    selection=fit["product"], decisions=decisions["files"])


def prepare(req, folder):
    if req["stage"] == "repair":
        from .repair import repair
        ds, previous = repair(req, folder), None
    else:
        ds, previous = historical(req)
    validate_order(ds, req["info"])
    identity = dict(key=req["key"], dataset_sha=digest(ds),
                    checkpoint_sha=ds["source"]["identity"]["files"]["best_checkpoint.pt"])
    # The fit request never receives the full dataset or decision inventory.
    view = dict(**identity, blocks=[b for b in ds["blocks"] if b["split"] in ("train", "validation")],
                reference=previous and {k: previous[k] for k in ("slot", "constants")})
    attempt = Path(req["attempt"])
    write(attempt/"fit_view.json", view)
    write(attempt/"dataset.json", dict(**identity, dataset=ds, previous=previous))
    return dict(**identity, product=ref(attempt/"dataset.json"), fit_view=ref(attempt/"fit_view.json"))
