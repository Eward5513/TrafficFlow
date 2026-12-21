"""Independent, validation-locked AFR width masks. No models, hidden arrays or oracle labels."""
import numpy as np

from MSTT.data.local_calibration import array_sha, load_day
from MSTT.local_protocol import (
    AUDIT, BASE, N, SIDES, SIZE, SPEC, W, atomic, checked, digest, package, product_of,
    read, ref, require, seal, sha, unseal, write)
from MSTT.local_training import constant
from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.design import GEN, review
from analysis.mstt_auto_functional_routing.oracle_learnability.expert_function.source import local
from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.inventory import SHARD
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import STATES


def sources(key, test):
    folder = review()
    manifest = folder/"artifact_manifest.json"
    require(sha(manifest) == SPEC["v5_manifest"], manifest)
    docs = read(manifest)
    require(docs["generation"] == GEN and docs["status"] == "complete", GEN)
    records = {r["path"]: r for r in docs["files"]}
    for name in ("QC.json", "cache_manifest.json", "dataset_manifest.json"):
        require(sha(folder/name) == records[name]["sha256"], name)
    qc = read(folder/"QC.json")
    require(qc["passed"] and qc["generation"] == GEN and qc["status"] == "complete"
            and (qc["trained"], qc["audits"], qc["thresholds"]) == (50, 24, 8)
            and records["cache_manifest.json"]["sha256"] == SPEC["v5_cache"], GEN)
    view = read(folder/"dataset_manifest.json")[key]
    cache = read(folder/"cache_manifest.json")[("test/" if test else "cache/")+key]
    expert = view["expert"]
    require(view["key"] == key and expert["job"]["name"] == {"C":"ffn_competition","E":"head_competition"}[key[0]]
            and cache["checkpoint_sha"] == view["checkpoint_sha"] == expert["identity"]["files"]["best_checkpoint.pt"]
            and sum(b["origin"] == "v3" for b in view["blocks"]) == (9 if key == "C_1h" else 0), key)
    return view, cache


def fallback(key, test, view, cache, entry, raw):
    # Accepted Stack packages stored both unsliced inflows before their second windowing step.
    name = "timee_afr_expert_feature_regression_stage2_gpu4"
    stage = "test_data" if test else "prepare"
    path = BASE/"operations/mstt_auto_functional_routing"/name/"receipts"/key/(stage+".json")
    link = unseal(path, {})
    done = unseal(checked(local(link["receipt"])), dict(stage=stage, key=key, status="complete",
                                                      signature=link["signature"]))
    src = checked(local(done["product"]))
    pack = read(src)
    row = next(r for r in pack["days"] if r["block"] == entry["block"])
    require(pack["view_sha"] == digest(view) and pack["cache_sha"] == digest(cache)
            and pack["checkpoint_sha"] == cache["checkpoint_sha"] and pack["feature_slots"] == [11, 287]
            and row["final_sha"] == entry["physical_sha"]["final"] and row["physical"] == entry["file"]["sha256"]
            and row["sequence"] == entry["sequence_sha"], src)
    file = src.parent/(row["block"]+".npz")
    require(sha(file) == row["sha256"], file)
    with np.load(file) as z:
        x = z["z"]
        require(x.shape == (W, N, 3) and np.array_equal(x[..., 0], raw[..., 3])
                and np.array_equal(z["y"], raw[..., -1:]), file)
        return x[..., 1:], ref(file)


def physical(entry, raw):
    item = local(entry["file"])
    path = checked(item)
    require(path.name == "physical.npz" and item["arrays"] == SHARD, path)
    with np.load(path) as z:
        require(set(z.files) == set(SHARD), path)
        arrays = {k: z[k] for k in ("x", "y", "final")}
    for k, x in arrays.items():
        require([list(x.shape), str(x.dtype)] == SHARD[k] and np.isfinite(x).all()
                and array_sha(x) == entry["physical_sha"][k], (path, k))
    require(np.array_equal(arrays["y"][:, 0], raw[..., -1].reshape(-1))
            and np.array_equal(arrays["x"], raw[..., [3, 7, 8]].reshape(SIZE, 3)), path)
    return arrays["final"][..., STATES.index("inflow")].reshape(W, N, 2), None


def build(key, test, tick):
    freq = key.split("_", 1)[1]
    doc = package(freq, test)
    view, cache = sources(key, test)
    require(view["nodes"] == doc["edges"] and view["job"]["dataset"] == doc["source"]["dataset"], key)
    cuts = SPEC["cuts_and_counts"][key][:3]
    entries = {r["block"]: r for r in cache["blocks"]}
    blocks = {f"{b['split']}_{b['seed']}_{b['date']}": b for b in view["blocks"]}
    require(len(entries) == len(cache["blocks"]) == len(doc["rows"]) and len(blocks) == 65, key)
    dest = AUDIT/"masks"/key
    masks, proof = {}, {}
    counts = {}
    for row in doc["rows"]:
        tag = row["tag"]
        tick(tag)
        entry, block = entries[tag], blocks[tag]
        require(entry["source"] == digest(block) and row["rest"] == block["daytype"]
                and entry["sequence_sha"] == row["sequence_sha"] and not entry["qc"]["issues"]
                and all(row["files"][k] == v["sha256"] for k, v in block["inputs"].items())
                and block["target_sha"] == row["target_sha"] == entry["physical_sha"]["y"]
                and block["observed_sha"] == row["observed_sha"] == entry["physical_sha"]["x"], tag)
        identity = digest([digest(entry), row["identity"], cuts, key])
        index = dest/(tag+".json")
        if index.exists():
            info = unseal(index, dict(identity=identity))
            try:
                checked(info["mask"])
            except (OSError, ValueError):
                index.rename(index.with_suffix(".broken"))
        if not index.exists():
            raw = load_day(row)
            try:
                pair, alt = physical(entry, raw)
            except (OSError, ValueError):
                pair, alt = fallback(key, test, view, cache, entry, raw)
            w = np.abs(pair[..., 0].astype(float)-pair[..., 1].astype(float))
            q = np.where(w == 0, 0, 1+np.searchsorted(cuts, w, side="left")).astype(np.uint8)
            require(np.array_equal(q == 4, w > cuts[2]), tag)
            path = dest/(tag+".npy")
            with atomic(path) as out:
                np.save(out, q, allow_pickle=False)
            info = dict(identity=identity, mask=ref(path), zero=int((w == 0).sum()),
                        ties=[int((w == v).sum()) for v in cuts], q4=int((q == 4).sum()),
                        fallback=alt, origin=block["origin"], physical=entry["file"]["sha256"],
                        final=entry["physical_sha"]["final"], sequence=entry["sequence_sha"])
            seal(index, info)
        masks[tag], proof[tag] = info["mask"], info
        split = row["split"]
        counts[split] = counts.get(split, 0)+info["q4"]
    for split, n in counts.items():
        require(n == SPEC["cuts_and_counts"][key][3+SIDES.index(split)], (key, split, n))
    result = dict(key=key, counts=counts, cuts=cuts, cut_source=SPEC["cut_source"], masks=masks, proof=proof,
                  checkpoint=view["checkpoint_sha"], cache=digest(cache), manifest=SPEC["v5_cache"])
    if not test:
        result["constant"] = constant(doc["rows"], masks)
    else:
        result["lock"] = sha(product_of("cache_q", key))
    path = dest/("test.json" if test else "cache.json")
    write(path, result)
    return path
