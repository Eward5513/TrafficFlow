"""Full replay and matched diagnostic probes on disposable eval models."""
import time

import numpy as np
import torch

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import N_NODES, array_sha256
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CONDITIONS, MAIN, LOSS, PROTOCOL, QUOTAS, SEEDS, SPLITS, WEIGHTS, check, csv_table, digest, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import output_rows
from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
from analysis.mstt_temporal_mix_e_stage2_audit.prepare import open_data
from analysis.mstt_temporal_mix_e_stage2_audit.replay import (
    baseline, forward_probes, gradients, predict, probe_groups, replacements, summarize, swapped,
)
from analysis.mstt_temporal_mix_e_stage2_audit.worker import inventory


def conditions(job):
    if job["d_model"] == 80:
        names = ("nid", "tod", "st", "pe")
        plan = ["baseline", *("zero_"+n for n in names), *("mean_"+n for n in names)]
        plan += [f"permute_{n}_{seed}" for n in ("nid", "tod", "pe") for seed in SEEDS[:3]]
        plan += ["permute_st_42", "swap_class", "swap_hour"]
        for mode in WEIGHTS:
            plan += [f"st_{mode}_drop_{part}" for part in ("space", "time", "interaction")]
            plan += ["mu_interaction_"+mode, "pure_interaction_"+mode]
        return plan + [f"st_svd_{rank}" for rank in (16, 12, 8, 4)]
    base = ["nid", "tod", "jointhour"]
    if job["package_key"]:
        plan = list(CONDITIONS) + ["interaction_only_"+mode for mode in WEIGHTS]
        plan += ["swap_class", "swap_hour", "permute_st_42"]
        names = base + ["st", "pe"]
    else:
        names = base + (["adaptive"] if job["kind"] == "e" else [])
        plan = ["baseline", *("zero_"+n for n in names)]
        plan += [f"permute_{name}_{seed}" for name in base for seed in SEEDS[:3]]
        if "adaptive" in names:
            plan += ["permute_adaptive_42"]
    return plan + ["zero_tod_jointhour", "zero_nid_tod_jointhour", *("mean_"+n for n in names)]


def replacement(name, original, maps, parts):
    if name == "baseline":
        return {}
    if name.startswith("mean_"):
        key = name[5:]
        x = original[key]
        return {key: x.reshape(-1, x.shape[-1]).mean(0).expand_as(x)}
    if name == "permute_adaptive_42":
        return {"adaptive": original["adaptive"][:, maps["permute_nid_42"]["index"]]}
    if name.startswith("st_svd_"):
        rank = int(name.rsplit("_", 1)[1])
        st = original["st"]
        x = st.cpu().double().numpy().reshape(-1, st.shape[-1])
        mean = x.mean(axis=0)
        u, s, vh = np.linalg.svd(x-mean, full_matrices=False)
        check(0 < rank <= len(s), rank)
        value = mean + (u[:, :rank]*s[:rank]) @ vh[:rank]
        if rank == len(s):
            check(np.allclose(value, x, atol=1e-10, rtol=0), "full rank reconstruction")
        return {"st": st.new_tensor(value).reshape_as(st)}
    if name.startswith(("mu_interaction_", "pure_interaction_")):
        p = parts[name.split("_", 2)[2]]
        value = p["interaction"] + p["mu"] if name.startswith("mu_") else p["interaction"]
        return {"st": original["st"].new_tensor(value)}
    if name.startswith("interaction_only_"):
        p = parts[name.removeprefix("interaction_only_")]
        return {"st": original["st"].new_tensor(p["mu"] + p["interaction"])}
    if name == "swap_class":
        return {"st": original["st"].roll(1, dims=0)}
    if name == "swap_hour":
        x = original["st"]
        return {"st": x.reshape(len(x), 2, 24, x.shape[-1]).roll(1, dims=2).reshape_as(x)}
    if name == "permute_st_42":
        x = original["st"]
        return {"st": x.flatten(0, 1)[np.random.default_rng(42).permutation(len(x)*48)].reshape_as(x)}
    return replacements(name, original, maps, parts)


def probe_support(indexed, labels, context):
    groups, positions = indexed
    check(labels is not None and labels.shape == (N_NODES,), f"{context} seed=pooled class road labels")
    sizes = np.bincount(labels)
    support = {}
    for field, names in groups.items():
        for name in names:
            roads = int(sizes[name]) if field == "class" else N_NODES
            total = 0
            for seed in SEEDS:
                if field == "class":
                    windows = len(positions[seed, "all", "all"]) if roads else 0
                else:
                    windows = len(positions[seed, field, name])
                support[str(seed), field, name] = windows, roads
                total += windows
            for stat in ("pooled", "mean", "std"):
                support[stat, field, name] = total, roads

    quotas = {str(seed): n for seed, n in zip(SEEDS, QUOTAS, strict=True)}
    quotas["pooled"] = 128
    for seed, quota in quotas.items():
        total = support[seed, "all", "all"][0]
        check(total == quota, f"{context} seed={seed} all windows={total} expected={quota}")
        for field in ("date", "period"):
            count = sum(support[seed, field, name][0] for name in groups[field])
            check(count == total, f"{context} seed={seed} {field} windows={count} expected={total}")
        for name in groups["class"]:
            count, roads = support[seed, "class", name]
            check(not roads or count == total, f"{context} seed={seed} class={name} windows={count} expected={total}")
    return support


def diagnose(study, key, role, split, dest, progress):
    job = study.sources[key]
    freq = job["frequency"]
    prep = study.prep(freq)
    prefix = "" if split == "validation" else "test_"
    probes = list(rows(prep/(prefix+"windows.csv")))
    context = f"{key} role={role} split={split}"
    grad = [] if study.d80 else list(rows(prep/(prefix+"gradient_windows.csv")))
    sample_ids = {seed: [] for seed in SEEDS}
    previous = None
    for row in probes:
        seed, index = int(row["sampling_seed"]), int(row["sample_index"])
        check(seed in sample_ids, f"{context} seed={seed} all unexpected sampling seed")
        if study.d80:
            check(previous is None or previous < (seed, index), f"{context} seed={seed} all probe order {index}")
            previous = seed, index
        sample_ids[seed].append(index)
    for seed, count in zip(SEEDS, QUOTAS):
        full = set(sample_ids[seed])
        sub = {int(r["sample_index"]) for r in grad if int(r["sampling_seed"]) == seed}
        check(len(full) == count and len(sub) == (0 if study.d80 else 4) and sub <= full,
              f"{context} seed={seed} all probe membership")
    maps = read(prep/"permutations.json")
    for item in maps.values():
        check(digest(item["index"]) == item["sha256"], "permutation")
    run, model, tables, _ = restore(study, key, role, "cuda:0")
    parts = {}
    if job["package_key"]:
        for mode in WEIGHTS:
            with np.load(study.shard("static", key)/f"{role}_{mode}.npz") as src:
                parts[mode] = dict(src)
    if job["kind"] == "e":
        tables["adaptive"] = model.adaptive.adaptive_embedding
    labels = run.class_time_ids
    if labels is None:
        leaf = study.sources[freq+"/stage2_96"]["package_key"]
        if read(prep/"data.json")["packages"][leaf]["status"] == "verified_input":
            labels = np.load(study.packages/leaf/"road_class_ids.npy")
    indexed = probe_groups(probes, labels)
    _, positions = indexed
    if study.d80:
        support = probe_support(indexed, labels, context)
    datasets = {s: open_data(study, freq, split, s) for s in SEEDS}
    original = {k: p.detach().clone() for k, p in tables.items()}

    def weights():
        return digest({n: array_sha256(p.detach().cpu().numpy()) for n, p in model.named_parameters()})

    before = weights()
    truth = np.stack([datasets[int(r["sampling_seed"])].y_raw[int(r["sample_index"]), 0] for r in probes])
    started = time.perf_counter()
    initial = baseline(study, key, run, model, datasets, 1, probes, dest, split=split, role=role)
    replay_seconds = time.perf_counter() - started
    reference, results, groups = {}, [], []
    plan = conditions(job)
    for name in plan:
        write(progress, dict(role=role, split=split, condition=name))
        changes = replacement(name, original, maps, parts)
        distances = {k: float((v-original[k]).norm()) for k, v in changes.items()}
        check(all(np.isfinite(v) for v in distances.values()), f"nonfinite intervention {name}")
        energy = {}
        if study.d80:
            for k, value in changes.items():
                energy[k] = dict(original=float(original[k].square().sum(-1).mean()),
                                 replacement=float(value.square().sum(-1).mean()),
                                 removed=float((value-original[k]).square().sum(-1).mean()))
        with swapped(tables, original, changes):
            pred = initial if not changes else forward_probes(run, model, datasets, 1, probes, sample_ids=sample_ids)
        check(weights() == before, f"parameter hash after {name}")
        first = len(results)
        for (variant, field), names, sums in summarize(pred, truth, probes, labels, indexed=indexed):
            if not changes:
                reference[variant, field] = sums
            for row in output_rows(sums, names, {"baseline": reference[variant, field]}):
                row.update(condition=name, variant=variant, grouping=field, replacement_l2=distances,
                           permutation_seed=int(name.split("_")[-1]) if name.startswith("permute_") else None)
                if study.d80:
                    seed, group = row["sampling_seed"], row["group"]
                    windows, roads = support[seed, field, group]
                    if "count" in row:
                        check(row["count"] == windows * roads,
                              f"{context} seed={seed} {field}={group} {name} {variant} {row['state']} "
                              f"count={row['count']} expected={windows * roads}")
                    row.update(uniform_vector_energy=energy, probe_windows=windows)
                (results if field == "all" else groups).append(row)
        for variant, delta in zip(("final", "raw"), pred-initial):
            for seed in SEEDS:
                mask = positions[seed, "all", "all"]
                shifts = np.abs(delta[mask]).mean((0, 1), dtype=float)
                for row, shift in zip([r for r in results[first:] if r["variant"] == variant and
                                       r["sampling_seed"] == str(seed)], shifts, strict=True):
                    row["output_mae_shift"] = float(shift)
                    if not study.d80:
                        row["probe_windows"] = len(mask)
    csv_table(dest/"gpu_intervention_summary.csv", results)
    csv_table(dest/"gpu_intervention_groups.csv", groups)
    restored = predict(run, model, datasets[42], [int(probes[0]["sample_index"])])
    check(np.allclose(restored[:, 0], initial[:, 0], atol=PROTOCOL["atol"], rtol=PROTOCOL["rtol"]), "restore QC")
    if study.d80:
        check(weights() == before and len(probes) == sum(QUOTAS), "D80 intervention QC")
        return dict(conditions=plan, windows=len(probes), weights_sha256=before,
                    replay={str(s): len(d) for s, d in datasets.items()}, replay_seconds=replay_seconds,
                    probes_sha256=sha(prep/(prefix+"windows.csv")), raw_weight=run.config["projection_raw_loss_weight"])
    # This process owns a disposable model and no optimizer. Enable gradients only after all counterfactuals.
    diagnostic = dict(tables)
    diagnostic.update({n: p for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2})
    for p in diagnostic.values():
        p.requires_grad_(True)
    with torch.enable_grad():
        gradients(run, model, diagnostic, datasets, grad, dest, diagnostic=True)
    check(weights() == before, "post-gradient weight hash")
    return dict(conditions=plan, windows=len(probes), gradient_windows=len(grad), gradient_parameters=list(diagnostic),
                weights_sha256=before, replay={str(s): len(d) for s, d in datasets.items()},
                probes_sha256=sha(prep/(prefix+"windows.csv")), raw_weight=run.config["projection_raw_loss_weight"])


def replay(study, key, out):
    torch.manual_seed(42)
    job = study.sources[key]
    prep = study.prep(job["frequency"])
    for name, value in read(prep/"data.json")["files"].items():
        check(sha(prep/name) == value, name)
    fingerprint = read(study.status("gpu", key))["fingerprint"]
    same = read(study.run(key)/"checkpoint_comparison.json")["same_epoch"]
    result = {}
    for role in job["roles"]:
        for split in SPLITS:
            tag = role+"/"+split
            if role == LOSS and same:
                result[tag] = dict(result[MAIN+"/"+split], same_predictions_as=MAIN)
                continue
            dest = out / tag
            dest.mkdir(parents=True, exist_ok=True)
            marker = dest / "done.json"
            if marker.exists():
                try:
                    record = read(marker)
                    if (record["fingerprint"] == fingerprint and record["files"] == inventory(dest)
                            and record["summary_sha256"] == digest(record["summary"])):
                        result[tag] = record["summary"]
                        continue
                except (KeyError, ValueError, OSError):
                    pass
            summary = diagnose(study, key, role, split, dest, out/"progress.json")
            result[tag] = summary
            write(marker, dict(fingerprint=fingerprint, files=inventory(dest), summary=summary, summary_sha256=digest(summary)))
    return dict(roles=result, same_epoch=same, gpu=torch.cuda.get_device_name())
