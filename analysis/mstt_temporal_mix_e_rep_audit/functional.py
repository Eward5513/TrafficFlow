"""Full replay and matched diagnostic probes on disposable eval models."""
import numpy as np
import torch

from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import array_sha256
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CONDITIONS, MAIN, LOSS, PROTOCOL, QUOTAS, SEEDS, SPLITS, WEIGHTS, check, csv_table, digest, read, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import output_rows
from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
from analysis.mstt_temporal_mix_e_stage2_audit.prepare import open_data
from analysis.mstt_temporal_mix_e_stage2_audit.replay import (
    baseline, forward_probes, gradients, predict, replacements, summarize, swapped,
)
from analysis.mstt_temporal_mix_e_stage2_audit.worker import inventory


def conditions(job):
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
    if name.startswith("interaction_only_"):
        p = parts[name.removeprefix("interaction_only_")]
        return {"st": original["st"].new_tensor(p["mu"] + p["interaction"])}
    if name == "swap_class":
        return {"st": original["st"].roll(1, dims=0)}
    if name == "swap_hour":
        x = original["st"]
        return {"st": x.reshape(len(x), 2, 24, 24).roll(1, dims=2).reshape_as(x)}
    if name == "permute_st_42":
        x = original["st"]
        return {"st": x.flatten(0, 1)[np.random.default_rng(42).permutation(len(x)*48)].reshape_as(x)}
    return replacements(name, original, maps, parts)


def diagnose(study, key, role, split, dest, progress):
    job = study.sources[key]
    freq = job["frequency"]
    prep = study.prep(freq)
    prefix = "" if split == "validation" else "test_"
    probes = list(rows(prep/(prefix+"windows.csv")))
    grad = list(rows(prep/(prefix+"gradient_windows.csv")))
    for seed, count in zip(SEEDS, QUOTAS):
        full, sub = [{r["sample_index"] for r in data if int(r["sampling_seed"]) == seed} for data in (probes, grad)]
        check(len(full) == count and len(sub) == 4 and sub <= full, "probe membership")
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
        leaf = study.sources[freq+"/width112"]["package_key"]
        if read(prep/"data.json")["packages"][leaf]["status"] == "verified_input":
            labels = np.load(study.packages/leaf/"road_class_ids.npy")
    datasets = {s: open_data(study, freq, split, s) for s in SEEDS}
    original = {k: p.detach().clone() for k, p in tables.items()}

    def weights():
        return digest({n: array_sha256(p.detach().cpu().numpy()) for n, p in model.named_parameters()})

    before = weights()
    truth = np.stack([datasets[int(r["sampling_seed"])].y_raw[int(r["sample_index"]), 0] for r in probes])
    initial = baseline(study, key, run, model, datasets, 1, probes, dest, split=split, role=role)
    reference, results, groups = {}, [], []
    plan = conditions(job)
    for name in plan:
        write(progress, dict(role=role, split=split, condition=name))
        changes = replacement(name, original, maps, parts)
        distances = {k: float((v-original[k]).norm()) for k, v in changes.items()}
        check(all(np.isfinite(v) for v in distances.values()), f"nonfinite intervention {name}")
        with swapped(tables, original, changes):
            pred = initial if not changes else forward_probes(run, model, datasets, 1, probes)
        check(weights() == before, f"parameter hash after {name}")
        first = len(results)
        for (variant, field), names, sums in summarize(pred, truth, probes, labels):
            if not changes:
                reference[variant, field] = sums
            for row in output_rows(sums, names, {"baseline": reference[variant, field]}):
                row.update(condition=name, variant=variant, grouping=field, replacement_l2=distances,
                           permutation_seed=int(name.split("_")[-1]) if name.startswith("permute_") else None)
                (results if field == "all" else groups).append(row)
        for variant, delta in zip(("final", "raw"), pred-initial):
            for seed in SEEDS:
                mask = [i for i, r in enumerate(probes) if int(r["sampling_seed"]) == seed]
                shifts = np.abs(delta[mask]).mean((0, 1), dtype=float)
                for row, shift in zip([r for r in results[first:] if r["variant"] == variant and
                                       r["sampling_seed"] == str(seed)], shifts, strict=True):
                    row.update(output_mae_shift=float(shift), probe_windows=len(mask))
    csv_table(dest/"gpu_intervention_summary.csv", results)
    csv_table(dest/"gpu_intervention_groups.csv", groups)
    restored = predict(run, model, datasets[42], [int(probes[0]["sample_index"])])
    check(np.allclose(restored[:, 0], initial[:, 0], atol=PROTOCOL["atol"], rtol=PROTOCOL["rtol"]), "restore QC")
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
