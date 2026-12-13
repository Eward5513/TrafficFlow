"""Like-for-like physical errors and reuse of verified, frozen historical interventions."""
from contextlib import ExitStack
import csv
import hashlib
import io

import numpy as np

from MSTT.class_time_data import require
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    MAIN, LOSS, CONDITIONS, SEEDS, SPLITS, STATES, TABLES, PROTOCOL, check, digest, read, rows, sha,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import METRICS, output_rows
from analysis.mstt_temporal_mix_e_stage2_audit.report import group_tables


def contributions(values, refs, tags, tables):
    groups = values.sum(axis=0)
    n = groups[..., 4].sum(0)
    # The highest nonempty right-closed train bin. All models share this partition.
    top = int(np.flatnonzero(groups[:, 0, 4])[-1])
    for j, state in enumerate(STATES):
        for ref, other in refs.items():
            base = other.sum(axis=0)
            check(np.array_equal(groups[..., 3:], base[..., 3:]), "inflow partition")
            for i in range(len(groups)):
                a, b = groups[i, j, 0], base[i, j, 0]
                tables["flow_contributions"].append(dict(**tags, state=state, reference=ref, group=i,
                    highest=i == top, support=groups[i, j, 4], total_count=n[j], absolute_error_sum=a,
                    reference_sum=b, contribution=(a-b)/n[j], relative=(a-b)/b if b else None))


def compare(study, done, out, tables):
    winners = {(r["key"], r["role"]): r for r in tables["parameter_counts"]}
    for split in SPLITS:
        with ExitStack() as stack:
            data = {(k, role): stack.enter_context(np.load(study.shard("prediction", k) / f"{role}_{split}.npz"))
                    for k, job in study.sources.items() if "prediction/"+k in done for role in job["roles"]}
            for (key, role), base in data.items():
                job = study.sources[key]
                tags = dict(key=key, frequency=job["frequency"], role=role, split=split,
                            model_seed=42, train_sampling_seed=42, output="final")
                current = winners[key, role]
                values = base["all"]
                refs = {}
                controls = dict(job["control_source_ids"])
                if job.get("policy"):
                    controls["width112"] = job["frequency"] + "/width112"
                for name, control in controls.items():
                    ref_role = role if name == "stage2_96" or getattr(study, "dual", False) else MAIN
                    if (control, ref_role) in data:
                        other = data[control, ref_role]
                        check(np.array_equal(values[..., 3:], other["all"][..., 3:]), f"target mismatch {key}")
                        refs[name] = other
                if getattr(study, "dual", False):
                    from analysis.mstt_temporal_mix_e_rep_audit.report import variants
                    variants(study, key, role, split, base, refs, out, tables)
                if job["package_key"]:
                    extremes = group_tables(study, key, split, base, refs, out / "tables/groups" / key / role / split,
                                            package=job["package_key"], role=role)
                    tables["group_extremes"].extend(dict(r, role=role) for r in extremes)
                    contributions(base["inflow"], {k: v["inflow"] for k, v in refs.items()}, tags, tables)
                if role == LOSS:
                    primary = winners[key, MAIN]
                    for row in output_rows(values, ["all"], {"main": data[key, MAIN]["all"]}):
                        tables["checkpoint_sensitivity"].append(dict(**tags, **row,
                            inflow_epoch=primary["epoch"], loss_epoch=current["epoch"],
                            inflow_selection=primary["validation_value"], loss_selection=current["validation_value"]))
                for row in output_rows(values, ["all"], {k: v["all"] for k, v in refs.items()}):
                    row.update(tags, epoch=current["epoch"], selection=current["validation_value"])
                    tables["performance"].append(row.copy())
                    if not job["package_key"]:
                        continue
                    for name in controls:
                        for metric in METRICS:
                            other = row.get(name+"_"+metric)
                            diff = row.setdefault("delta_"+name+"_"+metric, None)
                            row["relative_"+name+"_"+metric] = diff/abs(other) if other and diff is not None else None
                    row.update(recovery=None, gap_96_e=None)
                    if job["gpu_audit"] and "stage2_96" in refs and "e" in refs and row["sampling_seed"] != "std":
                        gap = row["stage2_96_mae"]-row["e_mae"]
                        row.update(gap_96_e=gap, recovery=-row["delta_stage2_96_mae"]/gap if gap > 1e-8 else None)
                    tables["performance_deltas"].append(row)


def original_rows(report, leaf, file, expected):
    # The prior report prepended only the key. Re-encode the shard in original row/column order.
    selected = []
    for row in rows(report / "tables" / file):
        if row.pop("key") == leaf:
            selected.append(row)
    check(selected, file)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(selected[0]))
    writer.writeheader()
    writer.writerows(selected)
    require(hashlib.sha256(buffer.getvalue().encode()).hexdigest(), expected[file], file)
    return selected


def reuse(study, key, prior, done, tables):
    job = study.sources[key]
    leaf, freq = job["package_key"], job["frequency"]
    control = job["control_source_ids"]["stage2_96"]
    report = study.prior.report
    check("static/"+control in done and "gpu/"+key in done, "missing old static or new GPU result")
    require(digest(prior["protocol"]), digest(PROTOCOL), "historical GPU protocol")
    require(prior["args"]["gpu_batch_size"], 1, "microbatch")
    previous = prior["sources"][leaf]
    require(previous["checkpoints"], study.sources[control]["checkpoints"], "paired checkpoints")
    require(previous["package_sha256"], job["package_sha256"], "paired labels")
    verified = prior["verified"]
    old_gpu = verified["gpu/"+leaf]
    require(old_gpu["status"], "done", "old GPU")
    require(old_gpu["summary"]["conditions"], CONDITIONS, "old interventions")
    prep = done["prepare/"+freq]["summary"]
    check(prep["prior_probes"], prep.get("pairing_error"))
    old_data = verified["prepare/"+freq]["summary"]
    for field in ("identity", "files", "hour_hits"):
        require(prep[field], old_data[field], field)
    weights = report / "tables/details" / leaf / "weights.json"
    require(sha(weights), verified["static/"+leaf]["files"]["weights.json"], "old support weights")
    for source in (key, control):
        cfg = read(study.run(source) / "resolved_config.json")
        require([cfg[k] for k in ("loss", "projection_raw_loss_weight", "projection_consistency_weight",
                                  "projection_supervision", "channel_balance")],
                ["mae_raw", .5, 0, "all", "none"], "gradient objective")
        require(read(study.shard("static", source) / "weights.json")["sha256"], read(weights)["sha256"],
                "decomposition weights")
    require(old_gpu["summary"]["raw_weight"], done["gpu/"+key]["summary"]["raw_weight"], "raw weight")
    old = original_rows(report, leaf, "gpu_intervention_summary.csv", old_gpu["files"])
    gradients = original_rows(report, leaf, "embedding_gradient_windows.csv", old_gpu["files"])
    baseline = original_rows(report, leaf, "gpu_baseline_reconciliation.csv", old_gpu["files"])
    check(len(baseline) == 40 and all(r["passed"] == "True" for r in baseline), "historical full validation")
    fields = ("condition", "variant", "state", "sampling_seed")
    def index(r):
        return tuple(r[k] for k in fields)
    old_values = {index(r): r for r in old}
    conditions = [r for r in tables["gpu_intervention_summary"] if r["key"] == key]
    require(len(old_values), len(CONDITIONS)*2*4*(len(SEEDS)+3), "historical coverage")
    require(list(map(index, conditions)), list(map(index, old)), "paired conditions")
    paired = []
    for row in conditions:
        other = old_values[index(row)]
        before, after = (float(r["delta_baseline_mae"]) for r in (other, row))
        paired.append(dict(key=key, reference=control, **{k: row[k] for k in fields},
                           delta_96=before, delta_112=after, change=after-before))
    fresh = [r for r in tables["embedding_gradient_windows"] if r["key"] == key]
    paired_grad = []
    require(len(gradients), 20*len(TABLES), "historical gradient coverage")
    for a, b in zip(gradients, fresh, strict=True):
        tags = {k: b[k] for k in ("sampling_seed", "sample_index", "date", "table", "raw_weight")}
        require({k: a[k] for k in tags}, tags, "gradient pairing")
        paired_grad.append(dict(key=key, reference=control, **tags,
            **{k+suffix: v for suffix, record in (("_96", a), ("_112", b)) for k, v in record.items()
               if k.endswith(("_rms", "_zero", "_disconnected")) or k.startswith("cos_") or k == "negative_fraction"}))
    tables["paired_interventions"].extend(paired)
    tables["paired_gradients"].extend(paired_grad)
    return len(CONDITIONS)
