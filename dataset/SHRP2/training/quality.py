"""Reduce per-scene receipts. Keep all denominators and the full seed matrix on CPU2."""
from ..common import csvout, read, record, require
from .package import DAYS, SEEDS, SPECS, SPLITS, UNITS, W
from .passages import paths


def key(dataset, seed, day):
    return f"{dataset}-{seed}-{day}"


def receipt(control, name):
    return read(control/"qc/stages"/(name+".json"))


def reduce_quality(control):
    qc = control/"qc"

    def stats(name):
        return receipt(control, name)["statistics"]

    scenes = {day: stats("source/"+day) for day in DAYS}
    require(sum(s["records"] for s in scenes.values()) == 107469885
            and sum(s["vehicles"] for s in scenes.values()) == 5651086, "source totals")
    mean = sum(scenes[d]["inflow"] for d in SPLITS["train"])/len(SPLITS["train"])
    full = {}
    for name, days in {**{d: [d] for d in DAYS}, **SPLITS}.items():
        totals = {k: sum(scenes[d][k] for d in days)
                  for k in ("records", "vehicles", "inflow", "outflow", "end", "cells", "zero_in", "exit_at_limit")}
        avg = totals["inflow"]/len(days)
        full[name] = dict(**totals, scenes=len(days), mean_inflow=avg, delta_vs_train=avg/mean-1,
                          zero_fraction=totals["zero_in"]/totals["cells"])
    draws = {(s, d): stats(f"draw/{s}-{d}")["datasets"] for s in SEEDS for d in DAYS}
    sampled, checks = {}, []
    for dataset, seed, day in UNITS:
        unit = key(dataset, seed, day)
        sample = stats("observe/"+unit)
        window = stats("windows/"+unit)
        schedule = draws[seed, day][dataset]
        require(schedule["selected"] == sample["selected"] and schedule["eligible"] == sample["eligible"]
                and sample["full_inflow"] == scenes[day]["inflow"] and window["windows"] == W
                and window["representations"] == 6 and window["all_sp_c"] and window["four_state"]
                and schedule["schedule_sha256"] == SPECS[dataset]["schedule_sha256"], unit)
        require(all((paths(control/"candidate", dataset, seed, day)[3]/(name+".npz")).is_file()
                    for name in ("inflow", "outflow", "accumulation_start", "accumulation_end", "all", "all_sp_c")), unit)
        sampled[dataset, seed, day] = sample
        checks.append(window)
    ratios = []
    for dataset, spec in SPECS.items():
        for seed in SEEDS:
            for split, days in SPLITS.items():
                observations = [sampled[dataset, seed, d] for d in days]
                segments = [r for d in days for r in draws[seed, d][dataset]["segments"]]
                denom = sum(r["eligible"] for r in segments)
                sums = {k: sum(r[k] for r in observations)
                        for k in ("selected", "inflow", "full_inflow", "full_positive", "missed_positive")}
                require(sums["selected"] == sum(r["selected"] for r in segments), dataset)
                ratios.append(dict(dataset=dataset, frequency=spec["mode"], key=spec["observation_key"],
                    split=split, seed=seed, segments=len(segments), eligible=denom, **sums,
                    p_min=min(r["p"] for r in segments), p_max=max(r["p"] for r in segments),
                    p_segment_mean=sum(r["p"] for r in segments)/len(segments),
                    p_vehicle_weighted=sum(r["eligible"]*r["p"] for r in segments)/denom,
                    vehicle_ratio=sums["selected"]/denom, inflow_ratio=sums["inflow"]/sums["full_inflow"],
                    missed_ratio=sums["missed_positive"]/sums["full_positive"]))
    require(len(ratios) == 180, "distribution matrix")
    csvout(qc/"distribution.csv", list(ratios[0]), (r.values() for r in ratios))
    csvout(qc/"matrix.csv", list(checks[0]), (r.values() for r in checks))
    speed = [r["speed"] for r in sampled.values()]
    totals = {k: sum(r[k] for r in speed) for k in (
        "valid", "completed", "occupied", "available", "equal", "deficit", "invalid_length",
        "zero_duration", "tt_discrepant_used", "tt_discrepant_zero", "cross_slot")}
    require(totals["valid"] + totals["deficit"] == totals["completed"]
            and totals["invalid_length"] + totals["zero_duration"] == totals["deficit"], totals)
    peak = max(sampled.values(), key=lambda r: r["speed"]["speed_kmh_p0_25_50_75_95_99_100"][-1])
    totals.update(peak_unit=[peak["dataset"], peak["seed"], peak["scene"]],
                  peak=peak["speed"]["speed_kmh_p0_25_50_75_95_99_100"][-1],
                  max_deficit=max(r["max_deficit"] for r in speed),
                  max_reference_error=max(r["max_reference_error"] for r in speed),
                  fraction_available=totals["available"]/totals["occupied"],
                  fraction_equal=totals["equal"]/totals["occupied"])
    segments = [r for v in draws.values() for d in v.values() for r in d["segments"]]
    result = dict(full=full, speed=totals, datasets=len(SPECS), combinations=len(SEEDS)*len(SPECS),
                  windows=sum(w["windows"] for w in checks), physical_windows=len(DAYS)*W, units=len(checks),
                  four_state=True, all_sp_c=True, shared=True, input_inverse_max=max(w["input_inverse_max"] for w in checks),
                  target_inverse_max=max(w["target_inverse_max"] for w in checks),
                  split={k: W*sum(w["split"] == k for w in checks) for k in SPLITS},
                  total_cells=sum(r["cells"] for r in [*sampled.values(), *scenes.values()]),
                  empty_segments=sum(r["eligible"] == 0 for r in segments), segments=len(segments),
                  cross_segment=sum(r["cross_segment"] for r in segments),
                  max_rounding=max(r["eligible"]*r["p"]-r["selected"] for r in segments),
                  max_balance=max(r["max_residual"] for r in [*sampled.values(), *scenes.values()]),
                  max_excess=max(r["max_partial_minus_full"] for r in sampled.values()))
    require(result["split"] == {"train": 45360, "validation": 22680, "test": 22680}
            and result["windows"] == 90720 and result["units"] == 480, result)
    record(qc/"summary.json", result)
    return result
