"""Oracle train-only interventions and prospective, target-slot-indexed frozen replay."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from analysis.mstt_id_pretrain.intervene import _parameter_sha256
from analysis.mstt_temporal_mix_e_stage2_audit.common import STATES, check, csv_table, read, rows, sha, write

from . import H, N, SEEDS, SPEC, T
from .gradients import batch_of, batches, extract, panel_roads, physical, strata
from .sources import OLD, one, open_model, read_day, verify_sources


@torch.no_grad()
def panel(stage, run, model, table, spec, src):
    flow = np.mean(read(stage.base / "describe/scale/scale.json")["mean_flow"], axis=0)
    groups = strata(flow)

    def produce(path):
        day = read_day(spec, src, 42, index)
        delta = np.load(stage.base / "describe" / date / "delta.npy")
        jac = np.load(stage.base / "extract" / date / "j.npy")
        archived = np.load(stage.base / "extract" / date / "final.npy")
        single, joint = [], []
        for slot in SPEC["panel_slots"]:
            t = slot-11
            batch = batch_of(day, slice(t, t+1), run.device)
            target = batch["y_raw"][0, 0, :, 0].double()
            baseline = physical(run, model, batch)[0]["final"][0, :, 0].double()
            reference = torch.as_tensor(archived[t, :, 0], device=run.device).double()
            check(torch.allclose(baseline, reference, atol=SPEC["qc_atol"], rtol=SPEC["qc_rtol"]),
                  (date, slot, "panel baseline differs from extraction"))
            ae = (target-baseline).abs()
            local = torch.from_numpy(delta[t]).to(run.device)
            diagonal = torch.as_tensor(jac[t], device=run.device).mul(local).sum(-1).double()
            for road in [*panel_roads(flow, index, slot), None]:
                modification = local
                if road is not None:
                    modification = torch.zeros_like(local)
                    modification[road] = local[road]
                for alpha in SPEC["strengths"]:
                    z = (table + alpha*modification)[None]
                    pred = physical(run, model, batch, z)[0]["final"][0, :, 0].double()
                    diff = (target-pred).abs()-ae
                    check(torch.isfinite(diff).all() and (alpha or torch.equal(pred, baseline)), (date, slot, road))
                    record = dict(date=date, slot=slot, sample_index=index*T+t, strength=alpha,
                                  original_mae=ae.mean().item(), network_delta_mae=diff.mean().item())
                    if road is None:
                        # A sum of own-row predictions omits spatial spillovers. It is not a joint Jacobian.
                        approx = ((target-baseline-alpha*diagonal).abs()-ae).mean().item()
                        joint.append(dict(**record, diagonal_only_delta_mae=approx,
                                          observed_mean_dy=(pred-baseline).mean().item(),
                                          observed_mean_abs_dy=(pred-baseline).abs().mean().item()))
                    else:
                        dy = diagonal[road].item()*alpha
                        residual = (target[road]-baseline[road]).item()
                        single.append(dict(**record, road=road, edge_id=src["roads"][road], group=groups[road],
                                           train_flow=flow[road], residual=residual, predicted_dy=dy,
                                           actual_dy=(pred[road]-baseline[road]).item(),
                                           linear_delta_ae=abs(residual-dy)-abs(residual),
                                           own_delta_ae=diff[road].item(), own_over_N=diff[road].item()/N,
                                           others_delta_sum=(diff.sum()-diff[road]).item(),
                                           others_delta_mae=(diff.sum()-diff[road]).item()/(N-1)))
        check(len(single) == len(joint)*len(np.unique(groups)) and
              len(joint) == len(SPEC["panel_slots"])*len(SPEC["strengths"]), date)
        csv_table(path / "single_road.csv", single)
        csv_table(path / "all_roads.csv", joint)

    for index, row in enumerate(src["days"]):
        date = row["date"]
        stage.block(date, produce, day=date)


def plans(base, split):
    root = base / "classify/templates"
    if split == "validation":
        entries = read(root / "plans.json")["candidates"]
        hashes = {name: sha(root / (name+".npy")) for name in entries}
        return [dict(name="original", strength=0, family="original", k=0, df=0)] + [
            dict(name=name, family=v["family"], k=v["k"], df=v["df"], strength=a,
                 template_sha256=hashes[name])
            for name, v in entries.items() for a in SPEC["strengths"]]
    check(split == "test", split)
    return read(base / "freeze/selection/frozen.json")["test_plans"]


def split_source(base, split):
    name = {"validation": "classify", "test": "test_inputs"}[split]
    return read(base / name / (split+"_source/source.json"))


@torch.no_grad()
def replay(stage, run, model, table, spec, limits):
    split = stage.name
    src = split_source(stage.base, split)
    selected = plans(stage.base, split)
    templates = {}
    for item in selected[1:]:
        name = item["name"]
        if name not in templates:
            path = stage.base / "classify/templates" / (name+".npy")
            check(sha(path) == item["template_sha256"], path)
            templates[name] = np.load(path)
            check(templates[name].shape == (T, N, H), path)

    def produce(path):
        day = read_day(spec, src, seed, index)
        truth_hash = hashlib.sha256(day["y_raw"].tobytes()).hexdigest()
        if seed != 42:
            ref = read(stage.path / f"42_{date}/windows.json")
            check(truth_hash == ref["truth_sha256"], (split, date, seed, "labels"))
        # Evaluate all conditions on the identical ordered rows including the final short batch.
        scores = np.empty((len(selected), T, 4), dtype=np.float64)

        def process(start, stop):
            batch = batch_of(day, slice(start, stop), run.device)
            slots = day["target_slot"][start:stop]-11
            predictions = []
            for item in selected:
                alpha = item["strength"]
                if not alpha and predictions:
                    predictions.append(predictions[0])
                    continue
                z = None
                if alpha:
                    delta = torch.as_tensor(templates[item["name"]][slots], device=run.device)
                    z = table[None] + alpha*delta
                y = physical(run, model, batch, z)[0]["final"]
                predictions.append((y-batch["y_raw"][:, 0]).abs().double().mean(1))
            return torch.stack(predictions).cpu().numpy()

        for start, stop, values in batches(T, limits, process):
            scores[:, start:stop] = values
        check(np.isfinite(scores).all(), (date, seed))
        np.save(path / "window_mae", scores)
        write(path / "windows.json", dict(plans=selected, date=date, seed=seed, split=split,
                                           sample_index=day["sample_index"], target_slot=day["target_slot"],
                                           truth_sha256=truth_hash, channels=STATES))

    for seed in SEEDS:
        for index, row in enumerate(src["days"]):
            date = row["date"]
            key = f"{seed}_{date}"
            stage.block(key, produce, day=key)


def gpu(stage, src):
    directory = Path(src["run"])
    run, model, table, spec = open_model(stage.freq, src)
    before = _parameter_sha256(model)
    limits = dict(batch=SPEC["batch_windows"], query=SPEC["query_rows"], oom_retries=0)
    try:
        if stage.name == "extract":
            extract(stage, run, model, table, spec, src, limits)
        elif stage.name == "panel":
            panel(stage, run, model, table, spec, src)
        else:
            replay(stage, run, model, table, spec, limits)
    finally:
        after = _parameter_sha256(model)
        cp = sha(directory / "best_checkpoint.pt")
        check(cp == SPEC["sources"][stage.freq][1] and before == after, f"model changed at {directory}")
    stage.block("integrity", lambda p: write(p / "hashes.json", dict(
        before=before, after=after, checkpoint_sha256=cp, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        limits=limits, device=torch.cuda.get_device_name(), fp32=True, eval=True)))


def summarize(path, base, split, freq):
    src = split_source(base, split)
    selected = plans(base, split)
    scores = np.empty((len(SEEDS), len(src["days"]), len(selected), T, 4), np.float64)
    daily, per_seed, summaries, history = [], [], [], []
    archived = read(Path(src["run"]) / (split+"_sampling_metrics.json"))["per_seed"]
    check(set(archived) == set(map(str, SEEDS)), src["run"])
    for s, seed in enumerate(SEEDS):
        for d, item in enumerate(src["days"]):
            date = item["date"]
            root = base / split / f"{seed}_{date}"
            meta = read(root / "windows.json")
            check(meta["plans"] == selected and meta["date"] == date and meta["seed"] == seed and
                  meta["sample_index"] == list(range(d*T, (d+1)*T)) and meta["target_slot"] == list(range(11, 288)),
                  root)
            scores[s, d] = np.load(root / "window_mae.npy")
            for i, plan in enumerate(selected):
                value = scores[s, d, i]
                daily.append(dict(**plan, date=date, sampling_seed=seed, windows=T,
                                  delta_mae=(value[:, 0]-scores[s, d, 0, :, 0]).mean(),
                                  **dict(zip(STATES, value.mean(0)))))
        expected = float(archived[str(seed)]["inflow_mae"])
        observed = scores[s, :, 0, :, 0].mean()
        history.append(dict(seed=seed, expected=expected, actual=observed, abs_error=abs(observed-expected)))
    for i, plan in enumerate(selected):
        value = scores[:, :, i].mean((1, 2))
        delta = (scores[:, :, i, :, 0]-scores[:, :, 0, :, 0]).mean((1, 2))
        for s, seed in enumerate(SEEDS):
            per_seed.append(dict(**plan, sampling_seed=seed, delta_mae=delta[s], **dict(zip(STATES, value[s]))))
        summaries.append(dict(**plan, mean=float(value[:, 0].mean()), sd=float(value[:, 0].std(ddof=1)),
                              delta_mae=float(delta.mean()), delta_sd=float(delta.std(ddof=1)),
                              channels=dict(zip(STATES, value.mean(0).tolist())),
                              channels_sd=dict(zip(STATES, value.std(0, ddof=1).tolist()))))
    csv_table(path / "daily.csv", daily)
    csv_table(path / "per_seed.csv", per_seed)
    csv_table(path / "reconcile.csv", history)
    write(path / "summary.json", summaries)
    old = OLD / "checkpoint_comparison.csv"
    record = one(rows(old), old, axis="road", frequency=freq, ffn_hidden_dim="96",
                 rule="best_by_inflow", primary_audit_checkpoint="1")
    check(max(r["abs_error"] for r in history) <= SPEC["mae_atol"] and
          abs(summaries[0]["mean"]-float(record[split+"_inflow_mae"])) <= SPEC["mae_atol"],
          (split, freq, path, history))
    if split == "validation":
        # One global strength per family and frequency, with ties preferring zero then smaller K.
        chosen = [selected[0]]
        for family in sorted({item["family"] for item in selected[1:]}):
            idx = min((i for i, plan in enumerate(selected) if plan["family"] == family),
                      key=lambda i: (summaries[i]["mean"], selected[i]["strength"], selected[i]["k"]))
            chosen.append(selected[idx])
        # Retain the tie-broken candidate and template hash even when its table is never applied.
        for plan in chosen:
            enabled = plan["strength"] != 0
            plan.update(correction_enabled=enabled, effective_k=plan["k"] if enabled else None,
                        k_selected=enabled and plan["family"] not in ("static", "tod", "original"))
        write(path / "frozen.json", dict(freq=freq, validation_sha256=sha(path / "summary.json"),
                                         test_plans=chosen, sampling_seeds=SEEDS))


def summarize_split(stage, split):
    stage.block("selection" if split == "validation" else "scores",
                lambda p: summarize(p, stage.base, split, stage.freq))
    if split == "test":
        verify_sources(stage.base)
        hashes = [read(stage.base / name / "integrity/hashes.json") for name in ("extract", "panel", "validation", "test")]
        check(len({r["before"] for r in hashes}) == 1, "weights differ across GPU stages")
        stage.block("verified", lambda p: write(p / "sources.json", dict(source_files_unchanged=True,
                                                                         parameters=hashes)))
