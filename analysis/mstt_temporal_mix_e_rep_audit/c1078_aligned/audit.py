"""Strict restoration and physically indexed A predictions. Never choose a winner on test."""
import numpy as np
import torch

from MSTT.aligned_evidence import ORDER, rng_hashes
from MSTT.rep_evidence import ROOT, fingerprint
from MSTT.run_contract import _torch_load
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    CHECKPOINTS, MAIN, SEEDS, SPLITS, STATES, csv_table, rows, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_audit.metrics import archive
from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
from analysis.mstt_temporal_mix_e_stage2_audit.replay import predict
from ..nidgen96.audit import close
from ..posgen96.audit import training
from ..share96.parts import block
from . import ALIGNED, DIAG, LEGACY, ROLES, SPEC, UNITS, check, digest, read

WINDOWS = {"validation": 1108, "test": 1385}


def restore_role(study, job, role, device):
    study.sources[job["key"]] = job
    run, model, _, info = restore(study, job["key"], role, device)
    check(not model.training and run.config["amp"] == "none" and not run.config["allow_tf32"]
          and run.config["eval_batch_size"] == 32, "math mode")
    info["weights"] = digest({k:fingerprint(v) for k,v in model.state_dict().items()})
    path = study.run(job["key"])
    winner = read(path/"checkpoint_comparison.json")[role]
    check(info["epoch"] == winner["epoch_index"] == winner["epoch_no"]-1, "winner numbering")
    return run, model, info


def official(path, role, split, seed, pred, truth):
    ref = read((path if role == MAIN else path/"by_loss")/f"{split}_sampling_metrics.json")
    check(ref["sampling_seeds"] == list(SEEDS) and ref["std_ddof"] == 1, "evaluation draws")
    expected = ref["per_seed"][str(seed)]
    actual = np.abs(pred.astype(float)-truth).mean((1,2))
    error = max([abs(actual[0,i]-expected[s+"_mae"]) for i,s in enumerate(STATES)]
                + [abs(actual[1,0]-expected["raw_inflow_mae"])])
    check(error <= 1e-4, (path, role, split, seed, error))
    return error


def draw(study, job, run, model, role, split, seed, checkpoint, reuse, folder):
    data = study.data(split, seed)
    check(len(data) == WINDOWS[split], split)
    path = study.run(job["key"])
    truth = data.y_raw[:, 0]
    bounds = [*range(0, len(data), 32), len(data)]
    physical = MAIN if job["same_epoch"] else role
    if role == DIAG:
        if reuse:
            pred = np.load(study.cache/reuse/split/str(seed)/"predictions.npy")
        else:
            pred = np.concatenate([predict(run, model, data, range(l,r)) for l,r in zip(bounds,bounds[1:])], 1)
        kind, physical, error = "diagnostic", reuse or DIAG, None
    else:
        with archive(study, job["key"], physical, split, seed, data, None) as (values, grade):
            check(grade == "bound_sidecar" and np.array_equal(truth, values["y_raw"]), "official identity")
            pred = np.stack([values[k] for k in ("pred_raw", "raw_pred_physical")])
        root = path if physical == MAIN else path/"by_loss"
        with np.load(root/f"predictions/seed_{seed}/{split}.npz") as saved:
            check(np.array_equal(saved["eval_batch"], np.arange(len(data))//32), "batch index")
        # Preserve actual batch composition, including the short final batch.
        for i in (0, len(bounds)-2):
            left, right = bounds[i:i+2]
            close(predict(run, model, data, range(left, right)), pred[:, left:right], folder/f"sample_{i}.json")
        kind, error = "new", official(path, role, split, seed, pred, truth)
    check(pred.shape == (2, len(data), 1406, 4) and np.isfinite(pred).all(), "final/raw support")
    np.save(folder/"predictions.npy", pred)
    np.save(folder/"truth.npy", truth)
    np.save(folder/"observed.npy", data.x_raw[:, -1])
    return dict(role=role, split=split, seed=seed, kind=kind, physical_role=physical, run_id=path.name,
                checkpoint=checkpoint, boundaries=bounds, count=len(data), order=["final", "raw"], states=list(STATES),
                official_error=error, truth=sha(folder/"truth.npy"), observed=sha(folder/"observed.npy"))


@torch.no_grad()
def replay(study, out):
    job = study.source()
    roles, units = {}, []
    for role in ROLES:
        run, model, roles[role] = restore_role(study, job, role, "cuda:0")
        checkpoint = job["checkpoints"][role]
        for split in SPLITS:
            for seed in SEEDS:
                units.append(block(study, out/role/split/str(seed), [role,split,seed,checkpoint],
                         lambda dest: draw(study, job, run, model, role, split, seed, checkpoint, None, dest)))
    if study.freq == SPEC["diagnostic"]["frequency"]:
        root = study.run(job["key"])/ROOT
        info = read(root/"diagnostic.json")
        check(info["owner"] == job["run_id"] and info["epoch_index"] == 81
              and info["sha256"] == sha(root/"diagnostic.pt"), "diagnostic checkpoint")
        model.load_state_dict(_torch_load(root/"diagnostic.pt"), strict=True)
        weights = {k:fingerprint(v) for k,v in model.state_dict().items()}
        check(weights == info["weights"], "diagnostic weights")
        reuse = None
        for role in ROLES:
            if roles[role]["epoch"] == 81:
                check(roles[role]["weights"] == digest(weights), "same epoch identity")
                reuse = role
        roles[DIAG] = dict(epoch=81, weights=digest(weights), checkpoint=info["sha256"], reuse=reuse)
        for split in SPLITS:
            for seed in SEEDS:
                units.append(block(study, out/DIAG/split/str(seed), [DIAG,split,seed,info["sha256"]],
                      lambda dest: draw(study, job, run, model, DIAG, split, seed, info["sha256"], reuse, dest)))
    write(out/"roles.json", roles)
    write(out/"units.json", units)
    return dict(units=sum(u["kind"] == "new" for u in units), diagnostic=len(units)-UNITS,
                roles=roles, max_official=max(u["official_error"] or 0 for u in units))


def statistics(pred, truth):
    check(pred.shape == (2, *truth.shape) and np.isfinite(pred).all() and np.isfinite(truth).all(), "point QC")
    residual = pred.astype(float)-truth
    mae, bias = np.abs(residual).mean((1,2)), residual.mean((1,2))
    return dict(final=mae[0,0], raw=mae[1,0], signed=bias[0,0], raw_bias=bias[1,0],
                states=mae[0], state_bias=bias[0], four=mae[0].mean(), four_bias=bias[0].mean())


def load_points(folder, data):
    pred, truth, obs = [np.load(folder/(k+".npy"), mmap_mode="r") for k in ("predictions","truth","observed")]
    check(np.array_equal(truth, data.y_raw[:,0]) and np.array_equal(obs, data.x_raw[:,-1]), folder)
    return pred


def score(study, out):
    replay_dir = study.part("replay")
    job = study.source()
    path = study.run(job["key"])
    old = study.run(study.freq+"/"+LEGACY)
    roles = read(replay_dir/"roles.json")
    results = []
    for u in read(replay_dir/"units.json"):
        role, split, seed = u["role"], u["split"], u["seed"]
        data = study.data(split, seed)
        pred = load_points(replay_dir/role/split/str(seed), data)
        results.append(dict(role=role, split=split, seed=seed, epoch=roles[role]["epoch"]+1,
                            count=len(data)*1406, **statistics(pred, data.y_raw[:,0])))
    resources = training(study, path, None, out)
    root = path/ROOT
    initial = read(root/"identity.json")
    check(initial["common_parameters"] == 159560 and initial["adaptive"] == 414336
          and resources["trainable"] == resources["parameters"] == 573896, "trainable parameters")
    orders = [read(root/ORDER/f"{n}.json") for n in range(1,101)]
    checks = {}
    for n in SPEC["snapshots"]:
        record = orders[n-1]
        step = _torch_load(root/f"step_{n}.pt")
        check(record["first"] == record["previous"]["samples"] == step["samples"].tolist()
              and record["first_rng"]["torch"] == record["previous"]["cpu"] == fingerprint(step["cpu"])
              and record["first_rng"]["cuda"] == [record["previous"]["cuda"]] == [fingerprint(step["cuda"])],
              "old snapshot RNG or order")
        checks[n] = dict(closure=step["closure"], first=record["first"], streams=record["first_rng"])
    # The old winner snapshots retain all RNG streams even if the new winners differ.
    rng = {}
    for role, file in CHECKPOINTS.items():
        checkpoint = _torch_load(old/file)
        epoch = checkpoint["epoch"]
        old_state = rng_hashes(checkpoint["rng_state"])
        new_state = orders[epoch]["checkpoint_rng"]
        check(new_state == old_state, ("winner RNG", role, epoch))
        rng[role] = dict(epoch=epoch+1, checkpoint_rng=new_state, old_after_validation=old_state,
                         matches={k: new_state[k] == v for k,v in old_state.items()})
    write(out/"rng.json", dict(snapshots=checks, winners=rng, order_digest=digest(orders)))
    csv_table(out/"metrics.csv", results)
    expected = 10 if study.freq == "2h" else 0
    check(len(results) == UNITS+expected and len({(r["role"],r["split"],r["seed"]) for r in results})
          == len(results), "score coverage")
    return dict(scientific_qc=True, units=UNITS, diagnostic=expected, training=resources,
                maximum_gradient_residual=max(x["closure"] for x in checks.values()))
