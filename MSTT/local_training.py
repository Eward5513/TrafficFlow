"""One optimizer step per shuffled window batch, validation-only selection, then frozen scoring."""
import math
import os
import time

import numpy as np
import torch

import task_runtime
from MSTT.afr_runtime import check_mount
from MSTT.data.local_calibration import Windows, load_day
from MSTT.local_protocol import (
    AUDIT, BATCH, N, OUT, POINTS, SEEDS, SIZE, W, atomic, checked, digest, inventory, package, product_of,
    read, ref, require, seal, selection, sha, unseal, work, write)
from MSTT.model.functional_routing import digest as state_hash
from MSTT.model.local_calibration import LocalCalibration
from MSTT.trainer import build_optimizer, build_scheduler

BEST = "best_checkpoint.pt"
LOSS = "best_by_loss_checkpoint.pt"
LAST = "last_checkpoint.pt"
HISTORY = "training_history.json"
CONFIG = "resolved_config.json"
FIT_FILES = {CONFIG, BEST, LOSS, LAST, HISTORY, "initialization.json", "monitoring/epochs.json", "training.log"}


def save(path, obj):
    with atomic(path) as f:
        torch.save(obj, f)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def resolved(job, doc):
    return dict(job, package=sha(product_of("prepare", job["frequency"])),
                scaler_sha256=doc["scaler_file"]["sha256"], scaler_record=doc["scaler"],
                implementation=doc["source"]["implementation"], source_sha=digest(doc["source"]),
                training_points=POINTS["train"], validation_points=POINTS["validation"],
                shuffle="CPU torch.Generator continuous randperm of 5540 windows",
                dropout_rng="dedicated CUDA default generator seeded after initialization")


def initialize(cfg):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(cfg["model_seed"])
    model = LocalCalibration(cfg).cuda()
    torch.cuda.manual_seed(cfg["model_seed"])
    return model


def describe(values):
    return dict(mean=float(np.mean(values)), sample_sd=float(np.std(values, ddof=1)))


@torch.inference_mode()
def evaluate(model, data, *, capture=False):
    model.eval()
    seeds, arrays = {}, {}
    for j, seed in enumerate(SEEDS):
        lo, hi = j*data.per_seed, (j+1)*data.per_seed
        errors, saved = [], []
        for i in range(lo, hi, 32):
            p, _, y = data.forward(model, slice(i, min(hi, i+32)))
            errors.append((p.double()-y).abs().sum())
            if capture:
                saved.append(p)
        total = float(torch.stack(errors).sum())
        n = (hi-lo)*N
        require(math.isfinite(total) and n*5 == POINTS[data.split], data.split)
        seeds[str(seed)] = dict(n=n, absolute_error=total, mae=total/n)
        if capture:
            arrays[seed] = torch.cat(saved).cpu().numpy()
    return dict(seeds=seeds, **describe([x["mae"] for x in seeds.values()])), arrays


@torch.inference_mode()
def initial_check(model, data):
    model.eval()
    errors = []
    for i in range(0, len(data), 32):
        idx = slice(i, i+32)
        p, gains, _ = data.forward(model, idx)
        a, t, c = data.slab[idx, :, -4:-1].double().unbind(-1)
        free = model.head == "R3"
        expected = t if free else t+(c-t)/3
        diff = (p-expected).abs()
        scale = 1 + a.abs() + t.abs() + c.abs()
        errors.append(torch.stack((diff.max(), (diff/scale).max(), (gains-(0 if free else 1/3)).abs().max())))
    maximum, scaled, coeff = torch.stack(errors).amax(0).tolist()
    require(scaled < 5e-7 and coeff == 0, (maximum, scaled, coeff))
    return dict(n=len(data)*N, reference="T" if free else "H", maximum=maximum, scaled=scaled,
                gain_error=coeff, scaled_tolerance=5e-7)


def check_history(rows, count):
    require(len(rows) == count <= 100 and [r["epoch"] for r in rows] == list(range(1, count+1)), "epochs")
    for r in rows:
        stats = r["validation"]
        vals = [stats["seeds"][str(s)] for s in SEEDS]
        require(len(stats["seeds"]) == 5 and all(m["n"]*5 == POINTS["validation"]
                and m["mae"] == m["absolute_error"]/m["n"] for m in vals)
                and stats["mean"] == r["selection_value"] == np.mean([m["mae"] for m in vals])
                and r["updates"] == 347 and r["points"] == POINTS["train"], r["epoch"])
    return min(rows, key=lambda r: r["selection_value"])


def check_state(state, cfg):
    epoch = state["epoch"]
    best = check_history(state["history"], epoch)
    opt = state["optimizer_state_dict"]
    require(state["config"] == cfg and state["best_epoch"] == best["epoch"]
            and state["best_sha"] == state_hash(state["best_state"].items())
            and state["model_sha"] == state_hash(state["model_state_dict"].items())
            and state["scheduler_state_dict"]["last_epoch"] == epoch
            and opt["state"] and all(int(x["step"]) == epoch*347 for x in opt["state"].values())
            and all(state["rng_state"][k].numel() for k in ("cpu", "dropout", "shuffle")), "last checkpoint")
    return best


def train_epoch(model, data, opt, shuffle, cfg):
    model.train()
    order = torch.randperm(len(data), generator=shuffle).cuda()
    steps, n = [], 0
    for idx in order.split(cfg["batch_size"]):
        opt.zero_grad(set_to_none=True)
        pred, action, y = data.forward(model, idx)
        loss = (pred-y).abs().mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"], error_if_nonfinite=True)
        opt.step()
        n += y.numel()
        with torch.no_grad():
            clipped = [(action == b).sum((0, 1)) for b in (0, 1)]
            steps.append(torch.cat((torch.stack((loss*y.numel(), grad)), *clipped)))
    summary = torch.stack(steps).double().sum(0).tolist()
    require(n == POINTS["train"] and len(steps) == 347, "training coverage")
    return dict(train_mae=summary[0]/n, points=n, updates=len(steps), grad_preclip=summary[1]/len(steps),
                saturation_0_then_1=None if model.head == "R3" else [v/n for v in summary[2:]])


def fit(job, tick):
    freq = job["frequency"]
    require(not (OUT/job["result_rel"]).exists(), "existing publication")
    task_runtime.begin_task(job["run_id"])
    directory = work(job)
    directory.mkdir(exist_ok=True, parents=True)
    doc = package(freq)
    cfg = resolved(job, doc)
    if (directory/CONFIG).exists():
        require(read(directory/CONFIG) == cfg, "changed run identity")
    else:
        write(directory/CONFIG, cfg)
    model = initialize(cfg)
    opt = build_optimizer(model, cfg)
    sched = build_scheduler(opt, cfg)
    shuffle = torch.Generator().manual_seed(cfg["shuffle_seed"])
    cache = task_runtime.task_cache_dir(job["run_id"])
    pointer = cache/"committed.json"
    rows, best_epoch, best_value = [], 0, float("inf")
    if pointer.exists():
        record = unseal(pointer, dict(run=job["run_id"], config=digest(cfg)))
        state = load(checked(record["last"]))
        best = check_state(state, cfg)
        rows, best_state = state["history"], state["best_state"]
        best_epoch, best_value = best["epoch"], best["selection_value"]
        model.load_state_dict(state["model_state_dict"], strict=True)
        opt.load_state_dict(state["optimizer_state_dict"])
        sched.load_state_dict(state["scheduler_state_dict"])
        rng = state["rng_state"]
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["dropout"])
        shuffle.set_state(rng["shuffle"])
        require(sha(directory/"initialization.json") == state["initialization"], "initialization changed")
    elif any((directory/name).exists() for name in (LAST, BEST, HISTORY)) or (cache/"last1.pt").exists():
        raise ValueError("unsealed training progress")
    if len(rows) < 100:
        train = Windows(doc, "train", cfg["input_dim"])
        val = Windows(doc, "validation", cfg["input_dim"])
        if not rows:
            init = dict(parameters=sum(p.numel() for p in model.parameters()), epoch=0,
                        state=state_hash(model.state_dict().items()), train=initial_check(model, train),
                        validation=initial_check(model, val))
            write(directory/"initialization.json", init)
        init_sha = sha(directory/"initialization.json")
    for epoch in range(len(rows)+1, 101):
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        stats = train_epoch(model, train, opt, shuffle, cfg)
        sched.step(epoch)
        duration = time.monotonic()-start
        scores, _ = evaluate(model, val)
        value = scores["mean"]
        if value < best_value:
            best_value, best_epoch = value, epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        row = dict(epoch=epoch, lr=lr, validation=scores, selection_value=value, **stats,
                   train_seconds=duration, points_per_second=stats["points"]/duration,
                   epoch_seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_reserved() / 2**20,
                   gpu=os.environ["CUDA_VISIBLE_DEVICES"])
        rows.append(row)
        state = dict(epoch=epoch, config=cfg, history=rows, initialization=init_sha,
                     model_state_dict=model.state_dict(), model_sha=state_hash(model.state_dict().items()),
                     best_state=best_state, best_sha=state_hash(best_state.items()), best_epoch=best_epoch,
                     optimizer_state_dict=opt.state_dict(), scheduler_state_dict=sched.state_dict(),
                     rng_state=dict(cpu=torch.get_rng_state(), dropout=torch.cuda.get_rng_state(),
                                    shuffle=shuffle.get_state()))
        # Never overwrite the committed generation until its successor has a durable pointer.
        last = cache/f"last{epoch%2}.pt"
        save(last, state)
        seal(pointer, dict(run=job["run_id"], config=digest(cfg), last=ref(last)))
        tick("validation complete", epoch=epoch, peak_mib=row["peak_mib"], throughput=row["points_per_second"],
             best=best_value, stable=True)
    check_state(state, cfg)
    check_history(rows, 100)
    save(directory/LAST, state)
    for name in (BEST, LOSS):
        save(directory/name, dict(config=cfg, epoch=best_epoch, model_state_dict=best_state))
    write(directory/HISTORY, rows)
    write(directory/"monitoring/epochs.json", rows)
    write(directory/"training.log", "\n".join(f"{r['epoch']} {r['train_mae']} {r['selection_value']}" for r in rows))
    result = dict(run_id=cfg["run_id"], epoch=best_epoch, mae=best_value, package=cfg["package"],
                  files={k:v for k,v in inventory(directory).items() if k in FIT_FILES}, steps=34700,
                  same_objective=True)
    path = directory/"training_finished.json"
    write(path, result)
    return path


def verify_fit(job, folder):
    path = product_of("fit", job["key"])
    winner = read(path)
    require(sha(folder/"training_finished.json") == sha(path) and winner["run_id"] == job["run_id"]
            and set(winner["files"]) == FIT_FILES, path)
    for name, entry in winner["files"].items():
        require(entry == [(folder/name).stat().st_size, sha(folder/name)], name)
    cfg = read(folder/CONFIG)
    require(cfg == resolved(job, package(job["frequency"])), CONFIG)
    last = load(folder/LAST)
    best = check_state(last, cfg)
    require(read(folder/HISTORY) == read(folder/"monitoring/epochs.json") == last["history"]
            and last["epoch"] == 100 and winner["epoch"] == best["epoch"]
            and winner["mae"] == best["selection_value"] and winner["steps"] == 34700, job["key"])
    for role in (BEST, LOSS):
        ck = load(folder/role)
        require(ck["config"] == cfg and ck["epoch"] == best["epoch"]
                and state_hash(ck["model_state_dict"].items()) == last["best_sha"], role)
    return dict(sha=sha(folder/BEST), fit=sha(path), epoch=best["epoch"], validation=best["validation"])


def constant(rows, masks=None):
    """Evaluate the predeclared grid over the full support, seed means weighted equally."""
    grid = sorted([i/1000 for i in range(1001)]+[1/3])
    scores = np.zeros((5, len(grid)))
    counts = np.zeros(5)
    for row in rows:
        if row["split"] != "validation":
            continue
        raw = load_day(row)
        t, c, y = (raw[..., k].astype(float) for k in (1, 2, -1))
        error, step = t-y, c-t
        if masks is not None:
            m = np.load(checked(masks[row["tag"]])) == 4
            error, step = error[m], step[m]
        j = row["seed"]-42
        counts[j] += error.size
        scores[j] += [(np.abs(error+w*step)).sum() for w in grid]
    require(np.all(counts > 0), "empty constant support")
    values = (scores/counts[:, None]).mean(0)
    i = int(values.argmin())
    return dict(coefficient=grid[i], mae=float(values[i]), grid=grid, values=values.tolist(), n=counts.tolist())


def lock(freq, jobs, tick):
    winners = {}
    for job in jobs:
        tick(job["key"])
        winners[job["key"]] = verify_fit(job, work(job))
    require(len(winners) == 36, "incomplete validation grid")
    ranking = sorted(winners, key=lambda k: (winners[k]["validation"]["mean"], k))
    path = AUDIT/"locks"/freq/"selection.json"
    result = dict(batch=BATCH, frequency=freq, winners=winners, ranking=ranking, chosen=ranking[0],
                  controls=["A", "T", "C", "H", "nominal", "expected", "constant"],
                  constant=constant(package(freq)["rows"]), package=sha(product_of("prepare", freq)))
    if path.exists():
        require(read(path) == result, "selection conflict")
    else:
        write(path, result)
    return path


def selected(job, folder):
    winner = selection(job["frequency"])["winners"][job["key"]]
    require(verify_fit(job, folder) == winner, "unsealed winner")
    ck = load(folder/BEST)
    model = initialize(ck["config"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model, winner


def finish(job, tick):
    f, folder = job["frequency"], work(job)
    model, winner = selected(job, folder)
    artifacts = {}
    for split in ("validation", "test"):
        tick(split)
        doc = package(f, split == "test")
        if split == "test":
            require(doc["lock"] == sha(product_of("selection_lock", f)), "test lock")
        data = Windows(doc, split, job["input_dim"])
        scores, arrays = evaluate(model, data, capture=True)
        if split == "validation":
            require(scores == winner["validation"], "winner validation replay")
        for seed, array in arrays.items():
            name = f"predictions/seed_{seed}/{split}.npy"
            start = (seed-42)*data.per_seed
            truth = data.slab[start:start+data.per_seed, :, -1].cpu().numpy()
            require(abs(np.abs(array.astype(float)-truth).sum()-scores["seeds"][str(seed)]["absolute_error"]) < 1e-5,
                    "score versus prediction")
            with atomic(folder/name) as stream:
                np.save(stream, array, allow_pickle=False)
            artifacts[name] = dict(sha=sha(folder/name), bytes=(folder/name).stat().st_size,
                                   checkpoint=winner["sha"], seed=seed, split=split,
                                   tags=[row["tag"] for row in data.days if row["seed"] == seed])
        write(folder/(split+"_metrics.json"), scores)
        write(folder/(split+"_sampling_metrics.json"), scores["seeds"])
        del arrays, data
    write(folder/"checkpoint_comparison.json", dict(same_epoch=True, shared_predictions=True, primary=winner,
                                                  secondary_sha=sha(folder/LOSS)))
    write(folder/"monitoring/summary.json", dict(epochs=100, steps=34700, status="completed",
                                               validation_replayed=True, archives=10))
    meta = dict(run_id=job["run_id"], selection=sha(product_of("selection_lock", f)), winner=winner,
                test_package=sha(product_of("test_data", f)), predictions=artifacts, support=POINTS,
                validation_replayed=True, additional_updates=0)
    write(folder/"run_metadata.json", meta)
    path = folder/"completion.json"
    write(path, dict(run_id=job["run_id"], files={k: v for k, v in inventory(folder).items()
                                               if k != "completion.json"}))
    return path


def accept(job, folder):
    f = job["frequency"]
    result = product_of("finish", job["key"])
    manifest = read(result)
    require(manifest["run_id"] == job["run_id"] and inventory(folder) == {
        **manifest["files"], "completion.json": [result.stat().st_size, sha(result)]}, folder)
    winner = verify_fit(job, folder)
    meta = read(folder/"run_metadata.json")
    require(meta["winner"] == winner == selection(f)["winners"][job["key"]]
            and meta["selection"] == sha(product_of("selection_lock", f))
            and meta["test_package"] == sha(product_of("test_data", f)) and meta["validation_replayed"]
            and len(meta["predictions"]) == 10 and meta["additional_updates"] == 0
            and read(folder/"monitoring/summary.json")["status"] == "completed"
            and read(folder/"checkpoint_comparison.json")["primary"] == winner, "finalization")
    for split in ("validation", "test"):
        metrics = read(folder/(split+"_metrics.json"))
        doc = package(f, split == "test")
        require(metrics["seeds"] == read(folder/(split+"_sampling_metrics.json"))
                and (split != "validation" or metrics == winner["validation"]), split)
        maes = []
        for seed in SEEDS:
            name = f"predictions/seed_{seed}/{split}.npy"
            rows = [r for r in doc["rows"] if r["split"] == split and r["seed"] == seed]
            entry = meta["predictions"][name]
            p = np.load(folder/name, mmap_mode="r")
            score = metrics["seeds"][str(seed)]
            require(p.shape == (len(rows)*W, N) and p.dtype == np.float32 and np.isfinite(p).all()
                    and entry["checkpoint"] == winner["sha"] and entry["sha"] == manifest["files"][name][1]
                    and entry["tags"] == [r["tag"] for r in rows] and entry["seed"] == seed and entry["split"] == split
                    and score["n"] == len(rows)*SIZE == POINTS[split]//5
                    and score["mae"] == score["absolute_error"]/score["n"], name)
            maes.append(score["mae"])
        require(all(metrics[k] == v for k, v in describe(maes).items()), split)


def publication(job, stage, folder):
    src, dst = work(job), OUT/job["result_rel"]
    check_mount(dst)
    if stage == "publish":
        accept(job, src)
        if dst.exists():
            require(inventory(src) == inventory(dst), "publication collision")
        task_runtime.publish_result(job["run_id"], job["result_rel"], contract=lambda p: accept(job, p),
                                    cleanup=False)
    else:
        require(read(product_of("publish", job["key"]))["completion"] == sha(dst/"completion.json"), dst)
    accept(job, dst)
    files = inventory(dst)
    require(files == inventory(src), "CPU2 file inventory")
    from experiment_delivery import register_training
    registration = register_training(dst, batch=job["batch"])
    path = folder/(stage+".json")
    write(path, dict(stage=stage, delivery=registration["key"], mount=check_mount(dst), run=job["run_id"], files=files, path=job["result_rel"],
                     completion=sha(dst/"completion.json"), cpu2_verified=stage == "archive"))
    return path
