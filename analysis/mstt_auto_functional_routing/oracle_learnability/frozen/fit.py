"""Train only on train42. No test paths, targets or metrics in this worker's data view."""
from pathlib import Path
import pickle
import random
import time
import traceback
from uuid import uuid4

import numpy as np
import torch

from ..protocol import GRID, SEEDS, SIZE, VAL, digest, read, require, write
from .classifiers import network, score
from .store import (IdentityError, METHODS, atomic, check_index, checked, load, progress, quarantine, ref, same_identity,
                    seal, stopped, unseal)


def materialize(blocks, split):
    parts = [b for b in blocks if b["split"] == split]
    expected = ([(42, b["date"]) for b in parts] if split == "train" else
                [(s, d) for s in SEEDS for d in VAL])
    require(len(parts) == len(set(expected)) == 20 and [(b["seed"], b["date"]) for b in parts] == expected,
            f"fit data {split}")
    count = len(parts)*SIZE
    features = np.empty((count, 96), np.float32)
    y = np.empty(count, np.int64)
    errors = np.empty((count, 2), float)
    grid = np.zeros(len(GRID))
    for i, block in enumerate(parts):
        checked(block["file"])
        fields = ["mean96", "production", "error"]
        if split == "validation":
            fields.extend(["final", "y"])
        x = load(block, fields)
        sl = slice(i*SIZE, (i+1)*SIZE)
        features[sl], y[sl], errors[sl] = x["mean96"], x["production"], x["error"]
        if split == "validation":
            p = x["final"][:, :, 0].astype(float)
            for k, alpha in enumerate(GRID):
                grid[k] += np.abs((1-alpha)*p[:, 0]+alpha*p[:, 1]-x["y"][:, 0]).sum()
    require(y.min() >= 0 and y.max() <= 1 and np.isfinite(features).all(), "fit labels or inputs")
    return (features, y, errors), grid/count


def train_epoch(model, optimizer, data, generator, batch_size):
    x, y, _ = data
    model.train()
    count = 0
    # Carry the short batch into the next date so there is only one short batch per epoch.
    carry = np.empty(0, dtype=np.int64)
    for i in generator.permutation(len(y)//SIZE):
        indices = np.concatenate((carry, i*SIZE+generator.permutation(SIZE)))
        full = len(indices)//batch_size*batch_size
        carry = indices[full:]
        if count+len(indices) == len(y):
            full = len(indices)
        for start in range(0, full, batch_size):
            ids = indices[start:start+batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(x[ids]))
            loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y[ids]))
            require(torch.isfinite(loss).item(), "non-finite CE")
            loss.backward()
            optimizer.step()
            count += len(ids)
    require(count == len(y), f"epoch coverage {count}")


def save_best(directory, method, model, step):
    path = directory/f"{step}_{uuid4().hex}.{'joblib' if method == 'hgb96' else 'pt'}"
    with atomic(path) as file:
        if method == "hgb96":
            import joblib
            joblib.dump(model, file, compress=3)
        else:
            torch.save(model.state_dict(), file)
    return ref(path)


def monitor(state, step, metrics, plan, snapshot):
    saved = None
    for name, delta in plan["min_delta"].items():
        value = metrics[name]
        if value is None:
            require(name == "balanced_accuracy" and name not in state["anchors"], "lost validation support")
            continue
        require(np.isfinite(value), "undefined selection value")
        signed = value if name == "balanced_accuracy" else -value
        if name not in state["anchors"] or signed-state["anchors"][name] > delta:
            state["anchors"][name] = signed
            state["stale"][name] = 0
        else:
            state["stale"][name] += 1
        key = "best_"+name
        if key not in state["best"] or signed > state["best"][key]["signed"]:
            if saved is None:
                saved = snapshot()
            state["best"][key] = dict(file=saved, step=step, signed=signed, validation=metrics)


def initialize(req, method):
    plan = req["plan"]
    tree = method == "hgb96"
    cfg = plan["tree" if tree else "neural"]
    seed = plan["seed"]
    torch.default_generator.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    generator = np.random.default_rng(seed)
    if tree:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=req["threads"])
        model = HistGradientBoostingClassifier(**cfg["parameters"], max_iter=cfg["step"])
        optimizer = None
    else:
        model = network(method).cpu().float()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    return model, optimizer, generator


def stop_reason(state, cfg, maximum):
    if state["step"] >= cfg["minimum"] and min(state["stale"].values()) >= cfg["patience"]:
        return "early_stop"
    if state["step"] == maximum:
        return "budget_limit"
    return None


def recover(req, folder, method, identity, cfg, count):
    """Use only committed, checksummed steps. Never resume from a validation-best model."""
    latest = folder/"latest.json"
    attempt = Path(req["attempt"])
    if latest.exists():
        try:
            current = unseal(latest, identity)
            last_path = checked(current["resume"])
            require(last_path.parent == folder and last_path.name.startswith("resume_") and
                    last_path.suffix == ".pt" and not last_path.is_symlink(), "foreign latest step")
            index = last_path.with_suffix(".json")
            check_index(index, current, identity, attempt)
        except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
            quarantine(latest, attempt, exc)
    # Each immutable step has its own receipt, even if publishing latest was interrupted.
    for index in sorted(folder.glob("resume_*.json"), reverse=True):
        try:
            snap = unseal(index, identity)
            path = checked(snap["resume"])
            require(path == index.with_suffix(".pt") and not path.is_symlink(), "foreign checkpoint")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state = payload["state"]
            same_identity(state, identity)
            step = state["step"]
            require(digest(state) == snap["state_sha"] and step == snap["step"] and
                    0 < step <= req["plan"]["maximum"] and
                    [r["step"] for r in state["history"]] == list(range(cfg["step"], step+1, cfg["step"])) and
                    state["history"][-1]["step"] == step and
                    all(row[s]["support"] == count for row in state["history"] for s in ("train", "validation")),
                    "invalid saved trajectory")
            last = state["history"][-1]
            require(last["anchors"] == state["anchors"] and last["stale"] == state["stale"] and
                    last["best_steps"] == {k: v["step"] for k, v in state["best"].items()} and
                    "best_inflow_mae" in state["best"] and
                    state["stop"] == stop_reason(state, cfg, req["plan"]["maximum"]), "monitor state")
            for best in state["best"].values():
                require(checked(best["file"]).parent == folder and
                        best["validation"] == state["history"][best["step"]//cfg["step"]-1]["validation"],
                        "invalid validation snapshot")
            model, optimizer, generator = initialize(req, method)
            if optimizer is None:
                tree = payload["model"]
                require(type(tree) is type(model) and tree.n_iter_ == step and tree.n_trees_per_iteration_ == 1
                        and tree.classes_.tolist() == [0, 1] and payload["optimizer"] is None and
                        tree.get_params() == model.set_params(max_iter=step).get_params(), "HGB state")
                model = tree
            else:
                model.load_state_dict(payload["model"], strict=True)
                optimizer.load_state_dict(payload["optimizer"])
                require(len(optimizer.param_groups) == 1 and optimizer.param_groups[0]["lr"] == cfg["lr"]
                        and optimizer.param_groups[0]["weight_decay"] == cfg["weight_decay"], "Adam parameters")
                updates = step*((count+cfg["batch_size"]-1)//cfg["batch_size"])
                for p in model.parameters():
                    opt = optimizer.state[p]
                    require(opt["step"].item() == updates and all(opt[k].shape == p.shape and
                            torch.isfinite(opt[k]).all().item() for k in ("exp_avg", "exp_avg_sq"))
                            and torch.isfinite(p).all().item(), "invalid Adam state")
            generator.bit_generator.state = payload["shuffle"]
            torch.set_rng_state(payload["torch"])
            random.setstate(payload["random"])
            np.random.set_state(payload["numpy"])
        except (IdentityError, torch.OutOfMemoryError):
            raise
        except (FileNotFoundError, KeyError, ValueError, TypeError, IndexError, AttributeError,
                EOFError, pickle.UnpicklingError, RuntimeError) as exc:
            quarantine(index, attempt, exc)
            continue
        seal(latest, snap)
        print("restored", method, index, step, flush=True)
        return model, optimizer, generator, state, snap
    print("initializing", method, "no verified step", flush=True)
    return (*initialize(req, method), dict(**identity, step=0, history=[], anchors={}, stale={}, best={}, stop=None), None)


def trajectory(req, folder, method, train, val):
    plan = req["plan"]
    tree = method == "hgb96"
    cfg = plan["tree" if tree else "neural"]
    identity = dict(method=method, dataset_sha=req["dataset_sha"], signature=req["signature"],
                    plan_sha=digest(plan))
    model, optimizer, generator, state, snap = recover(req, folder, method, identity, cfg, len(train[1]))
    start, initial = time.monotonic(), state["step"]
    while not state["stop"]:
        if stopped(req):
            raise InterruptedError("STOP")
        step = state["step"]+cfg["step"]
        completed = state["step"]-initial
        status = dict(method=method, step=step, unit="trees" if tree else "epoch",
                      current=state["history"][-1:] or None, best=state["best"], completed=state["step"],
                      eta_to_budget_seconds=((time.monotonic()-start)*(plan["maximum"]-state["step"])/completed
                                             if completed else None))
        progress(req, **status, phase="fit", split="train", seed=42)
        if tree:
            model.set_params(max_iter=step)
            model.fit(train[0], train[1])
            require(model.n_iter_ == step and model.n_trees_per_iteration_ == 1, "HGB rounds")
        else:
            train_epoch(model, optimizer, train, generator, cfg["batch_size"])
        metrics = {}
        for side, data in (("train", train), ("validation", val)):
            progress(req, **status, phase="score", split=side, seeds=[42] if side == "train" else SEEDS)
            metrics[side] = score(method, model, data)
        monitor(state, step, metrics["validation"], plan, lambda: save_best(folder, method, model, step))
        state["step"] = step
        state["stop"] = stop_reason(state, cfg, plan["maximum"])
        row = dict(step=step, **metrics, stale=state["stale"].copy(), anchors=state["anchors"].copy(),
                   best_steps={k: v["step"] for k, v in state["best"].items()})
        state["history"].append(row)
        path = folder/f"resume_{step:02d}_{time.time_ns()}_{uuid4().hex}.pt"
        with atomic(path) as file:
            torch.save(dict(state=state, model=model if tree else model.state_dict(),
                            optimizer=None if tree else optimizer.state_dict(), shuffle=generator.bit_generator.state,
                            torch=torch.get_rng_state(), random=random.getstate(), numpy=np.random.get_state()), file)
        snap = dict(**identity, generation=req["generation"], step=step, resume=ref(path), state_sha=digest(state))
        seal(path.with_suffix(".json"), snap)
        seal(folder/"latest.json", snap)
        print(method, step, row, flush=True)
        progress(req, method=method, completed=step, phase="saved", current=row, best=state["best"])
    history = folder/("history_"+req["generation"]+".json")
    write(history, state["history"])
    return dict(status="trained", step=state["step"], unit="trees" if tree else "epoch",
                stop=state["stop"], best=state["best"], history=ref(history), resume=snap["resume"],
                checkpoint_generation=snap["generation"], step_receipt=snap,
                balanced_selectable="best_balanced_accuracy" in state["best"])


def fit(req, folder):
    view = read(checked(req["fit_view"]))
    require(view["dataset_sha"] == req["dataset_sha"] and len(view["blocks"]) == 40 and
            {b["split"] for b in view["blocks"]} == {"train", "validation"}, "fit-only view")
    train, _ = materialize(view["blocks"], "train")
    val, grid = materialize(view["blocks"], "validation")
    support = np.bincount(train[1], minlength=2)
    constants = dict(majority=int(support.argmax()), fixed=int(val[2].mean(0).argmin()),
                     blend=GRID[int(grid.argmin())], grid_mae=grid.tolist(),
                     gap_q75=float(np.quantile(np.abs(val[2][:, 1]-val[2][:, 0]), .75)))
    slots = {}
    for method in METHODS:
        if stopped(req):
            raise InterruptedError("STOP")
        if not support.min():
            slots[method] = dict(status="degenerate_target", constant=constants["majority"], best={},
                                 stop="degenerate_target", step=0, balanced_selectable=False)
            continue
        try:
            slots[method] = trajectory(req, folder/method, method, train, val)
        except InterruptedError:
            raise
        except Exception as exc:
            traceback.print_exc()
            slots[method] = dict(status="blocked", error=repr(exc), best={}, step=0, stop="error")
    choice = None
    if all(r["status"] == "trained" for r in slots.values()):
        choice = min(req["plan"]["priority"],
                     key=lambda m: slots[m]["best"]["best_inflow_mae"]["validation"]["inflow_mae"])
    lock = dict(key=req["key"], generation=req["generation"], signature=req["signature"], plan_sha=digest(req["plan"]),
                dataset_sha=req["dataset_sha"], train_support=support.tolist(),
                validation_support=np.bincount(val[1], minlength=2).tolist(), constants=constants,
                methods=slots, deployment=choice, fit_blocks=[tag_info(b) for b in view["blocks"]])
    write(Path(req["attempt"])/"selection_lock.json", lock)
    return lock


def tag_info(block):
    return {k: block[k] for k in ("split", "seed", "date", "rows")}
