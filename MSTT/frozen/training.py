"""Two separate AdamW fits. Last, minima, RNG and curves commit in one atomic epoch."""
import hashlib
import io
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

import experiment_archive as ar
import experiment_index as index
from MSTT.model.frozen_specialists import physical, blend
from MSTT.trainer import build_optimizer, build_scheduler, _rng_state, _restore_rng
from .protocol import BEST, SEEDS, TASK, digest, heartbeat, read, record, require, sha, stable, update, work
from .windows import Features, build


def module_sha(module):
    h = hashlib.sha256()
    for name, val in [*module.named_parameters(), *module.named_buffers()]:
        h.update(name.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def norm(xs):
    return float(torch.stack([x.detach().float().square().sum() for x in xs]).sum().sqrt())


def movement(model):
    t = model.teacher
    rows = []
    for b in model.private:
        row = {}
        for k, source in (("ffn", t.blocks[0].ffn), ("head", t.head)):
            size = norm(source.parameters())
            move = norm(a-b for a, b in zip(getattr(b, k).parameters(), source.parameters(), strict=True))
            row[k] = dict(distance=move, relative=move/size)
        rows.append(row)
    return rows


def compare(a, b, tolerance=2e-4):
    delta = (a-b).abs()
    require(a.shape == b.shape and torch.isfinite(delta).all().item(), "nonfinite or different shapes")
    row = dict(max=delta.max().item(), position=[int(i) for i in np.unravel_index(int(delta.argmax()), delta.shape)],
               exceeded=int((delta > tolerance).sum()), nonfinite=0, tolerance=tolerance)
    require(not row["exceeded"], row)
    return row


@torch.no_grad()
def initialization(model, train):
    model.eval()
    x, tod, dow, dt = train.probe
    parent = model.teacher
    native = parent.forward_with_aux(x, tod, dow, day_type=dt)
    s, z = model.prefix(*train.probe)
    e, ec = model.original(s, z)
    f, fc = model.assigned(s, z)
    require(all(m[k]["distance"] == 0 for m in movement(model) for k in m), "clone")
    return dict(native=compare(e, physical(parent.projection, native)), projection=compare(ec, native["correction_weights"]),
                cache=compare(train.read(slice(0, 16)), s, 0), E=compare(e, train.e[:16], 0),
                initial=[dict(pair=compare(f[:, model.owner == i], e[:, model.owner == i]),
                              coefficients=compare(fc[:, model.owner == i], ec[:, model.owner == i]))
                         for i in range(len(model.private))], counts=model.owner.bincount().tolist(),
                owner=digest(model.owner.cpu().numpy()), restore=digest(model.restore.cpu().numpy()),
                duplicates=0, missing=0)


def parameters(model, optimizer):
    target = model.private if model.gate is None else model.gate
    params = [p for g in optimizer.param_groups for p in g["params"]]
    names = [k for k, p in model.named_parameters() if p.requires_grad]
    required = {id(p) for p in target.parameters()}
    require(len(params) == len(required) == len(names) and {id(p) for p in params} == required
            and required == {id(p) for p in model.parameters() if p.requires_grad}, "optimizer whitelist")
    storage = [p.untyped_storage().data_ptr() for _, p in model.named_parameters(remove_duplicate=False)]
    require(len(storage) == len(set(storage)), "alias")
    if model.gate is not None:
        require(sum(p.numel() for p in params) == 1153, "gate size")
    groups = {k: dict(total=sum(p.numel() for p in m.parameters()),
                      trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))
              for k, m in model.named_modules() if any(True for _ in m.parameters())}
    return dict(modules=groups, independent=True, whitelist=names)


def objective(out, y):
    # [B,N,2,4] in vehicles. Raw auxiliary weight .5, consistency weight zero.
    err = (out-y.unsqueeze(-2)).abs()
    return err[:, :, 0].mean() + .5*err[:, :, 1].mean()


def probe_gradients(model, out, y, paths):
    target = model.private
    loss = (out[:, :, 0]-y).abs().mean()
    grads = torch.autograd.grad(loss, (paths["features"], paths["pred"]), retain_graph=True)
    matrix = []
    for i in range(len(target)):
        mask = model.owner == i
        j = objective(out[:, mask], y[:, mask]) * mask.sum()/1406
        direct = torch.autograd.grad(j, list(target.parameters()), retain_graph=True)
        ng = iter(direct)
        row = [{name: norm(next(ng) for _ in component.parameters())
                for name, component in (("ffn", b.ffn), ("head", b.head))} for b in target]
        require(all((v > 0 if i == k else v == 0) for k, r in enumerate(row) for v in r.values()), row)
        both = [norm([g[:, mask]]) for g in grads]
        require(min(both) > 0, both)
        matrix.append(dict(owner=i, gradients=row, final_via_last_and_raw=both))
    return matrix


def predict(model, data, ids, features, paths=None):
    if model.gate is None:
        z = model.teacher.blocks[0].ffn_norm(features)
        return model.assigned(features, z, paths)[0], None
    w = model.weight_by_road(features)
    return blend(data.e[ids], data.f[ids], w), w


@torch.no_grad()
def validate(model, validation):
    model.eval()
    scores = []
    for d in validation:
        rows = []
        for sl, x in d.batches():
            pair, _ = predict(model, d, sl, x)
            rows.append((pair-d.y[sl, :, None]).abs().sum((0, 1), dtype=torch.float64))
        scores.append(torch.stack(rows).sum(0)/(d.n*1406))
    scores = torch.stack(scores).cpu().numpy()
    rows = np.stack([scores[:, 0, 0], scores[:, 0].mean(-1)+.5*scores[:, 1].mean(-1)], axis=1)
    require(np.isfinite(scores).all(), "validation")
    return dict(I=rows[:, 0].mean(), J=rows[:, 1].mean(), std=rows.std(0, ddof=1).tolist(),
                per_seed=rows.tolist(), channels=scores.tolist())


def save(path, body):
    stream = io.BytesIO()
    torch.save(body, stream)
    ar.atomic(path, stream.getvalue())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def reload(model, folder, role="I"):
    info = read(folder/"accepted.json")
    path = folder/BEST[role]
    require(sha(path) == info["winners"][role]["sha256"], path)
    payload = load(path)
    require(payload["identity"] == info["identity"] and payload["epoch"] == info["winners"][role]["epoch"], path)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    require(module_sha(model.teacher) == info["frozen"]["E"], path)
    if model.gate is not None:
        require(module_sha(model.private) == info["frozen"]["F"], path)
    model.eval()
    return payload


def train_epoch(model, train, optimizer, order, epoch, stage, key):
    model.train()
    require(not any(m.training for m in model.teacher.modules()), "teacher dropout")
    if model.gate is not None:
        require(not any(m.training for m in model.private.modules()), "private dropout")
    groups = list(model.private) if model.gate is None else [model.gate]
    trainable = [p for p in model.parameters() if p.requires_grad]
    losses, probes = [], []
    for step, (ids, x) in enumerate(train.batches(order)):
        check = step == 0 and epoch in (1, 5, 20, 50, 100)
        optimizer.zero_grad(set_to_none=True)
        paths = {} if check else None
        out, w = predict(model, train, ids, x, paths)
        y = train.y[ids]
        loss = objective(out, y)
        if check:
            before = [[p.detach().clone() for p in b.parameters()] for b in groups]
            if w is None:
                proof = dict(matrix=probe_gradients(model, out, y, paths))
            else:
                proof = dict(min=float(w.detach().min()), max=float(w.detach().max()))
                if epoch == 1:
                    require(proof["min"] == proof["max"] == .5, proof)
                    proof["equal"] = compare(out.detach(), (train.e[ids]+train.f[ids])*.5)
        loss.backward()
        if check:
            proof["before_clip"] = [norm(p.grad for p in b.parameters()) for b in groups]
        total = torch.nn.utils.clip_grad_norm_(trainable, 5., error_if_nonfinite=True)
        if check:
            proof["after_clip"] = [norm(p.grad for p in b.parameters()) for b in groups]
            require(min(proof["after_clip"]) > 0, proof)
        optimizer.step()
        if check:
            proof["movement"] = [norm(p-q for p, q in zip(b.parameters(), orig))
                                 for b, orig in zip(groups, before)]
            require(min(proof["movement"]) > 0 and all(p.grad is None for p in model.parameters()
                                                      if not p.requires_grad), "update or freeze")
            with torch.no_grad():
                s, z = model.prefix(*train.probe)
                proof["teacher"] = compare(model.original(s, z)[0], train.e[:16], 0)
                if w is not None:
                    proof["expert"] = compare(model.assigned(s, z)[0], train.f[:16], 0)
            probes.append(proof)
        losses.append(torch.stack([loss.detach(), total.detach(), (out.detach()[:, :, 0, 0]-y[:, :, 0]).abs().mean()]))
        if step % 150 == 0:
            heartbeat(key, stage=stage, epoch=epoch, step=step+1, loss=float(loss.detach()))
    rows = torch.stack(losses).cpu().numpy()
    require(len(rows) == 347 and np.isfinite(rows).all(), key)
    return dict(train_J=float(np.average(rows[:, 0], weights=[16]*346+[4])),
                train_I=float(np.average(rows[:, 2], weights=[16]*346+[4])),
                order_sha=digest(np.array(order, dtype="<i8")), probes=probes), rows


def fit(model, cfg, data, job, state, stage, dependency):
    folder = work(job)/stage
    folder.mkdir(parents=True, exist_ok=True)
    key = job["key"]
    ident = dict(stage=stage, dependency=dependency, job=job, batch=state["batch"],
                 protocol=state["signature"], inputs=ar.identifier(state["inputs"][job["freq"]]))
    if (folder/"accepted.json").exists():
        info = read(folder/"accepted.json")
        require(info["identity"] == ident, folder)
        reload(model, folder)
        update(state, key, f"复用已验收 {stage} {info['winners']['I']['epoch']} 轮主最佳")
        return info
    train, validation = data[0], data[1:]
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    sampler = SimpleNamespace(generator=torch.Generator().manual_seed(42))
    frozen = dict(E=module_sha(model.teacher))
    if model.gate is not None:
        frozen["F"] = module_sha(model.private)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    stable(folder/"modules.json", parameters(model, optimizer))
    last = folder/"last_checkpoint.pt"
    history, best = [], {}
    if last.exists():
        old = load(last)
        history, best = old["history"], old["best"]
        require(old["identity"] == ident and old["frozen"] == frozen and old["epoch"] == len(history)
                and [r["epoch"] for r in history] == list(range(1, len(history)+1)), last)
        model.load_state_dict(old["model_state_dict"], strict=True)
        optimizer.load_state_dict(old["optimizer_state_dict"])
        scheduler.load_state_dict(old["scheduler_state_dict"])
        _restore_rng(old["rng"], sampler)
        require(module_sha(model.teacher) == frozen["E"] and
                ("F" not in frozen or module_sha(model.private) == frozen["F"]), last)
    update(state, key, f"{stage} 从已提交 {len(history)} 轮继续" if history else f"{stage} 新训")
    for epoch in range(len(history)+1, 101):
        start = time.monotonic()
        order = torch.randperm(train.n, generator=sampler.generator).tolist()
        metrics, steps = train_epoch(model, train, optimizer, order, epoch, stage, key)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(epoch)
        val = validate(model, validation)
        row = dict(epoch=epoch, **metrics, **val, lr=lr, seconds=time.monotonic()-start,
                   gpu=os.environ["CUDA_VISIBLE_DEVICES"], peak=torch.cuda.max_memory_allocated(),
                   utc=index.timestamp(), code=os.environ["FROZEN_CODE"])
        history.append(row)
        buf = io.BytesIO()
        np.save(buf, steps, allow_pickle=False)
        ar.atomic(folder/f"monitoring/epoch_{epoch:03}.npy", buf.getvalue())
        for metric in BEST:
            if metric not in best or val[metric] < best[metric]["value"]:
                best[metric] = dict(value=val[metric], epoch=epoch, identity=ident, metric=metric,
                                    model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
        save(last, dict(epoch=epoch, identity=ident, frozen=frozen, best=best, history=history,
                        model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                        scheduler_state_dict=scheduler.state_dict(), rng=_rng_state(sampler)))
        record(folder/"training_history.json", history)
        heartbeat(key, stage=stage, epoch=epoch, step=347, validation_I=val["I"], J=val["J"],
                  elapsed=row["seconds"], best=best["I"]["epoch"])
    require(len(history) == 100 and module_sha(model.teacher) == frozen["E"] and
            ("F" not in frozen or module_sha(model.private) == frozen["F"]), folder)
    record(folder/"training_history.json", history)
    winners = {}
    for metric in ("J", "I"):
        chosen = min(history, key=lambda r: r[metric])
        require(best[metric]["epoch"] == chosen["epoch"], metric)
        path = folder/BEST[metric]
        save(path, best[metric])
        model.load_state_dict(load(path)["model_state_dict"], strict=True)
        scores = validate(model, validation)
        require(np.max(np.abs(np.array(scores["per_seed"])-chosen["per_seed"])) <= 2e-5, path)
        winners[metric] = dict(sha256=sha(path), epoch=chosen["epoch"], validation=scores)
    info = dict(identity=ident, winners=winners, last=sha(last), history=sha(folder/"training_history.json"),
                frozen=frozen, frozen_after=dict(E=module_sha(model.teacher)), utc=index.timestamp())
    if model.gate is None:
        info["movement"] = movement(model)
    else:
        info["frozen_after"]["F"] = module_sha(model.private)
        for d in data:
            require(digest(d.e.cpu().numpy()) == d.cache_id["E"] and
                    digest(d.f.cpu().numpy()) == d.cache_id["F"], "changed gate candidates")
    require(frozen == info["frozen_after"], frozen)
    record(folder/"accepted.json", info)
    reload(model, folder)
    update(state, key, f"{stage} 完成100轮，I/J 最佳 {winners['I']['epoch']}/{winners['J']['epoch']}")
    return info


def train(state, job):
    import data_root as dr
    from .evaluation import evaluate
    identity = state["inputs"][job["freq"]]
    model, cfg, _ = build(job, identity)
    root = work(job)
    stable(root/"resolved_config.json", dict(dr.relativize_config_paths(cfg), parent=identity, task=TASK,
           penetration="p5_p15", schedule_seed=42, group=job["group"], stages=["expert", "gate"],
           batch=state["batch"], budget=state["plan"], base_revision=state["revision"]))
    if not (root/"gate/accepted.json").exists():
        data = [Features(model, cfg, identity, split, seed, job["key"]) for split, seeds in
                (("train", [42]), ("validation", SEEDS)) for seed in seeds]
        stable(root/"initialization.json", initialization(model, data[0]))
        expert = fit(model, cfg, data, job, state, "expert", identity["checkpoint"])
        dep = dict(**expert["winners"]["I"], run=job["run_id"], accepted=sha(root/"expert/accepted.json"))
        model.attach_gate()
        for d in data:
            d.freeze(model, dep["sha256"])
        stable(root/"cache.json", [d.cache_id for d in data])
        fit(model, cfg, data, job, state, "gate", dep)
        train_data = data[0]
        with torch.no_grad():
            w = torch.cat([model.weight_by_road(z) for _, z in train_data.batches()]).cpu().numpy()
        store_reference(root, w)
        del train_data, data, d
        torch.cuda.empty_cache()
    elif not (root/"static.npz").exists():
        model.attach_gate()
        reload(model, root/"gate")
        d = Features(model, cfg, identity, "train", 42, job["key"])
        d.freeze(model, sha(root/"expert"/BEST["I"]))
        with torch.no_grad():
            store_reference(root, torch.cat([model.weight_by_road(z) for _, z in d.batches()]).cpu().numpy())
        del d
    evaluate(state, job, "validation")


def store_reference(root, w):
    from MSTT.time_calendar import load_calendar
    from .protocol import DAYS
    cal = load_calendar()
    codes = np.concatenate([24*int(cal[d]["arranged_rest"])+np.arange(11, 288)//12 for d in DAYS["train"]])
    require(w.shape == (5540, 1406) and np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1, "training w")
    road = w.mean(0, dtype=np.float64)
    counts = np.bincount(codes, minlength=48)
    table = np.stack([w[codes == i].mean(0, dtype=np.float64) if counts[i] else road for i in range(48)])
    buf = io.BytesIO()
    np.savez(buf, w=w, codes=codes, road=road, table=table, counts=counts)
    ar.atomic(root/"static.npz", buf.getvalue())
