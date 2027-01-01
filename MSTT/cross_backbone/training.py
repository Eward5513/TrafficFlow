"""One role, one optimizer. Terminal testing is a separate scheduled GPU job."""
import copy
import hashlib
import io
import json
import math
import os
import random
import time

import numpy as np
import torch

import experiment_archive as ar
import experiment_index as idx
from experiment_archive import identifier, read, record, require, sha
from reimplementation.common.utils.atomic_io import atomic_write_npz
from reimplementation.common.utils.reproducibility import seed_everything
from MSTT.model.cross_backbone import FourStateBackbone
from . import data
from .protocol import (BATCH, KEY, TASK, SPEC, SEEDS, closed, freeze, information,
                       plan_path, product, require_access, unit, work)

BEST = {"I": "best_checkpoint.pt", "J": "best_by_loss_checkpoint.pt"}
LAST = "last_checkpoint.pt"


def mask(info, role):
    classes = np.asarray(info["groups"]["values"])
    return classes >= 2 if role == "H" else classes < 2 if role == "L" else np.ones(1406, bool)


def configuration(plan, job, info):
    model, role, f = job["model_name"], job["role"], job["frequency"]
    require(plan["inputs"][f] == identifier(info), job)
    native = plan["references"]["native"]["cases"][job["case"]]
    indices = np.flatnonzero(mask(info, role)).tolist()
    return dict(**native["config"], **job, native_path=native["path"], batch=BATCH,
                plan_sha256=sha(plan_path()), source_version=plan["code"], task=TASK, variant="four",
                dataset_id=info["dataset_id"], physical_definition_version=info["version"],
                seed=42, model_seed=42, train_sampling_seed=42, schedule_seed=42, fit_sampling_seed=42,
                evaluation_sampling_seeds=SEEDS, observation_key=KEY, input_type="all_sp_c", target_type="all",
                input_channels=6, output_channels=4, n_his=12, output_steps=1, num_nodes=1406,
                target_mode=info["target_mode"], dynamic_steps=11 if role == "R" else 12,
                inputs_order=info["inputs"], outputs_order=info["outputs"],
                input_dim=32 if model == "graph_wavenet" else 34, output_dim=4,
                input_scaler=info["input_scaler"], target_scaler=info["target_scaler"],
                normalization_sha256=info["normalization_sha"], extra_sha256=info["extra_sha"],
                node_sha256=info["node_sha"], schedule_sha256=info["schedule_sha"],
                calendar_sha256=info["calendar_sha"], data_file_sha256=info["train_sha"],
                target_sha256=info["target_sha"], definition_sha256=info["definition_sha"],
                fit_id=info["fit_id"], graph=info["gwn"] if model == "graph_wavenet" else None,
                road_classes=info["groups"]["class_array_sha256"], indices=indices,
                supervised=len(indices), raw_weight=0.5, projection_hidden=32,
                loss="physical all-state MAE(final) + 0.5 MAE(raw)",
                checkpoint_selection="mean_validation_final_inflow_mae", second="mean_validation_objective",
                epoch_numbering="1-based", tie="earliest", precision="float32", drop_last=False)


def construct(cfg, info):
    supports = None
    if cfg["model_name"] == "graph_wavenet":
        supports, identity = data.graph_supports(info)
        require(cfg["graph"] == identity, "graph changed")
    return FourStateBackbone(cfg, supports)


def optimizer_for(model, cfg):
    if model.name == "staeformer":
        from reimplementation.staeformer import engine
    elif model.name == "stid":
        from reimplementation.stid import engine
    else:
        from reimplementation.graph_wavenet import engine
    optimizer = engine.build_optimizer(model, cfg)
    schedule = None if model.name == "graph_wavenet" else engine.build_scheduler(optimizer, cfg)
    params = [id(p) for group in optimizer.param_groups for p in group["params"]]
    require(len(set(params)) == len(params) and set(params) == {id(p) for p in model.parameters()}, "optimizer owner")
    return optimizer, schedule


class Panel:
    def __init__(self, cfg, info, split, access=None):
        self.cfg, self.split = cfg, split
        arrays = data.load_cache(cfg["frequency"], info, split, access)
        self.days = len(info["days"][split])
        self.count = 277 * self.days
        self.batch = cfg["batch_size"]
        self.seeds = [42] if split == "train" else SEEDS
        self.x = torch.from_numpy(data.zscore(arrays["raw"], info)).to("cuda")
        self.y = torch.from_numpy(arrays["Y"]).to("cuda").flatten(0, 1)
        self.weekday = torch.as_tensor(arrays["weekday"], device="cuda")
        self.offsets = torch.arange(12, device="cuda")
        self.index = torch.as_tensor(cfg["indices"], device="cuda")
        require(self.y.shape == (self.count * len(self.seeds), 1406, 4)
                and self.count == info["counts"][split], split)

    def batches(self, seed, generator=None):
        order = (torch.randperm(self.count, generator=generator) if generator is not None
                 else torch.arange(self.count))
        order = order.to("cuda") + self.seeds.index(seed) * self.count
        for rows in order.split(self.batch):
            day = rows // 277
            slots = (rows % 277)[:, None] + self.offsets
            yield ((self.x[day[:, None], slots], slots, self.weekday[day, None].expand(-1, 12)), self.y[rows])

    def error(self, outputs, y):
        raw, final, _ = outputs
        if self.cfg["role"] in "HL":
            raw, final, y = (v.index_select(1, self.index) for v in (raw, final, y))
        return (final-y).abs(), (raw-y).abs()


def state_id(state):
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def gradient_evidence(model, trace):
    result, inactive = {}, []
    for name, param in model.named_parameters():
        if param.grad is None:
            inactive.append(name)
            continue
        value = param.grad.detach().norm().item()
        require(math.isfinite(value), name)
        result[name] = value
    if model.name == "graph_wavenet":
        # Original graph path bypasses residual_convs. The final skip is taken
        # before layer 7's graph convolution and batch norm.
        require(all(n.startswith(("core.residual_convs.", "core.gconv.7.", "core.bn.7.")) for n in inactive),
                inactive)
    else:
        require(not inactive, inactive)
    for prefix in ("value.0", "value.1", "value.2", "value.3", "gate.", "core.", "projection."):
        require(any(k.startswith(prefix) and v > 0 for k,v in result.items()), prefix)
    if model.name == "graph_wavenet":
        require(result["core.nodevec1"] > 0 and result["core.nodevec2"] > 0, "adaptive paths")
    return dict(norm=result, inactive=inactive, trace=trace)


def response(original, changed):
    diff = {k:float((a-b).abs().max()) for k,a,b in zip(("raw","final","weights"), original, changed)}
    require(all(math.isfinite(v) for v in diff.values()), diff)
    return diff


def encoder_magnitudes(model):
    layers = {f"value{i}":v[0] for i,v in enumerate(model.value)}
    layers["gate"] = model.gate.first
    return {k:float(layer.weight.detach().cpu().double().abs().max()) for k,layer in layers.items()}


def trace_inputs(model, inputs):
    """Observe all six channels before the learned layers and the resulting native input."""
    x, slot, weekday = inputs
    seen = []
    def observe(module, args):
        seen.append(args[0][:, -1].clone())
    hooks = [layer.register_forward_pre_hook(observe) for layer in [*model.value, model.gate, model.core]]
    try:
        outputs = model(x, slot, weekday)
    finally:
        for handle in hooks:
            handle.remove()
    require(len(seen) == 6 and torch.equal(torch.cat(seen[:5], -1), x[:, -1]), "current input disconnected")
    return outputs, seen[-1]


@torch.no_grad()
def intervention(model, inputs, original, initial, root):
    x, slot, weekday = inputs
    replacement = x.clone()
    replacement[:, -1] += 1.0
    changed = model(replacement, slot, weekday)
    diff = response(original, changed)
    proof = dict(max_abs=diff, change="all six standardized target channels +1", windows=len(x),
                 first_target_slot=int(slot[0, -1]))
    if model.role == "R":
        require(max(diff.values()) == 0, diff)
    elif min(diff["raw"], diff["final"]) <= 1e-7:
        # A fitted network can lose sensitivity despite receiving the inputs. Do not
        # reselect a checkpoint or count it as responsive. Establish the cause.
        magnitudes = encoder_magnitudes(model)
        require(model.name == "staeformer" and model.role == "L" and max(diff.values()) == 0
                and max(magnitudes.values()) < torch.finfo(torch.float32).tiny, (diff, magnitudes))
        prior = read(root / "initialization.json")["initial"]
        require(state_id(initial.state_dict()) == prior, "initialization identity")
        initial.cuda()
        baseline = response(initial(*inputs), initial(replacement, slot, weekday))
        require(min(baseline["raw"], baseline["final"]) > 1e-7, baseline)
        ref, encoded = trace_inputs(model, inputs)
        alt, other = trace_inputs(model, (replacement, slot, weekday))
        require(torch.all(replacement[:, -1] != x[:, -1]) and torch.equal(encoded, other)
                and max(response(original, ref).values()) == max(response(changed, alt).values()) == 0, diff)
        proof.update(sensitive=False, initial=prior, initial_max_abs=baseline, observed_channels=6,
                     native_input_max_abs=0., encoder_max=magnitudes, full_panel=True)
    return dict(proof, passed=True)


@torch.inference_mode()
def evaluate(model, panel, root=None, notify=None, initial=None):
    model.eval()
    result, files, tests = {}, {}, {}
    for s in SEEDS:
        total = torch.zeros(3, device="cuda", dtype=torch.float64)
        predictions = []
        count = 0
        for inputs, y in panel.batches(s):
            outputs = model(*inputs)
            if notify is not None:
                notify()
                notify = None
            if root is not None:
                if panel.split == "validation":
                    if count == 0:
                        tests[str(s)] = intervention(model, inputs, outputs, initial, root)
                    elif tests[str(s)].get("full_panel"):
                        x, slot, weekday = inputs
                        replacement = x.clone()
                        replacement[:, -1] += 1.
                        diff = response(outputs, model(replacement, slot, weekday))
                        require(max(diff.values()) == 0, (s, count, diff))
                        tests[str(s)]["windows"] += len(x)
                predictions.append(torch.stack(outputs, 1).cpu())
            final, raw = panel.error(outputs, y)
            total += torch.stack([v.sum(dtype=torch.float64) for v in (final[...,0], final, raw)])
            count += len(y)
        require(count == panel.count and torch.isfinite(total).all(), (s, count))
        points = count * panel.cfg["supervised"]
        inflow, fin, raw = (total / points).tolist()
        result[str(s)] = dict(inflow_mae=inflow, objective_loss=(fin+.5*raw)/4, mae=fin/4,
                              sample_count=count, effective_count=points)
        if root is not None:
            pred = torch.cat(predictions).numpy()
            path = root / "predictions" / panel.split / f"seed_{s}.npz"
            require(np.isfinite(pred).all(), path)
            atomic_write_npz(path, raw=pred[:,0], final=pred[:,1], weights=pred[:,2], seed=s, split=panel.split,
                run_id=panel.cfg["run_id"], fit=panel.cfg["fit_id"], edges_sha256=panel.cfg["node_sha256"],
                slot=np.tile(np.arange(11,288), panel.days), sample=np.arange(count), dataset_id=panel.cfg["dataset_id"],
                dates=np.repeat(information(panel.cfg["frequency"])["days"][panel.split], 277))
            files[str(s)] = sha(path)
    return dict(per_seed=result, I=np.mean([v["inflow_mae"] for v in result.values()]).item(),
                J=np.mean([v["objective_loss"] for v in result.values()]).item(), files=files, interventions=tests)


def save(path, payload):
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    ar.atomic(path, buffer.getvalue())


def load(path, cfg):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    require(payload["config"] == cfg and payload["owner"] == identifier(cfg) and
            payload["model_state_dict"] and payload["epoch"] > 0, path)
    return payload


def winners(history):
    return {k:min(history, key=lambda row:row[k])["epoch"] for k in BEST}


def finished(cfg, history):
    return bool(history and (len(history) == cfg["epochs"] or
                (cfg.get("early_stop") and len(history)-winners(history)["I"] >= cfg["early_stop"])))


def validate_history(cfg, history):
    for e, row in enumerate(history, 1):
        require(row["epoch"] == e and row["steps"] == math.ceil(5540/cfg["batch_size"]) and
                row["samples"] == 5540 and set(row["per_seed"]) == set(map(str, SEEDS)) and
                not finished(cfg, history[:e-1]), e)
        rate = cfg["learning_rate"] * cfg.get("lr_gamma", 1.)**sum(e > m for m in cfg.get("lr_milestones", []))
        require(math.isclose(rate, row["lr"], rel_tol=1e-12), row["lr"])
        for metric, field in (("I", "inflow_mae"), ("J", "objective_loss")):
            values = [v[field] for v in row["per_seed"].values() if v["sample_count"] == 1108
                      and v["effective_count"] == 1108 * cfg["supervised"]]
            require(len(values) == 5 and np.isfinite(values).all() and np.mean(values) == row[metric], metric)
    return winners(history)


def restore(root, cfg, model, optim, scheduler, generator):
    if not (root / LAST).exists():
        require(not any((root / name).exists() for name in (*BEST.values(), "training_history.json",
                "committed.json", "weights_ready.json")), "missing committed last")
        return []
    ck = load(root / LAST, cfg)
    history = ck["history"]
    require(ck["epoch"] == len(history) and validate_history(cfg, history) == ck["winners"], "checkpoint history")
    install(root, cfg, ck)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    optim.load_state_dict(ck["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        require(scheduler.last_epoch == len(history), "schedule resume")
    rng = ck["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state(rng["cuda"])
    generator.set_state(rng["loader"])
    return history


def install(root, cfg, ck):
    # Pending winners precede the atomic last checkpoint. Promote only its winners.
    for k, name in BEST.items():
        path = root / name
        pending = path.with_suffix(".pending.pt")
        if pending.exists() and sha(pending) == ck["digests"][k]:
            os.replace(pending, path)
        require(sha(path) == ck["digests"][k], path)
    record(root / "committed.json", dict(epoch=ck["epoch"], winners=ck["winners"], owner=identifier(cfg),
           digests=ck["digests"], last=sha(root / LAST)))
    record(root / "training_history.json", ck["history"])
    ar.atomic(root / "training_log.jsonl", "".join(
        json.dumps(row, sort_keys=True)+"\n" for row in ck["history"]).encode())


def commit_epoch(root, cfg, model, optim, scheduler, generator, history):
    selected = winners(history)
    common = dict(epoch=len(history), config=cfg, owner=identifier(cfg),
                  model_state_dict=model.state_dict(), history=history)
    digests = {}
    for k, name in BEST.items():
        path = root / name
        if selected[k] == len(history):
            path = path.with_suffix(".pending.pt")
            save(path, dict(**common, metric=k, value=history[-1][k]))
        digests[k] = sha(path)
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
               cuda=torch.cuda.get_rng_state(), loader=generator.get_state())
    ck = dict(**common, optimizer_state_dict=optim.state_dict(), winners=selected, digests=digests,
              scheduler_state_dict=scheduler.state_dict() if scheduler else None, rng=rng)
    save(root / LAST, ck)
    install(root, cfg, ck)


def qualify(root, cfg, model):
    ck = load(root / LAST, cfg)
    history = read(root / "training_history.json")
    selected = validate_history(cfg, history)
    require(ck["history"] == history and len(history) == ck["epoch"] <= cfg["epochs"] and
            finished(cfg, history) and selected == ck["winners"] and ck["optimizer_state_dict"]["state"] and
            (ck["scheduler_state_dict"] is None) == (cfg["model_name"] == "graph_wavenet") and
            set(ck["rng"]) == {"cuda", "torch", "loader", "numpy", "python"}, "last state")
    require(read(root / "committed.json") == dict(epoch=len(history), winners=selected, owner=identifier(cfg),
            digests=ck["digests"], last=sha(root / LAST)), "commit hash")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    ids = {}
    for k in ("J", "I"):
        # Primary is always the last state loaded for inference.
        path = root / BEST[k]
        require(sha(path) == ck["digests"][k], path)
        best = load(path, cfg)
        e = selected[k]
        require(best["epoch"] == e and best["history"] == history[:e] and best["metric"] == k and
                best["value"] == history[e-1][k], path)
        model.load_state_dict(best["model_state_dict"], strict=True)
        ids[k] = state_id(model.state_dict())
        require(ids[k] == state_id(best["model_state_dict"]), "strict reload")
    require(selected["I"] != selected["J"] or ids["I"] == ids["J"], "shared winner epoch")
    primary = history[selected["I"]-1]
    return dict(epochs=len(history), hashes=ck["digests"], last=sha(root / LAST), weights=ids,
                winners={k:dict(epoch=e, value=history[e-1][k]) for k,e in selected.items()},
                validation=primary["per_seed"], primary_objective=primary["J"], validation_source="per_seed",
                validation_samples=1108, roads=cfg["supervised"], strict=True,
                peak_mib=max(r["peak_mib"] for r in history), train_seconds=sum(r["seconds"] for r in history),
                gpu_names=sorted({r["gpu"] for r in history}), revisions=sorted({r["code"] for r in history}))


def shape_evidence(model, inputs, outputs):
    """Actual module calls are observed on the first optimization batch only."""
    handles = []
    core = model.core
    def observe(name, layer):
        def capture(module, args, out):
            outputs[name] = [list(args[0].shape), list(out.shape)]
            if name == "time_series":
                z = args[0].squeeze(-1).transpose(1, 2).reshape(len(args[0]), 1406, 12, 34)
                require(torch.equal(z[:,0,:,32], inputs[1].float()/288) and
                        torch.equal(z[:,0,:,33], inputs[2].float()/7), "STID clock order")
            if name == "input_proj":
                require(torch.equal(args[0][:,:,0,32], inputs[1].float()/288)
                        and torch.equal(args[0][:,:,0,33], inputs[2].float()), "STAEformer clock order")
        handles.append(layer.register_forward_hook(capture))
    if model.name == "staeformer":
        observe("input_proj", core.input_proj)
        observe("TOD", core.tod_embedding)
        observe("DOW", core.dow_embedding)
        outputs["adaptive"] = list(core.adaptive_embedding.shape)
        for direction, layers in [("temporal", core.attn_layers_t), ("spatial", core.attn_layers_s)]:
            for i, layer in enumerate(layers):
                observe(direction + str(i), layer)
    elif model.name == "stid":
        observe("time_series", core.time_series_emb_layer)
        observe("encoder", core.encoder)
        outputs["identities"] = [list(p.shape) for p in (core.node_emb, core.time_in_day_emb, core.day_in_week_emb)]
    else:
        observe("start", core.start_conv)
        observe("end1", core.end_conv_1)
        outputs["dilation"] = [c.dilation[1] for c in core.filter_convs]
        outputs["supports"] = [list(t.shape) for t in core.support_list()]
        for i, layer in enumerate(core.filter_convs):
            observe("causal" + str(i), layer)
    return handles


def train(plan, job, attempt, notify):
    closed()
    root = work(job)
    info = information(job["frequency"])
    cfg = configuration(plan, job, info)
    seed_everything(42)
    model = construct(cfg, info)
    freeze(root / "resolved_config.json", cfg)
    init = dict(owner=identifier(cfg), initial=state_id(model.state_dict()), core=type(model.core).__name__,
                parameters={n:list(p.shape) for n,p in model.named_parameters()},
                count=sum(p.numel() for p in model.parameters()))
    freeze(root / "initialization.json", init)
    initial = copy.deepcopy(model).eval() if model.name == "staeformer" and model.role == "L" else None
    model.cuda()
    optim, scheduler = optimizer_for(model, cfg)
    generator = torch.Generator().manual_seed(42)
    history = restore(root, cfg, model, optim, scheduler, generator)
    train_panel = Panel(cfg, info, "train")
    validation = Panel(cfg, info, "validation")
    gpu_name = torch.cuda.get_device_name(0)
    while not finished(cfg, history):
        start = time.monotonic()
        epoch = len(history)+1
        lr = optim.param_groups[0]["lr"]
        model.train()
        total = torch.zeros((), device="cuda", dtype=torch.float64)
        count = 0
        for step, (inputs, y) in enumerate(train_panel.batches(42, generator), 1):
            first = epoch == step == 1
            trace = {} if first else None
            handles = shape_evidence(model, inputs, trace) if first else []
            optim.zero_grad(set_to_none=True)
            outputs = model(*inputs, trace=trace)
            for handle in handles:
                handle.remove()
            final, raw = train_panel.error(outputs, y)
            loss = final.mean() + .5*raw.mean()
            loss.backward()
            if first:
                require(trace["gate_one"] and trace["target_zero"] == (job["role"] == "R"), trace)
                evidence = gradient_evidence(model, trace)
            if cfg.get("max_grad_norm"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            optim.step()
            total += loss.detach().double() * len(y)
            count += len(y)
            if step == 1:
                torch.cuda.synchronize()
                notify()
                if first:
                    evidence["after_update"] = state_id(model.state_dict())
                    require(evidence["after_update"] != init["initial"], "no update")
                    record(root / "gradients.json", evidence)
                print("updated", epoch, step, float(loss.detach()), flush=True)
            if step == 1 or step % 100 == 0:
                record(attempt / "step.json", dict(epoch=epoch, step=step, phase="train", time=idx.timestamp()))
        require(count == train_panel.count and torch.isfinite(total), "training coverage")
        if scheduler:
            scheduler.step()
        record(attempt / "step.json", dict(epoch=epoch, step=step, phase="validation", time=idx.timestamp()))
        values = evaluate(model, validation)
        row = dict(epoch=epoch, lr=lr, train_loss=float(total/count), steps=step, samples=count,
                   code=read(attempt / "task.json")["code"], attempt=attempt.name, seconds=time.monotonic()-start,
                   gpu=gpu_name, peak_mib=torch.cuda.max_memory_allocated()/(1<<20),
                   reserved_mib=torch.cuda.max_memory_reserved()/(1<<20), time=idx.timestamp(), **values)
        history.append(row)
        commit_epoch(root, cfg, model, optim, scheduler, generator, history)
        print(job["name"], epoch, values["I"], values["J"], winners(history), row["seconds"], flush=True)
    selection = qualify(root, cfg, model)
    freeze(root / "selection.json", selection)
    replay = evaluate(model, validation, root, notify, initial)
    require(max(abs(replay[k]-selection["winners"]["I"]["value"] if k == "I" else
                    replay[k]-selection["primary_objective"]) for k in ("I", "J")) <= 2e-5, "primary replay")
    freeze(root / "validation_sampling_metrics.json", replay)
    freeze(root / "weights_ready.json", dict(owner=identifier(cfg), selection=identifier(selection),
           initialization=identifier(init), gradients=sha(root / "gradients.json"), validation=identifier(replay)))


def test(plan, job, notify):
    root = work(job)
    info = information(job["frequency"])
    cfg = configuration(plan, job, info)
    access = identifier(read(product("test") / "opening.json"))
    require_access(access, unit(job["frequency"]), info)
    from .audit import verify_source
    verify_source(job, cfg, access)
    seed_everything(42)
    model = construct(cfg, info)
    selection = qualify(root, cfg, model)
    require(read(root / "selection.json") == selection, "test checkpoint")
    model.cuda()
    panel = Panel(cfg, info, "test", access)
    result = evaluate(model, panel, root, notify)
    freeze(root / "test_sampling_metrics.json", dict(**result, opening=access, primary=selection["hashes"]["I"]))
