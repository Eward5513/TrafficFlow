"""Native model builders, optimization steps and monitoring on the Chicago scene clock."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

import data_root as dr
from experiment_archive import identifier, read, record, require
from experiment_index import timestamp
from MSTT import trainer
from MSTT.config import task_spec
from MSTT.data.graph import load_r_graph
from MSTT.monitoring import RunMonitor
from reimplementation.staeformer import engine as stae
from reimplementation.staeformer.losses import HuberRawLoss
from reimplementation.stid import engine as stid
from reimplementation.stid.losses import MAERawLoss
from .inputs import Scenes, H, N, W, KEY, digest, exact, p, scales


class ChicagoMonitor(RunMonitor):
    """Reuse the full monitor with cached probes and no calendar or city-dependent lookups."""
    def _observation_spans(self, window_root, split):
        return [dict(date=day, start=i*W, count=W, slots=200, target_slot=p.START+11,
                     window_start_slot=p.START, day_index=np.full(W, -1))
                for i, day in enumerate(p.SPLITS[split])]

    def _read_probe(self, probe):
        data = self.run.draws[probe["split"], probe["sampling_seed"]]
        return default_collate([data[probe["sample_index"]]])

    def _input_scaler_note(self):
        return dict(fit_split="train", fit_sampling_seed=42, hashes=self.run.config["hashes"])

    def _write_manifest(self):
        super()._write_manifest()
        path = self.directory/"manifest.json"
        meta = read(path)
        meta.update(source="shrp2", calendar_known=False)
        meta["units"].update(day_index="unknown (-1)", slot="5-minute scene slot 0..199",
                             count="valid sampled passages completed in this slot")
        record(path, meta)


def open_draw(run, split, seed):
    data = Scenes(run.cache, run.config, split, seed, run.run_dir)
    run.draws[split, seed] = data
    training = split == "train"
    loader = DataLoader(data, batch_size=run.config["batch_size" if training else "eval_batch_size"],
                        shuffle=training, generator=torch.Generator().manual_seed(42), drop_last=False)
    if seed == 42:
        run.datasets[split], run.loaders[split] = data, loader
    return loader


def build(cfg, directory, cache, *, checkpoint_residuals=False):
    run = SimpleNamespace(config=cfg, run_dir=directory, cache=cache, draws={}, datasets={}, loaders={},
                          data_root=Path(cfg["data_root"]), task=task_spec(cfg["task"]), rate=KEY,
                          channel_names=cfg["target_channels"], device=torch.device("cuda:0"), num_nodes=N)
    require(list(run.task.input_channels) == cfg["input_channels"] and
            list(run.task.output_channels) == run.channel_names, "unexpected model channels")
    run.train = open_draw(run, "train", 42)
    run.validation = {s: open_draw(run, "validation", s) for s in p.SEEDS}
    base = dr.shrp2_training_root()/"datasets"/cfg["dataset_id"]
    _, target = scales(base, KEY)
    mean, std = (v[:run.task.out_channels] for v in target)
    require(mean.shape == std.shape == (run.task.out_channels,), "target scaler width")
    run.mean_y, run.std_y = mean, std
    run.timee = cfg["model_name"] == "MSTT"
    run.stae = cfg["model_name"] == "staeformer"
    if run.timee:
        graph, info = load_r_graph(Path(cfg["graph_path"]), r_nodes_path=Path(cfg["r_nodes"]),
                                  window_node_mapping=run.data_root/"node_mapping.csv",
                                  expected_nodes=N, direction=cfg["spatial_direction"])
        require(info["node_ids"] == p.IDS.tolist() and info["graph_sha256"] == cfg["hashes"]["graph"], info)
        run.graph, run.graph_info = graph, info
        run.package = dict(node_mapping=cfg["r_nodes"], split_manifest_sha256=cfg["hashes"]["split"],
                           state_normalization_sha256=cfg["hashes"]["state"])
        spec = trainer.model_config(cfg, run.task)
        model = trainer.MSTT(spec, graph, target_mean=mean, target_std=std, isolate_aux_rng=cfg["isolate_aux_rng"])
        model.blocks[0].checkpoint_residuals = checkpoint_residuals
        require(tuple(model.adaptive.adaptive_embedding.shape) == (12,N,32) and len(model.embedding.value_mlps) == 4
                and hasattr(model.embedding, "auxiliary_gate") == (run.task.in_channels == 6), "TimeE dimensions")
        run.criterion = trainer.RawScaleLoss(mean, std, kind=cfg["loss"]).to(run.device)
        run.scaler = torch.amp.GradScaler("cuda", enabled=False)
        engine = trainer
    else:
        engine = stae if run.stae else stid
        width, out = run.task.in_channels + 2, run.task.out_channels
        require((cfg["input_dim"], cfg["output_dim"]) == (width, out), "baseline widths")
        model = engine.build_model(cfg)
        if run.stae:
            require(model.input_proj.in_features == width and model.output_proj.out_features == out, "STAEformer projection")
            for layer in model.attn_layers_s:
                layer.attn.global_query_chunk = cfg["global_query_chunk"]
            run.criterion = HuberRawLoss(mean, std, cfg["huber_delta"])
        else:
            require(model.time_series_emb_layer.in_channels == H*width and model.regression_layer.out_channels == out,
                    "STID projection")
            run.criterion = MAERawLoss(mean, std)
    params = {name: digest(t.detach().numpy()) for name,t in model.named_parameters()}
    common = {k:v for k,v in params.items() if not k.startswith("embedding.auxiliary_gate.")}
    init = dict(params=params, common_sha256=identifier(common), count=sum(t.numel() for t in model.parameters()))
    path = directory/"initialization.json"
    if path.exists():
        require(read(path) == init, "initialization changed on resume")
    record(path, init)
    run.init = init
    run.model = model.to(run.device)
    run.optimizer = engine.build_optimizer(model, cfg)
    run.scheduler = engine.build_scheduler(run.optimizer, cfg)
    run.monitor = ChicagoMonitor(run, model, train_data_sha256=identifier(run.datasets["train"].evidence)) if run.timee else None
    return run


def features(batch):
    slot = batch["shrp2_slots"].long()
    require(torch.equal(slot[:,-1], batch["target_slot"].long()) and bool((batch["day_index"] == -1).all())
            and not bool(batch["day_type"].any()) and torch.equal(slot//12, batch["hour"].long())
            and torch.equal(slot, batch["window_start_slot"][:,None] + batch["relative_position"]),
            "scene time mismatch")
    # Compute the fraction before rounding to model precision. CUDA division
    # by a scalar can otherwise multiply by a rounded float32 reciprocal.
    tod = (slot.double()/288).float()
    require(torch.equal((tod*288).round().long(), slot), "TOD round trip")
    time = torch.stack((tod, torch.zeros_like(tod)), -1).unsqueeze(2).expand(-1,-1,N,-1)
    return torch.cat((batch["x"], time), -1), slot


def baseline(run, batch):
    x, slot = features(batch)
    require(x.shape == (len(x), H, N, run.config["input_dim"]), "baseline input")
    index = slot if run.stae else slot[:, -1]
    pred = run.model(x, time_of_day_index=index, day_of_week_index=torch.zeros_like(index))
    require(pred.shape == batch["y"].shape == batch["y_raw"].shape ==
            (len(x),1,N,run.task.out_channels), "baseline output")
    return pred


def parts(batch, size):
    for start in range(0, len(batch["x"]), size):
        yield {k:v[start:start+size].cuda() for k,v in batch.items()}


def check_recomputation(block, stack, trace):
    """Compare the real first forward with backward replay, without another training pass."""
    from torch.utils.checkpoint import set_checkpoint_early_stop
    stack.enter_context(set_checkpoint_early_stop(False))
    norms, drops = [], []

    def observe(rows):
        def capture(layer, args, value):
            rows.append(dict(output=digest(value.detach().cpu().numpy()),
                             cuda=digest(torch.cuda.get_rng_state().numpy()), cpu=digest(torch.get_rng_state().numpy())))
        return capture

    def done():
        require(len(norms)==len(drops)==6 and norms[:3]==norms[3:][::-1] and drops[:3]==drops[3:][::-1],
                ("residual recomputation",norms,drops))
        require(drops[2]["cuda"] == digest(torch.cuda.get_rng_state().numpy()), "dropout RNG drift")
        trace["residual_replay"] = dict(norms=norms,dropout=drops,bitwise_equal=True)

    for norm in (block.temporal_norm,block.spatial_norm,block.ffn_norm):
        require(isinstance(norm,torch.nn.RMSNorm) and not list(norm.buffers()), "stateful normalization")
        stack.enter_context(norm.register_forward_hook(observe(norms)))
    stack.enter_context(block.dropout.register_forward_hook(observe(drops)))
    return done


def install_checks(run, b, stack, trace):
    """Hooks on the actual first training forward, including STID's flattened Conv2d input."""
    m = run.model
    slots = b["shrp2_slots"].long()
    trace.update(time=timestamp(), indices=b["sample_index"].tolist(), slots=slots.tolist(),
                 target=b["target_slot"].tolist(), day_index=-1, day_type=0,
                 shapes={k:list(b[k].shape) for k in ("x","x_raw","y","y_raw")},
                 sha256={k:digest(b[k].numpy()) for k in ("x","x_raw","y","y_raw")})
    data = run.datasets["train"]
    for i, ix in enumerate(trace["indices"]):
        source = data[ix]
        for k in trace["sha256"]:
            require(torch.equal(b[k][i], source[k]), (ix,k))
    require(torch.equal(slots[:,-1], b["target_slot"].long()) and
            torch.equal(slots, b["window_start_slot"][:,None]+b["relative_position"])
            and torch.equal(slots//12, b["hour"].long()), "first forward clock")
    if run.timee:
        def clock(layer, args, result):
            slot, kind = args
            require(torch.equal(slot.cpu(), slots) and not bool(kind.any()), "time tables")
            expected = torch.cat((layer.tod[slot], layer.jointhour[slot//12]), -1)
            require(torch.equal(result, expected), "JointHour")
            trace["joint_hour"] = (slots//12).tolist()

        def value(layer, args):
            require(torch.equal(args[0].cpu(), b["x"]), "TimeE input")
            trace["projected_from"] = list(args[0].shape)

        def projection(layer, args, out):
            final = run.criterion.denormalize(out["final_pred"].detach()).unsqueeze(1)
            require(final.shape == b["y"].shape, "projected output")
            from MSTT.model.conservation import conservation_residual
            trace["projected_residual"] = float(conservation_residual(final).abs().max())
            require(trace["projected_residual"] < 1e-3, "projection residual")
            trace["output"] = list(final.shape)
        stack.enter_context(m.embedding.register_forward_pre_hook(value))
        stack.enter_context(m.embedding.time_tables.register_forward_hook(clock))
        stack.enter_context(m.projection.register_forward_hook(projection))
    else:
        history, _ = features(b)
        trace["projected_from"] = list(history.shape)
        trace["identity_slot"] = (slots if run.stae else slots[:,-1]).tolist()
        # Preserve evidence of the original CPU/CUDA rounding discrepancy on
        # the actual batch, independently of the strict projection check below.
        delta = ((slots.float()/288) - (slots.to(run.device).float()/288).cpu()).abs()
        positions = delta.nonzero()
        trace["float32_tod_division"] = dict(
            first=positions[0].tolist() if len(positions) else None, max_abs=float(delta.max()))
        seen = 0

        def check(layer, args):
            nonlocal seen
            x = args[0]
            actual = x if run.stae else x.squeeze(-1).transpose(1,2).reshape(len(x),N,H,history.size(-1)).transpose(1,2)
            exact(actual.detach().cpu().numpy(), history[seen:seen+len(x)].numpy(),
                  ("traffic/TOD/DOW projection", seen))
            seen += len(x)
            trace["projection_weight"] = list(layer.weight.shape)
            trace["checked"] = seen
            trace["projection_check"] = dict(first=None, max_abs=0)
        layer = m.input_proj if run.stae else m.time_series_emb_layer
        stack.enter_context(layer.register_forward_pre_hook(check))

        def verify_raw(layer, args, prediction):
            physical = run.criterion.denormalize(prediction.detach())
            require(physical.shape == (len(prediction),1,N,run.task.out_channels) and
                    bool(physical.isfinite().all()), "baseline inverse")
            trace["physical"] = list(physical.shape)
            trace["target_scaler"] = [run.mean_y.tolist(), run.std_y.tolist()]
        stack.enter_context(m.register_forward_hook(verify_raw))


def staeformer_step(run, batch, trace):
    # One Adam update per native six-window batch, unmasked Huber in physical units.
    run.optimizer.zero_grad(set_to_none=True)
    total = 0.
    for part in parts(batch, run.config["train_microbatch"]):
        pred = baseline(run, part)
        loss = run.criterion(pred, part["y_raw"]) * (len(pred)/len(batch["x"]))
        loss.backward()
        total += float(loss.detach())
        trace["output"] = list(pred.shape)
    run.optimizer.step()
    return total


def stid_step(run, batch, trace):
    part = next(parts(batch, run.config["batch_size"]))
    pred = baseline(run, part)
    trace["output"] = list(pred.shape)
    loss = run.criterion(pred, part["y_raw"])
    run.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(run.model.parameters(), run.config["max_grad_norm"], error_if_nonfinite=True)
    run.optimizer.step()
    return float(loss.detach())


def train_epoch(run, epoch):
    start = time.monotonic()
    run.model.train()
    lr = run.optimizer.param_groups[0]["lr"]
    losses, order, components = [], [], {}
    if run.timee:
        run.monitor.begin_update_epoch(epoch, len(run.train))
    for step, batch in enumerate(run.train):
        trace = {}
        first = epoch == step == 0
        order.extend(batch["sample_index"].tolist())
        with ExitStack() as stack:
            if first:
                install_checks(run, batch, stack, trace)
            if run.timee:
                replay = first and run.model.blocks[0].checkpoint_residuals
                if replay:
                    check = check_recomputation(run.model.blocks[0],stack,trace)
                loss, norm = trainer.train_step(run, run.model, batch, run.optimizer, run.scaler,
                        amp="none", clip=run.config["clip_grad_norm"], epoch=epoch, monitor=run.monitor, step_index=step)
                if replay:
                    check()
                require(np.isfinite(norm), "gradient norm")
                for k,v in run.last_train_components.items():
                    components[k] = components.get(k, 0.) + v*len(batch["x"])
            elif run.stae:
                loss = staeformer_step(run, batch, trace)
            else:
                loss = stid_step(run, batch, trace)
        require(np.isfinite(loss), "training loss")
        losses.append(loss)
        if first:
            require("output" in trace and "projected_from" in trace and
                    (run.timee or trace["checked"] == len(order)), "missing first-batch hook")
            updated = [name for name,t in run.model.named_parameters()
                       if digest(t.detach().cpu().numpy()) != run.init["params"][name]]
            require(updated, "no optimizer update")
            trace.update(first_loss=loss, updated=updated, optimizer_step=1)
            record(run.run_dir/"first_batch.json", trace)
            print(timestamp(), "first_batch", trace["shapes"], trace["output"], "step=1", loss, flush=True)
        if step % 20 == 0:
            print(timestamp(), "train", epoch+1, step+1, len(run.train), loss, flush=True)
    require(sorted(order) == list(range(756)), "training coverage")
    if run.timee:
        run.scheduler.step(epoch+1)
    else:
        run.scheduler.step()
    return dict(train_loss=float(np.mean(losses)), train_batches=len(losses), learning_rate=lr,
                order_sha256=identifier(order), tail=len(batch["x"]), train_seconds=time.monotonic()-start,
                **{"train_"+k:v/756 for k,v in components.items()})
