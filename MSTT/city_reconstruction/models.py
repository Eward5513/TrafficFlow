"""Native model steps. Only the time, data and evidence adapters are shared."""
from contextlib import ExitStack
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate

from experiment_archive import identifier, read, record, require
from MSTT import trainer
from MSTT.config import task_spec, rate_tag
from MSTT.data.graph import load_r_graph
from MSTT.model.conservation import conservation_residual
from MSTT.monitoring import RunMonitor
from reimplementation.staeformer import engine as stae
from reimplementation.staeformer.losses import HuberRawLoss
from reimplementation.stid import engine as stid
from reimplementation.stid.losses import MAERawLoss
from .inputs import Windows, city_meta, digest, scaling
from .protocol import EXPECTED, KEY, MODELS, SEEDS, WIDE, package, work


class CityMonitor(RunMonitor):
    # Keep every JSONL row and regenerate the full derived CSVs at epoch boundaries.
    epoch_update_tables = True
    ordered_road_groups = True

    def observation_aux(self,split,seed,span):
        data = self.run.draws[split,seed]
        i = data.days.index(span["date"])
        return data.arrays[i]["x_raw"][11:,:,4:6].numpy()

    def _read_probe(self, probe):
        data = self.run.draws[probe["split"], probe["sampling_seed"]]
        sample = data[probe["sample_index"]]
        require(data.days[sample["date_index"]] == probe["date"]
                and sample["target_slot"] == probe["target_slot"], probe)
        return default_collate([sample])

    def _observation_spans(self, window_root, split):
        data = self.run.draws[split,42]
        width = data.width
        return [dict(date=d,start=i*width,count=width,slots=width+11,window_start_slot=np.arange(width),
                     target_slot=np.arange(11,width+11),day_index=np.full(width,data.evidence[i]["calendar"]["day_index"]))
                for i,d in enumerate(data.days)]

    def _input_scaler_note(self):
        return dict(fit_split="train",fit_sampling_seed=42,city=self.run.config["city"],**self.run.hashes)

    def _write_manifest(self):
        super()._write_manifest()
        if self.run.config["city"] != "shrp2":
            return
        path = self.directory/"manifest.json"
        meta = read(path)
        meta.update(source="shrp2", calendar_known=False)
        meta["units"].update(day_index="unknown (-1)", slot="5-minute scene slot 0..199",
                             count="valid sampled passages completed in this slot")
        record(path, meta)

    def _ensure_switch_context(self):
        # The parent has neither the TSF IO gate nor its optional context statistics.
        raise RuntimeError("TSF IO gate is outside the frozen TimeE protocol")


def draw(run, split, seed):
    data = Windows(run.config,split,seed)
    train = split == "train"
    loader = DataLoader(data, batch_size=run.config["batch_size" if train else "eval_batch_size"],
                        shuffle=train, drop_last=False, generator=torch.Generator().manual_seed(42))
    run.draws[split,seed] = data
    if seed == 42:
        run.datasets[split],run.loaders[split] = data,loader
    record(run.run_dir/"inputs"/f"{split}_{seed}.json",data.evidence)
    return loader


def build(job, phase, code):
    city,n = job["city"],job["num_nodes"]
    t = package(city)
    meta = city_meta(city)
    task = task_spec(job["task"])
    sx,sy,hashes = scaling(job)
    mean,std = (v[:task.out_channels] for v in sy)
    require(mean.shape == std.shape == (task.out_channels,) and rate_tag(KEY,allowed=[KEY]) == KEY, task)
    run = SimpleNamespace(config=job, run_dir=work(job), device=torch.device("cuda:0"), num_nodes=n,
                          task=task,rate=KEY,channel_names=job["target_channels"],phase=phase,code=code,
                          timee=job["model_name"]=="MSTT",stae=job["model_name"]=="staeformer",
                          draws={},datasets={},loaders={},data_root=Path(job["data_root"]),ids=meta["ids"],hashes=hashes)
    run.train = draw(run,"train",42)
    run.validation = {s:draw(run,"validation",s) for s in SEEDS}
    record(run.run_dir/"input_identity.json", dict(**meta,**hashes, input_scaler=[v[:task.in_channels].tolist() for v in sx],
                                                   target_scaler=[mean.tolist(),std.tolist()]))
    if run.timee:
        run.graph,run.graph_info = load_r_graph(t/"graph/r_graph.npz",r_nodes_path=t/("shared/node_mapping.csv" if city == "shrp2" else "graph/r_nodes.csv"),
            window_node_mapping=t/"shared/node_mapping.csv", expected_nodes=n, direction=job["spatial_direction"])
        require(run.graph_info["node_ids"] == run.ids and run.graph_info["graph_sha256"] == meta["graph_sha256"], t)
        run.package = dict(node_mapping=t/"shared/node_mapping.csv",split_manifest_sha256=meta["identity"]["split_sha256"],
                           state_normalization_sha256=hashes["state_scaler_sha256"])
        model = trainer.MSTT(trainer.model_config(job,task), run.graph, target_mean=mean, target_std=std,
                             isolate_aux_rng=job.get("isolate_aux_rng", False))
        model.blocks[0].checkpoint_residuals = job["checkpoint_residuals"]
        temporal = model.blocks[0].temporal
        temporal.sequence_chunk = job.get("temporal_sequence_chunk")
        temporal.pack_sequence_pairs = not temporal.sequence_chunk and n * job["batch_size"] > 65535
        require(tuple(model.adaptive.adaptive_embedding.shape) == (12,n,32) and len(model.embedding.value_mlps) == 4
                and model.embedding.auxiliary_gate is not None and model.io_gate is None and not model.routed
                and not model.projection.joint_obs_lower_bound and trainer.selects_inflow_mae(task), "TimeE structure")
        run.criterion = trainer.RawScaleLoss(mean,std,kind=job["loss"]).to(run.device)
        run.scaler = torch.amp.GradScaler("cuda",enabled=False)
        engine = trainer
    else:
        engine = stae if run.stae else stid
        model = engine.build_model(job)
        if run.stae:
            require(model.input_proj.in_features == 3 and model.output_proj.out_features == 1, "mixed projection")
            for layer in model.attn_layers_s:
                require(layer.attn.head_dim == 38 and not layer.attn.mask,"spatial heads")
                layer.attn.global_query_chunk = job.get("global_query_chunk")
                layer.attn.efficient_global = city != "shrp2"
            run.criterion = HuberRawLoss(mean,std,job["huber_delta"])
        else:
            require(model.time_series_emb_layer.in_channels == 36 and model.regression_layer.out_channels == 1,
                    "STID projection")
            run.criterion = MAERawLoss(mean,std)
    run.count = sum(p.numel() for p in model.parameters())
    initial = dict(count=run.count, params={k:digest(v.detach().numpy()) for k,v in model.named_parameters()})
    if WIDE:
        require(identifier(initial["params"]) == job["reference"]["initialization"], "initial parameter stream changed")
    path = run.run_dir/"initialization.json"
    if path.exists():
        require(read(path) == initial, "initialization mismatch on recovery")
    else:
        record(path,initial)
    run.model = model.to(run.device)
    run.optimizer = engine.build_optimizer(model,job)
    run.scheduler = engine.build_scheduler(run.optimizer,job)
    run.monitor = CityMonitor(run,model,train_data_sha256=identifier(run.datasets["train"].evidence)) if run.timee else None
    return run


def features(b, is_stae):
    slots,week = trainer.time_features(b,12)
    time = torch.stack(((slots.double()/288).float(),week.float() if is_stae else (week.double()/7).float()),-1)
    x = torch.cat((b["x"],time.unsqueeze(2).expand(-1,-1,b["x"].size(2),-1)),dim=-1)
    return x,slots,week


def baseline(run, b):
    x,slots,week = features(b,run.stae)
    pred = run.model(x,time_of_day_index=slots if run.stae else slots[:,-1],
                     day_of_week_index=week if run.stae else week[:,-1])
    require(pred.shape == b["y"].shape == (len(x),1,run.num_nodes,1), "I2I prediction")
    return pred


def parts(b,size):
    for i in range(0,len(b["x"]),size):
        yield {k:v[i:i+size].cuda() for k,v in b.items()}


def stae_step(run,b):
    run.optimizer.zero_grad(set_to_none=True)
    total = 0.
    for part in parts(b,run.config["train_microbatch"]):
        pred = baseline(run,part)
        loss = run.criterion(pred,part["y_raw"]) * (len(pred)/len(b["x"]))
        loss.backward()
        total += float(loss.detach())
    run.optimizer.step()
    return total


def stid_step(run,b):
    part = next(parts(b,run.config["batch_size"]))
    loss = run.criterion(baseline(run,part),part["y_raw"])
    run.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(run.model.parameters(),run.config["max_grad_norm"],error_if_nonfinite=True)
    run.optimizer.step()
    return float(loss.detach())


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


def checks(run, b, stack):
    """Observe the real projections and embeddings of both boundary updates."""
    m,n = run.model,run.num_nodes
    size = len(b["x"])
    slots,week = trainer.time_features(b,12)
    require(b["x"].shape == (size,12,n,run.task.in_channels) and
            b["y"].shape == b["y_raw"].shape == (size,1,n,run.task.out_channels), "batch layout")
    evidence = dict(shapes={k:list(b[k].shape) for k in ("x","x_raw","y","y_raw")}, slots=slots.tolist(),
                    day_index=b["day_index"].tolist(), day_type=b["day_type"].tolist(),
                    indices=b["sample_index"].tolist(),zero_targets=int((b["y_raw"]==0).sum()))
    before = {k:v.detach().clone() for k,v in m.named_parameters()}
    outputs = []
    if run.timee:
        layout = m.blocks[0].temporal.sdpa_shape(size*n,12)
        chunk = m.blocks[0].temporal.sequence_chunk
        blocks = [layout]
        if chunk and layout[0] > 65535:
            blocks = [(min(chunk,layout[0]-i),*layout[1:]) for i in range(0,layout[0],chunk)]
        require(all(b[0] <= 65535 and b[2:] == (12,24) for b in blocks)
                and sum(b[0]*b[1] for b in blocks) == size*n*4, blocks)
        evidence["temporal_sdpa_shape"] = list(layout)
        if WIDE:
            evidence.update(temporal_calls=blocks, spatial_chunk=run.config["spatial_chunk_size"])
            replay = check_recomputation(m.blocks[0], stack, evidence)

        def clock(layer,args,out):
            slot,kind = args
            joint = 24*kind+slot//12
            require(torch.equal(slot.cpu(),slots) and torch.equal(kind.cpu(),b["day_type"][:,None].expand_as(slots))
                    and torch.equal(out,torch.cat((layer.tod[slot],layer.jointhour[joint]),-1)), "JointHour")
            evidence["joint_hour"] = joint.tolist()

        def value(layer,args):
            require(torch.equal(args[0].cpu(),b["x"]), "six channel input")
            evidence["input_checked"] = size

        def result(layer,args,out):
            pred,raw = (run.criterion.denormalize(out[k].detach()).unsqueeze(1) for k in ("final_pred","raw_pred"))
            outputs.append(pred)
            evidence["projected_residual"] = float(conservation_residual(pred).abs().max())
            require(evidence["projected_residual"] < 1e-3,"conservation")
            evidence["pre_projection_mae"] = float((raw.cpu().double()-b["y_raw"]).abs().mean())

        stack.enter_context(m.embedding.register_forward_pre_hook(value))
        stack.enter_context(m.embedding.time_tables.register_forward_hook(clock))
        stack.enter_context(m.projection.register_forward_hook(result))
    else:
        history,_,_ = features(b,run.stae)
        def incoming(layer,args):
            offset = evidence.get("input_checked",0)
            x = args[0]
            actual = x if run.stae else x.squeeze(-1).transpose(1,2).reshape(len(x),n,12,3).transpose(1,2)
            require(torch.equal(actual.cpu(),history[offset:offset+len(x)]),"time/traffic columns")
            evidence.update(input_checked=offset+len(x), projection=list(layer.weight.shape))

        def indices(layer,args,kwargs):
            offset = sum(len(o) for o in outputs)
            for name,expected in (("time_of_day_index",slots),("day_of_week_index",week)):
                want = expected[offset:offset+len(args[0])]
                require(torch.equal(kwargs[name].cpu(),want if run.stae else want[:,-1]),name)
            evidence["integer_indices"] = True

        def identities(layer,args):
            hidden = args[0][:,-64:,:,0].transpose(1,2)
            want = torch.cat((m.time_in_day_emb[slots[:,-1]],m.day_in_week_emb[week[:,-1]]),-1)
            require(torch.equal(hidden,want[:,None].expand_as(hidden)),"STID last identities")

        def embedding(expected):
            def check(layer,args):
                offset = sum(len(o) for o in outputs)
                idx = args[0].cpu()
                require(torch.equal(idx,expected[offset:offset+len(idx),:,None].expand_as(idx)),"STAE index")
            return check

        layer = m.input_proj if run.stae else m.time_series_emb_layer
        stack.enter_context(layer.register_forward_pre_hook(incoming))
        stack.enter_context(m.register_forward_pre_hook(indices,with_kwargs=True))
        if run.stae:
            evidence.update(scale=38**-.5, query_chunk=run.config.get("global_query_chunk"),
                            global_keys=n, microbatch=run.config["train_microbatch"])
            stack.enter_context(m.tod_embedding.register_forward_pre_hook(embedding(slots)))
            stack.enter_context(m.dow_embedding.register_forward_pre_hook(embedding(week)))
        else:
            stack.enter_context(m.encoder.register_forward_pre_hook(identities))
        stack.enter_context(m.register_forward_hook(
            lambda layer,args,out: outputs.append(run.criterion.denormalize(out.detach()))))

    def verify(loss):
        if WIDE and run.timee:
            replay()
        pred = torch.cat(outputs).cpu().double()
        require(pred.shape == b["y"].shape and evidence["input_checked"] == size,"projection coverage")
        diff = (pred-b["y_raw"]).abs()
        objective = torch.where(diff <= 1,.5*diff.square(),diff-.5) if run.stae else diff
        exact = float(objective.mean()) + .5*evidence.get("pre_projection_mae",0.)
        grad = trainer.global_grad_l2(m.parameters())
        delta = max(float((v.detach()-before[k]).abs().max()) for k,v in m.named_parameters())
        require(np.isfinite(grad+delta) and grad > 0 and delta > 0
                and np.isclose(loss,exact,rtol=2e-6,atol=2e-6), (grad,delta,loss,exact))
        evidence.update(loss=loss, recomputed=exact, gradient_l2=grad, max_update=delta,
                        prediction=list(pred.shape),monitor=bool(run.monitor))
        return evidence
    return verify


def train_epoch(run,epoch):
    start = time.monotonic()
    run.model.train()
    cfg = run.config
    lr = run.optimizer.param_groups[0]["lr"]
    order,losses,components = [],[],{}
    expected,tail = EXPECTED[cfg["city"]][MODELS.index(cfg["model_name"])]
    require(len(run.train) == expected, "batch count")
    if run.monitor:
        run.monitor.begin_update_epoch(epoch,expected)
    for step,b in enumerate(run.train):
        order.extend(b["sample_index"].tolist())
        require(len(b["x"]) == (tail if step == expected-1 else cfg["batch_size"]), "tail")
        observe = epoch == 0 and step in (0,expected-1)
        with ExitStack() as stack:
            if observe:
                verify = checks(run,b,stack)
            if run.timee:
                loss,norm = trainer.train_step(run,run.model,b,run.optimizer,run.scaler,amp="none",
                        clip=cfg["clip_grad_norm"],epoch=epoch,monitor=run.monitor,step_index=step)
                require(np.isfinite(norm),"TimeE gradient")
                for k,v in run.last_train_components.items():
                    components[k] = components.get(k,0.)+v*len(b["x"])
            elif run.stae:
                loss = stae_step(run,b)
            else:
                loss = stid_step(run,b)
        require(np.isfinite(loss), "training loss")
        losses.append(loss)
        if observe:
            record(run.run_dir/("first_batch.json" if step==0 else "tail_batch.json"), verify(loss))
            del verify
        if step%25 == 0 or step+1 == expected:
            run.phase("train",epoch+1,step=step+1,steps=expected,loss=loss)
    updates = {int(state["step"]) for state in run.optimizer.state.values() if "step" in state}
    require(sorted(order) == list(range(len(run.train.dataset))) and updates == {(epoch+1)*expected}
            and len(losses) == expected, ("coverage",updates))
    if run.timee:
        run.scheduler.step(epoch+1)
    else:
        run.scheduler.step()
    return dict(train_batches=expected,train_samples=len(order),tail=tail,optimizer_steps=updates.pop(),
                order_sha256=identifier(order),train_loss=float(np.mean(losses)),learning_rate=lr,
                train_seconds=time.monotonic()-start,**{"train_"+k:v/len(order) for k,v in components.items()})
