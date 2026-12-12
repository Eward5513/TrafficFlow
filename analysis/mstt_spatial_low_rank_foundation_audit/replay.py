"""Replay the trainer's model, date wrapper, scalers and projected prediction."""

from dataclasses import replace
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from data_root import sampling_window_root
from MSTT.config import load_config
from MSTT.data.dataset import input_scaler
from MSTT.model.spatial_lowrank import observe, recipe
from MSTT.run_contract import _torch_load
from MSTT.time_calendar import _day_index
from MSTT.train import resolve_output_root
from MSTT.trainer import TaskRun, assert_model_checkpoint_matches, assert_conservation_checkpoint, build_optimizer, predict_with_aux, move_batch
from .contracts import RATE, TASK, RULES, PERIOD, deep, read, require, sha, write


def runtime(job, splits, device='cuda:0'):
    cfg = load_config(Path(job['config']))
    cfg.update(run_id=job['run_id'], device=device)
    return TaskRun(cfg, task=TASK, rate=RATE, output_root=resolve_output_root(cfg), splits=splits)


def restore(run, path):
    payload = _torch_load(path)
    assert_model_checkpoint_matches(payload, run.model_config.to_dict())
    assert_conservation_checkpoint(payload, run.config, normalization_sha256=run.package['state_normalization_sha256'])
    require(payload['graph_sha256'] == run.graph_info['graph_sha256'], 'checkpoint graph identity')
    model = run.build_model().eval()
    model.load_state_dict(payload['model_state_dict'], strict=True)
    return model, int(payload['epoch'])


class Samples:
    def __init__(self, run):
        self.run = run
        self.datasets = {(split, 42): dataset for split, dataset in run.datasets.items()}
        self.dates = read(run.data_root / 'split_manifest.json')
        self.offsets = {}

    def dataset(self, split, seed):
        key = split, seed
        if key not in self.datasets:
            self.datasets[key] = self.run.datasets[split].reopen(sampling_window_root(self.run.config['sampling_root'], seed))
        return self.datasets[key]

    def index(self, row):
        split, seed = row['split'], row['sampling_seed']
        dataset = self.dataset(split, seed)
        if (split, seed) not in self.offsets:
            days = _day_index(np.asarray(dataset.window_start_slot))
            self.offsets[split, seed] = np.flatnonzero(np.r_[True, days[1:] != days[:-1]])
        start = self.offsets[split, seed][self.dates[split].index(row['date'])]
        index = int(start + row['sample_index'])
        require(dataset.target_slot[index] == row['target_slot'] and dataset.window_start_slot[index] == row['window_start_slot'], f"window identity {row['key']}")
        return index

    def batch(self, row):
        dataset = self.dataset(row['split'], row['sampling_seed'])
        return move_batch(default_collate([dataset[self.index(row)]]), self.run.device)


def outputs(model, batch):
    return predict_with_aux(model, batch, amp='none', device=batch['x'].device)


def replay(model, batch, overrides=None, ambient=None):
    with observe(model.blocks[0].spatial, overrides, ambient) as capture:
        result = outputs(model, batch)
    require('spatial_output_96' in capture, 'missing actual spatial capture')
    return result, capture


def compare(actual, reference, name):
    diff = (actual - reference).detach().double()
    scaled = diff.abs() / (RULES['atol'] + RULES['rtol'] * reference.detach().double().abs())
    summary = dict(name=name, max_abs=diff.abs().max().item(), relative_l2=(diff.norm() / reference.double().norm().clamp_min(1e-30)).item(),
                   max_scaled_error=scaled.max().item())
    require(summary['max_scaled_error'] <= 1, f'numerical QC: {summary}')
    return summary


def training_shape_qc(run, model):
    from MSTT.utils.losses import conservation_objective
    dataset = run.datasets['train']
    batch = move_batch(default_collate([dataset[index] for index in range(16)]), run.device)
    model.train()
    try:
        with torch.enable_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            torch.cuda.reset_peak_memory_stats()
            result = outputs(model,batch)
            loss, _ = conservation_objective(run.criterion,result,batch['y_raw'],run.config)
            loss.backward()
            for name, param in model.named_parameters():
                require(not param.requires_grad or (param.grad is not None and torch.isfinite(param.grad).all()), 'invalid backward: '+name)
            metrics=dict(loss=float(loss.detach()), batch=16, input_dtype=str(batch['x'].dtype),output_dtype=str(result['final_pred'].dtype),
                        chunk=model.blocks[0].spatial.chunk_size,torch_version=str(torch.__version__),cuda=torch.version.cuda,
                        gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],free_total=torch.cuda.mem_get_info(),
                        allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),
                        backend=[])
        metrics['backend']=[event.key for event in profile.key_averages() if 'attention' in event.key]
        model.eval()
        model.zero_grad(set_to_none=True)
        del batch,result,loss
        eval_batch=move_batch(default_collate([dataset[index] for index in range(32)]),run.device)
        with torch.no_grad():
            output=outputs(model,eval_batch)
            require(all(torch.isfinite(output[key]).all() for key in ('raw_pred','final_pred')), 'batch32 eval')
        metrics['eval_batch']=32
        return metrics
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def paired_qc(run, rows):
    cfg = run.model_config
    row = next(item for item in rows if item['split'] == 'train')
    batch = Samples(run).batch(row)
    def build(spec):
        run.model_config = replace(cfg, spatial_lowrank=spec)
        torch.manual_seed(42)
        return run.build_model().eval()
    records = {}
    try:
        with torch.random.fork_rng(devices=[run.device]), torch.no_grad():
            dense = build(None)
            records['dense_backward'] = training_shape_qc(run, dense)
            reference, refcap = replay(dense, batch)
            native = outputs(dense, batch)
            for key in ('raw_pred', 'final_pred'):
                compare(reference[key], native[key], 'dense capture ' + key)
            from MSTT.model.spatial_lowrank import COUNTS
            from .geometry import matrices
            originals = matrices(dense.blocks[0].spatial)
            prefixes = {}
            checked_widths = set()
            for scope, rank in COUNTS:
                receipt = None
                for mode in 'SD':
                    model = build(recipe(scope, rank, mode))
                    backward = training_shape_qc(run, model)
                    optimizer = build_optimizer(model, run.config)
                    require(sorted(id(param) for group in optimizer.param_groups for param in group['params']) ==
                            sorted(id(param) for param in model.parameters() if param.requires_grad), 'optimizer inventory')
                    result, capture = replay(model, batch)
                    ordinary = outputs(model, batch)
                    checks = [compare(result[key], ordinary[key], 'capture ' + key) for key in ('raw_pred', 'final_pred')]
                    if capture['value_head_dim'] not in checked_widths:
                        from MSTT.model.attention import global_softmax_attention
                        inputs = [capture[key] for key in ('q','k','value_latent')]
                        with torch.enable_grad():
                            query,key,value=[tensor[:1].detach().requires_grad_() for tensor in inputs]
                            native=torch.nn.functional.scaled_dot_product_attention(query,key,value)
                            equivalent=global_softmax_attention(query,key,value)
                            checks.append(compare(equivalent,native,'native SDPA equivalence'))
                            cotangent=torch.ones_like(native)/native.shape[-2]
                            for label,actual,ref in zip(('q','k','v'),torch.autograd.grad(equivalent,(query,key,value),cotangent),
                                                        torch.autograd.grad(native,(query,key,value),cotangent)):
                                checks.append(compare(actual,ref,'native SDPA VJP '+label))
                        for size in (16,32):
                            repeated = [value.repeat(size,1,1,1) for value in inputs]
                            aggregated = global_softmax_attention(*repeated,chunk_size=64)
                            checks.append(compare(aggregated[:12],capture['aggregated_latent'],f'full SDPA batch{size}'))
                            del repeated, aggregated
                        checked_widths.add(capture['value_head_dim'])
                    local = {}
                    for path, part in model.blocks[0].spatial.factors.items():
                        projected = part.left @ part.right
                        residual = (projected - originals[path]).double()
                        local[path] = dict(max_abs=float(residual.abs().max()), relative_l2=float(residual.norm()/originals[path].double().norm()))
                        if rank == 24:
                            checks.append(compare(projected, originals[path], 'full head '+path))
                        for factor_name, value in (('left',part.left.transpose(1,2)),('right',part.right)):
                            identifier = path, factor_name
                            previous = prefixes.get(identifier)
                            if previous is not None:
                                width = min(value.shape[1], previous.shape[1])
                                checks.append(compare(value[:,:width],previous[:,:width], 'SVD prefix '+path))
                            if previous is None or previous.shape[1] < rank:
                                prefixes[identifier] = value.detach().clone()
                    if mode == 'S':
                        receipt = model.spatial_init
                        static = ordinary
                    else:
                        for key in ('untouched_parameters_hash', 'canonical_dense_hash', 'factor_hashes'):
                            require(receipt[key] == model.spatial_init[key], f'pair mismatch {key}')
                        for path, gate in capture['gates_by_path'].items():
                            checks.append(compare(gate, torch.ones_like(gate), path + ' identity'))
                        checks.extend(compare(result[key], static[key], 'D/S ' + key) for key in ('raw_pred', 'final_pred'))
                    if rank == 24:
                        checks.extend(compare(result[key], reference[key], 'rank24 dense ' + key) for key in ('raw_pred', 'final_pred'))
                        checks.extend(compare(run.criterion.denormalize(result[key]),run.criterion.denormalize(reference[key]),
                                              'physical rank24 dense ' + key) for key in ('raw_pred','final_pred'))
                        checks.append(compare(capture['spatial_output_96'], refcap['spatial_output_96'], 'rank24 spatial'))
                    records[f'{mode}_{scope}_R{rank}'] = dict(window=row['key'], local_matrix_errors=local, checks=checks, backward=backward, **model.spatial_init)
    finally:
        run.model_config = cfg
    return records


def data_qc(run, rows):
    samples = Samples(run)
    dataset = run.datasets['train']
    order = [str(item) for item in run.graph_info['node_ids']]
    require(len(set(order)) == len(order) == 1406, 'node order')
    total = np.zeros(1406)
    import hashlib
    label_digest = hashlib.sha256()
    for start in range(0, len(dataset), 16):
        labels = np.ascontiguousarray(dataset.y_raw[start:start+16], dtype=np.float32)
        label_digest.update(labels.tobytes())
        total += labels[..., 0].reshape(-1, 1406).sum(0, dtype=np.float64)
    mean = total / len(dataset)
    ranked = np.lexsort((order, mean))
    layers = np.empty(len(order), dtype=int)
    for number, group in enumerate(np.split(ranked, [len(order)//3, 2*len(order)//3])):
        layers[group] = number
    rng = np.random.default_rng(RULES['seed'])
    probes = sorted(int(node) for layer, count in enumerate((22, 21, 21)) for node in rng.choice(np.flatnonzero(layers == layer), count, replace=False))
    for row in rows:
        samples.index(row)
    scalers = [sha([part.tolist() for part in input_scaler(sampling_window_root(run.config['sampling_root'], seed), RATE, run.task)]) for seed in range(42, 47)]
    require(len(set(scalers)) == 1, 'input scaler changed across observation seeds')
    from .contracts import file_digest
    files = {}
    labels_by_split = {}
    for (split, seed), view in samples.datasets.items():
        label_hash = hashlib.sha256()
        for offset in range(0,len(view),32):
            label_hash.update(np.ascontiguousarray(view.y_raw[offset:offset+32],dtype=np.float32).tobytes())
        split_identity = dict(labels=label_hash.hexdigest(),slots=sha(view.target_slot.tolist()),days=sha(view.day_index.tolist()))
        require(split_identity==labels_by_split.setdefault(split,split_identity),f'physical labels/indices changed across seeds: {split}/{seed}')
        mmap_sources = {item['path']:item['sha256'] for item in view.manifest['sources']}
        for day in samples.dates[split]:
            for filename in ('all.npz','all_sp_c.npz'):
                source = Path(view.data_root)/RATE/split/day/filename
                files[str(source)] = dict(size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns,sha256=file_digest(source))
                require(mmap_sources[str(source)]==files[str(source)]['sha256'],f'mapped cache refers to different bytes: {source}')
    probes_array=np.asarray(probes)
    train_rows=[item for item in rows if item['split']=='train']
    observations=np.stack([dataset.x_raw[samples.index(item),-1,probes_array] for item in train_rows])
    edges={name:np.quantile(values,[.25,.5,.75]).tolist() for name,values in
           [('count',observations[...,5]),('observed_inflow',observations[...,0])]}
    from MSTT.data.dataset import train_data_sha256
    training_sha=train_data_sha256(run.data_root,run.rate,run.task,run.package['days']['train'])
    return dict(nodes=order, layer=layers.tolist(), mean_inflow=mean.tolist(), probe=probes, observation_bins=edges, dates=samples.dates, sources=files,
                labels_by_split=labels_by_split,training_data_sha256=training_sha,normalization_sha256=run.package['state_normalization_sha256'],
                label_sha256=label_digest.hexdigest(), slot_sha256=sha(dataset.target_slot.tolist()),
                input_scaler_sha256=scalers[0], target_scaler_sha256=sha([run.mean_y.tolist(), run.std_y.tolist()]), node_order_sha256=sha(order))


def snapshot(run, model, directory, epoch):
    from .contracts import windows

    freq = run.config['dataset_id'].split('_')[1]
    rows = [row for row in windows()[freq] if row['split'] == 'train' and row['date'] == '2023_04_01']
    samples = Samples(run)
    training = model.training
    ledger = []
    anchor_path = directory / 'monitoring' / 'spatial_lr' / 'epoch_000.json'
    anchor = {item['window']:item['measures'] for item in read(anchor_path,[])} if epoch else {}
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[run.device]):
            model.eval()
            for row in rows:
                _, cap = replay(model, samples.batch(row))
                measures = {}
                for path, gate in cap['gates_by_path'].items():
                    measures[path] = gate_stats(gate)
                for name in ('q_pre_norm', 'k_pre_norm', 'q', 'k', 'per_head_output_96', 'spatial_output_96'):
                    measures[name] = float(cap[name].norm())
                spatial = model.blocks[0].spatial
                for path, part in spatial.factors.items():
                    scale = cap['gates_by_path'].get(path)
                    scale = 1 if scale is None else scale[0, -1, 0, :, None, :]
                    matrix = ((part.left * scale) @ part.right).cpu()
                    field = path + '_node0_map'
                    measures[field] = matrix.tolist()
                    if epoch:
                        measures[field+'_update_from_init'] = float((matrix-torch.tensor(anchor[row['key']][field])).norm())
                heads = cap['per_head_output_96'][0,-1,0].cpu()
                measures['node0_head_outputs'] = heads.tolist()
                if epoch:
                    measures['node0_output_update_from_init'] = float((heads-torch.tensor(anchor[row['key']]['node0_head_outputs'])).norm())
                ledger.append(dict(window=row['key'], measures=measures))
    finally:
        model.train(training)
    write(directory / 'monitoring' / 'spatial_lr' / f'epoch_{epoch:03}.json', ledger)


def gate_stats(gate):
    require(bool(torch.isfinite(gate).all()), 'nonfinite gate')
    return dict(mean=float(gate.mean()), std=float(gate.std(unbiased=False)), quantiles=torch.quantile(gate.float().flatten(), gate.new_tensor([.05,.5,.95])).tolist(),
                boundary_fraction=float(((gate < .51) | (gate > 1.49)).float().mean()), common_scale_std=float(gate.mean(-1).std()),
                direction_std=float(gate.std(-1, unbiased=False).mean()), constant=bool(gate.min() == gate.max()))
