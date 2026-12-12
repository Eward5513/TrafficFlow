"""Measured spectra and VJPs (never an optimizer update)."""

import math

import numpy as np
import torch

from MSTT.utils.losses import conservation_objective
from .contracts import RULES, STATE, require
from .replay import compare, outputs, replay, gate_stats


def spectrum(singular, shape, eps):
    energy = np.square(singular)
    total = energy.sum()
    tol = max(shape) * eps * singular[0]
    result = dict(shape=list(shape), singular=singular.tolist(), numeric_tol=float(tol), numeric_rank=int((singular > tol).sum()),
                  rank_at_1e_4=int((singular > 1e-4*singular[0]).sum()), zero_energy=not bool(total), source_epsilon=float(eps))
    result['condition']=float(singular[0]/singular[-1]) if singular[-1]>tol else None
    if not total:
        return dict(result, effective=None, stable=None)
    prob = energy / total
    cumulative = prob.cumsum()
    result.update(effective=float(np.exp(-(prob[prob > 0]*np.log(prob[prob > 0])).sum())), stable=float(total/energy[0]))
    for count in (8,16,24):
        result[f'top{count}'] = float(cumulative[min(len(prob), count)-1])
        result[f'capped{count}'] = len(prob) < count
    for level in (90,95,99):
        result[f'r{level}'] = int(np.searchsorted(cumulative, level/100)+1)
    return result


def spectra(matrix, centered):
    rows = matrix.detach().flatten(0,-2).double()
    if centered:
        rows = rows - rows.mean(0)
    gram = (rows.T @ rows).cpu().numpy() / len(rows)
    values, vectors = np.linalg.eigh(gram)
    floor = len(gram)*np.finfo(float).eps*max(abs(values))
    require(values.min() >= -max(floor, 1e-30), 'Gram not positive semidefinite')
    singular = np.sqrt(np.where(values[::-1] > floor, values[::-1], 0)*len(rows))
    result = spectrum(singular, rows.shape, torch.finfo(matrix.dtype).eps)
    result.update(centered=centered, gram_roundoff=float(floor), negative_eigenvalues=int((values < 0).sum()))
    return result, vectors[:,::-1][:,:min(result['numeric_rank'], 24)].copy()


def matrices(spatial):
    factors = getattr(spatial, 'factors', {})
    if hasattr(spatial, 'qkv'):
        dense = dict(zip(('q','k','v'), spatial.qkv.weight.reshape(3,4,24,96).transpose(-1,-2)))
    else:
        dense = {name: weight.reshape(4,24,96).transpose(1,2) for name, weight in spatial.dense.items()}
    if hasattr(spatial, 'out_proj'):
        dense['o'] = spatial.out_proj.weight.T.reshape(4,24,96)
        dense['vo'] = dense['v'] @ dense['o']
    dense.update({path: part.left @ part.right for path, part in factors.items()})
    return dense


def attention(cap, step, queries=slice(None)):
    logits = cap['q'][step,:,queries] @ cap['k'][step].transpose(-1,-2) / math.sqrt(cap['qk_head_dim'])
    return logits, logits.softmax(-1)


def describe(model, cap, probes, layers):
    result, bases = {}, {}
    for key in ('q_pre_norm','k_pre_norm','q','k','value_latent','aggregated_latent','per_head_output_96','spatial_output_96'):
        value = cap[key]
        if key == 'per_head_output_96':
            value = value[0].transpose(1,2)
        if key == 'spatial_output_96':
            value = value[0,:,None]
        for head in range(value.shape[1]):
            for label, tensor in (('target',value[-1,head]), ('window',value[:,head])):
                for centered in (False,True):
                    name = f'{key}.{head}.{label}.{int(centered)}'
                    result[name], basis = spectra(tensor, centered)
                    if label == 'target' and not centered:
                        bases[name] = basis
    stats = {}
    head_grams = torch.zeros(4,4, device=cap['q'].device, dtype=torch.float64)
    for step in range(cap['q'].shape[0]):
        for start in range(0, cap['q'].shape[2], 96):
            logits, weights = attention(cap, step, slice(start,start+96))
            count = weights.shape[1]
            top = weights.topk(100).values.cumsum(-1)
            idx = torch.arange(count,device=weights.device)
            values = dict(entropy=-(weights * weights.clamp_min(1e-30).log()).sum(-1), self_weight=weights[:,idx,start+idx],
                          logit_mean=logits.mean(-1), logit_second=logits.square().mean(-1),
                          **{f'top{number}':top[...,number-1] for number in RULES['topk']})
            for name, tensor in values.items():
                stats[name] = stats.get(name,0) + tensor.double().sum(-1)
            flat = weights.flatten(1).double()
            head_grams += flat @ flat.T
    normalizer = cap['q'].shape[0]*cap['q'].shape[2]
    attention_stats = {name:(total/normalizer).tolist() for name,total in stats.items()}
    norms = head_grams.diag().sqrt()
    attention_stats['head_cosine'] = (head_grams / norms[:,None] / norms[None,:]).tolist()
    gates, conditional = {}, {}
    for path, gate in cap['gates_by_path'].items():
        part = model.blocks[0].spatial.factors[path]
        entries = {}
        for head in range(4):
            sample = gate[...,head,:]
            flat = sample.reshape(-1,sample.shape[-1])
            entries[head] = dict(gate_stats(sample), mean_direction=flat.mean(0).tolist(), std_direction=flat.std(0).tolist(),
                                 direction_quantiles=torch.quantile(flat,flat.new_tensor([.05,.5,.95]),dim=0).tolist(),
                                 probe_gates=sample[0,-1,probes].tolist(), gate_rank=spectra(flat,True)[0],
                                 covariance=torch.cov(flat.T).tolist(), layer_mean=[sample[:,:,layers == number].mean((0,1,2)).tolist() for number in range(3)])
        gates[path] = entries
        matrix = (part.left[None] * gate[0,-1,probes,:,None,:]) @ part.right[None]
        singular = torch.linalg.svdvals(matrix.cpu().double()).numpy()
        conditional[path] = [[spectrum(head, matrix.shape[-2:], np.finfo('f4').eps) for head in node] for node in singular]
    return dict(spectra=result, attention=attention_stats, gates=gates, conditional=conditional), bases


def tangent(weight, grad):
    left, singular, right = torch.linalg.svd(weight.detach().cpu().double(), full_matrices=False)
    rank = int((singular > max(weight.shape)*torch.finfo(weight.dtype).eps*singular[0]).sum())
    left, right = left[:,:rank], right[:rank].T
    grad = grad.detach().cpu().double()
    norm = grad.norm()
    if not norm:
        return dict(numeric_rank=rank, zero_grad=True, retention=None)
    col, row = left @ (left.T @ grad), (grad @ right) @ right.T
    both = (col @ right) @ right.T
    proj = col + row - both
    ratios = {key:float((part.norm()/norm)**2) for key,part in (('left',col),('right',row),('both',both),('retention',proj))}
    require(all(-1e-10 <= val <= 1+1e-10 for val in ratios.values()), 'projection squared norm outside [0,1]')
    return dict(numeric_rank=rank, zero_grad=False, residual=float((grad-proj).norm()/norm),
                angle_deg=math.degrees(math.acos(min(1., math.sqrt(ratios['retention'])))), **ratios)


def vjps(model, run, batch, objectives):
    spatial = model.blocks[0].spatial
    dynamic = any(part.router is not None for part in getattr(spatial,'factors',{}).values())
    weights = matrices(spatial)
    ambient = {} if dynamic else {key:torch.zeros_like(weights[key], requires_grad=True) for key in ('q','k','vo')}
    with torch.no_grad():
        native = outputs(model,batch)
    result, cap = replay(model,batch,ambient=ambient)
    qc = [compare(result[key],native[key],key) for key in ('raw_pred','final_pred')]
    objective, _ = conservation_objective(run.criterion, result, batch['y_raw'],run.config)
    errors = (run.criterion.denormalize(result['final_pred']) - batch['y_raw']).abs().mean((0,1,2))
    variables = dict(model.named_parameters())
    variables.update({'ambient.'+key:val for key,val in ambient.items()})
    variables.update({'gate.'+key:val for key,val in cap['gates_by_path'].items()})
    variables.update({key:cap[key] for key in ('q','k','value_latent','per_head_output_96','aggregated_latent')})
    variables = {key:val for key,val in variables.items() if val.requires_grad}
    for index, name in enumerate(objectives):
        loss = objective if name == 'objective' else errors[STATE.index(name)]
        grads = dict(zip(variables, torch.autograd.grad(loss, tuple(variables.values()), retain_graph=index+1<len(objectives),allow_unused=True)))
        summary = {}
        for key, grad in grads.items():
            if grad is None:
                raise ValueError('disconnected VJP: '+key)
            require(bool(torch.isfinite(grad).all()), 'nonfinite VJP '+key)
            norm = float(grad.norm())
            summary[key] = dict(norm=norm, near_zero=float((grad.abs()<1e-10).float().mean()),
                                relative=norm/float(variables[key].norm()) if variables[key].norm() else None)
            if key in ('q','k','value_latent','aggregated_latent'):
                summary[key]['per_head_norm']=grad.transpose(0,1).reshape(4,-1).norm(dim=1).tolist()
            elif key=='per_head_output_96' or key.startswith('gate.'):
                summary[key]['per_head_norm']=grad.movedim(-2,0).reshape(4,-1).norm(dim=1).tolist()
            elif key.startswith('ambient.') or ('.spatial.factors.' in key and '.router.' not in key):
                summary[key]['per_head_norm']=grad.reshape(4,-1).norm(dim=1).tolist()
        projections = {}
        for path in ambient:
            grad = grads['ambient.'+path]
            projections[path] = [tangent(weights[path][head],grad[head]) for head in range(4)]
            if path in getattr(spatial,'factors',{}):
                part = spatial.factors[path]
                prefix = 'blocks.0.spatial.factors.' + path
                compare(grads[prefix+'.left'],grad @ part.right.transpose(1,2),prefix+' dL')
                compare(grads[prefix+'.right'],part.left.transpose(1,2) @ grad,prefix+' dR')
            elif path == 'vo':
                value_grad = grad @ weights['o'].transpose(1,2)
                writer_grad = weights['v'].transpose(1,2) @ grad
                compare(grads['blocks.0.spatial.out_proj.weight'].T.reshape_as(writer_grad),writer_grad,'dense O chain')
                actual = grads['blocks.0.spatial.qkv.weight'][192:] if hasattr(spatial,'qkv') else grads['blocks.0.spatial.dense.v']
                compare(actual.reshape(4,24,96).transpose(1,2),value_grad,'dense V chain')
            else:
                offset=0 if path=='q' else 96
                actual=grads['blocks.0.spatial.qkv.weight'][offset:offset+96] if hasattr(spatial,'qkv') else grads['blocks.0.spatial.dense.'+path]
                compare(actual.reshape(4,24,96).transpose(1,2),grad,'dense '+path+' chain')
        vector = torch.cat([grad.detach().flatten() for key,grad in grads.items() if key.startswith('blocks.0.spatial.')]).cpu().numpy()
        yield name, dict(value=float(loss.detach()), gradients=summary, tangent=projections, replay_qc=qc), vector
