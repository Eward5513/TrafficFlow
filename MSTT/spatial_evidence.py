"""Extra evidence required only for spatial LR72 training and publication."""
import os
from pathlib import Path

import numpy as np

from analysis.mstt_spatial_low_rank_foundation_audit.contracts import immutable, read, require, sha


def check_initialization(model, optimizer, cfg, directory, resume):
    receipt = read(Path(os.environ['LR72_EXPECTED_INIT']))
    require(receipt['run_id'] == cfg['run_id'] and receipt['init'] == model.spatial_init, 'pre-step template mismatch')
    actual = [id(param) for group in optimizer.param_groups for param in group['params']]
    require(sorted(actual) == sorted(id(param) for param in model.parameters() if param.requires_grad), 'optimizer inventory')
    target = directory / 'expected_initialization.json'
    if resume:
        require(read(target) == receipt and read(directory/'spatial_initialization.json') == receipt['init'], 'resume template mismatch')
    immutable(target, receipt)


def spatial_epoch_hashes(directory,epoch):
    from MSTT.run_contract import sha256_file
    names=[]
    if epoch==0:
        names.extend(['epoch_000.json','gradient_step_0.json','gradient_step_1.json'])
    if epoch+1 in (1,5,10,20,40,60,80,100):
        names.append(f'epoch_{epoch+1:03}.json')
    return {name:sha256_file(directory/'monitoring/spatial_lr'/name) for name in names}


def verify_evidence(directory, run_id, rows):
    receipt = read(directory/'expected_initialization.json')
    init = read(directory/'spatial_initialization.json')
    require(len(rows) == 100 and receipt['run_id'] == run_id and init == receipt['init'], 'training/initialization identity')
    require(sha({key: value for key, value in receipt.items() if key != 'digest'}) == receipt['digest'], 'receipt digest')
    for row in rows:
        require(row['spatial_evidence']==spatial_epoch_hashes(directory,row['epoch']), 'epoch probe digest mismatch')
    from MSTT.run_contract import _torch_load
    for name,role in [('best_checkpoint.pt','best_by_inflow'),('best_by_loss_checkpoint.pt','best_by_loss')]:
        ckpt=_torch_load(directory/name)
        require(ckpt and ckpt['selection_rule']==role and ckpt['config']['run_id']==run_id,'winner role/run identity')
    folder = directory/'monitoring/spatial_lr'
    keys = set(receipt['probe_keys'])
    require(len(keys) == 3, 'expected three distinct probe windows')
    for epoch in (0, 1, 5, 10, 20, 40, 60, 80, 100):
        ledger = read(folder/f'epoch_{epoch:03}.json')
        require(len(ledger) == 3 and {row['window'] for row in ledger} == keys, 'snapshot keys')
        sha(ledger)
        for row in ledger:
            measures = row['measures']
            require(np.isfinite(measures['spatial_output_96']) and np.shape(measures['node0_head_outputs']) == (4,96), 'snapshot shape')
            for path in init['factor_hashes']:
                require(np.shape(measures[path+'_node0_map']) == (4,96,96 if path == 'vo' else 24), 'map shape')
    names = {name.removeprefix('factors.') for name in init['shapes'] if name.startswith('factors.')}
    for step in (0,1):
        evidence = read(folder/f'gradient_step_{step}.json')
        require(set(evidence) == names, 'gradient parameter set')
        require(all(np.isfinite(item[field]) for item in evidence.values() for field in ('preclip_norm','postclip_norm','update_norm')), 'gradient evidence')
