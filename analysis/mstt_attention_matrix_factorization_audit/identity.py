"""Resolve official inputs and intersect slots before any scores exist."""
import csv
import hashlib
import inspect
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.decomposition import NMF
from sklearn.utils.extmath import randomized_svd

import data_root as dr
from MSTT.time_calendar import load_calendar, calendar_sha256
from MSTT.trainer import load_checkpoint
from reimplementation.common.data.state_windows import (
    ALL_SP_C_CHANNELS, CHANNELS, read_all_sp_c_input_scaler, read_state_target_scaler)
from .common import HERE, FREQS, N, read, sha, require, digest, shard

RATE = 'p5_p15'
EXP = 'state_aux_gate_tod8_jointhour8_projected_all'
PHYS = 'independent_fcd_v1'


def check(data, expected, where):
    for k,v in expected.items():
        require(data.get(k)==v,where,k,data.get(k),v)


def inputs(c):
    old = read(next(HERE.parent.glob('mstt_spatial_qkvo_functional_sharing_audit/report/cpu2/cpu2-e-qkvo-functional-sharing-20261212/identity.json')))
    require(not old['scaler_adaptation'],'old scaler')
    base = dr.xuancheng26_training_3s_root()
    shared = base/'shared'
    dates = read(shared/'split_manifest.json')
    target = read(shared/'target_normalization.json')
    graph = base/'graph/r_graph.npz'
    with (shared/'node_mapping.csv').open() as file:
        ids = [r['edge_id'] for r in csv.DictReader(file)]
    with np.load(graph) as g:
        require(g['edge_ids'].tolist()==ids and len(set(ids))==N,graph)
    files = [graph,base/'graph/r_nodes.csv',*(shared/x for x in
             ['node_mapping.csv','target_normalization.json','split_manifest.json','physical_definition.json'])]
    common = dict(node_order_hash=sha(files[2]),calendar_sha256=calendar_sha256(),
                  files={str(p):sha(p) for p in files},graph=str(graph),
                  input_channels=ALL_SP_C_CHANNELS,target_channels=CHANNELS,
                  versions=dict(torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                  NMF=str(inspect.signature(NMF)),randomized_svd=str(inspect.signature(randomized_svd))))
    runs = {}
    for f in FREQS:
        fixed = c['runs'][f]
        check(next(r for r in old['runs'] if r['frequency']==f),fixed,f)
        ds = dr.resolve_xuancheng_dataset(dataset_id=f'variable_{f}_{RATE}')
        path = dr.sampling_run_results_dir(dr.xuancheng26_training_results_3s_root(),'all_sp_c','all',
                RATE,42,physical_version=PHYS,dataset_id=ds['dataset_id'],model_name='MSTT',
                experiment_id=EXP,run_id=fixed['run_id'])
        ck,cf = path/'best_checkpoint.pt',path/'resolved_config.json'
        check(dict(checkpoint_sha256=sha(ck),config_sha256=sha(cf)),
              {k:fixed[k] for k in ('checkpoint_sha256','config_sha256')},path)
        saved = read(cf)
        payload = load_checkpoint(ck,map_location='cpu')
        root = dr.sampling_window_root(ds['sampling_root'],42)
        norm = root/'state_normalization.json'
        aux = ds['dataset_root']/'all_sp_c_normalization.json'
        scale = read(norm)
        check(scale,dict(target=target['target'],channels=list(CHANNELS),
              definition_sha256=target['definition_sha256'],physical_definition_version=PHYS),norm)
        checks = dict(normalization_sha256=sha(norm),physical_definition_version=PHYS,
                      train_sampling_seed=42,evaluation_sampling_seeds=list(range(42,47)),model_seed=42)
        check(payload,dict(**checks,graph_sha256=sha(graph)),ck)
        contract = dict(**checks,experiment_id=EXP,task='AllSpC2All',time_layout='tod_jointhour',
            run_id=fixed['run_id'],dataset_id=ds['dataset_id'],penetration=RATE,
            input_type='all_sp_c',target_type='all',num_nodes=N,attention_layout='factorized_ts',
            num_heads=4,d_model=96,num_layers=1,input_window=12,tsf_mode='shared',attention_order='TS',
            ffn_placement='after_spatial',ffn_hidden_dim=176,adaptive_embedding_dim=32,
            use_qk_norm=True,use_rope=True,use_gated_attention=False,spatial_attention='global',
            value_embedding_mode='state_aux_gate',head_type='flatten',conservation_mode='projected',
            input_normalization_mode='zscore',input_normalization_sha256='',target_mode='last-observed-step',
            calendar_sha256=calendar_sha256(),definition_sha256=target['definition_sha256'],
            schedule_sha256=ds['schedule_sha256'])
        for raw,source in [(saved,cf),(payload['config'],ck)]:
            check(raw,contract,source)
        require(not saved['spatial']['graph_mask'],path)
        for s in range(42,47):
            w = dr.sampling_window_root(ds['sampling_root'],s)
            require(sha(w/'node_mapping.csv')==common['node_order_hash'] and
                    sha(w/'state_normalization.json')==sha(norm) and
                    read(w/'split_manifest.json')==dates,w)
        runs[f] = dict(**fixed,run_dir=path,contract=contract,
            original_hashes=[{k:v for k,v in raw.items() if 'normalization' in k and 'sha' in k}
                             for raw in (saved,payload,payload['config'])],
            train_sha=payload['data_file_sha256'],aux_sha=sha(aux),sampling_root=ds['sampling_root'],
            dataset_sha=sha(ds['manifest_path']),xscale=read_all_sp_c_input_scaler(root,RATE),
            yscale=read_state_target_scaler(root,'all'),day_scaler=hashlib.sha256(json.dumps({
            k:scale[k] for k in ('input','target','definition_sha256')},sort_keys=True).encode()).hexdigest())
    return dict(common=common,runs=runs,scaler_adaptation=None),dates


def manifests(c,ident,dates):
    cal = load_calendar()
    result = defaultdict(list)
    for split in ('train','validation','test'):
        for s in ([42] if split=='train' else range(42,47)):
            offset = dict.fromkeys(FREQS,0)
            for date in dates[split]:
                source = {}
                for f,r in ident['runs'].items():
                    path = dr.sampling_window_root(r['sampling_root'],s)/RATE/split/date
                    dy = read(path/'day_identity.json')
                    did = r['contract']['dataset_id']
                    meta = dict(dataset_id=did,sampling_seed=s,date=date,observation_key=RATE,
                                node_order_sha256=ident['common']['node_order_hash'])
                    check(dy,dict(**meta,split=split,physical_definition_version=PHYS,
                          scaler_sha256=r['day_scaler'],schedule_sha256=r['contract']['schedule_sha256']),path)
                    xp,yp = path/'all_sp_c.npz',path/'all.npz'
                    with np.load(xp) as x,np.load(yp) as y:
                        expected = dict(**meta,scaler_sha256=r['aux_sha'],vehicle_list_sha256=dy['vehicle_list_sha256'])
                        check({k:x[k].item() for k in expected},expected,xp)
                        require(tuple(x['channels'])==ALL_SP_C_CHANNELS,xp)
                        keys = ['day_index','target_slot','window_start_slot']
                        require(all(np.array_equal(x[k],y[k]) for k in keys),path)
                        day,ts,ws = (x[k].reshape(-1) for k in keys)
                        require((day==int(cal[date]['dow'])).all() and np.array_equal(ts,ws+11)
                                and len(set(ts))==len(ts)==dates['samples_per_day'],path)
                        source[f] = (dict(zip(ts.tolist(),range(len(ts)))),dict(
                            dataset_id=did,frequency=f,split=split,date=date,sampling_seed=s,
                            day_index=int(day[0]),day_type=int(cal[date]['arranged_rest']),
                            path=path,node_order_hash=meta['node_order_sha256'],
                            source_all_sha=x['source_all_sha256'].item(),
                            stats=[[p.stat().st_size,p.stat().st_mtime_ns] for p in (xp,yp)]))
                common = set.intersection(*(set(item[0]) for item in source.values()))
                for period,(lo,hi,goal) in c['periods'].items():
                    options = [t for t in common if lo+11<=t<hi]
                    require(options,'missing triplet',split,date,s,period)
                    t = min(options,key=lambda x:(abs(x-goal),x))
                    for f,(idx,meta) in source.items():
                        result[split].append(dict(**meta,period=period,file_row_index=idx[t],
                            target_slot=t,window_start_slot=t-11,sample_index=offset[f]+idx[t],
                            uid=shard(meta)+'_'+period))
                for f,(idx,_) in source.items():
                    offset[f]+=len(idx)
    result['anchors'] = [w for split in ('train','validation') for w in result[split]
                         if w['date']==min(dates[split]) and w['sampling_seed']==42]
    lookup = {(w['frequency'],w['date'],w['period']):w for split in ('validation','test')
              for w in result[split] if w['sampling_seed']==42}
    for (f,date,p),w in lookup.items():
        ds = dates[w['split']]
        for mode,d,q in [('same_day_cross_period',date,'evening' if p!='evening' else 'morning'),
                         ('same_period_cross_day',ds[(ds.index(date)+1)%len(ds)],p)]:
            result['donor_pairs'].append(dict(recipient=w,donor=lookup[f,d,q],direction=mode,
                                              basis_id=f+'/heads_0_1_2_3/train_0_5_11'))
    require([len(result[k]) for k in ['train','validation','test','anchors']]==[240,240,300,24],
            'split sizes',dates)
    return result

