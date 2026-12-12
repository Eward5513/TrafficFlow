"""Separate numerical, probability, physical and task diagnostics."""
from functools import lru_cache
import ctypes
import numpy as np
import torch
from .common import N, require


@lru_cache(None)
def library(path):
    func=ctypes.CDLL(path).stats
    func.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_int,ctypes.c_double]
    func.restype=None
    return func


def quant(x):
    return np.quantile(x,[0,.25,.5,.75,.95,.99,1]).tolist()


def matrix(ctx,a,b,ref,c,weight):
    cfg=ctx['config']
    m=np.zeros((N,22))
    b=b.contiguous()
    require(a.is_contiguous() and a.dtype==b.dtype==torch.float32 and b.shape==a.shape==(N,N),'matrix layout')
    library(ctx['lib'])(a.data_ptr(),b.data_ptr(),m.ctypes.data,N,ctx['threads'],cfg['row_tol'])
    prob=bool(m[:,1].max()<=cfg['row_tol'] and m[:,2].min()>=0)
    require(not m[:,21].any() and torch.isfinite(c).all(),'nonfinite operator')
    g=dict(row_sum_max=m[:,1].max(),row_sum_mae=m[:,1].mean(),minimum=m[:,2].min(),
           maximum=m[:,3].max(),negative_fraction=m[:,4].mean(),negative_mass=m[:,5].mean(),
           diagonal_mass=m[:,6].mean(),attention_probability_valid=prob,nonfinite=int(m[:,21].sum()))
    if prob:
        names=['tv','entropy','mass1','mass8','mass16','mass32','mass64','mass128','mass256',
               'keys50','keys80','keys90','keys95','keys99']
        g.update(zip(names,m[:,7:21].mean(0)))
    den=ref.norm(dim=1).numpy()
    norm=c.norm(dim=1).numpy()
    err=(ref-c).norm(dim=1).numpy()
    cosine=np.divide((ref*c).sum(1).numpy(),den*norm,out=np.full_like(den,np.nan),
                     where=(den>0)&(norm>0))
    ratio=err/(den+cfg['eps'])
    for key,abs_err,base in [('A',np.linalg.norm(m[:,0]),a.norm().item()),
                             ('AV',float(np.linalg.norm(err)),float(np.linalg.norm(den))),
                             ('head_out',((ref-c)@weight.T).norm().item(),(ref@weight.T).norm().item())]:
        g.update({f'e_{key}':abs_err/(base+cfg['eps']),f'abs_{key}':abs_err,
                  f'den_{key}':base,f'near_zero_{key}':bool(base<=cfg['zero'])})
    g.update(query_A=quant(m[:,0]),query_AV=quant(err),query_relative_AV=quant(ratio),
             cosine=float(np.nanmean(cosine)) if np.isfinite(cosine).any() else None)
    return g,np.stack([m[:,0],err,ratio,cosine],1).astype('f')


def physical(run,z,out,basis,cfg):
    y=z['batch']['y_raw'][0,0].numpy().astype('d')
    from reimplementation.common.data.state_windows import ALL_SP_C_CHANNELS
    raw=z['batch']['x_raw']
    require(tuple(ALL_SP_C_CHANNELS[:4]) == ('inflow','outflow','accumulation_start','accumulation_end')
            and raw.shape == (1,12,N,len(ALL_SP_C_CHANNELS))
            and ALL_SP_C_CHANNELS.count('speed_observation_count') == 1, 'raw channel contract')
    obs=raw[0,-1,:,:4].numpy()
    counts=raw[0,:,:,ALL_SP_C_CHANNELS.index('speed_observation_count')].numpy()
    require(np.isfinite(counts).all() and (counts>=0).all() and np.isfinite(obs).all(), 'invalid snapshots')
    count=counts[-1]
    tau=cfg['physical_scale']*np.maximum(1,run.std_y)
    flow=basis['flow'].numpy()
    cut=basis['cut'].numpy()
    masks=dict(low=flow<=cut[0],medium=(flow>cut[0])&(flow<=cut[1]),high=flow>cut[1],
               obs_inflow_zero=obs[:,0]==0,obs_inflow_1_2=(obs[:,0]>0)&(obs[:,0]<=2),
               obs_inflow_ge3=obs[:,0]>2,snapshot_zero=count==0,snapshot_positive=count>0,
               snapshot_low=(count>0)&(count<=2),snapshot_high=count>2)
    cross={a+'__'+b:int((masks[a]&masks[b]).sum())
           for a in ('obs_inflow_zero','obs_inflow_1_2','obs_inflow_ge3')
           for b in ('snapshot_zero','snapshot_low','snapshot_high')}
    def diagnose(outputs):
        result={}
        predictions=[]
        for key in ['raw','final']:
            x=run.criterion.denormalize(outputs[key+'_pred'])[0,0].numpy().astype('d')
            require(np.isfinite(x).all(),key,'invalid prediction')
            predictions.append(x)
            e=np.abs(x-y)
            residual=np.abs(x[:,3]-x[:,2]-x[:,0]+x[:,1])
            denom=np.abs(y).sum(0)
            values=dict(mae=e.mean(0),rmse=np.sqrt((e**2).mean(0)),
                   wape=[n/d if d>cfg['zero'] else None for n,d in zip(e.sum(0),denom)],
                   conservation=residual.mean(),conservation_max=residual.max(),nonfinite=0)
            for field,v in [('negative',-x),('below',obs-x)]:
                values[field+'_count']=(v>tau).sum(0)
                values[field+'_rate']=(v>tau).mean(0)
                values[field+'_amount']=np.maximum(0,v).mean(0)
            result[key]=values
            result[key+'_strata']={k:dict(n=int(mask.sum()),mae=e[mask].mean(0) if mask.any() else None)
                                   for k,mask in masks.items()}
        result.update(correction=np.abs(predictions[1]-predictions[0]).mean(0),
                      projection_delta=result['final']['mae']-result['raw']['mae'],
                      strata=result['final_strata'],inflow_snapshot_counts=cross)
        return result
    result=diagnose(out)
    baseline=diagnose(z['native']) if out is not z['native'] else result
    good=True
    for k in ['raw','final']:
        v,n=result[k],baseline[k]
        good &= v['conservation']<=n['conservation']+tau.sum()
        for field in ['negative','below']:
            good &= (v[field+'_count']<=n[field+'_count']).all()
            good &= (v[field+'_amount']<=n[field+'_amount']+tau).all()
    result.update(physical_nonworsening=bool(good),numerical_valid=True,
                  observed_inflow_mean=float(obs[:,0].mean()),inflow_zero_fraction=float(masks['obs_inflow_zero'].mean()),
                  snapshot_mean=float(count.mean()),snapshot_zero_fraction=float(masks['snapshot_zero'].mean()),
                  inflow_mean=float(y[:,0].mean()))
    return result
