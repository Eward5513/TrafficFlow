"""Per-head equal-weight train covariance, snapshot PCA, and frozen groups."""
import time
from .artifacts import artifact
import numpy as np
import torch
from sklearn.cluster import KMeans
from .capture import attention
from .common import N, require, seed, digest
from .worker import load_window


def basis(paths,f,h):
    return torch.load(artifact(paths['bases'][f'{f}_{h}'],'basis.pt'),weights_only=True,
                      map_location='cpu',mmap=True)


def angles(a,b):
    s=torch.linalg.svdvals(a.double().T@b.double()).clamp(0,1)
    return dict(angles_rad=s.acos().tolist(),projection_frobenius=float((2*(1-s*s).sum()).sqrt()))


def axes(gram,r,center):
    vals,vec=torch.linalg.eigh(gram)
    x=vec[:,-r:].flip(1)
    if center:
        x=x-x.mean(0)
    x=torch.linalg.qr(x).Q
    err=(gram@x-x*vals[-r:].flip(0)).norm()/gram.norm()
    return x,float(err)


def fit(job,ctx,out,progress):
    start=time.perf_counter()
    cfg=ctx['config']
    h=job['head']
    f=job['frequency']
    ws=job['windows']
    pos=cfg['fit_positions']
    r=max(cfg['shared'])-1
    m=max(cfg['modes'])
    require(m<len(ws)*len(pos),m)
    mu=torch.zeros(12,N,N,dtype=torch.double)
    samples=torch.empty((len(ws)*len(pos),N,N),dtype=torch.double)
    traffic=[]
    for i,w in enumerate(ws):
        z=load_window(ctx['paths'],w)
        q,k,_=z['qkv'][:,:,h]
        a=attention(q,k)
        mu+=a
        samples[3*i:3*i+3]=a[pos]
        traffic.append(z['batch']['y_raw'][0,0,:,0])
        progress(i+1,12*(i+1))
    mu/=len(ws)
    flow=torch.stack(traffic).double().mean(0)
    b=dict(mean=mu.float(),flow=flow,cut=torch.quantile(flow,torch.tensor([1/3,2/3],dtype=torch.double)))
    meta=dict(frequency=f,head=h,fit_windows=len(ws),positions=pos,weight=1/len(samples),
              history_means=12,cluster_seed=cfg['random_seed'],n_init=5,profile_width=N,
              standardization='none',groups=[],stability={},solver_error={})
    grams=torch.zeros((2,2,N,N),dtype=torch.double)
    for i,x in enumerate(samples):
        d=x-1/N
        half=i//(len(samples)//2)
        grams[half,0].addmm_(d,d.T)
        grams[half,1].addmm_(d.T,d)
        x-=mu[pos[i%3]]
        progress(len(ws),len(ws)*12+i+1)
    for j,key in enumerate(['U','V']):
        axis,err=axes(grams[:,j].sum(0),r,j==1)
        b[key]=axis.float()
        halves=[axes(g,r,j==1)[0] for g in grams[:,j]]
        meta['solver_error'][key]=err
        meta['stability'][key]={str(n):angles(halves[0][:,:n-1],halves[1][:,:n-1]) for n in cfg['shared']}
        for draw in [1,2]:
            rng=torch.Generator().manual_seed(seed(cfg['random_seed'],f,h,key,draw))
            rand=torch.randn(N,r,generator=rng,dtype=torch.double)
            if j:
                rand-=rand.mean(0)
            b[key+str(draw)]=torch.linalg.qr(rand).Q.float()
    b['constant']=(b['U'].double().T@(mu-1/N)@b['V'].double()).float()
    # Snapshot Gram matrix is 180 x 180. No feature covariance is formed.
    x=samples.flatten(1)
    vals,vec=torch.linalg.eigh(x@x.T)
    vals=vals.flip(0)
    require(vals[m-1]>0,'PCA degeneracy')
    b['patterns']=((vec.flip(1)[:,:m].T/vals[:m,None].sqrt())@x).float()
    meta['variance']=(vals[:m]/vals.sum()).tolist()
    meta['pca_mean_max']=float((b['patterns'].double()@x.mean(0)).abs().max())
    meta['pca_orthogonality']=float((b['patterns']@b['patterns'].T-torch.eye(m)).norm())
    del samples,x
    for axis,profiles in [('q',mu.mean(0)),('k',mu.mean(0).T)]:
        for g in cfg['groups']:
            for attempt in range(2):
                rs=seed(cfg['random_seed'],f,h,axis,g,attempt)
                labels=KMeans(n_clusters=g,n_init=5,algorithm='lloyd',random_state=rs).fit_predict(
                    profiles.contiguous().numpy()).astype('int64')
                count=len(set(labels))
                meta['groups'].append(dict(axis=axis,requested_groups=g,actual_nonempty_groups=count,
                                      seed=rs,attempt=attempt,label_hash=digest(labels)))
                if count==g:
                    break
            require(count==g,'empty groups',f,h,g)
            b[axis+str(g)]=torch.from_numpy(labels)
            for draw in (1,2):
                rng=np.random.default_rng(seed(cfg['random_seed'],f,h,axis,g,'perm',draw))
                b[f'{axis}{g}_{draw}']=torch.from_numpy(rng.permutation(labels))
            progress(len(ws),len(ws)*15)
    torch.save(b,out/'basis.pt')
    meta.update(seconds=time.perf_counter()-start,storage_bytes=(out/'basis.pt').stat().st_size,
                arrays={k:[list(v.shape),str(v.dtype)] for k,v in b.items()})
    return [meta]
