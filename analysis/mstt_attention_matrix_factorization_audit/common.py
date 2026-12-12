"""Small, deterministic objects shared by the coordinator and workers."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
FREQS = ('30min','1h','2h','day')
N = 1406
ALL = 'all_history_all_heads'
LAST = 'last_history_all_heads'
BASE = ['native','explicit_identity','zero_spatial_update','self_only','uniform_only',
        'train_mean_only','sample_column_marginal','train_column_marginal']
SV, CL, CE, NM, TK, TT, HY, KG, BG, UV, PC = FAMILIES = (
    'svd_raw','svd_clip_row','uniform_centered_svd','nmf_stochastic',
    'topk_renorm','topk_uniform_tail','svd_sparse_residual','key_group_average',
    'two_sided_group_average','shared_uv','sample_pattern_pca')
PCP = ['pcp_L','pcp_LS','pcp_L16','pcp_L16_S8','pcp_L16_S32']


def require(ok, *detail):
    if not ok:
        raise ValueError(str(detail))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      default=lambda x: str(x) if isinstance(x, Path) else x.tolist()).encode()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_bytes(encode(data)+b'\n')
    tmp.replace(path)


def digest(data):
    return hashlib.sha256(encode(data)).hexdigest()


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def production_hash(root):
    sources={str(p.relative_to(root)):sha(p) for folder in
             ['MSTT','reimplementation/common','analysis/mstt_time_decomposition']
             for p in (root/folder).rglob('*.py')}
    sources.update({p:sha(root/p) for p in ('data_root.py','task_runtime.py')})
    return digest(sources)


def seed(root, *parts):
    return int(digest([root,*parts])[:8],16)


def storage(f,r,k=0):
    """One operator, one head. Report the actual sparse int64 indices."""
    dense=4*N*N
    dynamic,fixed={
        UV:(4*(r-1)**2,8*N*(r-1)),
        PC:(4*r,dense*(12+r)),
        TK:(12*N*r,0), TT:(12*N*r+4*N,0),
        KG:(4*N*r,8*N), BG:(4*r*r,16*N),
        HY:(8*N*r+12*N*k,0), CL:(dense,0),
        CE:(8*N*(r-1),0)
    }.get(f,(8*N*r,0))
    return dict(dynamic_bytes=dynamic,fixed_bytes=fixed,one_use_bytes=dynamic+fixed,
                dense_A_bytes=dense,sparse_index_dtype='int64' if f in (TK,TT,HY) else None)


def catalog(c):
    grid = dict(zip(FAMILIES,[c['ranks'],c['ranks'],c['ranks'][1:],c['nmf'],
                              c['topk'],c['topk'],c['hybrid'],c['groups'],
                              c['groups'],c['shared'],c['modes']],strict=True))
    out = {}
    for f,values in grid.items():
        for v in values:
            r,k = v if f==HY else (v,0)
            require(0<r<N and 0<=k<N and (f!=HY or k>0),f,v)
            key = f+'_'+str(r)+(f'_{k}' if k else '')
            require(key not in out,key)
            prob = f in (CL,NM,TK,TT,KG,BG)
            bound = r if f in (SV,CE,NM,KG,BG,UV) else None
            size = {UV:(r-1)**2, PC:r, TK:N*2*r,TT:N*(2*r+1),KG:N*r,
                    BG:r*r,CL:N*N}.get(f,2*N*(r+k))*4
            out[key] = dict(family=f,requested_budget=v,order=[size if f==HY else r,r,k],
                            rank_budget=r if f in (SV,CE,CL,HY,NM,UV) else None,
                            mode_count=r if f==PC else None, algebraic_rank_bound=bound,
                            bound_valid=bound is not None,nonnegative_guarantee=prob,
                            row_stochastic_guarantee=prob,postprocess={CL:'clip_row',CE:'right_center',
                            NM:'row_scale',TK:'row_scale',TT:'uniform_tail'}.get(f,'none'),
                            supports_fast_matvec=f not in (CL,PC),legacy_pairing_bytes=size,**storage(f,r,k))
    require(len(out)==66 and set(grid)=={x['family'] for x in out.values()},'catalog')
    return out


def controls(cat, ids):
    result = set(ids).union(BASE)
    for key in ids:
        f = cat[key]['family']
        r = cat[key]['order'][1]
        if f in (UV,TK,TT,KG,BG,HY):
            result.update([key+'~random1',key+'~random2'])
        if f==UV:
            result.update([f'{CE}_{r}',key+'~constant'])
        if f in (TK,TT):
            result.update([f'{TK}_{r}',f'{TT}_{r}'])
        if f==HY:
            result.update([f'{SV}_{r}',key+'~clip'])
            for fam in [SV,TK]:
                result.add(min((i for i in cat if cat[i]['family']==fam),
                               key=lambda i:(abs(cat[i]['legacy_pairing_bytes']-cat[key]['legacy_pairing_bytes']),i)))
    return sorted(result)


def shard(w):
    return '_'.join(str(w[k]) for k in ('frequency','split','date','sampling_seed'))


def env(t):
    return dict(CUDA_VISIBLE_DEVICES='',OMP_DYNAMIC='FALSE',MKL_DYNAMIC='FALSE',
                OMP_MAX_ACTIVE_LEVELS='1',OMP_WAIT_POLICY='PASSIVE',KMP_BLOCKTIME='0',
                **{k+'_NUM_THREADS':str(t) for k in ('OMP','MKL','OPENBLAS','NUMEXPR','BLIS')})
