"""Lossless window exports and date-paired statistics, with compact matrix summaries."""
from collections import Counter, defaultdict
import json
import time

import numpy as np
import pandas as pd
from .common import ALL,LAST,BASE,SV,CE,NM,TK,TT,HY,UV,PC,KG,BG,FREQS,require,write
from .selection import score

CHANNELS=['inflow','outflow','accumulation_start','accumulation_end']
UNIT=['frequency','split','scope','candidate_id']
META=['uid','date','sampling_seed','period','day_type']


def export(report,name,df):
    file=report/'tables'/(name+'.csv')
    file.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(file,index=False,encoding='utf8',float_format='%.10g')
    return df


def matrices(details,windows,report,root):
    stats=defaultdict(Counter)
    counts=defaultdict(Counter)
    native=[]
    pcp=[]
    coefficients=[]
    nmf=[]
    graph=[]
    gaps=[]
    fields=['e_A','e_AV','e_head_out','entropy','tv','keys50','keys80','keys90','keys95','keys99',
            'negative_mass','negative_fraction','diagonal_mass','construct_sec','dense_sec',
            'mass8','mass16','mass32','mass64','mass128','mass256','row_sum_max','retained_mass',
            'n_iter','converged','objective','fallback_count','attention_probability_valid']
    total=0
    for i,(stage,path,size) in enumerate(details):
        if i%30==0:
            write(root/'status.json',dict(stage='matrix summaries',completed=i,total=len(details),
                                        last_heartbeat=time.time(),status='running'))
        pairs=set()
        with path.open() as file:
            for line in file:
                r=json.loads(line)
                uid,t,h,cid=(r[k] for k in ['uid','t','h','candidate_id'])
                require((t,h,cid) not in pairs and uid==path.stem,'matrix key',path,t,h,cid)
                pairs.add((t,h,cid))
                w=windows[uid]
                f,split=w['frequency'],w['split']
                key=(f,split,cid,h,'last' if t==11 else 'earlier')
                s,c=stats[key],counts[key]
                for field in fields:
                    value=r.get(field)
                    if value is not None:
                        s[field]+=value
                        c[field]+=1
                if t!=11:
                    continue
                meta=dict(uid=uid,frequency=f,split=split,head=h,candidate_id=cid)
                if cid=='native':
                    native.append(dict(**meta,**{k:r.get(k) for k in fields}))
                if cid.startswith('pcp_'):
                    pcp.append(dict(**meta,**{k:r[k] for k in ['e_A','e_AV','converged','rank',
                        'effective_rank','density','dual','primal','n_iter','combined_bytes','construct_sec']}))
                if cid.startswith(NM) and stage in ('robust','discovery'):
                    nmf.append(dict(**meta,**{k:r[k] for k in ['e_A','e_AV','converged','n_iter','init',
                                       'objective','construct_sec','reconstruction_error','fallback_count']}))
                if 'alpha' in r and '~' not in cid:
                    coefficients.append(dict(**meta,explained=r['explained_current'],
                                    **{'alpha'+str(i):v for i,v in enumerate(r['alpha'])}))
                if 'angles' in r:
                    gaps.append(dict(**meta,left=r['angles'][0]['projection_frobenius'],
                                right=r['angles'][1]['projection_frobenius']))
                if 'topology' in r:
                    graph.append(dict(**meta,**dict(zip(['self','downstream','upstream','two_hop','other'],r['topology']))))
        require(len(pairs)==size,path,'matrix count',len(pairs),size)
        total+=size
    require(len(native)==780*4,'native geometry',len(native))
    require(len(pcp)==96*5,'PCP')
    summary=[]
    for key,values in stats.items():
        summary.append(dict(zip(['frequency','split','candidate_id','head','history'],key),
            n=counts[key]['e_A'],probability_n=counts[key]['tv'],
            **{k:v/counts[key][k] for k,v in values.items()}))
    export(report,'matrix_approximation_summary',pd.DataFrame(summary))
    export(report,'matrix_geometry',pd.DataFrame(native))
    export(report,'pcp',pd.DataFrame(pcp))
    export(report,'nmf_diagnostics',pd.DataFrame(nmf))
    export(report,'principal_distances',pd.DataFrame(gaps).groupby(
                ['frequency','split','candidate_id','head']).mean(numeric_only=True).reset_index())
    export(report,'residual_support',pd.DataFrame(graph).groupby(
                ['frequency','split','candidate_id','head']).sum(numeric_only=True).reset_index())
    return total,pd.DataFrame(coefficients)


def spectra(rows,windows,report):
    result=[]
    for stage in ['spectral_anchors','validation_geometry','test_geometry']:
        for row in rows[stage]:
            w=windows[row['uid']]
            rec={k:v for k,v in row.items() if k not in ('sigma','cumulative','trials')}
            rec.update(frequency=w['frequency'],split=w['split'],anchor=stage=='spectral_anchors')
            rec.update({'energy'+str(k):row['cumulative'][k-1] for k in [1,2,4,8,16,32,64,128]})
            result.append(rec)
    return export(report,'spectrum_summary',pd.DataFrame(result))


def paired(records,freeze,report):
    lookup=defaultdict(list)
    native={r['uid']:r for r in records if r['candidate_id']=='native'}
    require(len(native)==780,'native',len(native))
    win=[]
    physical=[]
    for r in records:
        key=tuple(r[k] for k in UNIT)
        lookup[key].append(r)
        row={k:r[k] for k in [*META,*UNIT,'e_A','e_AV','e_head_out','out_proj_error','negative_mass',
                    'physical_nonworsening','attention_probability_valid','nonconverged','fallbacks',
                    'empty_fraction','inflow_mean','observed_mean']}
        row.update(inflow=r['final']['mae'][0],native=native[r['uid']]['final']['mae'][0])
        win.append(row)
        for side in ['raw','final']:
            a=r[side]
            data=dict(zip(UNIT,key),side=side,uid=r['uid'],physical_nonworsening=r['physical_nonworsening'])
            for k,v in a.items():
                if isinstance(v,list):
                    data.update({k+'_'+ch:x for ch,x in zip(CHANNELS,v)})
                else:
                    data[k]=v
            for k in ['correction','projection_delta']:
                data.update({k+'_'+ch:x for ch,x in zip(CHANNELS,r[k])})
            physical.append(data)
    df=pd.DataFrame(win)
    full=pd.DataFrame(physical)
    export(report,'native_metrics',full[full.candidate_id=='native'])
    export(report,'physical_checks',full.groupby(UNIT+['side']).mean(numeric_only=True).reset_index())
    export(report,'intervention_windows',df)
    bydate=[]
    strata=[]
    decisions=[]
    for key,group in sorted(lookup.items()):
        f,split,scope,cid=key
        meta=dict(zip(UNIT,key))
        result=score(group,native,freeze['config'])
        daily=result['all']['dates']
        for date,details in daily.items():
            other=[v['fraction'] for d,v in daily.items() if d!=date and v['fraction'] is not None]
            bydate.append(dict(**meta,date=date,**details,leave_out_fraction=np.mean(other) if other else None))
        period_delta=[]
        for kind in [*group[0]['strata'],'morning','offpeak','evening','rest','work']:
            def data(r):
                if kind in r['strata']:
                    a=r['strata'][kind]
                    return a['n'],a['mae']
                if kind==r['period'] or kind==('rest' if r['day_type'] else 'work'):
                    return 1406,r['final']['mae']
                return 0,None
            days=defaultdict(list)
            count=0
            for r in group:
                n,x=data(r)
                if n:
                    days[r['date']].append([x,data(native[r['uid']])[1]])
                    count+=n
            item=dict(**meta,stratum=kind,roads=count,dates=len(days))
            if count:
                values=np.array([np.mean(v,axis=0) for v in days.values()])
                cand,base=values.mean(0)
                item.update({k:v for k,v in zip(CHANNELS,cand)},native=base[0])
                if np.all(values[:,1,0]>freeze['config']['zero']):
                    item['fraction']=np.mean(values[:,0,0]/values[:,1,0]-1)
                    if kind in ['morning','offpeak','evening']:
                        period_delta.append(item['fraction'])
            strata.append(item)
        stats=result['all']
        is_primary=cid in freeze['primary'][f]
        frozen=cid in freeze['matched'][f]
        ok=result['accuracy_pass']
        decisions.append(dict(**meta,primary=is_primary,frozen=frozen,windows=len(group),
              n_dates=len(daily),mae=stats['mae'],native=stats['native'],delta_ratio_fraction=stats['ratio'],
              date_equal_relative_delta=stats['delta'],worst_date_fraction=stats['worst'],
              worst_period_fraction=max(period_delta,default=None),
              high_fraction=result['high']['delta'],unobserved_fraction=result['unobserved']['delta'],
              coverage_complete=True,accuracy_pass=ok,physical_nonworsening=result['physical_nonworsening'],
              numerical_valid=result['numerical_valid'],attention_probability_valid=result['attention_probability_valid'],
              nonconverged=result['nonconverged'],e_AV=result['e_AV'],
              e_A=np.mean([r['e_A'] for r in group]) if group[0]['e_A'] is not None else None,
              out_proj=np.mean([r['out_proj_error'] for r in group]),
              status='INCONCLUSIVE' if (not result['defined'] or result['nonconverged'] or not frozen
                      or split!='test' or scope!=ALL) else ('SUPPORTED' if ok and
                      freeze['five_seed'][f][cid]['accuracy_pass'] else 'NOT_SUPPORTED')))
    dec=export(report,'selection_decisions',pd.DataFrame(decisions))
    export(report,'intervention_by_date',pd.DataFrame(bydate))
    export(report,'intervention_by_stratum',pd.DataFrame(strata))
    export(report,'coverage_and_failures',dec[UNIT+['windows','coverage_complete','accuracy_pass',
               'nonconverged','physical_nonworsening','status']])
    return df,dec


def mechanisms(df,dec,freeze,coef,report):
    meta=df.drop_duplicates('uid').set_index('uid')
    coef=coef.join(meta[['inflow_mean','empty_fraction','period','observed_mean']],on='uid')
    coef['hour']=coef.period.map({'morning':8,'offpeak':13,'evening':18})
    rows=[]
    for key,group in coef.groupby(['frequency','split','candidate_id','head']):
        m=int(key[2].split('_')[-1])
        for j in range(m):
            x=group['alpha'+str(j)]
            rows.append(dict(frequency=key[0],split=key[1],candidate_id=key[2],head=key[3],
                mode_count=m,mode=j,explained=group.explained.mean(),**{
                'corr_'+k:x.corr(group[k]) for k in ['inflow_mean','empty_fraction','hour','observed_mean']}))
    export(report,'pattern_coefficients',pd.DataFrame(rows))
    swaps=[]
    gaps=[]
    sensitivity=[]
    for (f,split),data in df.groupby(['frequency','split']):
        for scope in (ALL,LAST):
            subset=data[data.scope==scope]
            byid={k:g.set_index('uid') for k,g in subset.groupby('candidate_id')}
            for k,g in byid.items():
                if not k.startswith(UV+'_') or '~' in k:
                    continue
                rank=k.split('_')[-1]
                for other in [CE+'_'+rank,k+'~random1',k+'~random2']:
                    if other not in byid:
                        continue
                    match=g.index.intersection(byid[other].index)
                    if len(match):
                        a,b=g.loc[match],byid[other].loc[match]
                        gaps.append(dict(frequency=f,split=split,scope=scope,candidate_id=k,control=other,
                            windows=len(match),e_AV=a.e_AV.mean(),control_AV=b.e_AV.mean(),
                            e_A=a.e_A.mean(),control_A=b.e_A.mean(),mae_gap=(a.inflow-b.inflow).mean()))
            if split=='train':
                continue
            for k in freeze['primary'][f]:
                if freeze['parameters'][k]['family'] not in [UV,PC]:
                    continue
                base=byid[k]
                for variant in ('constant','same_day_cross_period','same_period_cross_day'):
                    other='train_mean_only' if k.startswith(PC) and variant=='constant' else k+'~'+variant
                    donor=byid[other]
                    match=base[base.sampling_seed==42].index
                    require(set(match)<=set(donor.index),'donor coverage',k,variant)
                    a,b=base.loc[match],donor.loc[match]
                    for day,daydata in a.groupby('date'):
                        swaps.append(dict(frequency=f,split=split,scope=scope,candidate_id=k,variant=variant,
                            date=day,windows=len(daydata),own_native=(daydata.inflow-daydata.native).mean(),
                            swap_own=(b.loc[daydata.index].inflow-daydata.inflow).mean(),
                            swap_av=(b.loc[daydata.index].e_AV-daydata.e_AV).mean()))
        if split=='train':
            continue
        for k in freeze['representatives'][f]:
            for scope,g in data[(data.sampling_seed==42)&(data.candidate_id==k)].groupby('scope'):
                byday=g.groupby('date')[['inflow','native']].mean()
                sensitivity.append(dict(frequency=f,split=split,candidate_id=k,scope=scope,windows=len(g),
                     fraction=(byday.inflow/byday.native-1).mean(),e_AV=g.e_AV.mean()))
    export(report,'shared_subspace_gaps',pd.DataFrame(gaps))
    return (export(report,'coefficient_swap_deltas',pd.DataFrame(swaps)),
            export(report,'head_history_sensitivity',pd.DataFrame(sensitivity)))
