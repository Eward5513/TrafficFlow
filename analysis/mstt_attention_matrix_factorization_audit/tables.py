"""Lossless window exports and date-paired statistics, with compact matrix summaries."""
from collections import Counter, defaultdict
import json
import time

import numpy as np
import pandas as pd
from .common import N,ALL,LAST,BASE,SV,CE,NM,TK,TT,HY,UV,PC,KG,BG,require,write,digest
from .decisions import score,decision
from .protocol import shared_ids, SWAPS, ZERO

CHANNELS=['inflow','outflow','accumulation_start','accumulation_end']
UNIT=['frequency','split','scope','candidate_id']
META=['uid','date','sampling_seed','period','day_type']


def export(report,name,df):
    file=report/'tables'/(name+'.csv')
    file.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(file,index=False,encoding='utf8',float_format='%.10g')
    return df


def matrices(details,windows,report,root,records):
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
            'n_iter','converged','objective','fallback_count','attention_probability_valid',
            'bound_valid','row_stochastic_guarantee','nonnegative_guarantee','supports_fast_matvec']
    exchanges=[]
    exchanged={}
    for row in records:
        if row['candidate_id'].partition('~')[2] in SWAPS:
            for e in row['exchange']:
                cell=(row['uid'],e['t'],e['h'],row['candidate_id'])
                require(exchanged.setdefault(cell,e)==e,'inconsistent swap scopes',cell)
    expected=set()
    for row in records:
        if row['candidate_id']!=ZERO:
            expected.update((row['uid'],t,h,row['candidate_id'])
                            for t in row['time_indices'] for h in row['head_indices'])
    total=0
    for i,(stage,path,size,source) in enumerate(details):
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
                cell=(uid,t,h,cid)
                require(cell in expected,'unexpected or duplicate matrix',cell)
                expected.remove(cell)
                if cid.startswith('pcp_'):
                    if source=='reused_from_r1':
                        r['primal_feasible_at_tol']=r.pop('converged')
                        r['dual_iteration_residual']=r.pop('dual')
                        r['optimality_status']='PRIMAL_ONLY / OPTIMALITY_NOT_VERIFIED'
                    r['actual_index_combined_bytes']=8*N*r['rank']+12*round(r['density']*N*N)
                if 'exchange' in r:
                    entry=dict(**r['exchange'],t=t,h=h,coefficient_hash=r['coefficient_hash'])
                    require(exchanged.pop(cell)==entry,'swap JSONL mismatch',cell)
                    exchanges.append(dict(**entry,candidate_id=cid))
                w=windows[uid]
                f,split=w['frequency'],w['split']
                key=(f,split,cid,h,'last' if t==11 else 'earlier',source)
                s,c=stats[key],counts[key]
                for field in fields:
                    value=r.get(field)
                    if value is not None:
                        s[field]+=value
                        c[field]+=1
                meta=dict(uid=uid,frequency=f,split=split,head=h,t=t,candidate_id=cid,origin=source,stage=stage)
                if cid.startswith(NM):
                    nmf.append(dict(**meta,solver_version='cd'+cid.split('~cd')[1] if '~cd' in cid else 'cd300',
                        solver_eligible=bool(r['converged'] and not r['fallback_count']),**{k:r[k] for k in ['e_A','e_AV','converged','n_iter','init',
                        'objective','construct_sec','reconstruction_error','fallback_count','warnings','state']}))
                if t!=11:
                    continue
                if cid=='native':
                    native.append(dict(**meta,**{k:r.get(k) for k in fields}))
                if cid.startswith('pcp_'):
                    pcp.append(dict(**meta,**{k:r[k] for k in ['e_A','e_AV','primal_feasible_at_tol','rank',
                        'effective_rank','density','dual_iteration_residual','primal','n_iter','combined_bytes',
                        'actual_index_combined_bytes','construct_sec','optimality_status']},**r.get('certificate',{})))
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
    require(not expected and not exchanged,'missing matrix cells',len(expected))
    export(report,'donor_exchanges',pd.DataFrame(exchanges))
    require(len(native)==780*4,'native geometry',len(native))
    require(len(pcp)==96*5,'PCP')
    summary=[]
    for key,values in stats.items():
        summary.append(dict(zip(['frequency','split','candidate_id','head','history','origin'],key),
            n=counts[key]['e_A'],probability_n=counts[key]['tv'],
            **{k:v/counts[key][k] for k,v in values.items()}))
    export(report,'matrix_approximation_summary',pd.DataFrame(summary))
    export(report,'matrix_geometry',pd.DataFrame(native))
    export(report,'pcp',pd.DataFrame(pcp))
    nmf_table=export(report,'nmf_diagnostics',pd.DataFrame(nmf))
    export(report,'nmf_coverage',nmf_table.groupby(['origin','stage','frequency','candidate_id']).agg(
        solved=('uid','size'),converged=('converged','sum'),eligible=('solver_eligible','sum'),
        fallback_rows=('fallback_count','sum')).reset_index())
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


def paired(records,freeze,report,windows):
    lookup=defaultdict(list)
    baselines={(r['uid'],r['scope']):r for r in records if r['candidate_id']=='native'}
    native={uid:r for (uid,scope),r in baselines.items() if scope==LAST}
    require(len(native)==780,'native',len(native))
    win=[]
    physical=[]
    for r in records:
        key=tuple(r[k] for k in UNIT)
        lookup[key].append(r)
        row={k:r[k] for k in [*META,*UNIT,'e_A','e_AV','e_head_out','out_proj_error','negative_mass',
                    'physical_nonworsening','attention_probability_valid','nonconverged','fallbacks',
                    'snapshot_mean','snapshot_zero_fraction','inflow_zero_fraction','inflow_mean','observed_inflow_mean',
                    'matrix_origin','time_indices','head_indices','replacement_count','scope_version','context_error',
                    'solver_status','solver_required','reused_solver_cells','rank_bound_valid','structured']}
        row.update(r['inflow_snapshot_counts'])
        for label,d in r['strata'].items():
            row[label+'_roads']=d['n']
            for side in ('raw','final'):
                errors=r[side+'_strata'][label]['mae']
                row[side+'_'+label+'_inflow']=errors[0] if errors else None
        row.update(numerical_valid=r['numerical_valid'],solver_eligible=r['solver_eligible'],
                   cached_context_cells=r['cached_context_cells'],replay_check=r.get('replay_check'))
        row.update(inflow=r['final']['mae'][0],native=native[r['uid']]['final']['mae'][0])
        win.append(row)
        for side in ['raw','final']:
            a=r[side]
            data=dict(zip(UNIT,key),side=side,uid=r['uid'],date=r['date'],physical_nonworsening=r['physical_nonworsening'])
            base=native[r['uid']][side]
            for measure in ['negative_count','negative_amount','below_count','below_amount']:
                data.update({'change_'+measure+'_'+ch:x-y for ch,x,y in zip(CHANNELS,a[measure],base[measure])})
            data['change_conservation']=a['conservation']-base['conservation']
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
    daily_phys=full.groupby(UNIT+['date','side'])
    diff=[k for k in full if k.startswith('change_')]
    export(report,'physical_by_date',daily_phys.mean(numeric_only=True).join(
        daily_phys[diff].max().add_prefix('max_')).reset_index())
    export(report,'scope_audit',df.groupby(UNIT+['scope_version','replacement_count']).size().reset_index(name='rows'))
    export(report,'intervention_windows',df)
    bydate=[]
    strata=[]
    decisions=[]
    for key,group in sorted(lookup.items()):
        f,split,scope,cid=key
        meta=dict(zip(UNIT,key))
        paired_native={r['uid']:baselines[r['uid'],scope if scope in (LAST,ALL) else ALL] for r in group}
        registered=(split=='test' and cid in freeze['matched'][f]) or (
            split=='validation' and cid in freeze['validation_registered'][f])
        population={uid:w for uid,w in windows.items() if w['frequency']==f and w['split']==split}
        if not registered or scope not in (ALL,LAST):
            # Auxiliary scopes can have smaller planned coverage, already verified cell by cell.
            population={r['uid']:windows[r['uid']] for r in group}
        result=score(group,paired_native,freeze['config'],population)
        if split=='validation' and scope in (ALL,LAST) and cid in freeze['validation_registered'][f]:
            saved=freeze['five_seed' if scope==ALL else 'last_five_seed'][f][cid]
            require(digest(result)==digest(saved), 'frozen scores do not reconcile', key)
        daily=result['all']['dates']
        for date,details in daily.items():
            other=[v['fraction'] for d,v in daily.items() if d!=date and v['fraction'] is not None]
            bydate.append(dict(**meta,date=date,**details,leave_out_fraction=np.mean(other) if other else None))
        period_delta=[]
        for side in ('raw','final'):
            for kind in [*group[0]['strata'],'morning','offpeak','evening','rest','work']:
                days=defaultdict(list)
                weights=[]
                empty=0
                for r in group:
                    base=native[r['uid']]
                    if kind in r['strata']:
                        cur,ref=(v[side+'_strata'][kind] for v in (r,base))
                        require(cur['n']==ref['n'],'stratum denominator',key,kind)
                        n,x,y=cur['n'],cur['mae'],ref['mae']
                        if not n:
                            empty+=1
                            continue
                    elif kind==r['period'] or kind==('rest' if r['day_type'] else 'work'):
                        n,x,y=1406,r[side]['mae'],base[side]['mae']
                    else:
                        continue
                    days[r['date']].append([x,y])
                    weights.append((n,x,y))
                count=sum(v[0] for v in weights)
                item=dict(**meta,side=side,stratum=kind,roads=count,dates=len(days),empty_windows=empty,
                          supported_windows=len(weights),coverage_complete=bool(count and not empty))
                if count:
                    values=np.array([np.mean(v,axis=0) for v in days.values()])
                    cand,base=values.mean(0)
                    pooled=np.average([v[1:] for v in weights],axis=0,weights=[v[0] for v in weights])
                    item.update(zip(CHANNELS,cand))
                    item.update({'pooled_'+k:v for k,v in zip(CHANNELS,pooled[0])})
                    item.update(native=base[0],pooled_native=pooled[1,0])
                    if not empty and np.all(values[:,1,0]>freeze['config']['zero']):
                        item['fraction']=np.mean(values[:,0,0]/values[:,1,0]-1)
                        if side=='final' and kind in ['morning','offpeak','evening']:
                            period_delta.append(item['fraction'])
                item['reason']='NO_SUPPORT' if not count else 'EMPTY_WINDOWS' if empty else (
                    'ZERO_NATIVE' if 'fraction' not in item else '')
                strata.append(item)
        stats=result['all']
        is_primary=cid in freeze['primary'][f]
        frozen=cid in freeze['matched'][f]
        formal=is_primary and frozen and split=='test' and scope==ALL
        control=cid in BASE or (frozen and not is_primary) or '~' in cid
        validation=freeze['five_seed'][f].get(cid) if formal else None
        ruling=decision(result,validation,formal,control)
        if not formal:
            reasons=result['eligibility_reasons']+result['accuracy_reasons']
            reasons+=[k for k in ('attention_probability_valid','physical_nonworsening','rank_bound_valid',
                                   'structured') if result[k] is False]
            if result['fallback_count']:
                reasons.append('FALLBACK')
            ruling['reasons']='|'.join(reasons)
        flags=['coverage_complete','accuracy_pass','physical_nonworsening','numerical_valid',
               'attention_probability_valid','rank_bound_valid','solver_eligible','solver_status','fallback_count',
               'nonconverged','solver_required','reused_solver_cells','eligible','structured','legacy_inflow_zero_pass','e_AV']
        decisions.append(dict(**meta,primary=is_primary,frozen=frozen,windows=len(group),
              prespecified_mechanism_reference=cid in freeze['prespecified_mechanism_reference'],
              n_dates=len(daily),mae=stats['mae'],native=stats['native'],delta_ratio_fraction=stats['ratio'],
              date_equal_relative_delta=stats['delta'],worst_date_fraction=stats['worst'],
              worst_period_fraction=max(period_delta,default=None),
              high_fraction=result['high']['delta'],snapshot_zero_fraction_delta=result['snapshot_zero']['delta'],
              snapshot_zero_roads=result['snapshot_zero']['roads'],high_roads=result['high']['roads'],
              legacy_inflow_zero_delta=result['obs_inflow_zero']['delta'],
              e_A=np.mean([r['e_A'] for r in group]) if group[0]['e_A'] is not None else None,
              out_proj=np.mean([r['out_proj_error'] for r in group]),
              **{k:result[k] for k in flags},**ruling))
    export(report,'eligibility_stages',pd.DataFrame(freeze['decision_log']))
    dec=export(report,'selection_decisions',pd.DataFrame(decisions))
    export(report,'intervention_by_date',pd.DataFrame(bydate))
    export(report,'intervention_by_stratum',pd.DataFrame(strata))
    export(report,'coverage_and_failures',dec[UNIT+['windows','coverage_complete','accuracy_pass',
               'nonconverged','solver_eligible','physical_nonworsening','attention_probability_valid','status','reasons']])
    return df,dec


def mechanisms(df,dec,freeze,coef,report):
    meta=df.drop_duplicates('uid').set_index('uid')
    coef=coef.join(meta[['inflow_mean','snapshot_zero_fraction','period','snapshot_mean','inflow_zero_fraction']],on='uid')
    coef['hour']=coef.period.map({'morning':8,'offpeak':13,'evening':18})
    rows=[]
    for key,group in coef.groupby(['frequency','split','candidate_id','head']):
        m=int(key[2].split('_')[-1])
        for j in range(m):
            x=group['alpha'+str(j)]
            rows.append(dict(frequency=key[0],split=key[1],candidate_id=key[2],head=key[3],
                mode_count=m,mode=j,explained=group.explained.mean(),**{
                'corr_'+k:x.corr(group[k]) for k in ['inflow_mean','snapshot_zero_fraction','hour','snapshot_mean','inflow_zero_fraction']}))
    export(report,'pattern_coefficients',pd.DataFrame(rows))
    swaps=[]
    gaps=[]
    pairs=[]
    sensitivity=[]
    for (f,split),data in df.groupby(['frequency','split']):
        for scope in (ALL,LAST):
            subset=data[data.scope==scope]
            byid={k:g.set_index('uid') for k,g in subset.groupby('candidate_id')}
            for k,g in byid.items():
                if not k.startswith(UV+'_') or '~' in k:
                    continue
                rank=k.split('_')[-1]
                for other in [SV+'_'+rank,CE+'_'+rank,k+'~constant',k+'~random1',k+'~random2']:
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
            fixed=freeze['prespecified_mechanism_reference']
            comparisons={(k,'native') for k in fixed if k!='native'}
            for k in freeze['matched'][f]:
                if k not in freeze['parameters']:
                    continue
                family=freeze['parameters'][k]['family']
                if family in (KG,BG,UV,TK,TT,HY) and k+'~random1' in freeze['matched'][f]:
                    comparisons.update((k,k+'~random'+i) for i in '12')
                if family==UV:
                    comparisons.update([(k,k+'~constant'),(k,CE+'_'+k.split('_')[-1])])
                if family==PC:
                    comparisons.add((k,'train_mean_only'))
                for control in freeze['legacy_pairings'][f].get(k,[]):
                    if control!=k and control not in BASE:
                        comparisons.add((k,control))
            for k,other in sorted(comparisons):
                a,b=byid[k],byid[other]
                require(a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index),
                        'unpaired registered comparison',f,split,scope,k,other)
                b=b.loc[a.index]
                pairs.append(dict(frequency=f,split=split,scope=scope,candidate_id=k,control=other,
                                  windows=len(a),mae=a.inflow.mean(),control_mae=b.inflow.mean(),
                                  mae_gap=(a.inflow-b.inflow).mean(),e_A=a.e_A.mean(),e_AV=a.e_AV.mean(),
                                  control_A=b.e_A.mean(),control_AV=b.e_AV.mean()))
            for k in shared_ids(freeze['parameters'],freeze['matched'][f]):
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
                     fraction=(byday.inflow/byday.native-1).mean() if (byday.native>freeze['config']['zero']).all() else None,e_AV=g.e_AV.mean()))
    export(report,'matched_pairs',pd.DataFrame(pairs))
    export(report,'shared_subspace_gaps',pd.DataFrame(gaps))
    return (export(report,'coefficient_swap_deltas',pd.DataFrame(swaps)),
            export(report,'head_history_sensitivity',pd.DataFrame(sensitivity,columns=['frequency','split','candidate_id','scope','windows','fraction','e_AV'])))
