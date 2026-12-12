"""Paired validation and reporting share exactly the same denominators and gates."""
from collections import defaultdict
import math
from statistics import mean

from .common import FAMILIES, FREQS, NM, require
from .protocol import check_cell

LABELS = ('all', 'high', 'snapshot_zero', 'obs_inflow_zero')


def paired_stratum(rows, native, label, cfg, side='final'):
    bydate = defaultdict(list)
    for r in rows:
        base = native[r['uid']]
        if label == 'all':
            n, x, y = 1406, r[side]['mae'][0], base[side]['mae'][0]
        else:
            a,b = (item[side+'_strata'][label] for item in (r,base))
            require(a['n']==b['n'], 'stratum support mismatch', r['uid'], label)
            n = a['n']
            x,y = (a['mae'][0], b['mae'][0]) if n else (None,None)
        require(n==0 or (math.isfinite(x) and math.isfinite(y)), 'invalid denominator', label)
        bydate[r['date']].append((x,y,n))
    dates = {}
    for date, pairs in sorted(bydate.items()):
        supported = [(x,y,n) for x,y,n in pairs if n]
        count = sum(n for _,_,n in supported)
        def average(i, weighted=False):
            if not count:
                return None
            if weighted:
                return sum(v[i]*v[2] for v in supported)/count
            return mean(v[i] for v in supported)
        a,b = average(0),average(1)
        complete = len(supported)==len(pairs)
        reason = ('EMPTY_STRATUM_WINDOW' if not complete else
                  'ZERO_NATIVE' if b<=cfg['zero'] else None)
        dates[date] = dict(mae=a,native=b,absolute_delta=a-b if count else None,roads=count,
            pooled_mae=average(0,True),pooled_native=average(1,True),windows=len(pairs),
            supported_windows=len(supported),complete=complete,reason=reason,
            fraction=(a-b)/b if not reason else None)
    good = [v for v in dates.values() if v['fraction'] is not None]
    available = [v for v in dates.values() if v['roads']]
    count = sum(v['roads'] for v in available)
    def summary(key):
        return mean(v[key] for v in available) if count else None
    avg,base = summary('mae'),summary('native')
    complete = len(good)==len(dates) and bool(good)
    return dict(dates=dates,n_dates=len(dates),supported_dates=len(good),roads=count,
        complete=complete,reasons=sorted({v['reason'] for v in dates.values() if v['reason']}),
        mae=avg,native=base,pooled_mae=sum(v['pooled_mae']*v['roads'] for v in available)/count if count else None,
        pooled_native=sum(v['pooled_native']*v['roads'] for v in available)/count if count else None,
        ratio=(avg-base)/base if complete and base>cfg['zero'] else None,
        delta=mean(v['fraction'] for v in good) if complete else None,
        worst=max((v['fraction'] for v in good),default=None))


def score(rows, native, cfg, expected):
    """Expected is an independently enumerated UID -> window mapping."""
    require(rows and len(rows)==len(expected) and {r['uid'] for r in rows}==set(expected),
            'missing, unexpected or duplicate paired windows')
    require(len({(r['scope'],r['candidate_id']) for r in rows})==1,'mixed comparison')
    for r in rows:
        uid=r['uid']
        check_cell(r,expected[uid])
        check_cell(native[uid],expected[uid])
        require(native[uid]['candidate_id']=='native','bad baseline',uid)
    result={label:paired_stratum(rows,native,label,cfg) for label in LABELS}
    main=result['all']
    a,b,c=cfg['accuracy']
    invalid=[]
    for label in LABELS[:3]:
        invalid.extend(f'{label}/{reason}' for reason in result[label]['reasons'])
    defined=not invalid and all(result[k]['complete'] for k in LABELS[:3])
    numeric=all(r['numerical_valid'] and native[r['uid']]['numerical_valid'] for r in rows)
    nmf=rows[0]['candidate_id'].startswith(NM+'_')
    solver=all(r['solver_eligible'] for r in rows)
    failures=sum(r['nonconverged'] for r in rows)
    fallbacks=sum(r['fallbacks'] for r in rows)
    if not numeric:
        invalid.append('NUMERICAL_INVALID')
    if nmf and failures:
        invalid.append('SOLVER_UNCONVERGED_DIAGNOSTIC')
    if nmf and fallbacks:
        invalid.append('NMF_ZERO_ROW_FALLBACK')
    accuracy_reasons=[]
    for label,stat,limit in [('all','delta',a),('all','worst',b),('high','delta',c),
                             ('snapshot_zero','delta',c)]:
        value=result[label][stat]
        if value is None or value>limit:
            accuracy_reasons.append(f'{label}/{stat}/'+('UNDEFINED' if value is None else 'ABOVE_LIMIT'))
    legacy=result['obs_inflow_zero']['delta']
    def joint(key):
        values=[r[key] for r in rows]
        return None if any(v is None for v in values) else all(values)
    result.update(coverage_complete=True,numerical_valid=numeric,defined=defined,
        solver_eligible=solver,solver_status=('ELIGIBLE' if solver else 'SOLVER_LIMITED') if nmf else 'NOT_APPLICABLE',
        eligible=defined and numeric and solver,eligibility_reasons=invalid,accuracy_reasons=accuracy_reasons,
        accuracy_pass=defined and not accuracy_reasons,legacy_inflow_zero_pass=legacy<=c if legacy is not None else None,
        physical_nonworsening=joint('physical_nonworsening'),attention_probability_valid=joint('attention_probability_valid'),
        rank_bound_valid=joint('rank_bound_valid'),structured=joint('structured'),
        fallback_count=fallbacks,nonconverged=failures,windows=len(rows),
        solver_required=sum(r['solver_required'] for r in rows),
        reused_solver_cells=sum(r['reused_solver_cells'] for r in rows),
        e_AV=mean(r['e_AV'] for r in rows) if rows[0]['e_AV'] is not None else None)
    return result


def choose(cat, scores, phase):
    selection={f:[] for f in FREQS}
    decisions=[]
    for f,table in scores.items():
        for family in FAMILIES:
            grid=sorted((k for k in cat if cat[k]['family']==family),key=lambda i:(cat[i]['order'],i))
            tested=[k for k in grid if k in table]
            ids=[k for k in tested if table[k]['eligible']]
            passes=[i for i in ids if table[i]['accuracy_pass']]
            take=[]
            if phase=='expand':
                # An ineligible discovery result cannot re-enter via expansion.
                if not passes:
                    take=[i for i in grid if i not in tested]
            elif ids:
                best=min(ids,key=lambda i:table[i]['all']['mae'])
                if phase=='discovery':
                    cheap=[i for i in ids if table[i]['all']['delta']<=.01 and table[i]['e_AV']<=.05]
                    take=[best,cheap[0] if cheap else min(ids,key=lambda i:table[i]['e_AV']),ids[-1]]
                elif phase=='depth':
                    take=[best]+passes[:1]
                elif phase=='mechanism':
                    take=[best]
                else:
                    raise ValueError(phase)
            take=list(dict.fromkeys(take))
            selection[f].extend(take)
            decisions.append(dict(frequency=f,phase=phase,family=family,grid=grid,eligible=ids,
                tested=tested,not_run=[k for k in grid if k not in tested],chosen=take,
                rejected={k:table[k]['eligibility_reasons'] for k in tested if k not in ids},
                status='ELIGIBLE' if ids else 'NO_ELIGIBLE_CANDIDATE'))
    return selection,decisions


def decision(test, validation, formal, control):
    """Both entries must be for the same (frequency, candidate, all-history scope)."""
    reasons=[]
    valid=bool(formal and validation)
    accurate=physical=probability=rank=structured=no_fallback=True
    for side,s in [('validation',validation),('test',test)]:
        if s is None:
            valid=False
            reasons.append(side+'/NOT_REGISTERED')
            continue
        reasons.extend(side+'/'+v for v in s['eligibility_reasons']+s['accuracy_reasons'])
        valid &= s['coverage_complete'] and s['eligible']
        accurate &= s['accuracy_pass']
        physical &= bool(s['physical_nonworsening'])
        probability &= bool(s['attention_probability_valid'])
        rank &= bool(s['rank_bound_valid'])
        structured &= bool(s['structured'])
        no_fallback &= s['fallback_count']==0
        for field in ('coverage_complete','numerical_valid','solver_eligible','attention_probability_valid',
                      'physical_nonworsening','rank_bound_valid','structured'):
            if not s[field]:
                reasons.append(side+'/'+field)
        if s['fallback_count']:
            reasons.append(side+'/FALLBACK')
    accuracy=bool(valid and accurate and not control)
    strict=accuracy and physical and probability and no_fallback
    status=('CONTROL' if control else 'EXPLORATORY' if not formal else 'INCONCLUSIVE' if not valid
            else 'STRICT_SUPPORTED' if strict else 'ACCURACY_ONLY_PASS' if accuracy else 'NOT_SUPPORTED')
    return dict(status=status,accuracy_supported=accuracy,strict_supported=strict,
                strict_low_rank_supported=strict and rank and structured,reasons='|'.join(reasons))
