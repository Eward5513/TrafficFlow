"""R2 contracts. Only the scoring and intervention semantics migrate."""
import re
from collections import defaultdict

from .common import (ALL, LAST, SV, CE, UV, KG, BG, PC, NM, PCP,
                     controls, require)

R1 = 'cpu2-e-attention-matrix-factorization-20261212'
R2 = R1 + '-r2'
IMPLEMENTATION = '58bf711eb6e9413ca555783b942a1430db174693'
SNAPSHOT = '3403a36a3dafef7e13cb268a3142b39d5c1894e1'
VERSIONS = dict(capture=1, basis=1, spectrum=1, matrix_operator=1, suffix_replay=2,
                scope=2, score=2, selection=2, report=2, cost=2, pcp_certificate=1)
SCHEMA = 2
ZERO = 'zero_spatial_update'
SWAPS = ('same_day_cross_period', 'same_period_cross_day')
LOCALIZATION = [f'all_history_single_head/{h}' for h in range(4)] + [
    f'single_history_all_heads/{t}' for t in (0, 5)]
REPLAY_STAGES = ('train_shared', 'robust', 'discovery')
LEGACY_COUNTS = dict(identity_qc=8, train_validation_capture=152, bases=16,
                     spectral_anchors=16, validation_geometry=320,
                     train_shared=80, robust=8, discovery=16)
MIGRATION = dict(
    scope_version=VERSIONS['scope'], solver_policy='all required NMF cells converged, no fallback',
    support_policy='paired accuracy and strict separately, no missing strata',
    strata='train_fit inflow tertiles. Target speed_observation_count zero gates accuracy. '
           'Target inflow zero is legacy sensitivity only',
    legacy_zero='legacy_mislabeled_all12 excluded. Replace scoped pre-out_proj context',
    replay_tolerance=dict(atol=1e-5, rtol=1e-4),
    pcp_certificate=dict(relative_gap=1e-3, tolerance=1e-9, denominator_floor=1e-12),
    reference_policy='fixed ranks 8,16,32 and groups 8. Mechanism only unless independently selected',
    matching='legacy int32 pairing retained. Report actual int64 storage separately',
)


def diagnostic_ids(cat, cfg):
    limit=cfg.get('nmf_diagnostic_max_iter')
    return [f'{k}~cd{limit}' for k in sorted(cat) if cat[k]['family']==NM] if limit else []


def scope_indices(scope):
    times, heads = list(range(12)), list(range(4))
    if scope == LAST:
        return [11], heads
    if scope == ALL:
        return times, heads
    if re.fullmatch(r'all_history_single_head/[0-3]', scope):
        return times, [int(scope.split('/')[1])]
    if re.fullmatch(r'single_history_all_heads/(?:[0-9]|1[01])', scope):
        return [int(scope.split('/')[1])], heads
    raise ValueError(f'Unknown or out-of-range intervention scope {scope!r}')


def scope_record(cid, scope):
    times, heads = scope_indices(scope)
    return dict(time_indices=times, head_indices=heads, scope_version=VERSIONS['scope'],
                replacement_count=0 if cid == 'native' else len(times)*len(heads))


def references(cat):
    fixed = [f'{family}_{rank}' for rank in (8, 16, 32) for family in (SV, CE, UV)]
    return controls(cat, fixed + [KG+'_8', BG+'_8'])


def matched(cat, primary):
    return sorted(set(controls(cat, primary)).union(references(cat)))


def shared_ids(cat, ids):
    return [k for k in ids if k in cat and cat[k]['family'] in (UV, PC)]


def legacy_candidates(cat, stage, split):
    if stage == 'train_shared':
        return controls(cat, [k for k in cat if cat[k]['family'] in (UV, PC, CE)])
    if stage == 'robust':
        return sorted(PCP + ([k+s for k in cat if cat[k]['family'] == NM
                             for s in ('', '~restart1', '~restart2')] if split == 'train' else []))
    require(stage == 'discovery', stage)
    return controls(cat, cat)


def donor_plan(windows, pairs):
    """Reconstruct the declared pairing independently of the saved pairs."""
    by_key = {(w['frequency'], w['split'], w['date'], w['period']): w
              for w in windows if w['sampling_seed'] == 42}
    require(len(by_key) == sum(w['sampling_seed'] == 42 for w in windows), 'duplicate donor keys')
    dates = defaultdict(set)
    for f, split, d, _ in by_key:
        dates[f, split].add(d)
    result = defaultdict(dict)
    for pair in pairs:
        w, donor, mode = pair['recipient'], pair['donor'], pair['direction']
        f, split, day, period = (w[k] for k in ('frequency', 'split', 'date', 'period'))
        require(mode in SWAPS and w == by_key[f, split, day, period] and
                pair['basis_id'] == f+'/heads_0_1_2_3/train_0_5_11', 'invalid recipient', pair)
        if mode == SWAPS[0]:
            period = 'evening' if period != 'evening' else 'morning'
        else:
            ds = sorted(dates[f, split])
            day = ds[(ds.index(day)+1) % len(ds)]
        require(donor == by_key[f, split, day, period] and donor['uid'] != w['uid']
                and mode not in result[w['uid']], 'invalid donor', pair)
        result[w['uid']][mode] = donor
    require(all(set(result[w['uid']]) == set(SWAPS) for w in by_key.values()), 'MISSING_DONOR')
    return dict(result)


def check_cell(row, w):
    fields = ('uid', 'frequency', 'split', 'date', 'period', 'sampling_seed', 'day_type',
              'target_slot', 'window_start_slot', 'file_row_index', 'node_order_hash')
    require(all(row[k] == w[k] for k in fields), 'window metadata', w['uid'])
    expected = scope_record(row['candidate_id'], row['scope'])
    require(all(row[k] == v for k,v in expected.items()), 'scope mismatch', w['uid'])
    n = len(expected['time_indices'])*len(expected['head_indices'])
    require(row['numerical_valid'] and (row['candidate_id'] != ZERO or
            all(row[k] is None for k in ('attention_probability_valid','e_A','e_AV','e_head_out'))),
            'invalid numerical or zero-control record', w['uid'])
    require(row['matrix_cells'] == (0 if row['candidate_id'] == ZERO else n), 'matrix coverage', w['uid'])
    if row['candidate_id'].startswith(NM+'_'):
        require(row['solver_required'] == n and row['solver_eligible'] ==
                (row['nonconverged'] == row['fallbacks'] == 0), 'NMF coverage', w['uid'])
