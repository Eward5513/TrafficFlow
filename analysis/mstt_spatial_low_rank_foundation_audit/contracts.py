"""Frozen design, window identities and exact scientific primary keys."""

from experiment_archive import evidence
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from data_root import code_root, resolve_xuancheng_dataset, data_root
from MSTT.model.spatial_lowrank import COUNTS, recipe
from MSTT.run_temporal_mix_e_stage2 import file_digest, read, write


PACKAGE = 'mstt_spatial_low_rank_foundation_audit'
FREQ = ('30min', '1h', '2h', 'day')
PERIOD = {'morning': (84, 108, 96), 'offpeak': (108, 204, 156), 'evening': (204, 228, 216)}
TARGET = {'QK': ('all', 'q', 'k'), 'VO': ('vo',), 'Q': ('q',), 'K': ('k',), 'QKVO': ('all', 'q', 'k', 'vo', 'qk')}
STATE = ('inflow', 'outflow', 'accumulation_start', 'accumulation_end')
TASK, RATE, PHYSICAL = 'AllSpC2All', 'p5_p15', 'independent_fcd_v1'
BASE = 'MSTT/configs/time_decomposition/tod_jointhour.json'
CATALOG = 'analysis/mstt_ffn_functional_specialization_audit/report/gpu1/gpu1-base-ffn-functional-p5-p15/manifest.json'
SAMPLES = 'analysis/mstt_spatial_qk_low_rank_audit/report/cpu2/cpu2-e-qk-low-rank-20261211'
RULES = dict(seed=20261212, bootstrap=2000, atol=1e-5, rtol=1e-4, topk=[10, 50, 100],
             selection='five_seed_mean_final_projected_validation_inflow_mae', method='spatial-lr72-v1',
             rank_primary=16, pressure=8, full_head=24, negative_thresholds=[1e-6, 1e-3, .1, 1.])


def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def design():
    with (code_root() / 'MSTT/configs/spatial_lowrank72/jobs.csv').open(encoding='utf-8') as stream:
        jobs = list(csv.DictReader(stream))
    require(len(jobs) == 72 and [job['task_id'] for job in jobs] == [f'LR72_{number:03d}' for number in range(1, 73)], 'task IDs/order')
    combinations = set()
    for job in jobs:
        job['rank'] = int(job['rank'])
        scope, rank, mode, freq = (job[key] for key in ('scope', 'rank', 'mode', 'frequency'))
        require(job['variant_id'] == f'{mode}_{scope}_R{rank}' and job['dataset_id'] == f'variable_{freq}_p5_p15', 'variant/dataset alias')
        job['spatial_lowrank'] = recipe(scope, rank, mode)
        job['experiment_id'] = 'spatial_lr72_e_' + job['variant_id'].lower()
        combinations.add((scope, rank, mode, freq))
    require(combinations == {(scope, rank, mode, freq) for scope, rank in COUNTS for mode in 'SD' for freq in FREQ}, 'incomplete factorial')
    groups = {job['batch_id']: (job['scope'], job['rank']) for job in jobs}
    require(len(groups) == 9 and all(groups[job['batch_id']] == (job['scope'], job['rank']) for job in jobs), 'batch identity')
    return jobs


def config_for(job):
    sampling = resolve_xuancheng_dataset(dataset_id=job['dataset_id'])['sampling_root']
    return dict(read(code_root() / BASE), output_root='xuancheng26/training_results_3s/MSTT',
                sampling_root=Path(sampling).relative_to(data_root()).as_posix(), dataset_id=job['dataset_id'],
                experiment_id=job['experiment_id'], spatial_lowrank=job['spatial_lowrank'])


def windows():
    result = {freq: [] for freq in FREQ}
    expected = {(split, f'2023_04_{day:02d}', seed, period) for split, dates, seeds in (
        ('train', set(range(1, 22)) - {9}, [42]), ('validation', range(22, 26), range(42, 47)),
        ('test', range(26, 31), range(42, 47))) for day in dates for seed in seeds for period in PERIOD}
    for filename in ('train_manifest.json', 'eval_manifest.json'):
        for row in read(evidence(code_root() / SAMPLES / filename))['windows']:
            win = {key: row[key] for key in ('frequency', 'split', 'date', 'period', 'sampling_seed', 'target_slot', 'window_start_slot', 'sample_index')}
            low, high, anchor = PERIOD[win['period']]
            require(win['target_slot'] == anchor and row['history_slots'] == list(range(anchor - 11, anchor + 1))
                    and low <= anchor - 11 < anchor < high and win['window_start_slot'] == anchor - 11, f'invalid history {win}')
            win['key'] = '|'.join(str(win[key]) for key in ('frequency', 'split', 'date', 'period', 'sampling_seed', 'target_slot', 'sample_index'))
            result[win['frequency']].append(win)
    for freq, rows in result.items():
        require(Counter((row['split'], row['date'], row['sampling_seed'], row['period']) for row in rows) == Counter(expected), f'window identity {freq}')
    return result


def deep(rows):
    return [row for row in rows if row['sampling_seed'] == 42 and row['split'] != 'train']


def representative(rows):
    return [row for row in deep(rows) if row['date'] in ('2023_04_22', '2023_04_26')]


def donor_map(rows):
    lookup = {(row['split'], row['date'], row['period']): row['key'] for row in deep(rows)}
    result = {}
    for (split, date, period), key in lookup.items():
        dates = sorted({day for part, day, _ in lookup if part == split})
        shifted = dates[(dates.index(date) + 1) % len(dates)]
        result[key] = {'matched_shuffle': lookup[split, shifted, period], **{
            f'cross_period_swap:{other}': lookup[split, date, other] for other in PERIOD if period != other}}
    return result


def cases(job, rows):
    donors = donor_map(rows)
    for row in deep(rows):
        yield row, 'native', 'all', ''
        for target in TARGET[job['scope']]:
            for family in ('identity', 'global_mean', 'road_mean', 'time_mean', *donors[row['key']]):
                yield row, family.split(':')[0], target, donors[row['key']].get(family, '')


def expected(stage, job, rows):
    if stage == 'archive_replay':
        return job['missing_archives']
    if stage == 'description':
        return [row['key'] for row in rows]
    if stage == 'representatives':
        return [row['key'] for row in representative(rows)]
    if stage == 'gradients':
        return [row['key'] + '/' + obj for row in rows if row['sampling_seed'] == 42
                for obj in (('objective', 'inflow') if row['split'] == 'train' else ('objective', *STATE))]
    if stage == 'interventions':
        return ['/'.join((row['key'], family, target, donor)) for row, family, target, donor in cases(job, rows)]
    if stage == 'benchmark':
        return ['batch1', 'batch16']
    if stage == 'full':
        return [f'{split}/{seed}' for split in ('validation', 'test') for seed in range(42, 47)]
    raise ValueError(stage)


def immutable(path, value):
    if path.exists():
        require(read(path) == value, f'immutable identity changed: {path}')
    else:
        write(path, value)
