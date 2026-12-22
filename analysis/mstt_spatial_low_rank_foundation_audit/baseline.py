"""Locate an exact historical E and stage only evidence used by LR72."""
from experiment_archive import evidence
import os
from pathlib import Path
import shutil
import tempfile
import time

from MSTT.run_temporal_mix_e_stage2 import lock
from data_root import code_root, tmp_root, xuancheng26_training_results_3s_root
from .contracts import CATALOG, file_digest, read, require, write


def resolve(job, binding, baseline_root, ops, check):
    from reimplementation.common.errors import ReimplementationError
    catalog = read(evidence(code_root()/CATALOG))['catalog']['runs']
    entry, = [row for row in catalog if row['run_id'] == job['run_id'] and row['group'] == 'Base' and row['time_layout'] == 'tod_jointhour']
    pins={
        '30min':('20261208T170949_d053eed0_e',77,'2912fbda1c97585f57379ca644d2f66269ded8492ada18278216f4233df5f681'),
        '1h':('20261208T170949_cb11c8bc_e',87,'7810cf8de694dac7060f62e506897f7d4a36983edb86373b6593af2c0be20a17'),
        '2h':('20261208T170949_925ad5a3_e',81,'333abb6a64eb2af4747730704b1a33afe3635723f6f9c5483efb3bbe277d19fd'),
        'day':('20261208T170949_c53c3cc0_e',87,'b93dab92fe9322a5aa1df2bbe1f00ee9cc9de262634f53b482d9f39a26004859')}
    require((entry['run_id'],entry['expected_epoch'],entry['checkpoint_sha256'])==pins[job['frequency']], 'catalog disagrees with frozen E identity')
    relative = Path(entry['relative_directory'])
    canonical = Path(job['directory'])
    require(relative == canonical.relative_to(xuancheng26_training_results_3s_root()) and '..' not in relative.parts, 'baseline relative identity')
    candidates = [canonical]
    if baseline_root:
        candidates.append(Path(baseline_root)/relative)
    candidates.extend(Path(entry[key]) for key in ('source_directory','staged_directory') if entry.get(key))
    cache = tmp_root()/'trafficflow/baseline_cache'/job['archive_sha256']
    cache.parent.mkdir(parents=True, exist_ok=True)
    rejected = []
    def inspect(path):
        info = check(dict(job,directory=str(path)), binding)
        require(info['checkpoint_epoch'] == entry['expected_epoch'], 'historical epoch mismatch')
        return info
    with lock(cache.with_suffix('.lock')):
        if not cache.exists():
            for source in candidates:
                try:
                    require(source.is_absolute() and source.resolve().parts[-len(relative.parts):] == relative.parts, 'baseline path alias')
                    inspect(source)
                    files = [Path(name) for name in ('resolved_config.json','best_checkpoint.pt','training_history.json','run_metadata.json',
                                                     'validation_metrics.json','test_metrics.json','validation_sampling_metrics.json','test_sampling_metrics.json','checkpoint_comparison.json')]
                    for split in ('validation','test'):
                        for seed in range(42,47):
                            archive = Path(f'predictions/seed_{seed}/{split}.npz')
                            identity = archive.with_suffix('.identity.json')
                            if (source/archive).is_file() and read(source/identity,{}).get('checkpoint_sha256') == job['archive_sha256']:
                                files.extend([archive,identity])
                    files.extend(name for name in [Path('monitoring')/name for name in ('steps.jsonl','update_samples.csv','update_modules.csv','moment_lags.csv')]
                                 if (source/name).is_file())
                    require(all((source/name).resolve().is_relative_to(source.resolve()) for name in files),'baseline file escapes run')
                    require(shutil.disk_usage(cache.parent).free > sum((source/name).stat().st_size for name in files)+2**30, 'baseline cache space')
                    with tempfile.TemporaryDirectory(dir=cache.parent) as temp:
                        dest = Path(temp)/'run'
                        hashes = {}
                        for name in files:
                            (dest/name).parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source/name,dest/name)
                            hashes[str(name)] = file_digest(dest/name)
                            require(hashes[str(name)] == file_digest(source/name), 'source changed during staging')
                        inspect(dest)
                        write(dest/'baseline_source.json',dict(source=str(source),files=hashes,rejected=rejected))
                        os.rename(dest,cache)
                    break
                except (OSError, ValueError, KeyError, RuntimeError, TypeError, ReimplementationError) as exc:
                    rejected.append(dict(source=str(source),reason=str(exc)))
        require(cache.is_dir(), f'no eligible baseline: {rejected}')
        provenance = read(cache/'baseline_source.json')
        require(all(file_digest(cache/name) == digest for name,digest in provenance['files'].items()), 'corrupt immutable baseline cache')
        result = dict(status='COMPLETE',directory=str(cache),**inspect(cache),**provenance)
        write(ops/'baseline_history'/job['task_id']/f'{time.time_ns()}.json',result)
        return result
