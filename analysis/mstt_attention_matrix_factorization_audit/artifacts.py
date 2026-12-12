"""Read-only artifact views. A receipt, not a caller path, grants access to a file."""
from pathlib import Path
import data_root as dr

from .common import require, sha, read, shard
from .protocol import R1


def contained(path, parent):
    p, root = Path(path), Path(parent)
    require(p.is_absolute() and p.resolve() == p and p.is_relative_to(root.resolve())
            and p != root.resolve() and not any(x.endswith('.partial') for x in p.parts),
            'unsafe artifact path', p, parent)
    return p


def legacy_root():
    base = dr.tmp_root()/'trafficflow'/'audits'/R1
    return contained(base, dr.tmp_root())


def origin_files(receipt):
    files = {}
    origin = receipt.get('origin')
    if origin:
        require(origin['origin_audit_id'] == R1 and origin['origin_task_id'] == receipt['task_id'],
                'wrong origin', receipt['task_id'])
        parent = legacy_root()/'tasks'/receipt['task_id']
        for name, info in origin['files'].items():
            path = contained(info['path'], parent)
            require(path.name == name and path.parent == Path(origin['directory']), path)
            files[name] = (str(path), info['sha256'])
    return files


def view(receipt, root):
    """Merge newly written rows with registered, independently checked source files."""
    files = origin_files(receipt)
    local = contained(receipt['directory'], root/'tasks'/receipt['task_id'])
    if receipt.get('origin'):
        # Imported reference stages must expose the original rows and tensors.
        output = 'reference.json' if receipt['reuse_kind']=='reference' else 'rows.json'
        require(set(receipt['output_hashes'])=={str(local/output)},
                'unexpected local override of r1 evidence',receipt['task_id'],local)
    for name, h in receipt['output_hashes'].items():
        path = contained(name, local)
        require(path.parent == local and (path.name not in files or path.name == 'rows.json'), path)
        files[path.name] = (name, h)
    require('rows.json' in files, 'no rows', local)
    return files


def artifact(files, name):
    path, _ = files[name]
    p = Path(path)
    require(p.name == name and p.resolve() == p and p.is_file(), 'unregistered file', p)
    return p


def read_rows(files):
    return read(artifact(files, 'rows.json'))


def capture_files(paths, window):
    key = shard(window)
    matches = [paths[s][key] for s in ('identity_qc','train_validation_capture','test_capture')
               if key in paths.get(s,{})]
    require(len(matches)==1, 'ambiguous capture', key)
    return matches[0]


def capture_ref(paths, w):
    files = capture_files(paths, w)
    name = w['uid']+'.pt'
    return artifact(files,name), files[name][1]


CAPTURE_STAGES = ('identity_qc','train_validation_capture','test_capture')


def inputs_for(job, paths, windows, levels):
    """Bind only the tensors consumed by this job, independent of attempt paths."""
    stage, f = job['stage'], job['frequency']
    deps = {}
    selected = [windows[k] for k in job['window_ids']]
    if stage in CAPTURE_STAGES:
        folder = Path(selected[0]['path'])
        for field,name in [('x','all_sp_c.npz'),('y','all.npz')]:
            deps[field] = sha(folder/name)
        require(deps['y']==selected[0]['source_all_sha'],folder)
        return deps
    for w in selected:
        deps['capture/'+w['uid']] = capture_ref(paths,w)[1]
    if stage=='bases':
        return deps
    heads = [job['head']] if 'head' in job else [0] if stage=='cost' else range(4)
    for h in heads:
        name = f'{f}_{h}'
        deps['basis/'+name] = paths['bases'][name]['basis.pt'][1]
    if stage=='spectral_anchors':
        return deps
    deps['svd_levels'] = levels
    if stage.endswith('_geometry') or stage=='cost':
        return deps
    for w in selected:
        for donor in job.get('donors',{}).get(w['uid'],{}).values():
            deps['donor/'+donor['uid']] = capture_ref(paths,donor)[1]
        if job['reuse_kind']=='rescore':
            continue
        for other in job['reuse']:
            files = paths[other].get(shard(w))
            if files:
                deps[other+'/'+w['uid']] = files[w['uid']+'.pt'][1]
        if w['split']!='train' and stage!='robust':
            for h in range(4):
                files = paths[w['split']+'_geometry'][shard(w)+'_'+str(h)]
                for v in ('A','minus_J'):
                    name = w['uid']+v+'.pt'
                    deps[f'geometry/{h}/{name}'] = files[name][1]
    return deps
