from pathlib import Path
import torch
from .common import shard


def load_window(paths,w):
    k=shard(w)
    for stage in ['identity_qc','train_validation_capture','test_capture']:
        if k in paths.get(stage,{}):
            return torch.load(Path(paths[stage][k])/(w['uid']+'.pt'),map_location='cpu',
                              weights_only=True,mmap=True)
    raise KeyError(k)


def process(job,ctx,out,progress):
    stage=job['stage']
    if stage=='bases':
        from .bases import fit
        return fit(job,ctx,out,progress)
    if stage=='spectral_anchors':
        from .spectra import anchors
        return anchors(job,ctx,out,progress)
    if stage.endswith('_geometry'):
        from .spectra import geometry
        return geometry(job,ctx,out,progress)
    if stage=='cost':
        from .cost import measure
        return measure(job,ctx,out,progress)
    from .interventions import evaluate
    return evaluate(job,ctx,out,progress)
