from .artifacts import capture_ref
import torch


def load_window(paths,w):
    path,_=capture_ref(paths,w)
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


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
