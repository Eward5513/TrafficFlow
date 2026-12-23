"""Closed-form diagnostics in vehicle units. No inference or optimizer state."""
import torch

from .conservation import conservation_residual


def simplex(v, budget):
    """Independent last-axis Euclidean projections. budget has a singleton channel."""
    ordered = v.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, v.size(-1) + 1, device=v.device, dtype=v.dtype)
    offsets = (ordered.cumsum(-1) - budget) / ranks
    k = (ordered > offsets).sum(-1, keepdim=True)
    tau = offsets.gather(-1, (k - 1).clamp_min(0))
    return torch.where(budget > 0, (v - tau).clamp_min(0), 0.)


@torch.no_grad()
def allocation(d, m, teacher):
    if teacher == "mse4":
        return simplex(d, m)
    if teacher != "mae4_inflow":
        raise ValueError(teacher)
    inflow = torch.minimum(d[..., :1].clamp_min(0), m)
    return torch.cat((inflow, simplex(d[..., 1:], m - inflow)), dim=-1)


@torch.no_grad()
def geometry(z, y, *, train_reference=None):
    if z.shape != y.shape or z.shape[-1] != 4:
        raise ValueError((z.shape, y.shape))
    z, y = z.detach().double(), y.detach().double()
    r = conservation_residual(z).unsqueeze(-1)
    s = z.new_tensor([1., -1., 1., -1.])
    m = r.abs()
    d = r.sign() * s * (y - z)
    # The published independent stocks have seven paired, one-vehicle offsets in
    # training. Verify every original count by key. Held-out targets conserve exactly.
    e = conservation_residual(y).unsqueeze(-1)
    matches = (e == 0).all() if train_reference is None else torch.equal(y, train_reference)
    valid_truth = (matches & torch.isfinite(d).all() & (y >= 0).all() & (y == y.round()).all()
                   & ((d.sum(-1, keepdim=True)-m+r.sign()*e).abs() <= 1e-8).all())
    if not valid_truth:
        raise ValueError("nonfinite prediction or invalid physical four-state target")
    return r, m, d, s
