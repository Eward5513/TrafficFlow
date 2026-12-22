"""Weighted projection in vehicle counts. No observation, truth or model state is an input."""
import torch

WEIGHT_FLOOR = 1e-12
TIE = 1e-10
MODES = ("N", "J2", "J4")


def nonnegative(z, w):
    """Enumerate faces of a'x=0, x>=0 in FP64. Re-solve the winning face with gradients.

    The origin is feasible. Every other minimizer has at least one free coordinate
    of each sign. On its minimal face the equality projection is feasible.
    """
    a = z.new_tensor((-1, 1, -1, 1))
    lower = torch.zeros_like(z)
    with torch.no_grad():
        # Prefer the lowest mask on exact ties. Include the vertex.
        masks = torch.arange(16, device=z.device)
        free = (masks[:, None] & (1 << torch.arange(4, device=z.device))) == 0
        active = ~free
        zp, wp = z.unsqueeze(-2), w.unsqueeze(-2)
        denom = (wp * free).sum(-1, keepdim=True).clamp_min(WEIGHT_FLOOR)
        lam = (zp * a * free).sum(-1, keepdim=True) / denom
        x = torch.where(active, lower.unsqueeze(-2), zp - lam * wp * a)
        valid_face = (free[:, ::2].any(-1) & free[:, 1::2].any(-1)) | active.all(-1)
        valid = (x >= lower.unsqueeze(-2)).all(-1) & valid_face
        cost = ((x - zp).square() / wp).sum(-1).masked_fill(~valid, torch.inf)
        chosen = cost.argmin(-1)
        selected = free[chosen]
    denom = (w * selected).sum(-1, keepdim=True).clamp_min(WEIGHT_FLOOR)
    lam = (z * a * selected).sum(-1, keepdim=True) / denom
    return torch.where(selected, z - lam * w * a, lower), chosen


def stock(z, w, pair):
    d = pair[..., 0] - pair[..., 1]
    s = (w[..., 3]*z[..., 2] + w[..., 2]*(z[..., 3] - d)) / (w[..., 2] + w[..., 3])
    return torch.maximum(s, (-d).clamp_min(0)), d


def neighborhood(n):
    with torch.no_grad():
        flow = n[..., :2]
        i, o = flow.floor().unbind(-1)
        j, u = flow.ceil().unbind(-1)
        pairs = torch.stack((torch.stack((i, i, j, j), -1), torch.stack((o, u, o, u), -1)), -1)
        valid = torch.stack((i >= 0, o != u, i != j, (o != u) & (i != j)), -1)
        valid = valid & (pairs >= 0).all(-1) & pairs.isfinite().all(-1)
        nearest = (pairs == flow.round().unsqueeze(-2)).all(-1) & valid
        return pairs, valid, nearest


def choose(z, w, candidates, valid, nearest, ste):
    cost = (0.5 * ((candidates - z.unsqueeze(-2)).square() / w.unsqueeze(-2)).sum(-1))
    cost = cost.masked_fill(~valid, torch.inf)
    with torch.no_grad():
        tied = valid & (cost <= cost.amin(-1, keepdim=True) + TIE)
        # Candidates already lexicographic, argmax picks the first equal maximum.
        choice = (tied.long() + (tied & nearest).long()).argmax(-1)
        h = choice.unsqueeze(-1) == torch.arange(4, device=z.device)
    p = (-cost).softmax(-1)
    g = h + (p - p.detach()) if ste else h
    result = (g.unsqueeze(-1) * candidates).sum(-2)
    aux = dict(cost=cost, choice=choice, probability=p, candidates=candidates, ties=tied.sum(-1))
    if ste:
        aux.update(fixed=(h.unsqueeze(-1) * candidates).sum(-2),
                   selection=((p - p.detach()).unsqueeze(-1) * candidates.detach()).sum(-2))
    return result, aux


def project(z, weights, mode, *, ste=False, continuous=None):
    if mode not in MODES or z.shape != weights.shape or z.shape[-1] != 4:
        raise ValueError("invalid count projection")
    z, w = z.double(), weights.double().clamp_min(WEIGHT_FLOOR)
    n, face = nonnegative(z, w) if continuous is None else continuous
    aux = dict(face=face, continuous=n)
    if mode == "N":
        return n, aux
    pairs, valid, nearest = neighborhood(n)
    s, d = stock(z.unsqueeze(-2), w.unsqueeze(-2), pairs)
    if mode == "J4":
        s = s.detach().round() + (s - s.detach()) if ste else s.round()
    candidates = torch.cat((pairs, torch.stack((s, s+d), -1)), -1)
    x, stats = choose(z, w, candidates, valid, nearest, ste)
    return x, dict(**aux, **stats, valid=valid, nearest=nearest)
