"""FP32 NID usage derivatives. Only the substituted Z tensors are differentiable leaves."""

from contextlib import contextmanager
import gc
import math

import numpy as np
import torch

from analysis.mstt_temporal_mix_e_stage2_audit.common import check, csv_table, write
from MSTT.model.attention import global_softmax_attention
from MSTT.trainer import move_batch, predict_with_aux
from MSTT.utils.losses import conservation_objective

from . import H, N, SPEC, T
from .sources import read_day

PRED = ("raw", "final")
GRADS = ("I_net", "J_net", "I_self", "J_self", "j")
FIELDS = {**dict.fromkeys((*PRED, "residual", "residual_raw", "abs", "abs_raw"), 4),
          **dict.fromkeys(GRADS, H)}


@torch.no_grad()
def diagonal(q, k, rows):
    """One block of queries against ALL keys, including self. Bound the M and query axes."""
    scale = 1 / math.sqrt(q.size(-1))
    prob = q.new_empty((*q.shape[:-1], 1))
    for m in range(0, q.size(0), 12):
        part = slice(m, m+12)
        keys = k[part].transpose(-2, -1)
        for start in range(0, N, rows):
            stop = min(N, start + rows)
            logits = (q[part, :, start:stop] @ keys).mul_(scale)
            own = logits[..., start:stop].diagonal(dim1=-2, dim2=-1)
            prob[part, :, start:stop, 0] = (own - logits.logsumexp(dim=-1)).exp()
    return prob


def own_attention(layer, x, rows):
    b, steps, n, _ = x.shape
    q, k, v = layer.qkv(x).view(b*steps, n, 3, layer.num_heads, layer.head_dim).permute(2, 0, 3, 1, 4)
    q, k = layer.q_norm(q), layer.k_norm(k)
    a = global_softmax_attention(q, k.detach(), v.detach(), chunk_size=layer.chunk_size,
                                 use_checkpoint=layer.use_checkpoint, dropout_p=0.)
    p = diagonal(q, k, rows)
    dk = (q.detach() * (k-k.detach())).sum(-1, keepdim=True) / math.sqrt(layer.head_dim)
    own = a + p*(v-v.detach()) + p*(v-a).detach()*dk
    return layer.out_proj(own.transpose(1, 2).reshape(b, steps, n, layer.inner_dim))


@contextmanager
def substitute(model, z, rows=None):
    # Instance-local override. The original spatial module is untouched on the network/intervention paths.
    spatial = model.blocks[0].spatial
    check("forward" not in vars(spatial) and not model.training, "nested substitution or active dropout")

    def hook(module, args, output):
        uses = z[:, None].expand(-1, 12, -1, -1) if z.ndim == 3 else z
        return torch.cat((output[..., :32], uses), dim=-1)

    handle = model.embedding.register_forward_hook(hook)
    try:
        if rows is not None:
            spatial.forward = lambda x: own_attention(spatial, x, rows)
        yield
    finally:
        handle.remove()
        if rows is not None:
            del spatial.forward


def physical(run, model, batch, z=None, rows=None):
    def forward():
        return predict_with_aux(model, batch, amp="none", device=run.device)
    if z is None:
        out = forward()
    else:
        with substitute(model, z, rows):
            out = forward()
    return {key: run.criterion.denormalize(out[key+"_pred"])[:, 0] for key in PRED}, out


def objectives(y, truth):
    final = (y["final"] - truth).abs()
    raw = (y["raw"] - truth).abs()
    return dict(I=final[..., 0], J=final.mean(-1)+0.5*raw.mean(-1), inflow=y["final"][..., 0])


def vjp(loss, z):
    return torch.autograd.grad(loss.sum(), z, retain_graph=True)[0]


def compare(records, context, key, actual, reference, *, direction=False):
    a, b = actual.detach(), reference.detach()
    gap = (a-b).abs()
    finite = torch.isfinite(a) & torch.isfinite(b)
    mismatch = ~finite | (gap > SPEC["qc_atol"] + SPEC["qc_rtol"]*b.abs())
    failed = int(mismatch.sum())
    row = dict(**context, check=key, elements=a.numel(), failures=failed)
    if finite.all():
        row.update(max_abs=gap.max().item(),
                   max_relative=(gap / b.abs().clamp_min(SPEC["epsilon"])).max().item())
        if direction:
            lengths = torch.minimum(a.norm(dim=-1), b.norm(dim=-1))
            valid = lengths >= SPEC["qc_direction_min_norm"]
            cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)[valid]
            row.update(directions=cos.numel(), excluded=int((~valid).sum()),
                       min_cosine=cos.min().item() if cos.numel() else None,
                       mean_cosine=cos.mean().item() if cos.numel() else None)
            row["failures"] += int((cos < SPEC["qc_cosine"]).sum())
            if row["failures"]:
                row["direction_indices"] = valid.nonzero()[cos < SPEC["qc_cosine"]][:8].cpu().tolist()
    if row["failures"]:
        row["first_indices"] = mismatch.nonzero()[:8].cpu().tolist()
    records.append(row)


def compute(run, model, table, batch, rows, records, context, checks=()):
    truth = batch["y_raw"][:, 0].float()
    z = table.expand(len(truth), N, H).clone().requires_grad_()
    ordinary, out = physical(run, model, batch, z)
    loss = objectives(ordinary, truth)
    objective, _ = conservation_objective(run.criterion, out, batch["y_raw"], run.config)
    compare(records, context, "J_objective", loss["J"].mean(), objective)
    with torch.no_grad():
        original, _ = physical(run, model, batch)
    own, _ = physical(run, model, batch, z, rows)
    for name in PRED:
        compare(records, context, name+"_hook", ordinary[name], original[name])
        compare(records, context, name+"_self", own[name], original[name])
    # Evaluate both MAE subgradients at exactly the ordinary prediction, including its true zeros.
    base = {k: ordinary[k].detach() + (v-v.detach()) for k, v in own.items()}
    local = objectives(base, truth)
    result = {k: v.detach() for k, v in ordinary.items()}
    for label in ("I", "J"):
        result[label+"_net"] = -vjp(loss[label], z)
        result[label+"_self"] = -vjp(local[label], z)
    result["j"] = vjp(local["inflow"], z)
    for suffix, name in (("", "final"), ("_raw", "raw")):
        result["residual"+suffix] = truth-result[name]
        result["abs"+suffix] = result["residual"+suffix].abs()

    if checks:
        # Independent history leaves and the untouched attention for scalar reference VJPs.
        u = z.detach()[:, None].expand(-1, 12, -1, -1).clone().requires_grad_()
        ref, _ = physical(run, model, batch, u)
        ref_loss = objectives(ref, truth)
        for label in ("I", "J"):
            compare(records, context, label+"_sum_from_mean", result[label+"_net"],
                    -vjp(loss[label].mean(), z)*loss[label].numel(), direction=True)
            compare(records, context, label+"_net_steps", result[label+"_net"],
                    -vjp(ref_loss[label], u).sum(1), direction=True)
        for pos, roads in checks:
            single = {k: v[pos:pos+1] for k, v in batch.items()}
            per = compute(run, model, table, single, rows, records,
                          dict(**context, split_position=pos))
            for name in (*PRED, *GRADS):
                compare(records, dict(**context, split_position=pos), name+"_batch_split", result[name][pos], per[name][0],
                        direction=name in GRADS)
            for road in roads:
                sample = dict(**context, position=pos, road=int(road), slot=int(batch["target_slot"][pos]),
                              checked_index=int(batch["sample_index"][pos]))
                for label, name, sign in (("I", "I_self", -1), ("J", "J_self", -1), ("inflow", "j", 1)):
                    scalar = sign*vjp(loss[label][pos, road], z)[pos, road]
                    steps = sign*vjp(ref_loss[label][pos, road], u)[pos, :, road].sum(0)
                    compare(records, sample, name+"_scalar", result[name][pos, road], scalar, direction=True)
                    compare(records, sample, name+"_steps", scalar, steps, direction=True)
    return result


def batch_of(day, part, device):
    return move_batch({k: torch.as_tensor(v[part]) for k, v in day.items()}, device)


def batches(count, limits, operation):
    """Retry exactly the same uncommitted prefix after leaving the OOM traceback scope."""
    start = 0
    while start < count:
        stop = min(count, start + limits["batch"])
        try:
            value = operation(start, stop)
        except torch.cuda.OutOfMemoryError:
            if limits["batch"] > 1:
                limits["batch"] //= 2
            elif limits["query"] > 1:
                limits["query"] //= 2
            else:
                raise
            limits["oom_retries"] += 1
            print("CUDA OOM, retrying", start, limits, flush=True)
        else:
            yield start, stop, value
            start = stop
            del value
            continue
        gc.collect()
        torch.cuda.empty_cache()


def strata(flow):
    high = flow > SPEC["near_zero_flow"]
    labels = np.zeros(N, dtype=np.int64)
    if high.any():
        cut = np.quantile(flow[high], [0.25, 0.5, 0.75])
        labels[high] = 1 + np.searchsorted(cut, flow[high])
    return labels


def panel_roads(flow, date, slot):
    groups = strata(flow)
    rng = np.random.default_rng(42 + date*288 + slot)
    return [int(rng.choice(np.flatnonzero(groups == g))) for g in np.unique(groups)]


def extract(stage, run, model, table, spec, src, limits):
    def daily(path):
        day = read_day(spec, src, 42, index)
        flow = day["y_raw"][:, 0, :, 0].mean(axis=0, dtype=np.float64)
        arrays = {k: np.empty((T, N, width), np.float32) for k, width in FIELDS.items()}
        qc = []

        def process(start, stop):
            checks = []
            if index in SPEC["qc_date_indices"]:
                checks = [(slot-11-start, panel_roads(flow, index, slot)) for slot in SPEC["panel_slots"]
                          if start <= slot-11 < stop]
            records = []
            batch = batch_of(day, slice(start, stop), run.device)
            context = dict(date=date, sample_index=index*T+start, size=stop-start, query=limits["query"])
            values = compute(run, model, table, batch, limits["query"], records, context, checks)
            failures = [r for r in records if r["failures"]]
            if failures:
                write(path / "failed_qc.json", records)
                raise ValueError(f"{path} failed numerical reconciliation: {failures[:3]}")
            return {name: v.detach().cpu().numpy() for name, v in values.items()}, records

        for start, stop, (values, records) in batches(T, limits, process):
            qc.extend(records)
            for name, array in arrays.items():
                invalid = ~np.isfinite(values[name])
                if invalid.any():
                    write(path / "nonfinite.json", dict(date=date, start=start, name=name,
                          count=int(invalid.sum()), first_indices=np.argwhere(invalid)[:8]))
                    raise ValueError(f"nonfinite {name} at {date}/{start} in {path}")
                array[start:stop] = values[name]
        if index in SPEC["qc_date_indices"]:
            check(any(r["size"] > 1 and r["check"] == "j_batch_split" for r in qc),
                  (date, "could not validate independence of a multi-window batch"))
            for name in ("I_self", "J_self", "j"):
                check({r["slot"] for r in qc if r["check"] == name+"_scalar"} == set(SPEC["panel_slots"]),
                      (date, name, "scalar coverage"))
        for key, array in arrays.items():
            np.save(path / key, array)
        csv_table(path / "qc.csv", qc)
        write(path / "windows.json", dict(date=date, sampling_seed=42, road_mean_inflow=flow,
                                         **{k: day[k] for k in ("window_start_slot", "target_slot", "sample_index")}))
    for index, item in enumerate(src["days"]):
        date = item["date"]
        stage.block(date, daily, day=date)
    stage.block("identity", lambda p: np.save(p / "E", table.cpu().numpy()))
