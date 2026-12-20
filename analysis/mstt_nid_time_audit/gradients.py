"""FP32 NID usage derivatives. Only the substituted Z tensors are differentiable leaves."""

from contextlib import contextmanager
import gc
import json
import math
import traceback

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
SCALARS = (("I", "I_self", -1), ("J", "J_self", -1), ("inflow", "j", 1))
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


def at_base(pred, base, truth):
    # Preserve the current derivatives, but take MAE signs (including exact zeros) at the supplied predictions.
    return objectives({k: base[k] + (v-v.detach()) for k, v in pred.items()}, truth)


def split_check(run, model, table, batch, rows, records, context, pos, result):
    single = {k: v[pos:pos+1] for k, v in batch.items()}
    idx = int(single["sample_index"][0])
    slot = int(single["target_slot"][0])
    sample = dict(**context, split_position=pos, checked_index=idx, slot=slot)
    anchor = {k: result[k][pos:pos+1] for k in PRED}
    per = compute(run, model, table, single, rows, records,
                  {**sample, "size": 1, "sample_index": idx, "sample_indices": [idx]}, anchor=anchor)
    truth = single["y_raw"][0, 0].float()
    for name in PRED:
        a, b = result[name][pos], per[name][0]
        changes = (a-truth).sign() != (b-truth).sign()
        compare(records, dict(**sample, sign_changes=int(changes.sum()), sign_indices=changes.nonzero().cpu().tolist()),
                name+"_batch_split", a, b)
    for name in GRADS:
        compare(records, sample, name+"_batch_split", result[name][pos], per[name][0], direction=True)
        if name != "j":
            compare(records, sample, name+"_common_base", result[name][pos], per[name+"_common_base"][0],
                    direction=True)


def compute(run, model, table, batch, rows, records, context, checks=(), *, anchor=None):
    truth = batch["y_raw"][:, 0].float()
    z = table.expand(len(truth), N, H).clone().requires_grad_()
    with torch.no_grad():
        original = physical(run, model, batch)[0]
    result, scalars = {}, {}

    # Each call owns one graph. Retain only detached outputs and tiny scalar references across calls.
    def differentiate(query):
        net = query is None
        pred, out = physical(run, model, batch, z, query)
        for name in PRED:
            compare(records, context, name+("_hook" if net else "_self"), pred[name], original[name])
        if net:
            result.update({k: v.detach() for k, v in pred.items()})
            loss = objectives(pred, truth)
            objective, _ = conservation_objective(run.criterion, out, batch["y_raw"], run.config)
            compare(records, context, "J_objective", loss["J"].mean(), objective)
        else:
            loss = at_base(pred, result, truth)
            result["j"] = vjp(loss["inflow"], z)
        if anchor is not None:
            common = at_base(pred, anchor, truth)
        for label in ("I", "J"):
            key = label+("_net" if net else "_self")
            result[key] = -vjp(loss[label], z)
            if anchor is not None:
                result[key+"_common_base"] = -vjp(common[label], z)
            if net and checks:
                compare(records, context, label+"_sum_from_mean", result[key],
                        -vjp(loss[label].mean(), z)*loss[label].numel(), direction=True)
        if net:
            for pos, roads in checks:
                for road in roads:
                    for label, name, sign in SCALARS:
                        scalars[pos, road, name] = sign*vjp(loss[label][pos, road], z)[pos, road]

    differentiate(None)
    differentiate(rows)
    for suffix, name in (("", "final"), ("_raw", "raw")):
        result["residual"+suffix] = truth-result[name]
        result["abs"+suffix] = result["residual"+suffix].abs()

    def history_check():
        # Independent history leaves and the untouched attention for scalar reference VJPs.
        u = z.detach()[:, None].expand(-1, 12, -1, -1).clone().requires_grad_()
        ref, _ = physical(run, model, batch, u)
        ref_loss = objectives(ref, truth)
        for label in ("I", "J"):
            compare(records, context, label+"_net_steps", result[label+"_net"],
                    -vjp(ref_loss[label], u).sum(1), direction=True)
        for pos, roads in checks:
            for road in roads:
                sample = dict(**context, position=pos, road=int(road), slot=int(batch["target_slot"][pos]),
                              checked_index=int(batch["sample_index"][pos]))
                for label, name, sign in SCALARS:
                    scalar = scalars[pos, road, name]
                    steps = sign*vjp(ref_loss[label][pos, road], u)[pos, :, road].sum(0)
                    compare(records, sample, name+"_scalar", result[name][pos, road], scalar, direction=True)
                    compare(records, sample, name+"_steps", scalar, steps, direction=True)

    if checks:
        history_check()
        if len(truth) > 1:
            for pos, _ in checks:
                split_check(run, model, table, batch, rows, records, context, pos, result)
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


def verify_daily_qc(records, date, index, flow):
    """Check the same day contract before sealing and when reading the CSV back for delivery."""
    check(records and all(r["date"] == date and not int(r["failures"]) for r in records), date)
    expected = {(slot, road) for slot in SPEC["panel_slots"] for road in panel_roads(flow, index, slot)}
    targets = {index*T+slot-11 for slot in SPEC["panel_slots"]}
    for label in ("I", "J"):
        for suffix in ("_sum_from_mean", "_net_steps"):
            covered = {i for r in records if r["check"] == label+suffix and r["source"] == "extract"
                       for i in range(int(r["sample_index"]), int(r["sample_index"])+int(r["size"]))}
            check(targets <= covered, (date, label+suffix, "missing panel windows"))
    for _, name, _ in SCALARS:
        for suffix in ("_scalar", "_steps"):
            actual = {(int(r["slot"]), int(r["road"])) for r in records
                      if r["check"] == name+suffix and r["source"] == "extract"
                      and int(r["checked_index"]) == index*T+int(r["slot"])-11}
            check(actual == expected, (date, name+suffix, "stratified panel coverage"))
    required = {k+"_batch_split" for k in (*PRED, *GRADS)} | {k+"_common_base" for k in GRADS if k != "j"}
    groups = {}
    for row in records:
        if row["check"] not in required:
            continue
        ids = row["sample_indices"]
        ids = json.loads(ids) if isinstance(ids, str) else ids
        start, size = int(row["sample_index"]), int(row["size"])
        pos, slot = int(row["split_position"]), int(row["slot"])
        check(size > 1 and index*T <= start and start+size <= (index+1)*T
              and ids == list(range(start, start+size)) and 0 <= pos < size
              and ids[pos] == int(row["checked_index"]) == index*T+slot-11 and slot in SPEC["panel_slots"]
              and (row["source"] == "extract" or (row["source"] == "pair" and size == 2)),
              (date, "invalid split evidence", row))
        groups.setdefault((row["source"], tuple(ids), pos), set()).add(row["check"])
    check(groups and all(keys == required for keys in groups.values()), (date, "missing multi-window comparisons"))
    return [dict(source=source, sample_indices=list(ids), checked_index=ids[pos]) for source, ids, pos in groups]


def extract(stage, run, model, table, spec, src, limits):
    def daily(path):
        day = read_day(spec, src, 42, index)
        flow = day["y_raw"][:, 0, :, 0].mean(axis=0, dtype=np.float64)
        arrays = {k: np.empty((T, N, width), np.float32) for k, width in FIELDS.items()}
        qc = []

        def process(start, stop, *, pair_query=None):
            checks = []
            if index in SPEC["qc_date_indices"]:
                checks = [(slot-11-start, panel_roads(flow, index, slot)) for slot in SPEC["panel_slots"]
                          if start <= slot-11 < stop]
            records = []
            batch = batch_of(day, slice(start, stop), run.device)
            ids = batch["sample_index"].tolist()
            query = limits["query"] if pair_query is None else pair_query
            context = dict(date=date, source="extract" if pair_query is None else "pair",
                           sample_index=ids[0], sample_indices=ids, size=len(ids), query=query)
            values = compute(run, model, table, batch, query, records, context, checks)
            failures = [r for r in records if r["failures"]]
            if failures:
                write(path / "failed_qc.json", records)
                raise ValueError(f"{path} failed numerical reconciliation: {failures[:3]}")
            if pair_query is not None:
                return records
            return {name: v.detach().cpu().numpy() for name, v in values.items()}, records

        def double_window(target):
            # Never pass a probe to batches(): even the last possible retry must be one joint forward.
            start = min(target, T-2)
            ids = day["sample_index"][start:start+2].tolist()
            check(ids == [index*T+start, index*T+start+1], (date, ids))
            query = limits["query"]
            while True:
                try:
                    return process(start, start+2, pair_query=query)
                except torch.cuda.OutOfMemoryError as exc:
                    frames = traceback.extract_tb(exc.__traceback__)
                    ops = [f"{f.name} {f.line}" for f in frames if f.filename == __file__]
                    failure = dict(frequency=stage.freq, date=date, sample_indices=ids, batch=2, query=query,
                                   operation=ops or [frames[-1].name], error=str(exc),
                                   allocated_bytes=torch.cuda.memory_allocated(run.device),
                                   reserved_bytes=torch.cuda.memory_reserved(run.device))
                    try:
                        failure["free_bytes"], failure["total_bytes"] = torch.cuda.mem_get_info(run.device)
                    except RuntimeError as err:
                        failure["memory_query_error"] = str(err)
                    print("double-window QC OOM", failure, flush=True)
                    if query == 1:
                        write(path / "pair_oom.json", failure)
                        raise ValueError(f"{path} minimum double-window QC failed: {failure}") from exc
                    query //= 2
                    limits["pair_oom_retries"] = limits.get("pair_oom_retries", 0)+1
                gc.collect()
                torch.cuda.empty_cache()

        for start, stop, (values, records) in batches(T, limits, process):
            qc.extend(records)
            if (index in SPEC["qc_date_indices"] and stop-start == 1 and start+11 in SPEC["panel_slots"]
                    and not any(r["size"] > 1 and r["check"] == "j_batch_split" for r in qc)):
                qc.extend(double_window(start))
            for name, array in arrays.items():
                invalid = ~np.isfinite(values[name])
                if invalid.any():
                    write(path / "nonfinite.json", dict(date=date, start=start, name=name,
                          count=int(invalid.sum()), first_indices=np.argwhere(invalid)[:8]))
                    raise ValueError(f"nonfinite {name} at {date}/{start} in {path}")
                array[start:stop] = values[name]
        if index in SPEC["qc_date_indices"]:
            verify_daily_qc(qc, date, index, flow)
        for key, array in arrays.items():
            np.save(path / key, array)
        csv_table(path / "qc.csv", qc)
        write(path / "windows.json", dict(date=date, sampling_seed=42, road_mean_inflow=flow,
                                         **{k: day[k] for k in ("window_start_slot", "target_slot", "sample_index")}))
    for index, item in enumerate(src["days"]):
        date = item["date"]
        stage.block(date, daily, day=date)
    stage.block("identity", lambda p: np.save(p / "E", table.cpu().numpy()))
