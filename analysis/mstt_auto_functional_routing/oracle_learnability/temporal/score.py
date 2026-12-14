"""Fixed checkpoint replay. Each intervention changes one slot of the router only."""
from concurrent.futures import ThreadPoolExecutor

import torch

from MSTT.model.temporal_router import TemporalRouter
from ..frozen.store import checked, progress, seal, tag
from ..protocol import SIZE, digest, read, require, write
from .cache import archive_arrays, frozen_identity, predictor
from .design import boundary, MAE, methods
from .fit import data_view, logits_for
from .resident import batch_from, mapping, portion


@torch.inference_mode()
def intervene(model, data, base, size):
    e = data["error"].cuda()
    oracle = e.min(1).values.mean()
    original = base.argmax(1)
    mae = e.gather(1, original[:, None]).mean()
    rows = []
    for t in range(12):
        chunks = []
        for i in range(0, SIZE, size):
            z = data["flat"][i:i+size].clone()
            z.view(-1, 12, 96)[:, t] = data["mean"][i:i+size].cuda()
            chunks.append(model(z))
        logits = torch.cat(chunks)
        require(torch.isfinite(logits).all().item(), "nonfinite intervention")
        route = logits.argmax(1)
        changed = e.gather(1, route[:, None]).mean()
        diff = (logits-base).double()
        rows.append(dict(slot=t, rows=SIZE, mean_abs_logit_change=float(diff.abs().mean()),
                         logit0_change=float(diff[:, 0].mean()), logit1_change=float(diff[:, 1].mean()),
                         flip_rate=float((route != original).double().mean()), base_mae=float(mae),
                         inflow_mae=float(changed), mae_change=float(changed-mae),
                         regret=float(changed-oracle), regret_change=float(changed-mae)))
    return rows


def load_models(ctx, lock):
    require(set(lock["methods"]) == set(methods(lock["key"])) and not lock["missing"], "selection coverage")
    models = {}
    for method, item in lock["methods"].items():
        best = read(checked(item))["best"][MAE]
        model = TemporalRouter(method, ctx.model)
        model.load_state_dict(torch.load(checked(best["file"]), map_location="cpu", weights_only=True), strict=True)
        models[method] = model.cuda().eval()
    return models


@torch.inference_mode()
def score_day(req, ctx, models, batch, labels, flat):
    data = data_view(ctx, labels, batch, flat)
    data["flat"] = data["flat"].cuda()
    data["mean"] = data["mean"].cuda()
    outputs, effects = {}, {}
    for m, model in models.items():
        size = req["plan"]["tsf"]["eval_batch_size"] if model.encoder else req["plan"]["light"]["batch_size"]
        logits = logits_for(model, m, data, size)
        prefix = m+"_"+MAE+"_"
        outputs[prefix+"logits"] = logits.cpu().numpy()
        outputs[prefix+"route"] = logits.argmax(1).byte().cpu().numpy()
        outputs[prefix+"probability"] = logits.double().softmax(1).cpu().numpy()
        if m.startswith("F"):
            effects[m] = intervene(model, data, logits, size)
    error = data["error"].numpy()
    outputs.update(error=error, delta=error[:, 1]-error[:, 0], inflow=data["inflow"].numpy())
    return outputs, effects


def persist_decisions(dest, signature, row, b, outputs, effects):
    entry = dict(signature=signature, block=tag(b), candidate_sha=row["file"]["sha256"],
                 target_sha=b["target_sha"], sequence_sha=row["sequence_sha"], interventions=effects,
                 file=archive_arrays(dest/"decisions.npz", outputs))
    seal(dest/"done.json", entry)
    return entry


def score(req, folder):
    inp = req["inputs"]
    lock = read(checked(inp["selection"]))
    cache = read(checked(inp["cache"]))
    view = read(checked(lock["dataset"]))
    require(cache["dataset"] == lock["dataset"] and lock["key"] == view["key"]
            and lock["cache"] == inp["cache"] and inp["split"] in ("train", "validation"), "scoring identity")
    ctx = predictor(view)
    require(frozen_identity(ctx.model) == cache["frozen_sha"], "frozen model mismatch")
    models = load_models(ctx, lock)
    memory = mapping(req)
    entries = []
    pending = None
    with ThreadPoolExecutor(max_workers=1) as writer:
        for i, row in enumerate(cache["blocks"]):
            b = view["blocks"][i]
            if b["split"] != inp["split"]:
                continue
            boundary(req)
            require(tag(b) == row["block"] and digest(b) == row["source"]
                    and b["sequence_sha"] == row["sequence_sha"], "resident alignment")
            progress(req, phase="score", completed=i%20, block=tag(b))
            part = portion(memory, i)
            outputs, effects = score_day(req, ctx, models, batch_from(part), part, part["flat"])
            if pending is not None:
                entries.append(pending.result())
            dest = folder.parent/"days"/tag(b)/req["generation"]
            pending = writer.submit(persist_decisions, dest, req["signature"], row, b, outputs, effects)
        entries.append(pending.result())
    require(len(entries) == 20 and frozen_identity(ctx.model) == cache["frozen_sha"], "incomplete scoring")
    write(folder/"decision_manifest.json", dict(**inp, files=entries))
