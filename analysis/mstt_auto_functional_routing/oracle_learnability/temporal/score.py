"""Fixed checkpoint replay. Each intervention changes one slot of the router only."""
from uuid import uuid4

import torch

from MSTT.model.temporal_router import TemporalRouter
from ..frozen.store import arrays, checked, progress, seal, tag, unseal
from ..protocol import SIZE, read, require, write
from .budget import boundary
from .cache import frozen_identity, predictor, stamp
from .design import MAE
from .fit import day, logits_for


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


def score(req, folder):
    inp = req["inputs"]
    lock = read(checked(inp["selection"]))
    cache = read(checked(inp["cache"]))
    view = read(checked(lock["dataset"]))
    require(cache["dataset"] == lock["dataset"] and lock["key"] == view["key"], "scoring identity")
    ctx = predictor(view)
    require(frozen_identity(ctx.model) == cache["frozen_sha"], "frozen model mismatch")
    models = {}
    for method, item in lock["methods"].items():
        best = read(checked(item))["best"][MAE]
        model = TemporalRouter(method, ctx.model)
        model.load_state_dict(torch.load(checked(best["file"]), map_location="cpu", weights_only=True), strict=True)
        models[method] = model.cuda().eval()
    tsf = any(m.startswith("T-") for m in models)
    light = any(not m.startswith("T-") for m in models)
    index = {r["block"]: r for r in cache["blocks"]}
    entries = []
    for b in view["blocks"]:
        if b["split"] != inp["split"]:
            continue
        boundary(req, 90)
        row = index[tag(b)]
        progress(req, phase="score", completed=len(entries), block=tag(b))
        identity = dict(signature=req["signature"], block=tag(b), candidate_sha=row["file"]["sha256"],
                        target_sha=b["target_sha"], sequence_sha=row["sequence_sha"])
        base = folder.parent/"days"/tag(b)
        for marker in sorted(base.glob("*/done.json")):
            try:
                entry = unseal(marker, identity)
                require(stamp(entry["file"]) == entry["file"], "changed decision")
                checked(entry["file"])
                break
            except (ValueError, FileNotFoundError, KeyError) as exc:
                print("invalid decision", marker, repr(exc), flush=True)
        else:
            data = day(ctx, view, b, row, tsf, light)
            if light:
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
            dest = base/uuid4().hex
            entry = dict(**identity, interventions=effects, file=stamp(arrays(dest/"decisions.npz", outputs)))
            checked(entry["file"])
            seal(dest/"done.json", entry)
            del data
        entries.append(entry)
    require(len(entries) == (25 if inp["split"] == "test" else 20)
            and frozen_identity(ctx.model) == cache["frozen_sha"], "incomplete scoring")
    write(folder/"decision_manifest.json", dict(**inp, files=entries))
