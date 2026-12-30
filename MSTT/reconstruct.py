"""Formal TimeE reconstruction. Run with python -m MSTT.reconstruct."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from MSTT.reconstruction.protocol import CONFIG, VARIANTS


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command",required=True)
    for name in ("run","resume","calibrate","score","deliver","status","_worker","retire"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--batch",required=True)
        cmd.add_argument("--scratch-root", type=Path, help="private local root for the GPU1 streaming policy")
        if name in ("resume","score","deliver"):
            cmd.add_argument("--repair-from", help="authorize a committed infrastructure-only revision of this HEAD")
        if name == "_worker":
            cmd.add_argument("--attempt",required=True)
        elif name == "retire":
            cmd.add_argument("--delivery-commit",required=True)
        elif name != "status":
            cmd.add_argument("--gpus",nargs="+",default=[],help="authorized physical indices or full GPU UUIDs")
            cmd.add_argument("--limit",type=int)
        if name=="run":
            cmd.add_argument("--config",type=Path,default=CONFIG/"reconstruction.json")
            cmd.add_argument("--frequency")
            cmd.add_argument("--variants",nargs="+",choices=VARIANTS)
            cmd.add_argument("--reuse",type=Path)
            cmd.add_argument("--train-roles",nargs="+",choices=list("THLR"))
    for name in ("predict","score-file"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--bundle",type=Path,required=True)
        cmd.add_argument("--opening",type=Path)
        cmd.add_argument("--input",type=Path,required=True)
        cmd.add_argument("--output",type=Path,required=True)
        if name=="score-file":
            cmd.add_argument("--targets",type=Path,required=True)
    return root


def standalone(args):
    import numpy as np
    from experiment_archive import read, record, require, sha
    from reimplementation.common.utils.atomic_io import atomic_write_npz
    from MSTT.reconstruction.bundle import Method, setting_fields
    from MSTT.reconstruction.metrics import Traffic
    output = args.output.resolve()
    require(not output.exists() and not output.is_relative_to(CONFIG.parents[1]), "output must be new, outside Git")
    folder = args.bundle if args.bundle.is_dir() else args.bundle.parent
    require(not output.is_relative_to(folder.resolve()), "cannot write inside a sealed package")
    method = Method.load(args.bundle,opening=args.opening)
    inference = method.inference_sha256
    manifest = sha(folder/"manifest.json")
    setting = setting_fields(method.case)
    keys = ("dataset_id","date","target_slot","edge_ids","sample_index","sampling_seed",*setting)
    with np.load(args.input,allow_pickle=False) as z:
        require(set(keys) <= set(z.files), "missing observation identity")
        meta = {k:z[k] for k in keys}
        require(all(meta[k].ndim == 0 and meta[k].item() == v for k,v in setting.items())
                and meta["dataset_id"].item() == method.case["dataset_id"], "wrong observation setting")
        day = str(meta["date"].item())
        indices = meta["sample_index"]
        seed = meta["sampling_seed"]
        require(seed.ndim == 0 and seed.dtype.kind in "iu" and seed.item() >= 0
                and meta["date"].ndim == meta["dataset_id"].ndim == 0, "day identity")
        require(indices.shape == meta["target_slot"].shape and indices.dtype.kind in "iu"
                and indices.ndim == 1 and len(indices) and indices.min() >= 0
                and np.all(indices[1:]>indices[:-1]), "sample indices")
        if args.command=="predict":
            receipt = Path(str(output)+".json")
            require(not receipt.exists(), "prediction receipt collision")
            require(set(z.files)==set(keys)|{"x_raw","channels"}, "expected observation-only NPZ")
            arrays = method.predict(z["x_raw"],date=day,target_slot=meta["target_slot"],edge_ids=meta["edge_ids"],
                                    channels=z["channels"],dataset_id=meta["dataset_id"].item(),**setting)
            atomic_write_npz(output,**arrays,**meta,manifest=np.asarray(manifest),
                             inference_sha256=np.asarray(inference), channels=np.asarray(method.meta["outputs"]))
            record(receipt, dict(manifest=manifest, inference_sha256=inference, input=sha(args.input), prediction=sha(output),
                                 unit=method.meta["unit"], variants=method.case["variants"], **setting))
        else:
            receipt = read(Path(str(args.input)+".json"))
            require(all(receipt.get(k) == v for k,v in setting.items()), "prediction receipt setting")
            require(receipt["manifest"] == manifest and receipt["prediction"] == sha(args.input)
                    and receipt["inference_sha256"] == z["inference_sha256"].item() == inference
                    and receipt["unit"] == method.meta["unit"] and receipt["variants"] == method.case["variants"],
                    "prediction receipt mismatch")
            require(z["manifest"].item()==manifest and z["channels"].tolist()==method.meta["outputs"]
                    and meta["edge_ids"].tolist()==method.meta["edges"]
                    and meta["dataset_id"].item()==method.case["dataset_id"], "prediction identity")
            with np.load(args.targets,allow_pickle=False) as labels:
                require(all(np.array_equal(labels[k],v) for k,v in meta.items())
                        and np.array_equal(z["channels"],labels["channels"]), "unaligned labels")
                y = labels["Y"]
                require(y.shape==(len(indices),len(method.classes),4), "physical truth axes")
                results = {}
                for variant in method.case["variants"]:
                    meter = Traffic()
                    meter.add(z[variant],y)
                    results[variant] = meter.result()
                record(output,dict(metrics=results,manifest=manifest,inference_sha256=inference,
                                   targets=sha(args.targets),input=sha(args.input),**setting))
    return dict(path=str(output),sha256=sha(output))


def main(argv=None):
    args = parser().parse_args(argv)
    if getattr(args, "scratch_root", None) is not None:
        from MSTT.reconstruction.workspace import activate
        activate(args.batch, args.scratch_root, args.command)
    if args.command=="retire":
        from MSTT.reconstruction.transfer import retire
        result = retire(args.batch,args.delivery_commit)
    elif args.command in ("predict","score-file"):
        result = standalone(args)
    elif args.command=="status":
        from MSTT.reconstruction.scheduler import status
        result = status(args.batch)
    elif args.command=="_worker":
        from MSTT.reconstruction.scheduler import worker
        return worker(args.batch,args.attempt)
    else:
        from MSTT.reconstruction.workflow import run
        if args.limit is not None and args.limit < 1:
            raise ValueError("limit must be positive")
        result = run(args)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    raise SystemExit(main())
