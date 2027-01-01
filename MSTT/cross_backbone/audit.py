"""CPU-only independent readback, calibration, global opening and publication."""
import shutil

import numpy as np
import data_root as dr
import experiment_archive as ar
import experiment_delivery as delivery
import experiment_index as idx
import task_runtime as rt
from experiment_archive import identifier, read, require, sha
from MSTT.model.cross_four import reconstruct, residual, close
from reimplementation.common.utils.atomic_io import atomic_write_npz
from . import data, calibration, metrics, training
from .protocol import (BATCH, FREQ, ROLES, SEEDS, archive, check_fields, closed, final, freeze,
                       information, jobs, plan_path, product, progress, require_access, scratch, unit, work)


def role_block(folder, job, info, split, s, checks):
    path = folder / "predictions" / split / f"seed_{s}.npz"
    expected = read(folder / (split + "_sampling_metrics.json"))
    require(sha(path) == expected["files"][str(s)], path)
    n = info["counts"][split]
    with np.load(path, allow_pickle=False) as z:
        for field, v in dict(run_id=job["run_id"], seed=s, split=split, fit=info["fit_id"],
                             dataset_id=info["dataset_id"], edges_sha256=info["node_sha"]).items():
            require(z[field].item() == v, (path, field))
        require(np.array_equal(z["slot"], np.arange(n)%277+11) and np.array_equal(z["sample"], np.arange(n))
                and np.array_equal(z["dates"], np.repeat(info["days"][split], 277)), path)
        raw, pred, weights = (z[name] for name in ("raw", "final", "weights"))
    require(all(a.shape == (n, 1406, 4) and np.isfinite(a).all() for a in (raw, pred, weights))
            and weights.min() >= 0 and weights.max() <= 1 and np.max(abs(weights.sum(-1)-1)) < 5e-7, path)
    a = np.array([-1., 1., -1., 1.])
    replay = raw - ((raw*a).sum(-1, keepdims=True)*weights)*a
    checks[f"{job['role']}_{s}"] = dict(projection=close(pred, replay, "projection", 1e-3),
        residual=close(residual(pred.astype("f8")), 0., "conservation", 1e-3),
        weight_min=float(weights.min()), weight_max=float(weights.max()),
        weight_std=weights.std(axis=(0,1), dtype="f8").tolist())
    return raw, pred


def verify_role(leaf, cfg, info, split):
    """Read predictions on CPU before accepting any role or publishing its run."""
    job = cfg
    seed_results = read(leaf / f"{split}_sampling_metrics.json")
    meta = read(leaf / "selection.json")
    if split == "validation":
        require(set(seed_results["interventions"]) == set(map(str, SEEDS)), job["name"])
        for proof in seed_results["interventions"].values():
            diff = proof["max_abs"]
            if proof.get("full_panel"):
                require(job["model_name"] == "staeformer" and job["role"] == "L"
                        and proof["passed"] and proof["sensitive"] is False
                        and proof["windows"] == info["counts"][split] == 1108 and max(diff.values()) == 0
                        and proof["observed_channels"] == 6 and proof["native_input_max_abs"] == 0
                        and proof["initial"] == read(leaf / "initialization.json")["initial"]
                        and min(proof["initial_max_abs"][k] for k in ("raw","final")) > 1e-7
                        and max(proof["encoder_max"].values()) < np.finfo("f4").tiny, proof)
                continue
            require(proof["passed"] and (max(diff.values()) == 0 if job["role"] == "R"
                    else min(diff["raw"], diff["final"]) > 1e-7), diff)
    else:
        require(seed_results["primary"] == meta["hashes"]["I"], "primary mismatch")
    checks = {}
    cache = data.load_cache(job["frequency"], info, split, seed_results.get("opening"))
    y = cache["Y"].reshape(5, -1, 1406, 4)
    area = training.mask(info, job["role"])
    for i,s in enumerate(SEEDS):
        raw, pred = role_block(leaf, job, info, split, s, checks)
        truth = y[i][:, area].astype("f8")
        final = np.abs(pred[:, area]-truth)
        values = dict(inflow_mae=final[...,0].mean(), mae=final.mean(),
                      objective_loss=final.mean()+.5*np.abs(raw[:,area]-truth).mean())
        for source in [seed_results["per_seed"]] + ([meta["validation"]] if split == "validation" else []):
            require(max(abs(source[str(s)][k]-v) for k,v in values.items()) <= 2e-5, job["name"])
        checks[job["role"]+"_"+str(s)]["verified"] = values
    return checks


def binds(job):
    return product("seal") / job["case"] / (job["role"] + ".json")


def pin_source(plan, job, info):
    root = work(job)
    cfg = training.configuration(plan, job, info)
    require(read(root / "resolved_config.json") == cfg, job)
    model = training.construct(cfg, info)
    selection = training.qualify(root, cfg, model)
    require(selection == read(root / "selection.json"), "checkpoint trace")
    init = read(root / "initialization.json")
    replay = read(root / "validation_sampling_metrics.json")
    require(read(root / "weights_ready.json") == dict(owner=identifier(cfg), selection=identifier(selection),
            initialization=identifier(init), gradients=sha(root / "gradients.json"), validation=identifier(replay)),
            job["name"])
    require(init["parameters"] == {n:list(p.shape) for n,p in model.named_parameters()} and
            init["core"] == type(model.core).__name__ and init["initial"] != selection["weights"]["I"], job)
    checks = verify_role(root, cfg, info, "validation")
    magnitudes = training.encoder_magnitudes(model)
    if any(v.get("full_panel") for v in replay["interventions"].values()):
        require(all(v.get("encoder_max") == magnitudes for v in replay["interventions"].values()),
                "inconsistent validation sensitivity")
    # The sealed deployment snapshot is self-contained and immutable before opening.
    target = binds(job).with_suffix(".pt")
    if not target.exists():
        ar.atomic(target, (root / training.BEST["I"]).read_bytes())
    require(sha(target) == selection["hashes"]["I"], target)
    sources = ar.snapshot(root)
    body = dict(job=job, config=cfg, selection=selection, files=sources, validation=checks,
                intervention=replay["interventions"], initialization=init, gradients=read(root / "gradients.json"),
                encoder_max=magnitudes)
    return freeze(binds(job), body)


def verify_source(job, cfg, access):
    opening = read(product("test") / "opening.json")
    require_access(access, unit(job["frequency"]), information(job["frequency"]))
    key, role = job["case"], job["role"]
    seal = product("seal") / key / "manifest.json"
    require(sha(seal) == opening["cases"][key]["seal"], key)
    manifest = read(seal)
    require(sha(binds(job)) == manifest["sources"][role] and
            sha(binds(job).with_suffix(".pt")) == manifest["weights"][role], role)
    binding = read(binds(job))
    require(binding["config"] == cfg and binding["job"] == job, key)
    for name, identity in binding["files"].items():
        path = ar.safe(work(job), name)
        require(path.stat().st_size == identity["bytes"] and sha(path) == identity["sha256"], path)
    require(sha(product("validation") / key / "verified.json") == opening["cases"][key]["validation"], key)


def blocks(case, info, split, checks, access):
    cache = data.load_cache(case["frequency"], info, split, access)
    actual = list(data.panel(case, info, split))
    n = len(info["days"][split])
    for i, s in enumerate(SEEDS):
        values = {}
        for role, job in case["jobs"].items():
            root = work(job) if split == "validation" else final(job)
            values[role+"_raw"], values[role] = role_block(root, job, info, split, s, checks)
        for j in range(n):
            k = i*n+j
            key = actual[k]
            require(cache["date"][k] == key["date"] and cache["seed"][k] == key["seed"] == s, key)
            y = cache["Y"][k]
            x = cache["raw"][k, 11:, :, :4]
            area = slice(j*277, (j+1)*277)
            block = {role:v[area] for role,v in values.items()}
            yield key, dict(**block, X=x), y


def calibrate(case, info, folder):
    closed()
    path = folder / "calibration.json"
    groups = np.asarray(info["groups"]["values"])
    training_rows = info["training"]
    if not path.exists():
        panel = (dict(**block, split=key["split"], Y=y) for key,block,y in
                 blocks(case, info, "validation", {}, None))
        params, proof = calibration.fit(panel, groups, training_rows, case["variants"])
        freeze(path, dict(params=params, proof=proof, case=case["key"], fit_id=info["fit_id"],
                sources={r:sha(binds(job)) for r,job in case["jobs"].items()}))
    body = read(path)
    check_fields(body, dict(case=case["key"], fit_id=info["fit_id"],
                 sources={r:sha(binds(job)) for r,job in case["jobs"].items()}), case["key"])
    require(calibration.parameters(body["proof"], training_rows, ["four"], 7789240) == body["params"], path)
    return body


def independent(block, groups, p):
    t,r,x = (block[k].astype("f8") for k in "TRX")
    high = groups >= 2
    weights = np.where(high, p["alpha_H"], p["alpha_L"])[:, None]
    expert = np.where(high[:,None], block["H"], block["L"])
    base = (1-weights)*t + weights*expert
    delta = (p["lambda"]*(r-base) + p["b"]*(x-p["p"]*r))[...,:2]
    q = base.copy()
    q[..., :2] += .5 * delta.sum(axis=-1, keepdims=True)
    shift = block["four"]-block["four_P"]
    return dict(P=close(base, block["four_P"], "P disk"), delta=close(delta, block["four_delta"], "delta disk"),
                Q=close(q, block["four"], "Q disk"), stocks=close(shift[...,2:], 0., "stocks", 0.),
                sync=close(shift[...,0], shift[...,1], "same shift"))


def score_case(plan, case, split, access=None):
    key, f = case["key"], case["frequency"]
    info = information(f)
    folder = product(split) / key
    groups = np.asarray(info["groups"]["values"])
    if split == "validation":
        closed()
        pins = {r:pin_source(plan, case["jobs"][r], info) for r in ROLES}
        fit = calibrate(case, info, folder)
        params = fit["params"]
        weights = {r:sha(binds(j).with_suffix(".pt")) for r,j in case["jobs"].items()}
        require(len(set(weights.values())) == 4, "shared checkpoint")
        freeze(product("seal") / key / "manifest.json", dict(plan=sha(plan_path()), case=case, sources=pins,
               weights=weights, params=params, fit=sha(folder / "calibration.json"), inputs=identifier(info)))
    else:
        require_access(access, unit(f), info)
        manifest = product("seal") / key / "manifest.json"
        require(sha(manifest) == read(product("test") / "opening.json")["cases"][key]["seal"], key)
        params = read(manifest)["params"]
    checks = {}
    hashes = {}
    def replay():
        for k,block,y in blocks(case, info, split, checks, access):
            path = folder / "predictions" / (k["name"] + ".npz")
            if not path.exists():
                out = reconstruct(block, block["X"], groups, params)
                atomic_write_npz(path, **out, identity=identifier(k), edge_ids=np.asarray(info["edges"]),
                                 target_slot=np.arange(11,288), offset=k["offset"], parameters=identifier(params))
            with np.load(path, allow_pickle=False) as z:
                require(z["identity"].item() == identifier(k) and z["edge_ids"].tolist() == info["edges"]
                        and z["parameters"].item() == identifier(params) and z["offset"].item() == k["offset"]
                        and np.array_equal(z["target_slot"], np.arange(11,288)), path)
                block.update({name:z[name] for name in ("four_P","four_delta","four")})
            proof = independent(block, groups, params)
            hashes[k["name"]] = dict(key=k, sha256=sha(path), Y=data.digest(y), X=data.digest(block["X"]), qc=proof)
            yield k, block, y, hashes[k["name"]]["Y"]
    scores = metrics.score(case, info, split, replay())
    points = sum(row["four"]["points"] for row in scores["per_seed"].values())
    require(points == (7789240 if split == "validation" else 9736550) and
            len(hashes) == (20 if split == "validation" else 25), key)
    if split == "validation":
        gaps = {r:metrics.replay_selection(scores, r, read(binds(j))["selection"])
                for r,j in case["jobs"].items()}
        require(abs(scores["summary"]["four_P"]["I_mae"]["mean"] -
                 .5*(fit["proof"]["H"]["objective"]+fit["proof"]["L"]["objective"])) < 1e-10, key)
    else:
        gaps = {}
    digest = freeze(folder / "scores.json", scores)
    return freeze(folder / "verified.json", dict(passed=True, case=key, params=params, points=points, checks=checks,
                  files=hashes, selection=gaps, scores=digest, access=access, input_sha=identifier(info)))


def before_test(plan):
    from .references import inspect_native, inspect_timee
    from .controller import revision
    path = product("test") / "opening.json"
    if path.exists():
        opening = read(path)
        require(opening["plan"] == sha(plan_path()) and set(opening["cases"]) == set(plan["cases"]), path)
        for receipt in opening["receipts"].values():
            ar.verify(receipt)
    else:
        closed()
        progress("validation", "48 项主轮已回载，逐条件复算和标定")
        cases = {}
        for key, case in plan["cases"].items():
            folder = product("validation") / key
            if not (folder / "verified.json").exists():
                score_case(plan, case, "validation")
            proof = read(folder / "verified.json")
            seal = product("seal") / key / "manifest.json"
            manifest = read(seal)
            require(proof["passed"] and sha(folder / "scores.json") == proof["scores"] and
                    manifest["plan"] == sha(plan_path()) and manifest["case"] == case and
                    manifest["params"] == proof["params"] and sha(folder / "calibration.json") == manifest["fit"]
                    and proof["input_sha"] == manifest["inputs"] == plan["inputs"][case["frequency"]], key)
            for name, entry in proof["files"].items():
                require(sha(folder / "predictions" / (name+".npz")) == entry["sha256"], name)
            for role, job in case["jobs"].items():
                require(sha(binds(job)) == manifest["sources"][role] and
                        sha(binds(job).with_suffix(".pt")) == manifest["weights"][role] and
                        ar.snapshot(work(job)) == read(binds(job))["files"], job["name"])
            cases[key] = dict(seal=sha(seal), validation=sha(folder / "verified.json"))
            progress("validation", f"{len(cases)}/12 已核验 · {key} · {proof['points']} 点")
        require(len(cases) == 12 and inspect_native(plan["cases"]) == plan["references"]["native"] and
                inspect_timee() == plan["references"]["timee"], "validation coverage or control changed")
        data._digest_file.cache_clear()
        for f in FREQ:
            info = information(f)
            require(identifier(info) == plan["inputs"][f] and
                    all(sha(data.cache_file(f,s)) == info["cache"][s]["sha256"] for s in ("train","validation")), f)
            data.verify_inputs(unit(f), info)
        revision(plan)
        receipts = {"plan":read(scratch() / "receipts/plan.json")}
        ar.verify(receipts["plan"])
        identity = dict(plan=sha(plan_path()), cases=cases,
                        runs={j["result_rel"]:sha(binds(j)) for j in jobs(plan)})
        for stage in ("seal", "validation"):
            receipts[stage] = archive(stage, identity, "12 套独立标定与验证 · 60 采样 · 48 个主轮来源均已核验")
        opening = dict(batch=BATCH, code=idx.head(), time=idx.timestamp(), plan=sha(plan_path()),
                       cases=cases, receipts=receipts, inputs=plan["inputs"])
        freeze(path, opening)
    freeze(scratch() / "opened.json", opening)
    access = identifier(opening)
    progress("opening", f"12/12 通过 · {opening['time']} · {access}")
    labels = [data.test_cache(f, access)["truth"] for f in FREQ]
    require(all(v == labels[0] for v in labels), "cross-frequency test truth")
    return access


def contract(root):
    rt.metadata_complete(root)
    body = read(root / "run_metadata.json")
    require(body["batch"] == BATCH and body["opening"] == identifier(read(product("test") / "opening.json"))
            and body["epochs"] == len(read(root / "training_history.json")), root)
    digest = read(root / "run_manifest.json")
    files = ar.snapshot(root)
    files.pop("run_manifest.json")
    require(digest == files, root)


def publication(job):
    return scratch() / "published" / (job["name"]+".json")


def publish(plan, job):
    root = work(job)
    if not publication(job).exists():
        cfg = training.configuration(plan, job, information(job["frequency"]))
        if not (root / "run_manifest.json").exists():
            access = identifier(read(product("test") / "opening.json"))
            verify_source(job, cfg, access)
            info = information(job["frequency"])
            selection = training.qualify(root, cfg, training.construct(cfg, info))
            test = verify_role(root, cfg, info, "test")
            freeze(root / "test_checks.json", test)
            freeze(root / "run_metadata.json", dict(status="completed", batch=BATCH, opening=access,
                   result_rel=job["result_rel"], parameter_count=read(root/"initialization.json")["count"],
                   **selection))
            freeze(root / "run_manifest.json", ar.snapshot(root))
        contract(root)
        target = rt.publish_result(job["run_id"], job["result_rel"], contract=contract, cleanup=False)
        status = rt.read_publish_status(job["run_id"])
        require(target == final(job) and status["phase"] == "published" and
                ar.verify(status["training_archive"]) == target, "official publication")
        freeze(publication(job), status["training_archive"])
    receipt = read(publication(job))
    require(ar.verify(receipt) == final(job), job)
    item = delivery.training_event(job["result_rel"])
    meta = read(final(job) / "run_metadata.json")
    require(item["archive"] == receipt and meta["result_rel"] == job["result_rel"], job)
    item.update(code=", ".join(meta["revisions"]), scope=f"主副选轮、回载、五采样复算通过 · {meta['epochs']} 轮")
    idx.update(item)
    return receipt


def verify_dispatch(plan, state):
    require(not state["active"] and state["cap"] == 4 and state["batch"] == BATCH, "incomplete GPU queue")
    success = {}
    peak = 0
    for event in state["events"]:
        cards = event["active"]
        peak = max(peak, len(cards))
        require(len(cards) == len(set(cards.values())) <= 4 and set(cards.values()) <= set(plan["cards"]), cards)
    for task in state["exits"]:
        token = task["token"]
        log = scratch() / "attempts" / token
        require(task["binding"] == plan["locks"][task["uuid"]], task)
        if task["status"] == "complete":
            info = read(log / "started.json")
            result = read(log / "result.json")
            require(info["uuid"] == task["uuid"] == result["uuid"] and info["pid"] == task["process"]["pid"]
                    and task["exit"] in (0, None) and result["success"] and task["id"] not in success, task)
            success[task["id"]] = dict(attempt=token, uuid=task["uuid"], seconds=result["seconds"],
                                       peak_mib=result["peak_mib"], code=task["code"])
    expected = {stage+"_"+j["name"] for j in jobs(plan) for stage in ("train","test")}
    require(success.keys() == expected and 0 < peak <= 4, "GPU stage accounting")
    return dict(peak=peak, successes=success, attempts=len(state["exits"]), waits=state["waits"])


def finish(plan, access, state):
    from .report import write
    from .references import scalars
    from .protocol import REPORT
    from .controller import revision
    folder = product("test")
    dispatch = verify_dispatch(plan, state)
    runs = {}
    for job in jobs(plan):
        receipt = read(publication(job))
        require(ar.verify(receipt) == final(job) and delivery.accepted(delivery.training_event(job["result_rel"])), job)
        require(read(final(job) / "run_manifest.json") == read(work(job) / "run_manifest.json"), "copy mismatch")
        runs[job["result_rel"]] = receipt
    require(len(runs) == 48, "publication coverage")
    freeze(folder / "runs.json", runs)
    freeze(folder / "dispatch.json", state)
    freeze(folder / "gpu_qc.json", dispatch)
    for name in ("attempts", "repairs", "failures", "logs"):
        if (scratch()/name).exists() and not (folder / "REPORT.md").exists():
            shutil.copytree(scratch()/name, folder/name, dirs_exist_ok=True)
    progress("scoring", "48 项已发布及回读，按同采样对照独立评分")
    summaries = {}
    for key, case in plan["cases"].items():
        root = folder / key
        if not (root/"verified.json").exists():
            score_case(plan, case, "test", access)
        proof = read(root / "verified.json")
        require(proof["passed"] and proof["access"] == access and proof["points"] == 9736550
                and sha(root / "scores.json") == proof["scores"] and len(proof["files"]) == 25 and
                all(sha(root/"predictions"/(name+".npz")) == v["sha256"] for name,v in proof["files"].items()), key)
        summaries[key] = sha(root / "verified.json")
        progress("scoring", f"{len(summaries)}/12 · {key} · 五采样 9,736,550 点")
    old = scalars(plan, access)
    freeze(folder / "controls.json", old)
    revision(plan)
    report = write(plan, old, dispatch)
    receipts = read(folder / "opening.json")["receipts"]
    for receipt in receipts.values():
        ar.verify(receipt)
    audit = archive("test", dict(plan=sha(plan_path()), runs=runs, opening=access, cases=summaries),
                    "12 条件 · 60 测试采样 · I2I 12 格、TimeE s42 四格 · 逐点复算与设备核对通过", report)
    for job in jobs(plan):
        item = delivery.training_event(job["result_rel"])
        item.update(audit_receipt=audit, report_link=REPORT.removeprefix("analysis/"))
        idx.update(item)
        require(delivery.accepted(item), job)
    for stage in ("plan", "seal", "validation", "test"):
        rel = str(product(stage).relative_to(dr.output_root()))
        require(delivery.accepted(idx.event("audit", rel, BATCH)), stage)
    progress("delivery", "48 训练、12 标定、验证及测试各 60 采样和四代归档均已核验，报告与索引已写入")
    freeze(scratch() / "accepted.json", dict(batch=BATCH, runs=runs, receipts=dict(**receipts, test=audit),
           report=REPORT, report_sha256=sha(dr.code_root()/REPORT), dispatch=dispatch, code=idx.head()))
