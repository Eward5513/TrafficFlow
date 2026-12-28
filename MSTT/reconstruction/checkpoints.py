"""Training-only evidence. These checks never ask the completion contract for test status."""
from __future__ import annotations

import json

from experiment_archive import identifier, read, require, sha
from reimplementation.common.utils.atomic_io import atomic_write_json
from reimplementation.common.utils.checkpoint import load_checkpoint
from .protocol import TASK, check_fields

LAST = "last_checkpoint.pt"
PROGRESS = "committed_epoch.json"
BEST = {"I": "best_checkpoint.pt", "J": "best_by_loss_checkpoint.pt"}


def _records(cfg):
    if "forecast_supervision" in cfg:
        return "forecast_owner.json", "forecast_init.json", "forecast_selection.json"
    return "owner.json", "initialization.json", "selection.json"


def progress(root, payload):
    owner, init, _ = _records(payload["config"])
    return dict(run_id=payload["config"]["run_id"], epoch=payload["epoch"],
                owner=sha(root/owner), initialization=sha(root/init),
                history=identifier(payload["history"]), last=sha(root/LAST))


def mark_committed(root, payload):
    # last is atomically installed first. A crash can leave this receipt one commit behind.
    atomic_write_json(root/PROGRESS, progress(root, payload))


def _validate_last(root, cfg, payload):
    rows = payload["history"]
    epoch = payload["epoch"]
    forecast = "forecast_supervision" in cfg
    identity = "forecast_supervision" if forecast else "reconstruction"
    check_fields(payload["config"], {k:cfg[k] for k in (
        "run_id", "result_rel", "experiment_id", identity, "model_seed", "train_sampling_seed",
        "evaluation_sampling_seeds", "epochs")}, root/LAST)
    if forecast:
        from MSTT.data.base_h1 import check_checkpoint, manifest
        check_checkpoint(payload, cfg)
        graph = manifest(cfg["forecast_data"])["graph_sha"]
        data = identifier(cfg["forecast_data"])
        panel = cfg["evaluation_sampling_seeds"]
    else:
        tag = cfg["reconstruction"]
        graph, data, panel = tag["graph"], tag["data"], tag["panels"]["validation"]
    task = TASK
    if forecast and "four" in cfg["forecast_data"]:
        from MSTT.data.four_h1 import TASK as task
    check_fields(payload, dict(task=task, seed=cfg["model_seed"], model_seed=cfg["model_seed"],
                 train_sampling_seed=cfg["train_sampling_seed"], evaluation_sampling_seeds=panel,
                 graph_sha256=graph, data_file_sha256=data,
                 normalization_sha256=cfg["normalization_sha256"]), root/LAST)
    require(0 <= epoch < cfg["epochs"] and [r["epoch"] for r in rows] == list(range(epoch+1)),
            f"invalid committed history {root}")
    rng = payload["rng_state"]
    require(payload["model_state_dict"] and payload["optimizer_state_dict"]["state"]
            and payload["optimizer_state_dict"]["param_groups"] and payload["scheduler_state_dict"]
            and all(rng.get(k) is not None for k in ("python","numpy","torch","loader")) and rng.get("cuda"),
            f"incomplete optimizer, scheduler or RNG state {root}")
    check_fields(payload["scheduler_state_dict"], dict(last_epoch=epoch+1, t_initial=cfg["epochs"]), root/LAST)
    for role, field, prefix in (("I","selection_value","best"), ("J","val_objective_loss","best_by_loss")):
        winner = min(rows, key=lambda row: row[field])
        index = winner["epoch"]
        require(payload[prefix+"_epoch"] == index and payload[prefix+"_metric"] == winner[field],
                f"last disagrees with {role} selection {root}")
        installed = root/BEST[role]
        pending = installed.with_suffix(".pending.pt")
        # A new pending winner may still be ahead of last. Only accept the committed winner.
        candidate = installed
        if pending.is_file():
            staged = load_checkpoint(pending)
            if forecast:
                check_checkpoint(staged, cfg)
            if staged["epoch"] == index:
                candidate = pending
        ck = load_checkpoint(candidate)
        if forecast:
            check_checkpoint(ck, cfg)
        check_fields(ck, dict(epoch=index, selection_metric_value=winner[field],
                     selection_rule="best_by_inflow" if role == "I" else "best_by_loss"), candidate)
        check_fields(ck["config"], {k:cfg[k] for k in ("run_id", identity)}, candidate)
        require(identifier(ck["history"]) == identifier(rows[:index+1]), f"winner history mismatch {candidate}")
        weights = payload["model_state_dict"]
        require(weights.keys() == ck["model_state_dict"].keys() and
                all(t.shape == weights[k].shape and t.dtype == weights[k].dtype
                    for k,t in ck["model_state_dict"].items()), f"incompatible recovery weights {root}")
    return rows


def resume_checkpoint(root, cfg):
    """Distinguish a fresh/unfinished first epoch from lost committed work before any writes."""
    meta = read(root/"run_metadata.json") if (root/"run_metadata.json").exists() else {}
    committed = int(meta.get("committed_epoch", -1))
    owner, init, selection = _records(cfg)
    require(not (root/selection).exists(), f"selection already locked {root}")
    if not (root/LAST).exists():
        evidence = [name for name in (*BEST.values(), PROGRESS, "training_finished.json",
                    "training_history.json", "training_history.csv") if (root/name).exists()]
        log = root/"training_log.jsonl"
        require(not evidence and committed < 0 and not meta.get("epochs_in_history")
                and meta.get("status") not in ("weights_ready", "completed")
                and not (log.exists() and log.stat().st_size),
                f"missing {root/LAST} with committed progress {evidence}, preserve the run")
        # Only a staged first winner can precede the very first commit.
        for name in BEST.values():
            pending = (root/name).with_suffix(".pending.pt")
            if pending.exists():
                ck = load_checkpoint(pending)
                require(ck["epoch"] == 0 and ck["config"]["run_id"] == cfg["run_id"], pending)
        return None

    payload = load_checkpoint(root/LAST)
    rows = _validate_last(root, cfg, payload)
    require((root/init).is_file() and (root/"resolved_config.json").is_file()
            and committed <= payload["epoch"], f"missing provenance or rolled back last {root}")
    if (root/"training_history.json").exists():
        history = read(root/"training_history.json")
        require(len(history) <= len(rows) and identifier(history) == identifier(rows[:len(history)]),
                f"history contradicts last {root}")
    if (root/"training_finished.json").exists():
        require(len(rows) == cfg["epochs"], f"last predates training completion {root}")
    if (root/PROGRESS).exists():
        old = read(root/PROGRESS)
        if old["epoch"] == payload["epoch"]:
            require(old == progress(root, payload), f"changed last {root}")
        else:
            check_fields(old, dict(run_id=cfg["run_id"], epoch=payload["epoch"]-1,
                                   initialization=sha(root/init), owner=sha(root/owner),
                                   history=identifier(rows[:-1])), root/PROGRESS)
    else:
        require(payload["epoch"] == 0, f"missing commit receipt {root}")
    return payload


def recovery_record(root, cfg, rows):
    """Bind the final state and all committed epochs, including non-winners, to selection."""
    last = load_checkpoint(root/LAST)
    committed = _validate_last(root, cfg, last)
    require(identifier(rows) == identifier(committed) and len(rows) == cfg["epochs"]
            and read(root/PROGRESS) == progress(root,last)
            and not any((root/name).with_suffix(".pending.pt").exists() for name in BEST.values()),
            f"training commit mismatch {root}")
    check_fields(read(root/"training_finished.json"), dict(status="training_finished", run_id=cfg["run_id"],
                 committed_epoch=len(rows)-1, epochs_required=len(rows), early_stopped=False,
                 history_epochs=len(rows)), root)
    with (root/"training_log.jsonl").open(encoding="utf-8") as stream:
        logged = [json.loads(line) for line in stream]
    expected = [dict(stage="epoch", task=cfg["task"], rate=cfg["penetration"], **row) for row in rows]
    require(identifier(logged) == identifier(expected), f"epoch log differs from committed history {root}")
    owner, init, _ = _records(cfg)
    return {name:sha(root/name) for name in (LAST, PROGRESS, init,
            "training_finished.json", "training_log.jsonl", "training_history.csv", owner)}


def verify_selected(root, sealed):
    """Recheck the exact files already strictly qualified at sealing, even on staging copies."""
    selection = sealed["selection"]
    require(selection["last_present"] and read(root/"selection.json") == selection,
            f"missing recovery commitment or changed selection {root}")
    expected = dict(selection["recovery"])
    require({LAST, PROGRESS, "initialization.json", "training_finished.json"} <= expected.keys()
            and expected["initialization.json"] == sealed["initialization"]
            and selection["hashes"]["I"] == sealed["checkpoint"], f"invalid sealed evidence {root}")
    expected.update({"training_history.json":selection["history"], "resolved_config.json":selection["config"],
                     **{name:selection["hashes"][key] for key,name in BEST.items()}})
    for name, digest in expected.items():
        path = root/name
        require(path.is_file() and sha(path) == digest, f"missing or changed sealed training file {path}")
