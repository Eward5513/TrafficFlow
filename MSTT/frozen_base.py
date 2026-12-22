"""One-way, verified transfer of three Adaptive0 tables. Never restore parent training state."""
import torch

from data_root import output_root, resolve_role_path
from MSTT.class_time_config import parameter_total
from MSTT.class_time_data import (
    DATA_IDENTITY, FROZEN, PHYSICAL, RATE, TASK, array_sha256, canonical_parent, file_sha256, read_json, require,
)
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import atomic_json

BASE = {"nid": ("embedding.node_embedding.weight", (1406, 16)),
        "tod": ("embedding.time_tables.tod", (288, 8)),
        "jointhour": ("embedding.time_tables.jointhour", (48, 8))}
NAMES = {name for name, _ in BASE.values()}


def hashes(state):
    result = {}
    for key, (name, shape) in BASE.items():
        table = state[name].detach().cpu()
        require((tuple(table.shape), table.dtype, bool(table.isfinite().all())), (shape, torch.float32, True), name)
        result[key] = array_sha256(table.numpy())
    return result


def load_parent(manifest, train_sha=None):
    from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.single_frequency_stage2 import audit_anchor, audited_source
    from analysis.mstt_temporal_mix_e_stage2_audit.sources import HISTORY
    from reimplementation.common.utils.checkpoint import load_checkpoint
    from MSTT.config import task_spec
    from MSTT.data.dataset import train_data_sha256, validate_state_package
    from task_runtime import validate_task_id

    source = manifest["source"]
    from data_root import resolve_training
    root = resolve_training(canonical_parent(output_root(), source) / validate_task_id(source["run_id"]))
    path = root / "best_checkpoint.pt"
    require(root.resolve(), root, "parent directory")
    require(path.resolve(), path, "parent checkpoint")
    require(path.stat().st_dev, output_root().stat().st_dev, "parent storage")
    proof = audited_source(manifest["frequency"], output_root(), audit_anchor(HISTORY))
    for field, value in proof["source"].items():
        require(source[field], value, f"parent {field}")
    for field in DATA_IDENTITY:
        require(manifest[field], proof["identity"][field], field)
    require(manifest["source_audit_manifest_sha256"], proof["audit_sha"], "parent audit")
    payload = load_checkpoint(path, map_location="cpu")
    require(file_sha256(path), source["checkpoint_sha256"], path)
    cfg = read_json(root / "resolved_config.json")
    window = resolve_role_path(cfg["data_root"], role="input", parameter="parent windows")
    package = validate_state_package(window, num_nodes=1406, n_his=12)
    if train_sha is None:
        train_sha = train_data_sha256(window, RATE, task_spec(TASK), package["days"]["train"])
    fields = dict(task=TASK, penetration_rate=RATE, physical_definition_version=PHYSICAL,
                  graph_sha256=manifest["graph_sha256"], normalization_sha256=package["state_normalization_sha256"],
                  data_file_sha256=train_sha, model_seed=42, train_sampling_seed=42,
                  evaluation_sampling_seeds=source["evaluation_sampling_seeds"], epoch=source["epoch"],
                  selection_rule="best_by_inflow")
    for field, value in fields.items():
        require(payload[field], value, f"parent {field}")
    for field in ("run_id", "experiment_id", "dataset_id", "calendar_sha256", "schedule_sha256",
                  "input_normalization_mode", "d_model", "use_adaptive_embedding"):
        require(payload["config"][field], cfg[field], f"parent config {field}")
    require(cfg["input_normalization_mode"], "zscore", "input normalization")
    require(cfg["d_model"], 64, "Adaptive0 width")
    require(cfg["use_adaptive_embedding"], False, "Adaptive0")
    require(payload["config"].get("use_class_time_embedding", False), False, "unexpected parent ST")
    require(not any(k.startswith(("adaptive.", "class_time.")) for k in payload["model_state_dict"]),
            True, "unexpected parent tail")
    dataset = window.parents[3]
    aux = file_sha256(dataset / "all_sp_c_normalization.json")
    require(aux, read_json(dataset / "all_sp_c_ready.json")["normalization_sha256"], "input scaler")
    target = file_sha256(dataset.parents[1] / "shared/target_normalization.json")
    require(target, read_json(window / "state_normalization.json")["target_source_sha256"], "target scaler")
    state = payload["model_state_dict"]
    values = hashes(state)
    require(values["nid"], source["nid_sha256"], "classification NID")
    return dict(policy=FROZEN, source=source, hashes=values, data_file_sha256=train_sha,
                normalization_sha256=fields["normalization_sha256"], input_scaler_sha256=aux,
                target_scaler_sha256=target, config_sha256=file_sha256(root / "resolved_config.json")), state


def freeze(model):
    for name in NAMES:
        model.get_parameter(name).requires_grad_(False)


@torch.no_grad()
def initialize(run, model, resuming):
    parent, state = load_parent(run.class_time_manifest, run.data_file_sha256)
    require(parent, run.config["class_time_parent"], "pinned parent")
    if resuming:
        return  # the only source of child weights is its own last checkpoint
    before = hashes(model.state_dict())
    comparisons = {}
    for key, (name, _) in BASE.items():
        param = model.get_parameter(name)
        param.copy_(state[name])
        value = param.detach().cpu()
        require(torch.equal(value, state[name]), True, name)
        comparisons[key] = dict(equal=True, max_abs=float((value-state[name]).abs().max()),
                                requires_grad=param.requires_grad, name=name)
    child = hashes(model.state_dict())
    require(child, parent["hashes"], "bitwise transfer")
    atomic_json(run.run_dir / "monitoring/class_time/freeze_lineage.json",
                dict(parent=parent, random_before_copy=before, copied=child, comparisons=comparisons))


def topology(model, optimizer, config):
    params = dict(model.named_parameters())
    excluded = NAMES if config.get("class_time_parent") else set()
    require({n for n, p in params.items() if not p.requires_grad}, excluded, "frozen names")
    reverse = {id(p): n for n, p in params.items()}
    groups = [[reverse[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    require(sorted(n for group in groups for n in group), sorted(params.keys() - excluded), "optimizer membership")
    for param in optimizer.state:
        require(reverse[id(param)] not in excluded, True, "optimizer moments")
    for name in excluded:
        require(params[name].grad is None, True, f"frozen gradient {name}")
    total = sum(p.numel() for p in params.values())
    trainable = sum(p.numel() for p in params.values() if p.requires_grad)
    require(total, parameter_total(config), "total parameters")
    require(total-trainable, 25184 if excluded else 0, "frozen count")
    result = dict(total=total, trainable=trainable, frozen=total-trainable, groups=groups,
                  excluded=sorted(excluded), excluded_grad_none=True, excluded_state_absent=True)
    if excluded:
        result["hashes"] = hashes(params)
        require(result["hashes"], config["class_time_parent"]["hashes"], "frozen parameter drift")
    return result


def verify_saved(payload, config):
    parent = config["class_time_parent"]
    proof = payload["base_evidence"]
    require(proof["hashes"], parent["hashes"], "frozen source")
    require(hashes(payload["model_state_dict"]), proof["hashes"], "saved base")
    require(payload["data_file_sha256"], parent["data_file_sha256"], "training files")
    require(payload["normalization_sha256"], parent["normalization_sha256"], "normalization")
    require(proof["excluded"], sorted(NAMES), "saved frozen names")
    require((proof["total"], proof["trainable"], proof["frozen"]),
            (parameter_total(config), parameter_total(config)-25184, 25184), "saved parameter counts")
    require(proof["excluded_grad_none"] and proof["excluded_state_absent"], True, "frozen optimizer QC")
    optimizer = payload["optimizer_state_dict"]
    ids = [idx for group in optimizer["param_groups"] for idx in group["params"]]
    require(ids, list(range(len(ids))), "AdamW parameter IDs")
    require(set(optimizer["state"]) <= set(ids), True, "unbound AdamW state")
    require([len(g["params"]) for g in optimizer["param_groups"]], list(map(len, proof["groups"])), "AdamW groups")
    names = [name for group in proof["groups"] for name in group]
    require(len(set(names)), len(names), "unique AdamW parameters")
    require(set(names).isdisjoint(NAMES), True, "AdamW exclusion")
    for group, decay in zip(optimizer["param_groups"], (config["weight_decay"], 0.), strict=True):
        require(group["weight_decay"], decay, "AdamW decay")
        for idx in group["params"]:
            parameter = payload["model_state_dict"][names[idx]]
            require(parameter.ndim >= 2, decay > 0, "AdamW tensor grouping")
            for moment in ("exp_avg", "exp_avg_sq"):
                require(optimizer["state"][idx][moment].shape, parameter.shape, f"AdamW moment {names[idx]}")
    require(sum(payload["model_state_dict"][name].numel() for name in names), proof["trainable"], "AdamW count")
    return proof
