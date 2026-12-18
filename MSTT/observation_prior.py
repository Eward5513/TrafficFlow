"""Bind a single accepted prior to a correction run."""
from data_root import output_root
from MSTT.model.functional_routing import digest
from MSTT.run_contract import assess_run, sha256_file


def verify(model, binding):
    actual = digest(model.prior_items())
    if actual != binding["state_sha256"]:
        raise ValueError("frozen prior changed")
    return actual


def initialize(run, model):
    import torch

    binding = run.config["prior_binding"]
    path = output_root() / binding["relative_path"]
    if (assess_run(path, run_id=binding["run_id"])["phase"] != "complete"
            or sha256_file(path / "best_checkpoint.pt") != binding["sha256"]):
        raise ValueError("prior publication or hash")
    payload = torch.load(path / "best_checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = payload["config"]
    if (cfg["dataset_id"] != run.config["dataset_id"] or cfg["run_id"] != binding["run_id"]
            or cfg["observation_mode"] != "prior" or payload["epoch"] != binding["epoch"]
            or payload["graph_sha256"] != run.graph_info["graph_sha256"]
            or payload["normalization_sha256"] != run.package["state_normalization_sha256"]
            or payload["data_file_sha256"] != run.data_file_sha256):
        raise ValueError("incompatible prior")
    state = payload["model_state_dict"]
    if state.keys() != dict(model.prior_items()).keys():
        raise ValueError("prior keys")
    model.load_state_dict({**model.state_dict(), **state}, strict=True)
    verify(model, binding)
