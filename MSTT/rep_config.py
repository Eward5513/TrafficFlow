"""Share96 experiments are opt-in. Do not add their fields to legacy default dictionaries."""
from MSTT.class_time_data import (CODE, CONFIG_PATH, DATASETS, W112, binding_fields, config_identity,
                                  expected_values, is_binding_field, reference_values, require)
from MSTT.model.representation import layout_fields
from analysis.mstt_temporal_mix_e_stage2_audit.common import digest, read

SPEC = read(CODE / "MSTT/configs/temporal_mix_e_rep/share96.json")


def profile(frequency, arm, slots=None):
    rep = dict(version=1, layout=SPEC["arms"][arm], arm=arm, protocol=digest(SPEC))
    if slots is not None:
        rep.update(slots=slots, mapping_sha256=digest(slots))
    return rep


def experiment(arm):
    return "state_aux_gate_share96_v1_" + arm.lower()


def check_profile(config):
    rep = config["representation"]
    freq = next(f for f, ds in DATASETS.items() if ds == config["dataset_id"])
    require(rep, profile(freq, rep["arm"], rep.get("slots")), "representation protocol")
    require(config["experiment_id"], experiment(rep["arm"]), "experiment")
    require(config.get("class_time_parent"), None, "fresh training")
    if not config["use_class_time_embedding"]:
        expected = {**reference_values(), **layout_fields(rep["layout"]),
                    "save_validation_predictions": True, "experiment_id": experiment(rep["arm"])}
        for key, value in expected.items():
            require(config.get(key), value, key)


def training_config(freq, arm, slots=None, package=None):
    from MSTT.class_time_data import INPUT_REL
    rep = profile(freq, arm, slots)
    if package:
        manifest, sha = package
        pre, k = W112[freq][:2]
        expected = expected_values(freq, pre, k, representation=rep)
        cfg = {key: value for key, value in expected.items() if not is_binding_field(key)}
        cfg.update(binding_fields(manifest, sha))
        cfg["class_time_manifest_path"] = (INPUT_REL / SPEC["sources"][freq][3] / "manifest.json").as_posix()
        cfg["class_time_config_sha256"] = config_identity(cfg)
    else:
        cfg = {**reference_values(), **layout_fields(rep["layout"]), "representation": rep,
               "experiment_id": experiment(arm), "save_validation_predictions": True}
    return dict(cfg, dataset_id=DATASETS[freq], reference_config_path=CONFIG_PATH, device="cuda:0",
                sampling_root=f"xuancheng26/training_data_3s/datasets/{DATASETS[freq]}/sampling_seeds",
                output_root="xuancheng26/training_results_3s/MSTT")
