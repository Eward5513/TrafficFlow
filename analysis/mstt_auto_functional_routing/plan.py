"""The only training grid. Historical TimeE entries are read-only audit inputs."""
from types import SimpleNamespace

from data_root import (code_root, new_run_id, output_root, sampling_run_results_dir,
                       xuancheng26_training_3s_root, xuancheng26_training_results_3s_root)
from MSTT.config import load_config, overlay_args, validate_config
from MSTT.functional_routing import MODES, FREQUENCIES, panel
from MSTT.time_calendar import CALENDAR
from MSTT.train import build_parser, resolve_output_root
from .common import BASE, SEEDS, SPLITS, fingerprint, read, sha

HISTORY = {
    "30min": ("20261208T170949_d053eed0_e", "2912fbda1c97585f57379ca644d2f66269ded8492ada18278216f4233df5f681"),
    "1h": ("20261208T170949_cb11c8bc_e", "7810cf8de694dac7060f62e506897f7d4a36983edb86373b6593af2c0be20a17"),
    "2h": ("20261208T170949_925ad5a3_e", "333abb6a64eb2af4747730704b1a33afe3635723f6f9c5483efb3bbe277d19fd"),
    "day": ("20261208T170949_c53c3cc0_e", "b93dab92fe9322a5aa1df2bbe1f00ee9cc9de262634f53b482d9f39a26004859"),
}


class Windows(SimpleNamespace):
    def __len__(self):
        return len(self.dates)


def inputs(dataset):
    root = xuancheng26_training_3s_root()
    d = root / "datasets" / dataset
    split = read(root / "shared/split_manifest.json")
    files = [root / "shared" / name for name in ("split_manifest.json", "node_mapping.csv",
             "target_normalization.json", "physical_definition.json")]
    files += [root / "graph/r_graph.npz", root / "graph/r_nodes.csv", CALENDAR,
              d / "dataset_manifest.json", d / "all_sp_c_normalization.json", d / "penetration_schedule.json"]
    files += [d / "shared/state_normalization.json", d / "shared/state_window_manifest.json",
              d / "shared/validation_summary.json", d / "all_sp_c_ready.json"]
    hashes = {p.name: sha(p) for p in files}
    scaler = read(d / "shared/state_normalization.json")
    target = read(root / "shared/target_normalization.json")
    if (scaler["dataset_id"] != dataset or scaler["target_source_sha256"] != hashes["target_normalization.json"]
            or scaler["target"] != target["target"] or scaler["fit_sampling_seed"] != 42
            or target["physical_definition_version"] != "independent_fcd_v1"
            or scaler["definition_sha256"] != target["definition_sha256"]):
        raise ValueError(f"{dataset}: variable input or shared target scaler mismatch")
    samples, windows = {}, []
    for name in ("train", *SPLITS):
        dates = [date for date in split[name] for _ in range(split["samples_per_day"])]
        slots = list(range(11, 288)) * len(split[name])
        if len(slots) != len(dates) or len(slots) != split[f"{name}_samples_per_rate"]:
            raise ValueError("unexpected split geometry")
        chosen = panel(Windows(dates=dates, target_slot=slots))
        samples[name] = dict(dates=split[name], count=len(slots), slots=[11, 287],
                             panel=[dict(index=i, date=dates[i], slot=slots[i]) for i in chosen])
        for seed in ((42,) if name == "train" else SEEDS):
            source = d / "sampling_seeds" / f"seed_{seed}" / "flow/window_data"
            for key in ("split_manifest.json", "node_mapping.csv", "state_normalization.json"):
                if sha(source / key) != hashes[key]:
                    raise ValueError(f"shared data mismatch {source}/{key}")
            for date in split[name]:
                for kind in ("all_sp_c", "all"):
                    p = source / "p5_p15" / name / date / f"{kind}.npz"
                    stat = p.stat()
                    windows.append((str(p.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    hashes["window_file_manifest"] = fingerprint(windows)
    return dict(data_sha=fingerprint(hashes), hashes=hashes, samples_sha=fingerprint(samples), samples=samples)


def destination(dataset, experiment, run_id):
    return sampling_run_results_dir(xuancheng26_training_results_3s_root() / "MSTT",
                                    "all_sp_c", "all", "p5_p15", 42, dataset_id=dataset,
                                    physical_version="independent_fcd_v1", model_name="MSTT",
                                    experiment_id=experiment, run_id=run_id)


def build(batch, previous=None):
    jobs, bases = [], []
    data = {}
    for group, mode in zip("ABCDE", MODES):
        name = f"{group.lower()}_{mode}"
        path = code_root() / "MSTT/configs/auto_functional_routing" / f"{name}.json"
        for freq in FREQUENCIES:
            dataset = f"variable_{freq}_p5_p15"
            if freq not in data:
                data[freq] = inputs(dataset)
            key = f"{group}_{freq}"
            rid = (previous["jobs"][len(jobs)]["run_id"] if previous else
                   f"{new_run_id('MSTT', dataset)}_{group.lower()}_{fingerprint(batch)[:8]}")
            argv = ["--task", "AllSpC2All", "--penetration", "p5_p15", "--config", str(path),
                    "--dataset-id", dataset, "--run-id", rid]
            cfg = overlay_args(load_config(path), build_parser().parse_args(argv))
            cfg.update(run_id=rid)
            cfg["output_root"] = str(resolve_output_root(cfg))
            validate_config(cfg)
            if cfg["functional_routing"] != mode:
                raise ValueError(name)
            run = destination(dataset, cfg["experiment_id"], rid)
            if previous is None and run.exists():
                raise FileExistsError(run)
            fixed = dict(frequency=freq, dataset=dataset, **data[freq])
            jobs.append(dict(**fixed, key=key, group=group, name=mode, run_id=rid, run=str(run),
                             relative=str(run.relative_to(output_root())), argv=argv, config=cfg))
            if group == "A":
                base_id, expected = HISTORY[freq]
                base = destination(dataset, "state_aux_gate_tod8_jointhour8_projected_all", base_id)
                bases.append(dict(**fixed, key=f"Base_{freq}", group=BASE, name=BASE, run_id=base_id,
                                  run=str(base), relative=str(base.relative_to(output_root())), expected_sha=expected))
    if len({x["run_id"] for x in jobs}) != 20 or len(jobs) != 20:
        raise ValueError("AFR requires 20 distinct runs")
    result = dict(batch=batch, jobs=jobs, references=bases)
    if previous and fingerprint(result) != fingerprint(previous):
        raise ValueError("persisted AFR manifest differs from inputs/configuration")
    return result
