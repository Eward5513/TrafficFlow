"""Read-only physical and scaling checks from chicago_1000_v1."""
import numpy as np

import data_root as dr
from experiment_archive import read, require, sha
from .package import (BINS, CONFIG, EXTRA, H, IDS, N, SLOTS, SPLIT, SPLITS, STATES,
                      W, match, metadata, paths)
LAYOUT = dict(**SPLITS, samples_per_day=W, num_nodes=N, n_his=H, output_steps=1,
              target_mode="last_observed_step", label_definition="full at window_start_slot+11",
              cross_day_windows_allowed=False, day_index_encoding="unknown (-1), weekday inference forbidden",
              day_type=0, calendar_known=False, actual_sample_counts={k: W*len(v) for k, v in SPLITS.items()})

HEADER = "time_bin,start_time," + ",".join(IDS)


def load_flow(folder):
    columns = []
    for name in STATES:
        with (folder/(name+".csv")).open() as stream:
            require(stream.readline().strip() == HEADER, folder)
            values = np.loadtxt(stream, delimiter=",", dtype=np.int32)
        require(values.shape == (BINS, N+2) and np.array_equal(values[:, 0], SLOTS)
                and np.array_equal(values[:, 1], SLOTS*300), folder)
        columns.append(values[:, 2:])
    return np.stack(columns, -1)


def sequence(root, day):
    return dr.sequence_targets_dir(root)/SPLIT[day]/(day+".npz")


def raw_day(root, dataset, seed, day):
    members, raw, feature, _ = paths(root, dataset, seed, day)
    base = load_flow(raw)
    with np.load(feature) as z:
        match(z, dict(**metadata(dataset, seed, day), vehicle_list_sha256=sha(members), edge_ids=IDS,
                      definition_version=CONFIG["feature_version"]), feature)
        speed, count = [z[name] for name in EXTRA]
    require(count.dtype == np.int32 and speed.dtype == np.float32
            and (count <= base[..., 1]).all() and (speed[count == 0] == 0).all(), feature)
    return np.concatenate([base, speed[..., None], count[..., None]], -1).astype(np.float32)


def scales(base, key):
    state = read(base/"shared/state_normalization.json")
    aux = read(base/"all_sp_c_normalization.json")
    require(state["target"] == read(base.parents[1]/"shared/target_normalization.json")["target"]
            and state["training_days"] == aux["training_days"] == SPLITS["train"]
            and state["fit_sampling_seed"] == aux["fit_sampling_seed"] == 42, base)

    def params(values, names):
        return tuple(np.asarray([values[k][field] for k in names], np.float64) for field in ("mean", "std"))

    return params({**state["input"][key], **aux["input"]}, STATES+EXTRA), params(state["target"], STATES)
