"""Train-only shared statistics, per-dataset input fits and lossless 12→1 windows."""
import numpy as np

from MSTT.data import inflow_statistics as flow, road_flow_classes as classes
from ..common import STATES, csvout, read, require, sha
from .package import (BINS, CONFIG, DAYS, EXTRA, H, HISTORY, IDENTITY, IDS, KINDS, N, PHYSICAL,
                      SCHEDULES, SEEDS, SPECS, SPLIT, SPLITS, W, _load, match, metadata, paths, time_index)
from .passages import load_flow, sequence

FIT = dict(fit_split="train", training_days=SPLITS["train"], ddof=0, formula="(value - mean) / std",
           std_zero_policy="reject", scope="global_scalar_per_channel")
LAYOUT = dict(**SPLITS, samples_per_day=W, num_nodes=N, n_his=H, output_steps=1,
              target_mode="last_observed_step", label_definition="full at window_start_slot+11",
              cross_day_windows_allowed=False, day_index_encoding="unknown (-1), weekday inference forbidden",
              day_type=0, calendar_known=False, actual_sample_counts={k: W*len(v) for k, v in SPLITS.items()})


def moments(cube, names, overlap=False):
    """Float64 moments on [train scenes, time, roads, channels], independently check weights."""
    weighted = np.bincount(HISTORY.ravel(), minlength=BINS) if overlap else np.ones(cube.shape[1], np.int64)
    stats = {}
    for j, name in enumerate(names):
        x = cube[..., j].astype(np.float64)
        n = len(x)*N*int(weighted.sum())
        mean = float(x.sum(axis=(0, 2)) @ weighted / n)
        std = float(np.sqrt(np.square(x).sum(axis=(0, 2)) @ weighted / n - mean**2))
        expanded = x[:, HISTORY] if overlap else x
        require(expanded.size == n and std > 0 and np.isfinite(std)
                and np.allclose([mean, std], [expanded.mean(), expanded.std()], atol=1e-10, rtol=1e-10), name)
        stats[name] = dict(mean=mean, std=std, count=n)
    return stats


def shared(out):
    root = out.root
    folder = root/"shared"
    sources = {day: sha(sequence(root, day)) for day in DAYS}
    out.json(folder/"physical_definition.json", dict(**PHYSICAL, definition_sha256=IDENTITY["definition_sha256"]))
    out.json(folder/"split_manifest.json", dict(**IDENTITY, **LAYOUT, training_days=SPLITS["train"],
                                               validation_days=SPLITS["validation"], test_days=SPLITS["test"]))
    out.json(folder/"sequence_targets_12step/sequence_manifest.json",
             dict(**IDENTITY, **LAYOUT, files=sources, channels=STATES, bins=BINS))
    train = []
    for day in SPLITS["train"]:
        with np.load(sequence(root, day)) as z:
            match(z, dict(edge_ids=IDS, channels=STATES, split="train", scene=day), day)
            train.append(z["full_raw"])
    cube = np.stack(train)
    target = moments(cube[:, H-1:], STATES)
    provenance = {d: sources[d] for d in SPLITS["train"]}
    out.json(folder/"target_normalization.json", dict(**IDENTITY, **FIT, channels=STATES, target=target,
             fit_source="training full_raw[11:200], once per cell", inputs=provenance))
    x = cube[..., 0].astype(np.float64)
    means = x.mean(axis=(0, 1))
    daily = np.stack((means, x.std(axis=(0, 1))), -1)
    groups = [x[:, j:j+12] for j in range(0, BINS, 12)]
    weights = np.array([len(x)*g.shape[1] for g in groups])
    hourly = np.stack([(g.mean(axis=(0, 1)), g.std(axis=(0, 1))) for g in groups]).transpose(2, 0, 1)
    pooled = np.average(hourly[:, :, 0], axis=1, weights=weights)
    variance = np.average(hourly[:, :, 1]**2+(hourly[:, :, 0]-means[:, None])**2, axis=1, weights=weights)
    require(weights.tolist() == [48]*16+[32] and weights.sum() == 800
            and np.allclose(means, pooled, rtol=0, atol=1e-10)
            and np.allclose(daily[:, 1]**2, variance, rtol=1e-12, atol=1e-9), "hourly pools")
    # Keep only observed hours. The last hour has 2/3 weight when pooling across hours.
    features = dict(daily_raw=daily.astype(np.float32), hourly_raw=hourly.astype(np.float32),
                    daily_sample_count=800, hourly_sample_count=weights, road_ids=IDS,
                    valid_hours=np.arange(17), feature_names=flow.FEATURE_NAMES)
    for prefix, raw, w in (("daily", daily, None), ("hourly", hourly, np.tile(weights, N))):
        flat = raw.reshape(-1, 2)
        center = np.average(flat, axis=0, weights=w)
        scale = np.sqrt(np.average((flat-center)**2, axis=0, weights=w))
        scale[scale < flow.SCALE_EPSILON] = 1
        features[prefix+"_normalized"] = ((raw-center)/scale).astype(np.float32)
        features[prefix+"_feature_center"] = center.astype(np.float32)
        features[prefix+"_feature_scale"] = scale.astype(np.float32)
    decile = classes.flow_deciles(means)
    labels = classes.class_ids_from_deciles(decile)
    counts = np.bincount(labels, minlength=4)
    require(counts.tolist() == [1441, 961, 961, 1442] and
            np.array_equal(decile[np.lexsort((np.arange(N), means))],
                           np.repeat(np.arange(1, 11), np.diff(np.arange(11)*N//10))), counts)
    roads = dict(road_ids=IDS, road_indices=np.arange(N, dtype=np.int32), train_mean_inflow=means,
                 flow_decile=decile, road_class_id=labels, class_counts=counts, class_names=classes.CLASS_NAMES)
    out.put(folder/"road_classes"/classes.SUMMARY_NAME, lambda p: csvout(
        p, "road_index road_id train_mean_inflow flow_decile road_class_id class_name".split(),
        ((j, IDS[j], means[j], decile[j], labels[j], classes.CLASS_NAMES[labels[j]]) for j in range(N))))
    for sub, module, arrays in (("inflow_statistics", flow, features), ("road_classes", classes, roads)):
        dest = folder/sub/module.NPZ_NAME
        h = out.npz(dest, **arrays)
        with np.load(dest) as z:
            match(z, arrays, dest)
        out.json(folder/sub/module.MANIFEST_NAME, dict(**IDENTITY, **FIT, sha256=h, inputs=provenance,
                 method="800 slots per road, 17 hours, weighted by valid slots, raw inflow, stable rank ties by index",
                 hourly_sample_count=weights.tolist(), class_deciles=classes.CLASS_DECILES, class_counts=counts.tolist()))
    return dict(hourly_samples=weights.tolist(), daily_samples=800, class_counts=counts.tolist(),
                max_pooled_mean_error=float(abs(means-pooled).max()),
                max_pooled_variance_error=float(abs(daily[:, 1]**2-variance).max()), target=target)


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


def fit(out, dataset):
    root = out.root
    spec = SPECS[dataset]
    base = root/"datasets"/dataset
    key = spec["observation_key"]
    target = root/"shared/target_normalization.json"
    cube = np.stack([raw_day(root, dataset, 42, day) for day in SPLITS["train"]])
    inputs = moments(cube[..., :4], STATES, overlap=True)
    extra = moments(cube[..., 4:], EXTRA)
    extra[EXTRA[0]]["unit"] = "km/h"
    extra[EXTRA[1]]["unit"] = "valid_completed_passage"
    state = dict(**spec, **FIT, channels=STATES, input={key: inputs}, target=read(target)["target"],
                 input_source="train seed 42 x_raw with overlap", target_source="shared/target_normalization.json",
                 target_source_sha256=sha(target), dataset_status="ready")
    aux = dict(**spec, **FIT, definition_version=CONFIG["feature_version"], channels=EXTRA, input=extra,
               aggregation="each of 200 slots once, including empty zeros", cell_count={k: v["count"] for k, v in extra.items()})
    for path, obj in ((base/"penetration_schedule.json", SCHEDULES[dataset]),
                      (base/"shared/state_normalization.json", state), (base/"all_sp_c_normalization.json", aux)):
        out.json(path, obj)
        require(read(path) == obj, path)
    return dict(input=inputs, extra=extra)


def scales(base, key):
    state = read(base/"shared/state_normalization.json")
    aux = read(base/"all_sp_c_normalization.json")
    require(state["target"] == read(base.parents[1]/"shared/target_normalization.json")["target"]
            and state["training_days"] == aux["training_days"] == SPLITS["train"]
            and state["fit_sampling_seed"] == aux["fit_sampling_seed"] == 42, base)

    def params(values, names):
        return tuple(np.asarray([values[k][field] for k in names], np.float64) for field in ("mean", "std"))

    return params({**state["input"][key], **aux["input"]}, STATES+EXTRA), params(state["target"], STATES)


def normalized(raw, params):
    center, scale = params
    # Round once for storage. Subtracting the speed center in float32 loses
    # precision for small positive observations far below the training mean.
    z = ((raw-center)/scale).astype(np.float32)
    error = np.abs((z*scale+center)-raw)
    require(np.isfinite(z).all() and np.all(error <= 2e-6+2e-7*abs(raw)),
            ("normalization inverse", float(error.max()), np.unravel_index(error.argmax(), error.shape)))
    return z, float(error.max())


def windows(out, dataset, seed, day):
    root = out.root
    base = root/"datasets"/dataset
    members, _, feature, folder = paths(root, dataset, seed, day)
    p, q = scales(base, SPECS[dataset]["observation_key"])
    raw = raw_day(root, dataset, seed, day)
    with np.load(sequence(root, day)) as z:
        y_raw = z["full_raw"][H-1:, None]
    x, xe = normalized(raw, p)
    y, ye = normalized(y_raw, q)
    fields = dict(**metadata(dataset, seed, day), **time_index(), edge_ids=IDS,
                  vehicle_list_sha256=sha(members), state_scaler_sha256=sha(base/"shared/state_normalization.json"),
                  target_scaler_sha256=sha(root/"shared/target_normalization.json"))
    hashes = {}
    for kind, channels in KINDS.items():
        dest = folder/(kind+".npz")
        if kind in STATES:
            j = STATES.index(kind)
            xc = yc = slice(j, j+1)
        else:
            xc, yc = slice(len(channels)), slice(4)
        meta = dict(**fields, channels=channels)
        if kind == "all_sp_c":
            meta.update(definition_version=CONFIG["feature_version"], daily_feature_sha256=sha(feature),
                        source_all_sha256=hashes["all"], scaler_sha256=sha(base/"all_sp_c_normalization.json"),
                        target_source="all.npz")
        hashes[kind] = out.npz(dest, x=x[..., xc][HISTORY], x_raw=raw[..., xc][HISTORY],
                               y=y[..., yc], y_raw=y_raw[..., yc], **meta)
        with np.load(dest) as z:
            match(z, meta, dest)
            for name, matrix in (("x_raw", raw), ("x", x), ("y", y), ("y_raw", y_raw)):
                actual = z[name]
                expected = (np.lib.stride_tricks.sliding_window_view(matrix[..., xc], H, axis=0).transpose(0, 3, 1, 2)
                            if name.startswith("x") else matrix[..., yc])
                require(actual.dtype == np.float32 and np.array_equal(actual, expected), (dest, name))
            del actual
    # All six representations have now matched the same raw grids, scalers,
    # target and times. Verify the four-channel prefix directly as well.
    with np.load(folder/"all.npz") as a, np.load(folder/"all_sp_c.npz") as b:
        for name in ("x", "x_raw", "y", "y_raw", *time_index()):
            require(np.array_equal(a[name], b[name][..., :4] if name.startswith("x") else b[name]), (folder, name))
    return dict(windows=W, input_inverse_max=xe, target_inverse_max=ye, representations=len(hashes),
                four_state=True, all_sp_c=True, scene=day, dataset=dataset, seed=seed, split=SPLIT[day])


def finalize(out, dataset):
    root = out.root
    base = root/"datasets"/dataset
    spec = SPECS[dataset]
    hashes = {k: sha(root/v) for k, v in dict(target="shared/target_normalization.json",
              split="shared/split_manifest.json", nodes="shared/node_mapping.csv", graph="graph/r_graph.npz").items()}
    hashes.update(state=sha(base/"shared/state_normalization.json"), extra=sha(base/"all_sp_c_normalization.json"))
    out.json(base/"shared/state_window_manifest.json", dict(**spec, **LAYOUT, channels=STATES,
             state_files=[k+".npz" for k in KINDS], rates=spec["observation_keys"],
             normalization_precision="float64 scaler and arithmetic, cast z once to float32",
             normalization_file="state_normalization.json", layout="window,step,road,channel"))
    out.json(base/"shared/validation_summary.json", dict(**spec, overall_validation_passed=True,
             dataset_status="ready", units=len(DAYS)*len(SEEDS), windows_per_unit=W, hashes=hashes))
    out.json(base/"all_sp_c_ready.json", dict(**spec, feature="all_sp_c", status="ready",
             definition_version=CONFIG["feature_version"], daily_files=40, window_files=40, fit_split="train",
             normalization="all_sp_c_normalization.json", normalization_sha256=hashes["extra"]))
    out.json(base/"dataset_manifest.json", dict(**spec, dataset_status="ready", hashes=hashes,
             sampling_algorithm_version=CONFIG["algorithm_version"], requires_package_receipt="verified.json"))
    return hashes


def readback(job):
    """Exercise the reader at the final path before opening the public ready gate."""
    root, dataset, seed, day = job
    ix = np.array([0, W//2, W-1])
    key = SPECS[dataset]["observation_key"]
    args = (root, dataset, key, seed, SPLIT[day], day)
    a = _load(*args, "all", "all", ix)
    b = _load(*args, "all_sp_c", "inflow", ix)
    raw = raw_day(root, dataset, seed, day)[HISTORY[ix]]
    with np.load(sequence(root, day)) as z:
        label = z["full_raw"][ix+H-1, None]
    p, q = scales(root/"datasets"/dataset, key)
    for k, expected in (("x_raw", raw), ("x", normalized(raw, p)[0]), ("y_raw", label), ("y", normalized(label, q)[0])):
        require(np.array_equal(a[k], expected[..., :4])
                and np.array_equal(b[k], expected if k.startswith("x") else expected[..., :1]), (args, k))
    require(np.array_equal(a["time_of_day"], HISTORY[ix]) and np.array_equal(b["target_slot"], ix+H-1), job)
    return dict(dataset=dataset, seed=seed, split=SPLIT[day], day=day, windows=ix.tolist(),
                targets=a["target_slot"].tolist(), all=True, all_sp_c=True, inflow=True)
