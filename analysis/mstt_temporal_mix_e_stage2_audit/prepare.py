"""Pre-register windows and train-only strata before reading prediction errors."""
from collections import Counter
import hashlib
import json

import numpy as np

from MSTT.class_time_data import DATASETS, INPUT_REL, PHYSICAL, RATE, load_package, require
from MSTT.data import mapped_windows
from MSTT.data.dataset import train_data_sha256, validate_state_package
from MSTT.config import task_spec
from MSTT.time_calendar import attach, calendar_sha256, digest_of_labels, load_calendar
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.common import canonical_sha, text_sha256
from analysis.mstt_temporal_mix_e_adaptive0_nid_audit.delivery import mapping_roads

from .common import DATA, PERMUTE, QUOTAS, SEEDS, SPLITS, STATES, check, csv_table, digest, package_key, read, sha, write

PERIODS = ("00-06", "06-10", "10-16", "16-20", "20-24")


def select(records, quota, purpose):
    # A fixed hash breaks ties inside each stratum, including both peak constraints.
    counts = Counter()
    chosen = []
    fields = ("period", "date", "day_type")
    candidates = {r["sample_index"]: r for r in records}
    order = {i: digest([42, purpose, r["sampling_seed"], r["date"], r["target_slot"]])
             for i, r in candidates.items()}

    def rank(i):
        r = candidates[i]
        return (sum(counts[f, r[f]] for f in fields), counts["period", r["period"]],
                counts[r["date"], r["period"]], order[i])

    def take(ids):
        r = candidates.pop(min(ids, key=rank))
        chosen.append(r)
        for f in fields:
            counts[f, r[f]] += 1
        counts[r["date"], r["period"]] += 1

    for hour in (7, 17):
        ids = [i for i, r in candidates.items() if hour <= r["hour"] < hour + 2]
        if ids:
            take(ids)
    while len(chosen) < quota and candidates:
        take(candidates)
    check(len(chosen) == quota, f"{purpose}: insufficient support {len(chosen)}/{quota}")
    return sorted(chosen, key=lambda r: r["sample_index"])


def open_data(audit, freq, split, seed):
    path = audit.prep(freq) / f"mapped/{split}_{seed}.json"
    manifest = read(path)
    check(manifest["data_root"] == str(audit.window(freq, seed)) and manifest["split"] == split, path)
    root = mapped_windows.cache_root() if getattr(audit, "dual", False) else path.parent
    return attach(mapped_windows.MappedStateWindows(root / manifest["fingerprint"], manifest), split)


def train_traffic(audit, days, calendar, roads):
    root = audit.input / DATA / "shared/sequence_targets_12step/train"
    dest = audit.cache / "traffic.npz"
    if not dest.exists():
        totals = np.zeros((2, 288, 1406))
        counts = np.zeros(2, dtype=int)
        for date in days:
            with np.load(root / f"{date}.npz") as src:
                require((src["date"].item(), src["split"].item()), (date, "train"), "shared train dates")
                check(np.array_equal(src["time_bin"], np.arange(288)), date)
                require(list(map(str, src["edge_ids"])), roads, "full target road order")
                require(tuple(src["channels"].tolist()), STATES, "shared full channels")
                raw = src["full_raw"]
                check(raw.shape == (288, 1406, 4) and np.isfinite(raw).all(), date)
                day = int(calendar[date]["arranged_rest"])
                totals[day] += raw[..., 0]
                counts[day] += 1
        mean = totals.sum((0, 1)) / (288 * len(days))
        curves = totals / np.maximum(counts, 1)[:, None, None]
        part = dest.with_suffix(".partial.npz")
        np.savez(part, mean=mean, curves=curves, days=counts, dates=days)
        part.replace(dest)
    with np.load(dest) as data:
        require(data["dates"].tolist(), days, "shared train dates")
        return data["mean"]


def window_index(data, dates, split, seed, freq, schedule, identity):
    records = []
    files = {r["path"]: r["sha256"] for r in data.manifest["sources"]}
    offsets = np.flatnonzero(np.r_[True, np.diff(data.window_start_slot) <= 0])
    require(len(offsets), len(dates), "calendar days")
    for day, start, end in zip(dates, offsets, [*offsets[1:], len(data)]):
        folder = data.data_root / RATE / split / day
        info = read(folder / "day_identity.json")
        for key, value in dict(dataset_id=DATASETS[freq], sampling_seed=seed, date=day, split=split,
                               observation_key=RATE, physical_definition_version=PHYSICAL,
                               schedule_sha256=identity["schedule_sha256"],
                               scaler_sha256=identity["day_scaler_sha256"],
                               node_order_sha256=identity["node_mapping_sha256"]).items():
            require(info[key], value, f"{folder} {key}")
        # The generator names the digest of the mapping CSV node_order_sha256.
        # The classifier uses a different digest over newline-separated IDs.
        with np.load(folder / "all_sp_c.npz") as src:
            for field, value in dict(dataset_id=DATASETS[freq], sampling_seed=seed, date=day,
                                     observation_key=RATE, node_order_sha256=identity["node_mapping_sha256"],
                                     scaler_sha256=identity["all_sp_c_sha256"],
                                     source_all_sha256=files[str(folder / "all.npz")]).items():
                require(src[field].item(), value, f"{folder} all_sp_c {field}")
            check(np.array_equal(src["window_start_slot"].reshape(-1), data.window_start_slot[start:end]),
                  f"{folder} date boundary")
        for i in range(int(start), int(end)):
            slot = int(data.window_start_slot[i])
            target = int(data.target_slot[i])
            kind = int(data.day_type[i])
            check(0 <= slot and slot + 11 == target < 288, (day, slot))
            slots = list(range(slot, target + 1))
            q = [kind * 24 + s // 12 for s in slots]
            records.append(dict(frequency=freq, dataset_id=DATASETS[freq], split=split, sampling_seed=seed,
                                split_sha256=identity["split_manifest_sha256"], date=day, sample_index=i,
                                archive_index=i, day_index=int(data.day_index[i]), day_type=kind,
                                window_start_slot=slot, slots=slots, day_types=[kind] * 12, q=q,
                                target_slot=target, target_q=q[-1], hour=target // 12,
                                period=PERIODS[sum(target >= h * 12 for h in (6, 10, 16, 20))],
                                schedule_p=schedule[day, target]))
    return records


def fixed_permutations(path):
    maps = {}
    for name, size in zip(PERMUTE, (1406, 288, 24, 12)):
        for seed in SEEDS[:3]:
            p = np.random.default_rng(seed).permutation(size)
            if name == "jointhour":
                p = np.r_[p, p + 24]
            maps[f"permute_{name}_{seed}"] = p.tolist()
    write(path, {k: dict(index=v, sha256=digest(v)) for k, v in maps.items()})


def catalog(audit, freq, identity):
    """A verified external input can exist even if its trained run is absent."""
    packages = {}
    for job in audit.sources.values():
        key = package_key(job)
        if not key or key in packages or job["frequency"] != freq:
            continue
        try:
            check(not audit.config["errors"].get(key), audit.config["errors"].get(key))
            directory = getattr(audit, "packages", audit.input / INPUT_REL)
            manifest, _, _, value = load_package(
                directory / key, frequency=freq, preprocess=job["preprocess"], k=job["k"],
                manifest_sha=audit.package_index()[key]["manifest_sha256"])
            for field in ("node_order_sha256", "node_mapping_sha256", "split_manifest_sha256",
                          "calendar_sha256", "graph_sha256", "dataset_manifest_sha256", "schedule_sha256"):
                require(manifest[field], identity[field], field)
            require(manifest["source_audit_manifest_sha256"], job["audit_anchor_sha256"], "audit anchor")
            source = audit.sources[freq + "/adaptive0"]["anchor"]
            for field in ("run_id", "checkpoint_sha256", "nid_sha256", "epoch"):
                require(manifest["source"][field], source[field], field)
            if job["bound"]:
                require(job["package_sha256"], value, "archived classification")
            packages[key] = dict(sha256=value, status="verified_input")
        except Exception as exc:
            packages[key] = dict(status="unverified", reason=str(exc))
    return packages


def prepare(audit, freq, out):
    base = audit.window(freq, 42)
    dataset = base.parents[3]
    shared = audit.input / DATA / "shared"
    roads = mapping_roads(base / "node_mapping.csv")
    calendar = load_calendar()
    package = validate_state_package(base, num_nodes=1406, n_his=12)
    ready = read(dataset / "all_sp_c_ready.json")
    scaler = read(base / "state_normalization.json")
    target = shared / "target_normalization.json"
    require(scaler["target_source_sha256"], sha(target), "shared target digest")
    require(scaler["target"], read(target)["target"], "shared target statistics")
    scaler_fields = {k: scaler[k] for k in ("input", "target", "definition_sha256")}
    day_scaler = hashlib.sha256(json.dumps(scaler_fields, sort_keys=True).encode()).hexdigest()
    schedule = read(dataset / "penetration_schedule.json")
    schedule_sha = canonical_sha({k: v for k, v in schedule.items() if k != "schedule_sha256"})
    require(schedule_sha, read(dataset / "dataset_manifest.json")["schedule_sha256"], "schedule hash")
    require(schedule_sha, schedule["schedule_sha256"], "schedule contents")
    require(scaler["schedule_sha256"], schedule_sha, "scaler schedule")
    require(sha(dataset / "all_sp_c_normalization.json"), ready["normalization_sha256"], "aux scaler")
    require(calendar_sha256(), sha(audit.root / "input/calendar.csv"), "calendar")
    identity = dict(split_manifest_sha256=sha(shared / "split_manifest.json"),
                    day_scaler_sha256=day_scaler, target_sha256=sha(target),
                    node_mapping_sha256=sha(shared / "node_mapping.csv"),
                    node_order_sha256=text_sha256("\n".join(roads) + "\n"),
                    graph_sha256=sha(audit.input / DATA / "graph/r_graph.npz"),
                    dataset_manifest_sha256=sha(dataset / "dataset_manifest.json"),
                    state_normalization_sha256=package["state_normalization_sha256"],
                    all_sp_c_sha256=ready["normalization_sha256"], calendar_sha256=calendar_sha256(),
                    schedule_sha256=schedule_sha, sample_counts=package["sample_counts"],
                    data_file_sha256=train_data_sha256(base, RATE, task_spec("AllSpC2All"), package["days"]["train"]))
    rates = {}
    for segment in schedule["segments"]:
        for slot in range(segment["start_s"] // 300, segment["end_s"] // 300):
            key = segment["date"], slot
            check(key not in rates, key)
            rates[key] = float(segment["p"])
    means = train_traffic(audit, package["days"]["train"], calendar, roads)
    index, probes, gradients = [], [], []
    support = {}
    identity["day_type_sha256"] = {}
    # Only this serial preparation subprocess builds the repository's mapped cache.
    # Its default location belongs to the training scheduler and must stay untouched.
    mapped = out / "mapped"
    dual = getattr(audit, "dual", False)
    if dual:
        check(not audit.config["errors"].get(freq), audit.config["errors"].get(freq))
        mapped.mkdir(exist_ok=True)
    for seed, quota in zip(SEEDS, QUOTAS):
        window = audit.window(freq, seed)
        for key in ("split_manifest", "node_mapping", "state_normalization"):
            suffix = ".csv" if key == "node_mapping" else ".json"
            require(sha(window / (key + suffix)), identity[key + "_sha256"], key)
        for split in (("train", *SPLITS) if seed == 42 else SPLITS):
            data = mapped_windows.open_mapped_split(
                window, RATE, split, input_type="all_sp_c", target_type="all", n_his=12, num_nodes=1406,
                output_steps=1, expected_count=package["sample_counts"][split], cache_directory=None if dual else mapped)
            write(mapped / f"{split}_{seed}.json", data.manifest)
            dated = attach(data, split)
            day_hash = digest_of_labels(dated)
            require(identity["day_type_sha256"].setdefault(split, day_hash), day_hash, "seed day types")
            records = window_index(dated, package["days"][split], split, seed, freq, rates, identity)
            index.extend(records)
            if split == "train":
                hits = np.bincount([q for r in records for q in r["q"]], minlength=48)
                count = data.x_raw[:, -1, :, 5]
                positive = count[count > 0]
                count_edges = np.unique(np.r_[0, np.quantile(positive, [.25, .5, .75])]) if positive.size else [0]
                thresholds = dict(count=list(count_edges),
                                  inflow=np.unique(np.quantile(means, np.arange(1, 10) / 10)).tolist(),
                                  schedule=np.unique(np.quantile([r["schedule_p"] for r in records],
                                                                 [.25, .5, .75])).tolist())
            if dual and split == "train":
                target = data.y_raw[:, 0, :, 0]
                if getattr(audit, "d80", False):
                    positive = target[target > 0]
                    cuts = np.quantile(positive, [.25, .5, .75, .9]) if positive.size else []
                    thresholds["target"] = np.unique(np.r_[0, cuts]).tolist()
                else:
                    thresholds["target"] = np.unique(np.quantile(target, [.25, .5, .75, .9])).tolist()
            if split == "validation":
                picked = select(records, quota, "validation")
                probes.extend(picked)
                gradients.extend(select(picked, 4, "gradient"))
                support[str(seed)] = dict(dates=sorted({r["date"] for r in records}),
                                          day_types=sorted({r["day_type"] for r in records}),
                                          peak_counts=[sum(h <= r["hour"] < h+2 for r in picked) for h in (7, 17)],
                                          strata=Counter(f"{r['date']}/{r['period']}" for r in picked))
    for name, entries in (("index", index), ("windows", probes), ("gradient_windows", gradients)):
        csv_table(out / f"{name}.csv", entries)
    fixed_permutations(out / "permutations.json")
    reused = {}
    if hasattr(audit, "prior"):
        import shutil

        prior = audit.prior.report / "probes" / freq
        try:
            old = read(prior / "data.json")
            require(digest(old["identity"]), digest(identity), "prior data identity")
            for name in ("index.csv", "windows.csv", "gradient_windows.csv", "permutations.json"):
                require(sha(prior / name), old["files"][name], name)
                require(sha(out / name), old["files"][name], f"regenerated order {name}")
            for name in ("windows.csv", "gradient_windows.csv", "permutations.json"):
                from .common import source_file
                shutil.copyfile(source_file(prior / name), out / name)
            reused = dict(prior_probes=True)
        except (OSError, KeyError, ValueError) as exc:
            reused = dict(prior_probes=False, pairing_error=str(exc))
    details = dict(identity=identity, thresholds=thresholds, hour_hits=hits, support=support,
                   traffic_sha256=sha(audit.cache / "traffic.npz"), packages=catalog(audit, freq, identity),
                   files={name: sha(out / name) for name in ("index.csv", "windows.csv", "gradient_windows.csv",
                                                           "permutations.json")})
    details.update(reused)
    if dual:
        if not getattr(audit, "share96", False):
            check(details.get("prior_probes"), details.get("pairing_error"))
        pool = index
        selections = [("test_windows", QUOTAS)]
        if not getattr(audit, "d80", False):
            selections.append(("test_gradient_windows", [4]*5))
        for name, size in selections:
            pool = [r for seed, n in zip(SEEDS, size) for r in select(
                [x for x in pool if x["split"] == "test" and x["sampling_seed"] == seed], n, name)]
            csv_table(out / (name+".csv"), pool)
            details["files"][name+".csv"] = sha(out / (name+".csv"))
    write(out / "data.json", details)
    return details
