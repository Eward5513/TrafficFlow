"""Stable axes and file conventions shared by the queue and its workers."""
import csv
import io
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from MSTT.run_contract import sha256_file, assess_run
from data_root import xuancheng26_training_3s_root

SEEDS = list(range(42, 47))
TARGETS = [36, 96, 144, 216, 252]
SCHEMES = ["learned", "equal", "class", "road", "schedule"]
ACTIONS = ["single", "remove", "boost10", "boost25"]
E_NAME = "state_aux_gate_tod8_jointhour8_projected_all"
PROTOCOL = dict(prediction_atol=2e-4, metric_atol=2e-5, weight_atol=1e-6, tiny=1e-5,
                derivative_zero=1e-7, delta=[.10, .25], panel_slots=TARGETS, conservation_atol=.001,
                period="night 00-06, am 06-10, midday 10-16, pm 16-20, late 20-24",
                observed=["0", "1", "2-4", "5-9", "10+"], zero_bins=["<90%", "90-99%", "99-<100%", "100%"],
                hypotheses=["equal vs learned I/J", "schedule vs learned", "low weight boost vs removal",
                            "joint objective vs inflow", "shared gradient interference"])


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding="utf-8")


def table(path, rows, *, verify_existing=False):
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    for start in range(0, len(rows), 60000):
        part = path if not start else path.with_name(f"{path.stem}_{start//60000:03d}.csv")
        verify = verify_existing and part.exists()
        with (io.StringIO(newline="") if verify else part.open("x", encoding="utf-8", newline="")) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows[start:start+60000])
            if verify:
                require(part.read_bytes() == f.getvalue().encode("utf-8"), f"existing table differs: {part}")


def rows(path):
    for p in [path, *sorted(path.parent.glob(path.stem + "_[0-9][0-9][0-9].csv"))]:
        with p.open(encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def periods(slots):
    return np.searchsorted([72, 120, 192, 240], slots, side="right")


def network(config):
    from MSTT.data.road_flow_classes import resolve_softmix_classes

    info = resolve_softmix_classes(dict(config))
    shared = xuancheng26_training_3s_root() / "shared"
    sources = read(shared / "inflow_statistics/daily_hourly_inflow_stats_v1_manifest.json")["source_file_sha256"]
    require([r["date"] for r in sources] == config["road_class_identity"]["train_dates"], "zero-rate date order")
    zeros = np.zeros(1406, np.int64)
    for row in sources:
        path = shared / "sequence_targets_12step/train" / (row["date"]+".npz")
        require(sha256_file(path) == row["sha256"], path)
        with np.load(path, allow_pickle=True) as z:
            require(z["edge_ids"].astype(str).tolist() == info["road_ids"] and str(z["channels"][0]) == "inflow"
                    and np.array_equal(z["time_bin"], np.arange(288)) and str(z["date"]) == row["date"], path)
            flow = z["full_raw"][..., 0]
            require(flow.shape == (288, 1406) and np.isfinite(flow).all() and flow.min() >= 0, path)
            zeros += (flow == 0).sum(0)
    ids = np.asarray(info["road_class_id"])
    ratio = zeros/(288*len(sources))
    return dict(road_id=np.asarray(info["road_ids"], str), cls=ids, decile=info["flow_decile"],
                eligible=np.where(ids[:, None] != np.arange(4))[1].reshape(-1, 3),
                zero_ratio=ratio, zero_bin=np.searchsorted([.9, .99, 1], ratio, side="right"))


def baseline(directory, archive_root):
    """Match the exact canonical E identity across verified roots, with no mtime tie break."""
    from data_root import output_root

    config = read(directory / "resolved_config.json")
    meta = read(directory / "run_metadata.json")
    from data_root import training_candidates
    experiment = training_candidates(directory)[1].parents[2].relative_to(output_root()) / E_NAME
    bases = list(dict.fromkeys(root/experiment/layout for root in (output_root(), archive_root)
                               for layout in ("seed_42", "training/seed_42")))
    excluded, candidates, conflicts = {}, {}, []
    fingerprints = {}
    files = ["resolved_config.json", "run_metadata.json", "best_checkpoint.pt", "training_history.json"]
    for split in ("validation", "test"):
        files.append(f"{split}_sampling_metrics.json")
        files.extend(f"predictions/seed_{s}/{split}.npz" for s in SEEDS)
    for base in bases:
        try:
            require(base.resolve() == base, "aliased baseline directory")
            if base.is_relative_to(archive_root):
                require(base.stat().st_dev == archive_root.stat().st_dev, "unexpected CPU2 E filesystem")
            entries = sorted(base.iterdir())
        except (OSError, ValueError) as exc:
            excluded[str(base)] = str(exc)
            continue
        for item in entries:
            if not item.is_dir():
                continue
            try:
                require(not item.is_symlink() and item.stat().st_dev == base.stat().st_dev, "unexpected E path")
                for name in files:
                    path = item/name
                    require(path.resolve() == path and path.stat().st_dev == base.stat().st_dev, path)
                other = read(item / "resolved_config.json")
                info = read(item / "run_metadata.json")
                require(other["experiment_id"] == info["experiment_id"] == E_NAME
                        and item.name == other["run_id"] == info["run_id"], "identity")
                for key in ("dataset_id", "physical_definition_version", "train_sampling_seed", "model_seed",
                            "evaluation_sampling_seeds", "task", "penetration", "time_layout", "calendar_sha256",
                            "day_type_sha256", "normalization_sha256", "input_normalization_mode",
                            "input_normalization_sha256", "schedule_sha256", "loss", "projection_raw_loss_weight",
                            "target_mode", "conservation_mode", "projection_supervision", "input_window", "num_nodes"):
                    require(other[key] == config[key], key)
                for key in ("dataset_id", "task", "train_sampling_seed", "model_seed", "evaluation_sampling_seeds",
                            "data_file_sha256", "state_normalization_sha256", "split_manifest_sha256",
                            "sample_counts", "effective_selection_metric", "selection_prediction"):
                    require(meta[key] == info[key], key)
                require(info["graph"]["graph_sha256"] == meta["graph"]["graph_sha256"], "graph")
                require(assess_run(item, run_id=item.name, epochs=100)["phase"] == "complete", "completion")
                # Only compare bytes here. Metric interpretation stays inside the split barrier.
                digest = {name:sha256_file(item/name) for name in files}
                fingerprints[str(item)] = digest
                candidates.setdefault(item.name, []).append(str(item))
            except (KeyError, OSError, ValueError, TypeError, RuntimeError, IndexError, AttributeError,
                    EOFError, BadZipFile) as exc:
                excluded[str(item)] = str(exc)
    for run_id, paths in candidates.items():
        copies = [str(base/run_id) for base in bases if (base/run_id).exists()]
        if any(fingerprints.get(p) != fingerprints[paths[0]] for p in copies):
            conflicts.append(run_id)
    reason = ("conflicting mirrors" if conflicts else "multiple eligible runs" if len(candidates)>1
              else "no eligible run" if not candidates else None)
    return dict(path=None if reason else next(iter(candidates.values()))[0], reason=reason,
                candidates=candidates, excluded=excluded, conflicts=conflicts, sha256=fingerprints,
                searched=list(map(str, bases)))


def locate(state, freq):
    job = next(j for j in state["jobs"] if j["frequency"] == freq)
    return (Path(job["spec"]["official_run"]), Path(state["audit"]) / freq,
            Path(state["scratch"]) / freq)
