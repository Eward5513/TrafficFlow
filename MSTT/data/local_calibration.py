"""Only this producer sees the twelve-step inputs and the frozen upstream models."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

import data_root as roots
from MSTT.local_protocol import (
    AUDIT, BATCH, CHANNELS, COUNTS, FEATURES, FREQ, N, OLD, OPS, OUT, PARENT, PHYSICAL, RATE, SEEDS,
    SIDES, SIZE, SPEC, W, atomic, checked, digest, evidence, package, product_of, read, ref,
    require, seal, selection, sha, split_days, unseal, write)
from MSTT.time_calendar import calendar_sha256, load_calendar

# X and e for speed. Expected speed remains defined on empty bins.
MASKED = (17, 19)


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def feature_array(raw):
    # The last column (Y) is never used to build a feature.
    a, t, c = (raw[..., j] for j in range(3))
    x, q = raw[..., 3:9], raw[..., 9:15]
    valid = (x[..., 5] > 0) & (x[..., 4] >= 0) & np.isfinite(x[..., 4])
    def triple(j):
        return x[..., j], q[..., j], x[..., j]-q[..., j]
    fields = [a, t, c, *triple(0), c-a, t-a]
    for j in range(1, 6):
        fields.extend(triple(j))
    return np.stack([*fields, valid], -1)


def load_day(row):
    x = np.load(checked(row["raw"]), mmap_mode="r")
    require(x.shape == (W, N, 16) and x.dtype == np.float32 and np.isfinite(x).all(), row["tag"])
    return x


def fit_scaler(rows):
    n = np.zeros(23, np.int64)
    mean, moment = np.zeros(23), np.zeros(23)
    for row in rows:
        if row["split"] != "train":
            continue
        require(row["seed"] == 42, row["tag"])
        z = feature_array(load_day(row)).reshape(SIZE, 24).astype(np.float64)
        # Merge daily centered moments to avoid cancellation for constant columns.
        for j in range(23):
            x = z[z[:, -1] == 1, j] if j in MASKED else z[:, j]
            if len(x):
                mu = x.mean()
                delta = mu-mean[j]
                total = n[j]+len(x)
                moment[j] += ((x-mu)**2).sum() + delta**2 * n[j]*len(x)/total
                mean[j] += delta*len(x)/total
                n[j] = total
    require(n[0] == 7789240 and n.min() > 0 and np.isfinite(moment).all(), "train/valid speed support")
    std = np.sqrt(moment/n)
    return dict(features=FEATURES, mean=mean.tolist(), std=std.tolist(), count=n.tolist(),
                constant_zero=np.flatnonzero(std == 0).tolist(), ddof=0, sampling_seed=42, split="train",
                empty_bin="raw km/h=0,count=0; valid iff count>0 and finite speed>=0",
                masked_indices=list(MASKED), flag="unscaled", constant_policy="map_to_zero")


def normalized(raw, scaler):
    z = feature_array(raw)
    std = np.asarray(scaler["std"])
    z[..., :23] = (z[..., :23].astype(float) - scaler["mean"]) / np.where(std > 0, std, 1)
    z[..., scaler["constant_zero"]] = 0
    for j in MASKED:
        z[..., j][z[..., -1] == 0] = 0
    require(np.isfinite(z).all(), "nonfinite z")
    return z


def restore(freq):
    from analysis.mstt_observation_correction.audit import restore as load
    from MSTT.config import ALL_SP_C_CHANNELS
    from MSTT.data.dataset import input_scaler, train_data_sha256
    from MSTT.model.functional_routing import digest as state_hash
    from MSTT.observation_prior import verify
    from MSTT.trainer import TaskRun

    old = read(evidence("batch.json"))
    items = {a: old["jobs"][a+"_"+freq] for a in "AC"}
    items["E"] = old["controls"][freq]
    proof = read(evidence(freq+"/weights.json"))
    saved = read(evidence(freq+"/data.json"))
    replay = read(evidence(freq+"/replay.json"))
    require(all(replay[s+str(seed)] for seed in SEEDS for s in SIDES[1:]), "historical replay")
    data = old["data"][freq]
    config = roots.bind_runtime_config(dict(items["A"]["config"]))
    run = TaskRun(config, task="AllSpC2All", rate=RATE, output_root=roots.xuancheng26_training_results_3s_root(),
                  splits=())
    dataset = f"variable_{freq}_{RATE}"
    root = Path(config["sampling_root"]).parent
    schedule = read(root/"penetration_schedule.json")
    aux = read(root/"all_sp_c_normalization.json")
    require(tuple(ALL_SP_C_CHANNELS) == CHANNELS and aux["dataset_id"] == dataset
            and aux["definition_version"] == "all_sp_c_raw_mean_v1" and aux["fit_sampling_seed"] == 42
            and schedule["dataset_id"] == dataset and schedule["schedule_seed"] == 42
            and sha(root/"penetration_schedule.json") == data["schedule"], "input definition")
    paths = [root/"all_sp_c_normalization.json", root/"penetration_schedule.json", root/"dataset_manifest.json",
             Path(config["graph_path"]), Path(config["r_nodes"]), roots.xuancheng26_shared_root()/"target_normalization.json"]
    for name in ("node_mapping.csv", "split_manifest.json", "state_normalization.json"):
        p = run.data_root/name
        paths.append(p)
        for seed in SEEDS:
            require(sha(roots.sampling_window_root(root/"sampling_seeds", seed)/name) == sha(p), name)
    require(all(run.package[k] == data[k] for k in ("days", "split_manifest_sha256", "state_normalization_sha256"))
            and list(run.graph_info["node_ids"]) == data["edges"] == old["data"][FREQ[0]]["edges"]
            and len(set(data["edges"])) == N and all(isinstance(e, str) for e in data["edges"]), "nodes or split")
    expected = [[f"2023_04_{d:02}" for d in values if d != 9]
                for values in (range(1, 22), range(22, 26), range(26, 31))]
    require([data["days"][s] for s in SIDES] == expected, "unexpected April dates")
    scales = [v.tolist() for v in (*input_scaler(run.data_root, RATE, run.task), run.mean_y, run.std_y)]
    require(scales == data["scales"], "input / target normalization")
    train_sha = train_data_sha256(run.data_root, RATE, run.task, data["days"]["train"])
    identity = dict(files={p.name: sha(p) for p in paths}, calendar=calendar_sha256(), dataset=dataset,
                    train_sha=train_sha, definition=config["definition_sha256"], scales=scales,
                    schedule=schedule["schedule_sha256"], graph=run.graph_info["graph_sha256"],
                    roles={}, observation_manifest=SPEC["observation_manifest"])
    experiments = dict(A="timee_history_prior_v1", C="timee_frozen_innovation_v1",
                       E="state_aux_gate_tod8_jointhour8_projected_all")
    ids = ("20261208T170949_d053eed0_e", "20261208T170949_cb11c8bc_e",
           "20261208T170949_925ad5a3_e", "20261208T170949_c53c3cc0_e")
    require(sha(PARENT) == old["sources"]["training"][str(PARENT.relative_to(roots.code_root()))], "TimeE config")
    models = {}
    for a, item in items.items():
        rid = ids[FREQ.index(freq)] if a == "E" else f"{OLD.name}_{a}_{freq}"
        cfg = item["config"] = roots.bind_runtime_config(dict(item["config"]))
        p = roots.resolve_role_path(item["relative_path"], role="output", parameter=a)
        require(p == OUT/item["relative_path"] and p.name == item["run_id"] == proof[a]["run_id"] == rid
                and cfg["experiment_id"] == experiments[a] and cfg["dataset_id"] == dataset, a)
        if a != "E":
            archive = read(evidence(f"receipts/{a}_{freq}/archive.json"))
            require(archive["cpu2_verified"] and archive["binding"]["sha256"] == proof[a]["sha256"], rid)
        models[a], info = load(run, item, train_sha, a)
        require(all(info[k] == proof[a][k] for k in ("config", "sha256", "epoch", "loss_sha256"))
                and info["config"]["calendar_sha256"] == identity["calendar"]
                and info["config"]["schedule_sha256"] == identity["schedule"], rid)
        identity["roles"][a] = dict(run_id=rid, path=item["relative_path"], epoch=info["epoch"],
                                     checkpoint=info["sha256"], config=sha(p/"resolved_config.json"))
    prior = proof["C"]["config"]["prior_binding"]
    require(prior == read(evidence(f"receipts/A_{freq}/archive.json"))["binding"]
            and verify(models["C"], prior) == state_hash(models["A"].state_dict().items()), prior)
    identity["prior"] = prior
    norm = read(run.data_root/"state_normalization.json")
    identity["state_scaler"] = digest({k: norm[k] for k in ("input", "target", "definition_sha256")})
    return models, data, saved, identity, root


def day_input(root, key, source, files):
    split, seed, date, tag = key
    base = roots.sampling_window_root(root/"sampling_seeds", seed)/RATE/split/date
    meta = read(base/"day_identity.json")
    expect = dict(dataset_id=source["dataset"], observation_key=RATE, sampling_seed=seed, date=date, split=split,
                  schedule_sha256=source["schedule"], physical_definition_version=PHYSICAL,
                  definition_sha256=source["definition"], node_order_sha256=source["files"]["node_mapping.csv"],
                  scaler_sha256=source["state_scaler"])
    require(all(meta[k] == v for k, v in expect.items()), (tag, "day identity"))
    stamps = {}
    for name in ("all_sp_c.npz", "all.npz"):
        path = base/name
        item = files[path.resolve()]
        require(item["size"] == path.stat().st_size and item["sha256"] == sha(path), path)
        stamps[name] = item["sha256"]
    stamps["day_identity.json"] = sha(base/"day_identity.json")
    calendar = load_calendar()[date]
    with np.load(base/"all_sp_c.npz") as a, np.load(base/"all.npz") as b:
        require(tuple(a["channels"].tolist()) == CHANNELS, tag)
        x, raw, y, truth = a["x"], a["x_raw"], b["y"], b["y_raw"]
        require(x.shape == raw.shape == (W, 12, N, 6) and truth.shape == y.shape == (W, 1, N, 4)
                and all(v.dtype == np.float32 and np.isfinite(v).all() for v in (x, raw, y, truth)), tag)
        inputs = {}
        for name, v in dict(target_slot=np.arange(11, 288), window_start_slot=np.arange(W),
                            day_index=np.full(W, int(calendar["dow"]))).items():
            require(np.array_equal(a[name], b[name]) and np.array_equal(a[name].reshape(-1), v), (tag, name))
            inputs[name] = torch.from_numpy(v)
    mx, sx, my, sy = map(np.asarray, source["scales"])
    errors = []
    for z, v, mean, std in ((x, raw, mx, sx), (y, truth, my, sy)):
        errors.append(float(max(np.abs(z[i:i+32]*std+mean-v[i:i+32]).max() for i in range(0, W, 32))))
    last = raw[:, -1]
    require(max(errors) < 1e-3 and np.array_equal(raw[:, -2, :, 3], last[..., 2])
            and (last >= 0).all() and (last[..., :4] <= truth[:, 0]).all()
            and (last[..., 4][last[..., 5] == 0] == 0).all() and np.equal(truth, np.rint(truth)).all(), tag)
    rest = int(calendar["arranged_rest"])
    inputs.update(x=torch.from_numpy(x), x_raw=torch.from_numpy(raw), day_type=torch.full((W,), rest))
    checks = dict(tag=tag, split=split, seed=seed, date=date, rows=SIZE, rest=rest, files=stamps,
                  inverse_max=errors, target_sha=array_sha(truth), observed_sha=array_sha(last[..., [0, 4, 5]]),
                  sequence_sha=array_sha(x.transpose(0, 2, 1, 3)), boundary_equal=True,
                  missing_speed=int((last[..., 5] == 0).sum()), lower_bound_violations=0)
    return inputs, truth, checks


def delta(a, b, label, atol=1e-6, rtol=1e-5):
    err = np.abs(a-b)
    require(a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=rtol), (label, err.max()))
    return dict(maximum=float(err.max()), quantiles=np.quantile(err, [.5, .95, .99]).tolist())


@torch.inference_mode()
def replay(models, inputs, truth, scales, reference, tail):
    from analysis.mstt_observation_correction.audit import infer
    mx, sx, my, sy = map(np.asarray, scales)
    captured = []
    # Keep the historical GEMM batch sizes, including the final short batch
    # of a whole seed. At day boundaries discard any overlap within this day.
    for i in [*range(0, W-tail, 32), *([W-tail] if tail else [])]:
        stop = W if i == W-tail else min(W-tail, i+32)
        start = i if i == W-tail else stop-32
        batch = {k: v[start:stop].cuda() for k, v in inputs.items()}
        c = infer(models["C"], batch)
        a = infer(models["A"], batch)
        t = infer(models["E"], batch)
        require(torch.allclose(a["final_pred"], c["prior_final"], atol=1e-6, rtol=1e-5), "C vs A")
        pred = [v["final_pred"][..., 0] * models["C"].projection.target_std[0]
                + models["C"].projection.target_mean[0] for v in (a, t, c)]
        values = torch.cat((torch.stack(pred, -1), c["expected"], c["innovation"]), -1)
        captured.append(values[i-start:].cpu().numpy())
    out = np.concatenate(captured)
    x = inputs["x_raw"][:, -1].numpy()
    q = (out[..., 3:9]*sx + mx).astype(np.float32)
    e = out[..., 9:]
    y = truth[:, 0, :, 0]
    stats = dict(innovation=delta(x-q, e*sx, "physical innovation", atol=1e-3, rtol=0))
    if reference:
        with np.load(reference) as old:
            for j, k in enumerate("AEC"):
                # Use the original audit tolerance in target z space.
                stats[k] = delta((out[..., j]-my[0])/sy[0], (old[k]-my[0])/sy[0], k)
            stats["e"] = delta(e[..., 0], old["e"], "z innovation")
            stats["truth"] = delta(y, old["r"]+old["A"], "truth", atol=1e-6, rtol=0)
    raw = np.concatenate((out[..., :3], x, q, y[..., None]), -1)
    require(np.isfinite(raw).all() and raw.dtype == np.float32, "physical fields")
    return raw, stats


def prepare(freq, test, tick):
    if test:
        selection(freq)
        before = package(freq)
    models, data, saved, source, root = restore(freq)
    source["implementation"] = digest(unseal(OPS/"batch.json", {})["train_code"])
    if test:
        require(source == before["source"], "upstream changed before test")
    sides = ("test",) if test else ("train", "validation")
    rows, targets = [], {}
    folder = AUDIT / "days" / freq
    folder.mkdir(parents=True, exist_ok=True)
    for key in split_days(data["days"], sides):
        split, seed, date, tag = key
        tick(tag)
        name = "train" if split == "train" else split+str(seed)
        files = {roots.resolve_role_path(x["path"], role="input", parameter=tag): x
                 for x in saved[name]["sources"]}
        reference = evidence(freq+f"/{split}_{date}_{seed}.npz") if split != "train" else None
        identity = digest([source, key, saved[name], FEATURES, SPEC["protocol"], "fp32"])
        path = folder/(tag+".json")
        row = None
        if path.exists():
            cached = unseal(path, dict(identity=identity))
            try:
                checked(cached["raw"])
                row = cached
            except (OSError, ValueError):
                # Retain the failed copy, replace only its index after a successful replay.
                path.rename(path.with_suffix(f".broken.{os.getpid()}"))
        if row is None:
            inputs, truth, checks = day_input(root, key, source, files)
            dates = data["days"][split]
            tail = len(dates)*W % 32 if date == dates[-1] else 0
            raw, diagnostics = replay(models, inputs, truth, source["scales"], reference, tail)
            dest = folder/(tag+".npy")
            with atomic(dest) as stream:
                np.save(stream, raw, allow_pickle=False)
            row = dict(**checks, identity=identity, raw=ref(dest), replay=diagnostics,
                       old_sha=sha(reference) if reference else None)
            require(np.array_equal(load_day(row), raw), tag)
            seal(path, row)
            del inputs, truth, raw
        require(targets.setdefault(date, row["target_sha"]) == row["target_sha"], tag)
        rows.append(row)
    scaler = before["scaler"] if test else fit_scaler(rows)
    if not test:
        write(folder/"scaler.json", scaler)
    require(read(folder/"scaler.json") == scaler, "scaler changed")
    doc = dict(batch=BATCH, frequency=freq, test=test, source=source, edges=data["edges"], dates=data["days"],
               slots=[11, 287], channels=list(CHANNELS), scaler=scaler, scaler_file=ref(folder/"scaler.json"),
               features=FEATURES, rows=rows, arrays={}, physical_definition_version=PHYSICAL,
               lock=sha(product_of("selection_lock", freq)) if test else None)
    for split in sides:
        tick("pack "+split)
        days = [row for row in rows if row["split"] == split]
        require(len(days) == COUNTS[split], split)
        # One contiguous shared file per side, with no hidden states or expert information.
        dest = folder/(split+".npy")
        shape = (W*len(days), N, 28)
        tmp = dest.with_suffix(f".{os.getpid()}.partial")
        slab = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
        for j, row in enumerate(days):
            raw = load_day(row)
            block = slab[j*W:(j+1)*W]
            block[..., :24] = normalized(raw, scaler)
            block[..., 24:27] = raw[..., :3]
            block[..., 27] = raw[..., -1]
        slab.flush()
        del block, slab
        os.replace(tmp, dest)
        doc["arrays"][split] = ref(dest)
    path = folder/("test.json" if test else "prepare.json")
    write(path, doc)
    return path


class Windows:
    """Contiguous read-only host mapping, one asynchronous transfer per chunk, no data-loader workers."""
    def __init__(self, doc, split, width):
        require(doc["test"] == (split == "test") and doc["features"] == FEATURES
                and read(checked(doc["scaler_file"])) == doc["scaler"], split)
        rows = [row for row in doc["rows"] if row["split"] == split]
        require([r["tag"] for r in rows] == [x[-1] for x in split_days(doc["dates"], [split])]
                and len(rows) == COUNTS[split], split)
        raw = np.load(checked(doc["arrays"][split]), mmap_mode="r")
        require(raw.shape == (len(rows)*W, N, 28) and raw.dtype == np.float32, split)
        self.width = width
        self.slab = torch.empty((len(raw), N, width+4), device="cuda")
        for i in range(0, len(raw), W):
            page = raw[i:i+W]
            chunk = torch.empty((W, N, width+4), pin_memory=True)
            chunk.numpy()[..., :width] = page[..., :width]
            chunk.numpy()[..., width:] = page[..., 24:]
            self.slab[i:i+W].copy_(chunk, non_blocking=True)
            if (i//W) % 4 == 3:
                torch.cuda.synchronize()
        self.slot = torch.arange(11, 288, device="cuda").repeat(len(rows))
        self.rest = torch.tensor([r["rest"] for r in rows], device="cuda").repeat_interleave(W)
        self.days = rows
        self.per_seed = len(doc["dates"][split])*W
        self.split = split

    def __len__(self):
        return len(self.slab)

    def forward(self, model, idx):
        x = self.slab[idx]
        pred, action = model(x[..., :self.width], x[..., -4:-1], self.slot[idx], self.rest[idx])
        return pred, action, x[..., -1]
