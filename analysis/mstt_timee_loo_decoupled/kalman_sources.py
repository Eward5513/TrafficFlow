"""Read only the frozen inflow members of two independently sealed CPU2 audits."""
from collections import defaultdict
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3

import numpy as np

import data_root as dr
import experiment_archive as archive
from .compact_io import DAYS, FREQ, MEAN, N, PRED, need, seeds, sha

BATCH = "20261221T193721_67f2d743"
BRANCH = "exp/mstt-functional-routing"
REVIEW = "a661d5f0e0234db0b545a19b247b85e53bc9c9b5"
REPORT = Path("analysis/mstt_timee_loo_decoupled/report") / BATCH
OBS = "analysis/mstt_observation_model/report/gpu4/timee_obs_model_gpu4_v1"
OLD = "67630ed2c667e45a33f2dfcd5d29e36b26cca8af"
HISTORY = "exp/mstt-observation-model"
DB = archive.RESULTS / "audits/git_history_cleanup/20261222T064051Z_765db02c765d/records/archive.sqlite"
EXPERIMENTS = dict(E="state_aux_gate_tod8_jointhour8_projected_all", A="timee_history_prior_v1",
                   S1="timee_road4_loo_independent_s1_v1", S2="timee_road4_loo_decoupled_s2_v1")
GROUPS = dict(validation="4381bf048737e0b05b0b1858ef911177f9951dbf8384aa7867659846f30d5702",
              test="1de69af04a8cc12604fe8330d10ac8250e575df3c54bbeee2f892e6fccae5c63")
SHAPE = (277, 1406)
SLOTS = np.arange(11, 288)


def group_digest(pairs):
    return sha("".join(f"{p} {h}\n" for p, h in sorted(pairs)).encode())


def array_hash(x):
    return sha(np.ascontiguousarray(x, dtype="<f8").tobytes())


def id_hash(ids):
    return sha(("\n".join(ids) + "\n").encode())


def checked(root, name, digest, size=None):
    blob = archive.safe(root, name).read_bytes()
    need((size is None or len(blob) == size) and sha(blob) == digest, name)
    return blob


class Inputs:
    """Open identities first. The caller controls when a split's payloads may be read."""

    def __init__(self):
        self.root = archive.cpu_root()
        self.expert = archive.safe(self.root, REPORT)
        self.meta = self.expert.parents[1] / "archive_meta" / BATCH
        receipt_hash = "1a5cea6afc003b728882a6e8d63f2366372d1d37ca212bb279e99bfccf22a066"
        receipt = json.loads(checked(self.meta, "receipt.json", receipt_hash))
        need(receipt["batch"] == BATCH and receipt["status"] == "verified"
             and not receipt["missing"] and not receipt["conflicts"], "expert receipt")
        shards = json.loads(checked(self.expert, "shards.json", receipt["shards_sha256"]))
        self.files, self.schema = shards["files"], shards["schemas"]
        self.parts = defaultdict(list)
        for key, v in self.files.items():
            if "offset" in v:
                self.parts[v["original"]].append((v["offset"], key))
        need(len(self.parts) == 180, "expert block count")
        self.m = json.loads(self.read("manifest.json"))
        need(self.m["batch"] == BATCH and self.m["code"] == receipt["base"], BATCH)
        db = archive.safe(self.root, DB)
        db_hash = archive.sha(db)
        need(db_hash == "44ad6240803c29462862976c030c19a38a837ede2e4ed8a640d30625db33300f", DB)
        with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)) as con:
            rows = con.execute(
                "SELECT path,location,bytes,sha256 FROM restore WHERE branch=? AND old_commit=? "
                "AND batch=? AND path GLOB ? AND kind='raw' ORDER BY path",
                (HISTORY, OLD, OBS, OBS+"/*")).fetchall()
        self.locations = {p.removeprefix(OBS+"/"): (loc, n, h) for p, loc, n, h in rows}
        need(len(rows) == len(self.locations), "ambiguous historical paths")
        self.manifest = json.loads(self.history("manifest.json"))
        obs = json.loads(self.history("batch.json"))
        need(obs["batch"] == Path(OBS).name, OBS)
        self.runs, self.network, self.proofs = {}, {}, {}
        for f in FREQ:
            self.bind(f, obs["data"][f])
        self.identity = dict(
            expert=dict(branch=BRANCH, review=REVIEW, path=str(REPORT), code=self.m["code"],
                        receipt=receipt_hash, shards=receipt["shards_sha256"],
                        manifest=self.files["manifest.json"]["sha256"]),
            observation=dict(branch=HISTORY, commit=OLD, batch=OBS, database=str(DB),
                             database_sha256=db_hash, manifest=self.locations["manifest.json"],
                             batch_json=self.locations["batch.json"], upstream=obs["spec"]["historical_commit"]),
            runs=self.runs, networks=self.proofs, train_sampling_seed=42, model_seed=42,
            evaluation_sampling_seeds=list(seeds("validation")), schedule_seed=42)

    def read(self, name):
        row = self.files[name]
        return checked(self.expert, name, row["sha256"], row["bytes"])

    def history(self, name):
        loc, size, digest = self.locations[name]
        if name != "manifest.json":
            need(self.manifest[name] == [size, digest], name)
        return checked(self.root, loc, digest, size)

    def members(self, name, names):
        schema = self.schema[str(self.files[name]["schema"])]
        with np.load(io.BytesIO(self.read(name)), allow_pickle=False) as z:
            need(len(set(z.files)) == len(z.files) and set(names) <= set(z.files), name)
            for key in names:
                x = z[key]
                need([str(x.dtype), list(x.shape)] == schema[key], (name, key))
                yield key, x

    def bind(self, f, data):
        inp = self.m["inputs"][f]
        src, ds = inp["sources"], data["manifest"]
        dataset = dr.variable_dataset_id(f, .05, .15)
        need(ds["dataset_id"] == dataset and ds["observation_keys"] == ["p5_p15"]
             and (ds["p_min"], ds["p_max"]) == (.05, .15)
             and ds["physical_definition_version"] == "independent_fcd_v1"
             and ds["schedule_seed"] == ds["fit_sampling_seed"] == 42
             and ds["sampling_seeds"] == list(seeds("validation"))
             and ds["schedule_sha256"] == src["schedule"]
             and data["source_sha256"] == inp["train_sha256"]
             and data["graph"] == src["graph"] and data["auxiliary_sha256"] == src["input_scaler"]
             and data["state_normalization_sha256"] == src["state_normalization.json"]
             and data["split_manifest_sha256"] == src["split_manifest.json"]
             and all(data["days"][s] == list(DAYS[s]) for s in GROUPS), (f, "data identity"))
        key = f + "/network.npz"
        net = dict(self.members(key, ("road_id", "cls")))
        ids, cls = net["road_id"], net["cls"]
        need(ids.dtype.kind == "U" and ids.shape == cls.shape == (1406,)
             and len(set(ids)) == 1406 and len(data["edges"]) == 1406 and set(ids) == set(data["edges"])
             and id_hash(ids) == src["classes"]["road_id_order_sha256"]
             and sha(cls.astype(np.int16).tobytes()) == src["classes"]["class_array_sha256"]
             and np.bincount(cls).tolist() == [421, 282, 281, 422], f)
        if self.network:
            ref = self.network[FREQ[0]]
            need(np.array_equal(ids, ref[0]) and np.array_equal(cls, ref[1]), (f, "cross-frequency roads"))
        self.network[f] = ids, cls
        self.proofs[f] = dict(file=self.files[key], order=id_hash(ids), sources=src,
                              dataset=ds, train_sha256=inp["train_sha256"])
        jobs = {j["identity"]["role"]: j for j in self.m["jobs"] if j["identity"]["frequency"] == f}
        self.runs[f] = {}
        for role, experiment in EXPERIMENTS.items():
            if role in ("E", "A"):
                info = data["controls"][role]
                rel, epoch, cfg_hash = info["relative_path"], info["epoch"], info["config_sha256"]
                if role == "E":
                    baseline = inp["baseline"]
                    need(not baseline["reason"] and Path(baseline["path"]).as_posix().endswith("/"+rel)
                         and baseline["sha256"]["best_checkpoint.pt"] == info["sha256"], (f, role))
                rec_hash = None
            else:
                job = jobs[role]
                info, identity = job["winner"], job["identity"]
                rel, epoch = info["result_rel"], info["epoch"]-1
                rec_hash = self.m["receipts"][role+"-"+f]["sha256"]
                rec = json.loads(checked(self.meta, "receipts/"+info["run_id"]+".json", rec_hash))
                need(rec["status"] == "verified" and rec["identity"] == identity
                     and identity["experiment_id"] == experiment and identity["code"] == self.m["code"]
                     and rec["destination"].endswith("/"+rel)
                     and identity["run_id"] == info["run_id"] and identity["dataset"] == dataset
                     and identity["sources"] == src and identity["train_sha256"] == inp["train_sha256"]
                     and identity["parent"] == (None if role == "S1" else jobs["S1"]["winner"])
                     and rec["inventory"]["best_checkpoint.pt"]["sha256"] == info["sha256"], (f, role))
                cfg_hash = rec["inventory"]["resolved_config.json"]["sha256"]
            run = dr.sampling_run_results_dir(
                dr.xuancheng26_training_results_3s_root(), "all_sp_c", "all", "p5_p15", 42,
                dataset_id=dataset, model_name="MSTT", experiment_id=experiment,
                physical_version="independent_fcd_v1", run_id=info["run_id"], result_rel=rel)
            parsed = dr.parse_canonical_run(run)
            need(run == archive.safe(self.root, rel) and parsed["experiment_id"] == experiment
                 and info["experiment_id"] == experiment and parsed["run_id"] == info["run_id"]
                 and archive.sha(run/"best_checkpoint.pt") == info["sha256"], run)
            cfg = json.loads(checked(run, "resolved_config.json", cfg_hash))
            md_raw = (run/"run_metadata.json").read_bytes()
            if role in ("S1", "S2"):
                need(sha(md_raw) == rec["inventory"]["run_metadata.json"]["sha256"], run)
            elif role == "E":
                need(sha(md_raw) == baseline["sha256"]["run_metadata.json"], run)
            md = json.loads(md_raw)
            need(md["status"] == "completed" and md["best_epoch"] == epoch
                 and all(d["dataset_id"] == dataset and d["run_id"] == run.name
                         and d["experiment_id"] == experiment and d["penetration"] == "p5_p15"
                         and d["task"] == "AllSpC2All" and d["model_seed"] == d["train_sampling_seed"] == 42
                         for d in (cfg, md))
                 and cfg["evaluation_sampling_seeds"] == ds["sampling_seeds"]
                 and cfg["physical_definition_version"] == ds["physical_definition_version"]
                 and cfg["schedule_sha256"] == ds["schedule_sha256"] and cfg["calendar_sha256"] == src["calendar"]
                 and (role != "A" or cfg["observation_mode"] == "prior"), run)
            self.runs[f][role] = dict(path=rel, epoch_zero_based=epoch, checkpoint=info["sha256"],
                                      metadata=sha(md_raw), config=cfg_hash, receipt=rec_hash,
                                      layout=parsed["layout"], experiment=experiment, run=run.name)

    def references(self, f, split):
        targets = {}
        for role, run in self.runs[f].items():
            key = split+"_sampling_metrics.json"
            raw = (self.root/run["path"]/key).read_bytes()
            if role == "E":
                need(sha(raw) == self.m["inputs"][f]["baseline"]["sha256"][key], (f, key))
            field = "equal_reference_inflow_mae" if role == "S1" else "inflow_mae"
            rows = json.loads(raw)["per_seed"]
            targets[role] = {s: rows[str(s)][field] for s in seeds(split)}
        for seed in seeds(split):
            name = f"{f}/main/{split}/{seed}/replay.json"
            rep = json.loads(self.read(name))
            need(rep["seed"] == seed and rep["split"] == split and rep["dates"] == list(DAYS[split])
                 and rep["points"] == len(DAYS[split])*N and rep["E_issue"] is None
                 and len(rep["E_archive_delta"]) == 2 and max(rep["E_archive_delta"]) <= MEAN, name)
            for role in ("S1", "S2"):
                run = self.runs[f][role]
                need(rep["winners"][role]["main"] ==
                     dict(epoch=run["epoch_zero_based"]+1, sha256=run["checkpoint"]), name)
        return targets

    def points(self, f, split, date, seed):
        base = f"{f}/main/{split}/{seed}/{date}/points.npz"
        start = 277*DAYS[split].index(date)
        keys = ("sample", "slot", "y", "obs", "E", "S1", "S2", "S2_schedule")
        out = {k: np.empty(SHAPE, np.float64) for k in keys[2:]}
        count, proof = 0, []
        for offset, name in sorted(self.parts[base]):
            v = self.files[name]
            end = offset + v["windows"]
            need(offset == count < end <= 277 and v["axis"] == 0 and v["first"] == start+offset
                 and v["last"] == start+end-1 and name == base[:-4]+f"_{offset:03}.npz", name)
            sl = slice(offset, end)
            for k, x in self.members(name, keys):
                if k in ("slot", "sample"):
                    expected = SLOTS[sl] if k == "slot" else np.arange(start+offset, start+end)
                    need(np.array_equal(x, expected), (name, k))
                else:
                    shape = {"y": (4,), "obs": (2,)}.get(k, (2, 4))
                    need(x.shape == (end-offset, 1406, *shape), (name, k))
                    out[k][sl] = x[..., 0] if len(shape) == 1 else x[..., 0, 0]
            proof.append(dict(file=name, **v))
            count = end
        need(count == 277 and all(np.isfinite(x).all() for x in out.values()), base)
        return out, proof

    def pair(self, f, split, date, seed):
        key = f"{f}/{split}_{date}_{seed}.npz"
        blob = self.history(key)
        ids, _ = self.network[f]
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            roads = z["edge_id"]
            need(roads.dtype.kind == "U" and roads.shape == (1406,) and len(set(roads)) == 1406
                 and set(roads) == set(ids) and np.array_equal(z["target_slot"], SLOTS), key)
            lookup = {r: i for i, r in enumerate(roads)}
            order = np.array([lookup[r] for r in ids])
            moved = int(np.count_nonzero(order != np.arange(1406)))
            a = {}
            for k in ("X", "Y", "T", "A"):
                x = z[k].astype(np.float64)
                need(x.shape == SHAPE and np.isfinite(x).all(), (key, k))
                a[k] = np.ascontiguousarray(x[:, order]) if moved else x
        d, shards = self.points(f, split, date, seed)
        diffs = {}
        for left, right, tol in (("X", "obs", 0.), ("Y", "y", 0.), ("T", "E", PRED)):
            diff = abs(a[left]-d[right])
            i, j = np.unravel_index(diff.argmax(), SHAPE)
            diffs[left] = dict(max=diff.max(), mean=diff.mean(), changed=np.count_nonzero(diff),
                               exceeded=np.count_nonzero(diff > tol), tolerance=tol,
                               slot=i+11, road=ids[j], observation=array_hash(a[left]),
                               expert=array_hash(d[right]))
            need(diffs[left]["exceeded"] == 0, (key, left, diffs[left]))
        a.update(replay=d["E"], S1=d["S1"], S2=d["S2"], schedule=d["S2_schedule"])
        loc, n, h = self.locations[key]
        return a, dict(file=key, location=loc, bytes=n, sha256=h, shards=shards, diffs=diffs,
                       order=id_hash(roads), aligned=id_hash(ids), moved=moved,
                       permutation=order.tolist() if moved else None, points=N)
