"""Readers and checks for a sealed LOO v3 report. No model or controller imports."""
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import data_root

FREQ = ("30min", "1h", "2h", "day")
DAYS = {s: tuple(f"2023_04_{i:02}" for i in range(a, b) if i != 9)
        for s, a, b in (("train", 1, 22), ("validation", 22, 26), ("test", 26, 31))}
ROUTES = ("Joint", "R", "S2")
FAMILIES = ("Joint", "S1")
METRICS = ("I", "J")
MODELS = ("Joint", "R", "S1_selection", "S1", "S2", "E")
N = 277 * 1406
G = [("all", 0), *(("cls", c) for c in range(4)), ("C3_obs_ge5", 1),
     *(("cls_obs", k) for k in range(30, 35))]
PARTITIONS = dict(cls=range(4), decile=range(1, 11), obs=range(5), count=range(5),
                  cls_obs=[10*c+i for c in range(4) for i in range(5)], rest=range(2),
                  true_zero=range(2), period=range(5), zero_bin=range(4))
STRATA = list(dict.fromkeys(G + [(k, v) for k, levels in PARTITIONS.items() for v in levels]))
PRED, MEAN, MASS, CONS = 2e-4, 2e-5, 1e-6, 1e-3


def seeds(split):
    return (42,) if split == "train" else (42, 43, 44, 45, 46)


def need(ok, location):
    if not ok:
        raise ValueError(location)


def ratio(x, n):
    return x/n if n > 1e-10 else None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plain(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       default=plain, indent=1) + "\n").encode()


class Checks:
    def __init__(self):
        self.items = {}

    def check(self, name, delta, limit, where):
        a = np.abs(delta)
        value = float(np.max(a))
        if name not in self.items or value > self.items[name]["max"]:
            pos = list(map(int, np.unravel_index(int(np.argmax(a)), np.shape(a)))) if np.ndim(a) else []
            self.items[name] = dict(max=value, limit=limit, at=[*where, *pos], failures=0)
        need(value <= limit, (name, value, limit, self.items[name], where))

    def merge(self, items):
        for name, row in items.items():
            if name not in self.items or self.items[name]["max"] < row["max"]:
                self.items[name] = row


class Source:
    def __init__(self, root, batch):
        from experiment_archive import cpu_root, component
        component(batch)
        self.root = root
        self.batch = batch
        self.path = Path("analysis/mstt_timee_loo_decoupled/report") / batch
        need(batch and Path(batch).name == batch and batch not in (".", "..")
             and root.resolve() == root == cpu_root()/self.path, root)
        self.meta = root.parents[1]/"archive_meta"/batch
        receipt = json.loads((self.meta/"receipt.json").read_bytes())
        data = (root/"shards.json").read_bytes()
        self.digest = sha(data)
        need(receipt["batch"] == batch and receipt["status"] == "verified"
             and receipt["shards_sha256"] == self.digest and not receipt["conflicts"]
             and not receipt["missing"], "unverified archive")
        index = json.loads(data)
        self.files, self.schemas = index["files"], index["schemas"]
        self.parts = defaultdict(list)
        self.blocks = defaultdict(list)
        sizes = {"shards.json": len(data)}
        for k, v in self.files.items():
            need(Path(k).as_posix() == k and not Path(k).is_absolute() and ".." not in Path(k).parts, k)
            sizes[k] = v["bytes"]
            if k.endswith(".csv"):
                self.parts[v["original"]].append((v["part"], k))
            if "offset" in v:
                self.blocks[v["original"]].append((v["offset"], k))
        for key, parts in self.parts.items():
            parts.sort()
            need([a for a, _ in parts] == list(range(len(parts))) and parts[0][1] == key, key)
        for parts in self.blocks.values():
            parts.sort()
        actual = {}
        for file in root.rglob("*"):
            need(not file.is_symlink(), file)
            if not file.is_dir():
                actual[file.relative_to(root).as_posix()] = file.stat().st_size
        need(sizes == actual and receipt["files"] == len(sizes) and sum(sizes.values()) == receipt["bytes"]
             and len(self.blocks) == 180, "archive file set or coverage")
        self.total = receipt["bytes"]
        self.m = self.json("manifest.json")
        self.qc = self.json("qc.json")
        self.frozen = self.json("frozen.json")
        self.main = list(self.rows("main.csv"))
        self.decisions = self.json("decision.json")
        for k in ("VALIDATION.md", "REPORT.md"):
            need(self.read(k).decode("utf8").strip(), k)
        need(self.m["batch"] == batch and self.qc["passed"] is True
             and self.m["code"] == self.frozen["revision"] == receipt["base"]
             and self.m["frozen"] == self.files["frozen.json"]["sha256"]
             and self.frozen["validation"] == self.decisions["validation"]
             and self.m["inputs"] == self.frozen["sources"] and self.frozen["policy"] == self.m["policy"], "root contract")
        self.network = {}
        self.paired = {}
        self.issues = {}
        self.fixed = {}
        self.identities = {}
        self.replays = {}
        self.history_qc = Checks()
        self.reference = []
        self.lock_identities()

    def read(self, key):
        data = (self.root/key).read_bytes()
        need(sha(data) == self.files[key]["sha256"], key)
        return data

    def json(self, key):
        return json.loads(self.read(key))

    def rows(self, key):
        header = None
        need(key in self.parts, key)
        for _, file in self.parts[key]:
            rows = csv.DictReader(io.StringIO(self.read(file).decode("utf8"), newline=""))
            if header is None:
                header = rows.fieldnames
            need(header == rows.fieldnames and len(header) == len(set(header)), file)
            yield from rows

    def arrays(self, key, use=None):
        schema = self.schemas[str(self.files[key]["schema"])]
        result = {}
        with np.load(io.BytesIO(self.read(key)), allow_pickle=False) as z:
            need(set(z.files) == set(schema) and len(z.files) == len(schema), key)
            for name in z.files:
                # For unused fields verify the NPY header and uncompressed length. The NPZ hash
                # already covers the payload. Avoid inflating entire unused prediction tensors.
                if use is not None and name not in use:
                    info = z.zip.getinfo(name+".npy")
                    with z.zip.open(info) as fd:
                        version = np.lib.format.read_magic(fd)
                        need(version in ((1, 0), (2, 0)), (key, name, version))
                        header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                  else np.lib.format.read_array_header_2_0)
                        shape, _, dtype = header(fd)
                        need([str(dtype), list(shape)] == schema[name] and not dtype.hasobject
                             and fd.tell()+dtype.itemsize*int(np.prod(shape)) == info.file_size, (key, name))
                    continue
                x = z[name]
                need([str(x.dtype), list(x.shape)] == schema[name], (key, name))
                if x.dtype.kind not in "US":
                    need(np.isfinite(x).all(), (key, name, "nonfinite"))
                result[name] = x
        return result

    def lock_identities(self):
        code = data_root.code_root()
        plan = (code/"MSTT/configs/road_class_experts/timee_loo_decoupled.json").read_bytes()
        cfg = json.loads(plan)
        calendar = (code/"analysis/mstt_workday_holiday_cpu_audit/tables/calendar.csv").read_bytes()
        self.calendar = {r["date"]: r for r in csv.DictReader(io.StringIO(calendar.decode()))}
        jobs = {(j["identity"]["frequency"], j["identity"]["role"]): j for j in self.m["jobs"]}
        need(len(jobs) == len(self.m["jobs"]) == len(self.m["receipts"]) == 12
             and cfg["batch"] == self.m["signature"]["experiment"]
             and sha(plan) == self.m["signature"]["plan"], "job plan")
        data = data_root.xuancheng26_training_3s_root()
        for f in FREQ:
            old = self.m["inputs"][f]
            src = old["sources"]
            net = self.network[f] = self.arrays(f + "/network.npz")
            ids, cls = net["road_id"], net["cls"]
            need(ids.dtype.kind == "U" and len(ids) == len(set(ids)) == 1406
                 and sha(("\n".join(ids)+"\n").encode()) == src["classes"]["road_id_order_sha256"]
                 and sha(cls.astype(np.int16).tobytes()) == src["classes"]["class_array_sha256"]
                 and np.bincount(cls).tolist() == [421, 282, 281, 422]
                 and np.array_equal(net["eligible"], np.where(cls[:, None] != np.arange(4))[1].reshape(1406, 3))
                 and sha(calendar) == src["calendar"], f)
            ds = data/"datasets"/f"variable_{f}_p5_p15"
            schedule = json.loads((ds/"penetration_schedule.json").read_bytes())
            need(schedule["schedule_sha256"] == src["schedule"], f)
            for name, path in (("graph", data/"graph/r_graph.npz"),
                               ("input_scaler", ds/"all_sp_c_normalization.json"),
                               *((k, ds/"shared"/k) for k in ("node_mapping.csv", "split_manifest.json",
                                                               "state_normalization.json"))):
                need(sha(path.read_bytes()) == src[name], (f, name))
            legacy, epoch, loss, e, best = cfg["legacy"][f]
            winners = self.frozen["winners"][f]
            need(old["joint"]["run_id"] == legacy and old["joint"]["sha256"] == best
                 and winners["Joint"] == old["winners"] and winners["Joint"]["main"] == dict(epoch=epoch, sha256=best)
                 and winners["Joint"]["loss"]["epoch"] == loss, (f, "parent"))
            baseline = old["baseline"]
            if not baseline.get("reason"):
                need(Path(baseline["path"]).name == e, (f, "TimeE"))
            identity = self.identities[f] = dict(sources=src, train_sha256=old["train_sha256"],
                Joint=legacy, E=e, E_checkpoint=(baseline.get("sha256") or {}).get("best_checkpoint.pt"),
                winners=winners, jobs={})
            for role in ("S1", "R", "S2"):
                job = jobs[f, role]
                i, spec = job["identity"], job["spec"]
                run = i["run_id"]
                raw = (self.meta/"receipts"/(run+".json")).read_bytes()
                rec = json.loads(raw)
                parent = {"S1": None, "S2": jobs[f, "S1"]["winner"], "R": old["joint"]}[role]
                need(sha(raw) == self.m["receipts"][role+"-"+f]["sha256"] and rec["identity"] == i
                     and rec["status"] == "verified" and spec["run_id"] == run and i["sources"] == src
                     and i["train_sha256"] == old["train_sha256"] and i["code"] == self.m["code"]
                     and i["config_sha256"] == sha(plan) and i["dataset"] == ds.name and i["epochs"] == 100
                     and i["parent"] == parent and all(i[k] == v for k, v in cfg["roles"][role].items())
                     and Path(spec["result_rel"]).parts[-3:] == (i["experiment_id"], "seed_42", run), run)
                for k, file in (("main", "best_checkpoint.pt"), ("loss", "best_by_loss_checkpoint.pt")):
                    need(winners[role][k]["sha256"] == rec["inventory"][file]["sha256"], run)
                need(all(job["winner"][k] == v for k, v in winners[role]["main"].items()), run)
                if role != "S1":
                    need(winners[role]["parameter_counts"]["trainable"] == 4612, run)
                identity["jobs"][role] = dict(run=run, receipt=sha(raw), experiment=i["experiment_id"],
                                               parent=parent and parent["sha256"])
            for role in (*ROUTES, "S1"):
                need(self.json(f"{f}/panel/{role}/winners.json") == winners[role], (f, role))
            self.fixed[f] = self.json(f"{f}/main/train/42/fixed.json")
            counts = {}
            for role in ROUTES:
                ref = self.arrays(f"{f}/main/train/42/{role}_reference.npz")
                counts[role] = ref["counts"]
                need(counts[role].sum() == 5540 and ref["schedule"].shape == (48, 1406, 3), role)
                for name in ("road", "classes", "schedule"):
                    self.history_qc.check("static_mass", ref[name].sum(-1)-1, MASS, [f, role, name])
                family = "S1" if role == "S2" else "Joint"
                fixed = self.fixed[f][family]
                need(np.argmin(fixed["sums"], axis=1).tolist() == fixed["slots"], f)
                for c, slot in enumerate(fixed["slots"]):
                    eligible = net["eligible"][cls == c][0]
                    self.reference.append(dict(frequency=f, role=role, cls=c, fixed=eligible[slot], rule=eligible[-1],
                        absent_hours=int((counts[role] == 0).sum()),
                        **{f"F{e}_I_sum": x for e, x in zip(eligible, fixed["sums"][c])},
                        **{f"F{e}_w": x for e, x in zip(eligible, ref["classes"][c])}))
            for split, days in DAYS.items():
                self.lock_split(f, split, days, counts, winners)

    def lock_split(self, f, split, days, counts, winners):
        key = f, split
        qc = self.json(f"{f}/summary/{split}/qc.json")
        issues = {}
        expected = seeds(split)
        need(qc == self.qc["reductions"][f][split] and qc["points"] == N*len(days)*len(expected), key)
        for seed in expected:
            prefix = f"{f}/main/{split}/{seed}"
            rep = self.replays[f, split, seed] = self.json(prefix+"/replay.json")
            need(rep == self.qc["coverage"][f][split][seed-42] and rep["winners"] == winners
                 and rep["seed"] == seed and rep["split"] == split and rep["dates"] == list(days)
                 and rep["points"] == N*len(days) and rep["windows"] == 277*len(days), prefix)
            need(self.decisions[split][f]["TimeE_support"] == qc["TimeE"], prefix)
            if rep["E_issue"] is not None:
                issues[str(seed)] = rep["E_issue"]
            elif split != "train":
                delta = rep["E_archive_delta"]
                need(delta is not None and len(delta) == 2 and all(0 <= x <= MEAN for x in delta), prefix)
            want = set(winners)
            if split != "train":
                want.update("loss_"+role for role, x in winners.items() if x["main"]["epoch"] != x["loss"]["epoch"])
            need(set(rep["metrics"]) == want, (prefix, want))
            for role, result in rep["metrics"].items():
                if split != "train":
                    self.history_qc.check("archive_IJ", result["archive_delta"], MEAN, [prefix, role])
            for field, v in rep["maxima"].items():
                kind, limit = ("conservation", CONS) if "conservation" in field else (
                    ("weights", MASS) if field.endswith(("_weight_mass", "_router")) else ("prediction", PRED))
                self.history_qc.check(kind, v["max"], limit, [prefix, field, *v["location"]])
            rows = list(self.rows(prefix+"/windows.csv"))
            need(len(rows) == 277*len(days), prefix)
            codes = []
            for idx, row in enumerate(rows):
                day = days[idx//277]
                cal = self.calendar[day]
                slot = idx % 277 + 11
                rest, dow = int(cal["arranged_rest"]), int(cal["dow"])
                need((int(row["sample_index"]), row["date"], int(row["target_slot"]), int(row["rest"]),
                      int(row["dow"])) == (idx, day, slot, rest, dow), (prefix, idx))
                codes.append(24*rest + slot//12)
            for role in ROUTES:
                need(int((counts[role][codes] == 0).sum()) == rep["schedule_fallbacks"][role], prefix)
                if split == "train":
                    need(np.array_equal(counts[role], np.bincount(codes, minlength=48)), role)
        need(qc["TimeE"]["issues"] == issues and qc["TimeE"]["complete"] == (not issues)
             and qc["TimeE"]["paired_seeds"] == [s for s in expected if str(s) not in issues], key)
        self.paired[key] = not issues
        if issues:
            self.issues[f+"/"+split] = {k: "E_issue" for k in issues}
