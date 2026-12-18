"""One immutable study, physical-source aliases, and an explicit evidence graph."""
import os
from pathlib import Path

from data_root import code_root, data_root, tmp_root
from analysis.mstt_temporal_mix_e_stage2_audit.common import (
    Audit, MAIN, LOSS, SEEDS, SPLITS, check, digest, read, sha, write,
)
from analysis.mstt_temporal_mix_e_stage2_w112_audit import PRIOR

SPEC = read(Path(__file__).resolve().parents[3]/"MSTT/configs/temporal_mix_e_rep/share96.json")
BATCH = "mstt-rep-share96-v1"
ARMS = ("C0", "C1", "C2", "C3", "A48", "A56", "ST", "Full")
C = ARMS[:4]
REFS = ("e", "stage2_96", "adaptive0")
FREQ = ("30min", "1h", "2h", "day")
SNAPS = SPEC["snapshots"]
OLD = Path(__file__).resolve().parents[1]/"report/gpu4-rep-d80-st16-nojh-v1"
REPORT = OLD.parent/BATCH
ROLES = (MAIN, LOSS)
SHARED = (*C, "ST", "Full", "stage2_96")
REUSABLE = {"train", "publish", "archive", "static", "prediction", "replay", "intervene", "gradient", "update"}
GPU = {"train", "replay", "intervene", "gradient", "update", "directions", "cost", "review", "response", "joint"}
check(SPEC["batch"] == BATCH and tuple(SPEC["arms"]) == ARMS and tuple(SPEC["sources"]) == FREQ, "matrix")
check((SPEC["independent"], SPEC["templates"], SPEC["capacity"]) == (422, 3, 328), "capacity")


def control():
    return tmp_root()/"trafficflow/control"/BATCH


def conditions(arm):
    tables = ["tod"]
    if arm not in ("A48", "A56"):
        tables.append("nid")
    if arm != "A56":
        tables.append("jointhour")
    if arm in ("stage2_96", "ST", "Full"):
        tables += ["st", "pe"]
    else:
        tables.append("adaptive")
    result = [f"{key}/{op}" for key in tables for op in ("zero", "mean", "demean", "permute")]
    result += ["all/zero"]
    if "st" in tables:
        result += ["tail/zero", "st/mean_interaction", "st/interaction_only"]
        result += ["st/drop_"+i for i in ("space", "time", "interaction", "constant")]
    else:
        parts = ["constant", "road", "position", "road_position"]
        if arm == "A56":
            parts += ["hour", "road_hour", "position_hour", "road_position_hour"]
        result += ["adaptive/drop_"+i for i in parts]
        if arm == "A48":
            result += [f"adaptive/drop_{segment}_{i}" for segment in ("node16", "tail32") for i in parts]
        if arm in C:
            result += ["adaptive/"+i for i in ("independent_mean", "shared_mean", "rotate_templates")]
    return result


def matrix():
    tasks = {}

    def add(arm, stage, deps=(), *args, priority=4, **extra):
        key = "/".join(map(str, (freq, arm, stage, *args)))
        check(key not in tasks, key)
        tasks[key] = dict(freq=freq, arm=arm, stage=stage, args=list(args), needs=list(deps),
                          gpu=stage in GPU, priority=priority, **extra)
        return key

    for freq in FREQ:
        prep = add("data", "prepare", priority=0)
        pkg = add("data", "package", [prep], priority=1)
        sources = {arm: add(arm, "history", [prep] + ([pkg] if arm == "stage2_96" else []),
                            priority=0 if arm == "e" else 3) for arm in REFS}
        e = sources["e"]
        binds = {}
        for arm in ARMS:
            deps = [prep]
            if arm in ("ST", "Full"):
                deps += [pkg]
            if arm == "C1":
                deps += [binds["C0"], e]
            if arm == "C2":
                graph = {}
                for side in ("A", "B"):
                    cuts = [add("C1", "directions", [sources["C1"]] + ([freq+"/C2/bind"] if side == "B" else []),
                                side, n, priority=0 if side == "A" else 4) for n in SNAPS]
                    graph[side] = add("C1", "graph", cuts, side, priority=0)
                deps += [binds["C0"], binds["C1"], graph["A"]]
            if arm == "C3":
                costs = add("C3", "cost", [binds["C2"], e], priority=0)
                deps += [binds[c] for c in C[:3]] + [costs]
            priority = 0 if arm in C else 3
            bind = binds[arm] = add(arm, "bind", deps, priority=priority)
            train = add(arm, "train", [bind], priority=priority)
            publish = add(arm, "publish", [train], priority=priority)
            sources[arm] = add(arm, "archive", [publish], priority=priority)
        add("C2", "review", [graph["B"], binds["C2"], e])
        add("C3", "review", [graph["B"], binds["C3"], e])
        response = add("C1", "response", [e])
        offline = add("C1", "offline", [binds["C3"], sources["adaptive0"], pkg, e, response])
        add("C1", "joint", [offline, e, graph["B"]])
        for arm in (*ARMS, "e", "stage2_96"):
            src = sources[arm]
            if arm in SHARED:
                for n in ([MAIN] if arm == "stage2_96" else SNAPS):
                    add(arm, "gradient", [src], n)
                    if n != MAIN:
                        add(arm, "update", [src], n)
            for role in ROLES:
                add(arm, "static", [src], role)
                for split in SPLITS:
                    add(arm, "prediction", [src], role, split, seeds=list(SEEDS))
                    replay = add(arm, "replay", [src], role, split, seeds=list(SEEDS))
                    add(arm, "intervene", [replay], role, split, conditions=conditions(arm),
                        inapplicable=[t for t in ("nid", "jointhour", "adaptive", "st", "pe")
                                      if t+"/zero" not in conditions(arm)],
                        real_updates=arm in SHARED and arm != "stage2_96")
    check(all(set(x["needs"]) <= tasks.keys() for x in tasks.values()), "unknown dependency")
    return tasks


class Study(Audit):
    dual = share96 = True
    d80 = False

    def __init__(self, settings, freq):
        self.name, self.control, self.report = BATCH, control(), REPORT
        self.prior = Audit(PRIOR)
        self.stop = self.control/"STOP"
        self.input, self.source = data_root(), Path(settings["cpu2"])
        self.root = Path(settings["root"])
        self.cache = self.root/"evidence"/freq
        self.packages = self.root/"packages"
        self.freq = freq
        self.settings = settings
        self.config = dict(errors={}, datasets={f: f"variable_{f}_p5_p15" for f in FREQ})
        self.sources = {k: v for k, v in read(OLD/"sources.json").items()
                        if k.split("/")[1] in REFS and k.startswith(freq+"/")}
        os.environ.update(MSTT_REP_PACKAGES=str(self.packages), MSTT_REP_CACHE=str(self.root/"mapped"),
                          MSTT_REP_INPUT_SHA=settings["identity"]["transfer"])

    def prep(self, frequency):
        check(frequency == self.freq, frequency)
        return self.part("data", "prepare")

    def package_index(self):
        j = self.sources[self.freq+"/stage2_96"]
        return {j["package_key"]: dict(manifest_sha256=j["package_sha256"])}

    def part(self, arm, stage, *args):
        return self.cache/arm/("-".join(map(str, (stage, *args))))

    def owner(self, arm):
        return read(self.part(arm, "bind")/"binding.json")["owner"] if arm in C else arm

    def source_job(self, arm):
        arm = self.owner(arm)
        path = self.part(arm, "history" if arm in REFS else "archive")
        job = read(path/"source.json")
        key = self.freq+"/"+arm
        check(job["key"] == key and job["bound"], key)
        self.sources[key] = job
        return key, job

    def run(self, key):
        return self.source/self.sources[key]["relative"]

    def data(self, split="train", seed=42):
        from analysis.mstt_temporal_mix_e_stage2_audit.prepare import open_data
        return open_data(self, self.freq, split, seed)

    def restore(self, arm, role=MAIN, device="cuda:0", snapshot=None):
        from analysis.mstt_temporal_mix_e_stage2_audit.model import restore
        from MSTT.run_contract import _torch_load
        from MSTT.rep_evidence import ROOT
        key, job = self.source_job(arm)
        run, model, tables, counts = restore(self, key, role, device)
        if model.adaptive is not None:
            tables["adaptive"] = model.adaptive.adaptive_embedding
        if snapshot is not None and snapshot != MAIN:
            if arm == "e":
                if job["feature"] == "last":
                    path = self.run(key)/"last_checkpoint.pt"
                    check(sha(path) == read(self.part("e", "history")/"inventory.json")[path.name], "E last SHA")
                    model.load_state_dict(_torch_load(path)["model_state_dict"], strict=True)
            else:
                path = self.run(key)/ROOT/f"weights_{snapshot}.pt"
                receipt = self.part(self.owner(arm), "archive")/"receipt.json"
                check(sha(receipt) == job["inventory_sha256"], receipt)
                files = read(receipt)["files_sha256"]
                check(sha(path) == files[ROOT+"/"+path.name] ==
                      read(path.with_name(f"epoch_{snapshot}.json"))["files"]["weights"], path)
                model.load_state_dict(_torch_load(path), strict=True)
        return run, model, tables, counts

    def mapping(self, arm):
        return read(self.part(arm, "bind")/"binding.json")["slots"]

    def training(self):
        return read(self.prep(self.freq)/"training.json")
