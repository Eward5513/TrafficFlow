"""The same task graph drives dispatch, dependency validation and QC."""
from pathlib import Path

from analysis.mstt_auto_functional_routing.oracle_learnability.frozen.store import checked, unseal
from analysis.mstt_auto_functional_routing.oracle_learnability.protocol import digest, read, records
from .design import DATES, FOLDS, FREQ, SEEDS, SIZE, TEST, VAL, check, probes, strategies


def graph(training):
    tasks = {}
    for f in FREQ:
        def add(stage, label, args, parents):
            name = "/".join(filter(None, (stage, f, label)))
            check(name not in tasks, name)
            tasks[name] = dict(stage=stage, freq=f, args=args, parents=parents)
            return name
        raw = {}
        for split in DATES:
            for seed in ([42] if split == "train" else SEEDS):
                label = f"{split}-{seed}"
                raw[label] = add("test" if split == "test" else "prepare", label, [split, seed], {})
        before = {k: v for k, v in raw.items() if not k.startswith("test-")}
        history = add("history", "", [], before)
        controls = {}
        for split in DATES:
            inputs = {k: v for k, v in raw.items() if k.startswith(split)}
            controls[split] = add("diagnostics" if split == "test" else "controls", split, [split],
                                  dict(inputs, history=history))
        deps = dict(before, history=history, validation_qc=controls["validation"], train_qc=controls["train"])
        locks = {k: add("lock", k, [k], deps) for k in FOLDS if k != "train" or training.get(f)}
        for split, days in (("validation", VAL), ("test", TEST)):
            methods = ["val_lodo" if split == "validation" else "val_refit"]
            if training.get(f):
                methods.append("train_fit")
            for method in methods:
                score = {}
                for day in days:
                    fold = dict(val_lodo=day, val_refit="refit", train_fit="train")[method]
                    stage = {k: v for k, v in raw.items() if k.startswith(split)}
                    stage.update({fold: locks[fold], "history": history, "control": controls[split]})
                    score[day] = add("score", method+"-"+day, [day, fold], stage)
                for arm in "CE":
                    add("cross", "-".join((split, method, arm)), [split, method, arm], dict(score, history=history))
    return tasks


def execute(spec, out):
    from .blocks import Store
    from .controls import historical, baseline
    from .features import history
    from .pairing import decode
    from .probes import fit
    from .risk import cross
    from .score import score

    def controls(db, split):
        historical(db, split)
        if split != "train":
            baseline(db, split)

    db = Store(spec, out)
    stage = spec["stage"]
    if spec["gate"]:
        gate = unseal(checked(spec["gate"]), {})
        check(gate["locked"] and gate["time"] <= spec["opened"], stage)
    else:
        check(stage in ("prepare", "history", "controls", "lock"), stage)
    dispatch = dict(prepare=decode, history=history, test=decode, controls=controls, diagnostics=controls,
                    lock=fit, score=score, cross=cross)
    dispatch[stage](db, *spec["args"])
    db.flush()
    if stage == "score":
        for arm in "TCE":
            for name, count in (("direction", len(list(strategies(arm)))+(4 if arm != "T" else 0)),
                                ("risk", sum(t != "direct" for _, t in probes(arm)))):
                for seed in SEEDS:
                    found = [r for r in db.tables[name] if r["kind"] == "visible" and r["arm"] == arm and r["seed"] == seed]
                    check(len(found) == count, name, arm, seed, len(found), count)
                    check(all((out/f"detail/{seed}/{arm}/{k}.npz").is_file() for k in ("points", "windows", "roads")), arm)
    if stage in ("prepare", "test"):
        check(len(db.tables["pairing_qc"]) == 2*len(DATES[spec["args"][0]]), stage)
    if stage == "cross":
        check(all(db.tables[k] for k in ("date_pairs", "seed_pairs", "width_strata", "equal_budget")), stage)


def axes(done, stages):
    seen, pairs, shared = {}, set(), {}
    for name, item in done.items():
        if name.split("/")[0] not in stages:
            continue
        for row in records(Path(item["out"])/"pairing_qc.csv"):
            key = tuple(row[k] for k in ("freq", "split", "date", "seed"))
            arm = row["arm"]
            check((*key, arm) not in pairs and int(row["rows"]) == SIZE, key)
            pairs.add((*key, arm))
            check(seen.setdefault(row["date"], row["y"]) == row["y"], key, "shared truth")
            identity = [row[k] for k in ("x", "sequence", "b")]
            check(shared.setdefault(key, identity) == identity and (row["b"] or row["split"] == "train"), key)
    n = 4*sum(len(d)*(1 if s == "train" else 5) for s, d in DATES.items()
              if ("test" if s == "test" else "prepare") in stages)
    check(len(shared) == n and len(pairs) == 2*n, n, len(shared), len(pairs))
    return dict(blocks=len(pairs), truth=seen, shared=digest(list(sorted(shared.items()))))


def semantics(order, where):
    from .design import CLOCK, MID_ROADS, SOURCES, TARGET
    for model, names in order.items():
        calendar = [k for k in names if k.rsplit("/", 1)[-1] in CLOCK]
        check(calendar == ["clock/"+k for k in CLOCK], where, model, calendar)
        if model.startswith("HL."):
            other = "HM."+model.split(".", 1)[1]
            check([k.replace(MID_ROADS, "L") for k in order[other]] == names, where, model, other)
        if model.startswith("H.B0."):
            for src in SOURCES:
                if TARGET[src] == "H":
                    check(order[src+model[1:]] == names, where, src, model)


def locks(done, tasks):
    from .features import columns
    from .design import BASE_COLUMNS, CLOCK, CURRENT, EXTRA
    from .probes import strategy_name
    result = {}
    for name, spec in tasks.items():
        if spec["stage"] != "lock":
            continue
        path = Path(done[name]["out"])
        fold, = spec["args"]
        for arm in "TCE":
            lock = read(path/f"parameters/{arm}/selection_lock.json")
            check(lock["arm"] == arm and all(lock[k] == v for k, v in FOLDS[fold].items())
                  and lock["model_count"] == len(list(probes(arm)))+len(list(strategies(arm)))
                  and set(lock["fit"]).isdisjoint(lock["score"]), name, arm)
            expected = {strategy_name(s): [g+"/"+k for g, k in columns(*s[:2])] for s in strategies(arm)}
            for level, task in probes(arm):
                expected[level+"."+task] = [*BASE_COLUMNS, *(() if level == "B0" else CURRENT),
                    *EXTRA.get(level, ()), *(g+"/"+k for g, k in columns("groups", level))]
            check(lock["columns"] == expected and abs(lock["effective"]-25000*len(lock["fit"])) <= 1e-8
                  and lock["keys"] == [[d, s] for d in lock["fit"] for s in ([42] if fold == "train" else SEEDS)],
                  name, arm, "whitelist, effective support or dates")
            semantics(lock["columns"], (name, arm))
            expected_base = [] if arm == "T" else [*BASE_COLUMNS, *CLOCK, *CURRENT]
            check(lock["conditional"] == expected_base, name, arm, lock["conditional"])
            result.setdefault(arm+"_"+spec["freq"], {})[fold] = digest(lock)
    check(len(result) == 12 and all(set(FOLDS)-{"train"} <= x.keys() for x in result.values()), "lock coverage")
    return result
