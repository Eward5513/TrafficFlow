"""Group decisions and physical accounting. Only scoring sees residuals."""
import numpy as np

from .blocks import close, load, ratio
from .design import GROUPS, N, SIZE, W, check
from .pairing import project


def candidates(v, family, scale, count):
    if family == "endpoints":
        low, high = v.M-v.D*.5, v.M+v.D*.5
    else:
        step = v.q if family == "sqrt" else (v.Dh if family == "history" else v.D)*.5
        low, high = -step, step
    return np.stack([np.zeros_like(v.b), scale*low, scale*high]+([scale*v.M] if count == 4 else []))


def gain_matrix(r, delta, mask):
    return np.column_stack([(abs(r[:, mask])-abs(r[:, mask]-d[:, mask])).mean(1) for d in delta])


def pick(g):
    return g.argmax(1)


def apply_action(delta, action, mask):
    step = delta[action, np.arange(W)].copy()
    step[:, ~mask] = 0
    return step


def costs(base, result, y):
    raw, after = base-y, result-y
    e, err = abs(raw), abs(after)
    d = e-err
    benefit, harm = np.maximum(d, 0).sum(), np.maximum(-d, 0).sum()
    n, changed = d.size, np.count_nonzero(base != result)
    net = benefit-harm
    close(net/n, e.mean()-err.mean(), "MAE closure")
    return dict(n=n, changed=changed, benefit=benefit, harm=harm, net=net, delta_mae=net/n,
                changed_gain=ratio(net, changed), base=e.mean(), mae=err.mean(), bias_before=raw.mean(),
                bias=after.mean(), under_before=(raw < 0).mean(), under=(after < 0).mean(),
                under_cost_before=np.maximum(-raw, 0).mean(), over_cost_before=np.maximum(raw, 0).mean(),
                under_cost=np.maximum(-after, 0).mean(), over_cost=np.maximum(after, 0).mean(),
                gain_under=np.where(raw < 0, d, 0).sum()/n, gain_over=np.where(raw > 0, d, 0).sum()/n,
                gain_exact=np.where(raw == 0, d, 0).sum()/n, contribution=net/SIZE)


def bounds(pred, obs):
    return dict(negative=(pred < 0).mean(), negative_amount=np.maximum(-pred, 0).mean(),
                below_obs=(pred < obs).mean(), below_amount=np.maximum(obs-pred, 0).mean())


def physical(x, y, obs):
    r = x[..., 3]-x[..., 2]-x[..., 0]+x[..., 1]
    return dict(residual=abs(r).mean(), residual_max=abs(r).max(), four_mae=abs(x-y).mean(),
                four_below=(x < obs).mean(), four_shortfall=np.maximum(obs-x, 0).mean(),
                **{f"mae{i}": value for i, value in enumerate(abs(x-y).mean((0, 1)))})


class Accounting:
    def __init__(self, db, day, seed, v, keys):
        self.db, self.keys, self.v = db, keys, v
        root = db.path(day, seed)
        self.truth = load(root/"y.npy")
        self.y = self.truth[..., 0]
        self.obs = v.obs[..., 0]
        self.states = None
        self.bases = dict(raw=v.b, lower=np.maximum(v.b, np.maximum(self.obs, 0)))
        if (root/"states.npy").exists():
            self.states, self.weights = load(root/"states.npy"), load(root/"weights.npy")
            baseline = project(self.states, self.weights)
            self.bases["conservation"] = baseline[..., 0]
            self.physical_base = physical(baseline, self.truth, v.obs[..., :4])
            self.original = physical(self.states, self.truth, v.obs[..., :4])
        self.windows, self.roads = {}, {}
        self.cache = {}

    def execute(self, keys, result):
        v = self.v
        historical = keys["level"] in ("Mhist", "Whist", "MWhist") or keys["family"] == "history"
        current = (keys["level"] not in ("B0", "B1", "Mhist", "Whist", "MWhist")
                   or keys["count"] == 4 or keys["family"] in ("current", "endpoints"))
        keys = dict(keys, dependency="current" if current else "history" if historical else "TimeE")
        target = self.db.mask[keys["target"]]
        methods = dict(raw=result, lower=np.maximum(result, np.maximum(self.obs, 0)))
        extra = {}
        if self.states is not None:
            x = self.states.copy()
            x[..., 0] = result
            before = physical(x, self.truth, v.obs[..., :4])
            out = np.empty_like(x)
            for i in range(0, W, 64):
                sl = slice(i, i+64)
                out[sl] = project(x[sl], self.weights[sl])
            methods["conservation"] = out[..., 0]
            extra = dict(physical(out, self.truth, v.obs[..., :4]),
                         **{"pre_"+k: val for k, val in before.items()},
                         **{"original_"+k: val for k, val in self.original.items()},
                         **{"base_"+k: val for k, val in self.physical_base.items()})
        for post, pred in methods.items():
            base = self.bases[post]
            key = dict(keys, post=post)
            score = costs(base[:, target], pred[:, target], self.y[:, target])
            full = abs(base-self.y).mean()-score["contribution"]
            close(full, abs(pred-self.y).mean(), key)
            if post == "raw":
                raw = score["delta_mae"]
            self.db.emit("by_date_seed", **key, **score, full_mae=full)
            self.db.emit("physical_qc", **key, **bounds(pred, self.obs), delta_mae=score["delta_mae"],
                         **{"base_"+k: val for k, val in bounds(base, self.obs).items()},
                         gain_change=score["delta_mae"]-raw, **(extra if post == "conservation" else {}))
            total = 0
            for group in GROUPS:
                idx = self.db.mask[group]
                sub = costs(base[:, idx], pred[:, idx], self.y[:, idx])
                total += sub["contribution"]
                self.db.emit("by_decile", **key, band=group, **sub)
            close(total, score["contribution"], key)
        return raw

    def choose(self, spec, estimate, kind="visible", transfer=None, donor=""):
        from .design import TARGET
        src, level, probe, family, scale, count = spec
        target = TARGET[src]
        mask = self.db.mask[target]
        keys = dict(self.keys, source=src, level=level, probe=probe, family=family, scale=scale,
                    count=count, target=target, kind=kind, donor=donor)
        name = "|".join(map(str, (*spec, kind, donor)))
        check(name not in self.windows and estimate.shape == (W, count-1), keys)
        estimated = np.column_stack((np.zeros(W), estimate))
        action = pick(estimated) if transfer is None else transfer
        check((kind == "transfer") == (transfer is not None), keys)
        if transfer is not None:
            ref = "|".join(map(str, (src, level, probe, "sqrt", scale, count, "visible", donor)))
            check(ref in self.windows and np.array_equal(action, self.windows[ref][:, 0])
                  and np.array_equal(action, pick(estimated)), keys, ref)
            keys["action_reference"] = ref
        delta = candidates(self.v, family, scale, count)
        step = apply_action(delta, action, mask)
        pred = self.v.b+step
        r = self.y-self.v.b
        index = (target, family, scale, count)
        if index not in self.cache:
            gain = gain_matrix(r, delta, mask)
            e = abs(r[:, mask][None]-delta[:, :, mask])
            distinct = 1+np.sum(np.diff(np.sort(delta[:, :, mask], axis=0), axis=0) != 0, axis=0)
            self.cache[index] = gain, dict(two_oracle=e[1:3].min(0).mean(), random_mae=e[1:3].mean(),
                point_oracle=e.min(0).mean(), group_oracle=gain.max(1).mean(),
                duplicates=(distinct < count).mean(), effective=distinct.mean())
        gain, oracle = self.cache[index]
        best = pick(gain)
        take = np.arange(W), action
        selected = gain[take]
        active = action != 0
        actual = self.execute(keys, pred)
        close(actual, selected.mean(), keys)
        check(actual <= oracle["group_oracle"]+1e-8 and
              oracle["point_oracle"] <= abs(r[:, mask]).mean()-oracle["group_oracle"]+1e-8, keys)
        d = abs(r)-abs(pred-self.y)
        self.windows[name] = np.column_stack((action, best, estimated, gain,
            *[a[:, self.db.mask[g]].sum(1) for g in GROUPS for a in (abs(r), abs(pred-self.y), d)]))
        if kind == "visible" and probe == "ridge" and scale == .25 and count == 3:
            self.roads[name] = d.sum(0)
        changed = step[:, mask]
        direction = np.sign(changed)
        expected = np.where(action == 1, -1, np.where(action == 2, 1, 0))[:, None]
        confusion = np.bincount(count*best+action, minlength=count**2)
        is_transfer = transfer is not None
        self.db.emit("direction", **keys, delta_mae=actual, **oracle, regret=oracle["group_oracle"]-actual,
                     selected=selected.mean(), selected_estimate=estimated[take].mean(),
                     prediction_mae=None if is_transfer else abs(estimate-gain[:, 1:]).mean(),
                     prediction_mse=None if is_transfer else np.square(estimate-gain[:, 1:]).mean(),
                     **{f"conf{i}{j}": confusion[count*i+j] for i in range(count) for j in range(count)})
        self.db.emit("action_cost", **keys, active=active.sum(), keep=(~active).mean(), low=(action == 1).mean(),
                     high=(action == 2).mean(), middle=(action == 3).mean(), up=(changed > 0).mean(),
                     down=(changed < 0).mean(), magnitude=abs(changed).mean(), shift=changed.mean(),
                     flips=(direction*expected < 0).mean(), unchanged_active=((changed == 0) & active[:, None]).sum(),
                     wrong=np.maximum(-selected, 0).sum(), missed=np.maximum(gain.max(1)-np.maximum(selected, 0), 0).sum(),
                     better=(active & (selected > 0)).sum(), worse=(active & (selected < 0)).sum(),
                     unchanged=(active & (selected == 0)).sum())
        return action

    def finish(self, prefix):
        self.db.detail(prefix+"/windows", **self.windows)
        if self.roads:
            self.db.detail(prefix+"/roads", **self.roads)
