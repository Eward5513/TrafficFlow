"""Paired initialization and the train-only supervision contract for TimeE."""
from collections import Counter
from dataclasses import replace
import json

import torch

from MSTT.model.functional_routing import digest
from MSTT.model.mstt import MSTT
from MSTT.utils.losses import conservation_objective
from reimplementation.common.utils.atomic_io import atomic_write_json

MODES = {"B": "flow_stock_ffn", "C": "flow_stock_parallel", "D": "shared"}


def check(condition, label):
    if not condition:
        raise ValueError(f"TimeE flow/stock protocol: {label}")


def configure_loss(run):
    cfg = run.config
    spec = cfg["flow_stock"]
    arm = spec["arm"]
    required = dict(tsf_mode=MODES[arm], time_layout="tod_jointhour", projection_weights="dynamic",
                    count_projection="E", joint_obs_lower_bound=False, conservation_mode="projected",
                    projection_supervision="all", projection_raw_loss_weight=.5, projection_consistency_weight=0.,
                    loss="mae_raw", channel_balance="none", chunked_eval=True, num_nodes=1406,
                    functional_routing="none")
    check(run.task.name == "AllSpC2All" and spec["signature"] and not cfg.get("projection_aux")
          and cfg.get("observation_mode", "none") == "none"
          and all(cfg[k] == v for k, v in required.items()), "configuration")
    indices = spec["supervised"]
    if arm == "D":
        check(len(indices) == 1152 and sorted(set(indices)) == indices and 0 <= indices[0] <= indices[-1] < 1406,
              "active road indices")
        run.criterion.supervised_nodes = torch.tensor(indices, device=run.device)
    else:
        check(indices is None, "unexpected mask")


def aligned_model(run):
    """Spend exactly the RNG draws of the historical single block at this point in training."""
    from MSTT.trainer import _rng_state, _restore_rng
    ref = MSTT(replace(run.model_config, tsf_mode="shared"), run.graph,
               target_mean=run.mean_y, target_std=run.std_y).to(run.device)
    loader = run.loaders["train"]
    state = _rng_state(loader)
    try:
        model = run.build_model()
    finally:
        _restore_rng(state, loader)
    baseline = ref.state_dict()
    mapped = {}
    for name in model.state_dict():
        parent = name.replace("blocks.1.", "blocks.0.").replace("stock_head.", "head.")
        value = baseline[parent]
        if model.parallel_tsf and parent.startswith("head.proj."):
            value = value[2:] if name.startswith("stock_head.") else value[:2]
        mapped[name] = value
    model.load_state_dict(mapped, strict=True)
    check(all(torch.equal(p, mapped[k]) for k, p in model.state_dict().items()), "initial tensors")
    named = list(model.named_parameters(remove_duplicate=False)) + list(ref.named_parameters())
    check(len(named) == len({p.untyped_storage().data_ptr() for _, p in named}), "parameter alias")
    run.initial_reference = ref
    return model


def verify_initial(run, model, optimizer):
    from MSTT.trainer import _rng_state, _restore_rng, _training_stream, move_batch, predict_with_aux
    ref = run.initial_reference
    del run.initial_reference
    loader = run.loaders["train"]
    state = _rng_state(loader)
    stream = _training_stream(loader, run.device)
    previous = model.training
    ordered = [p for g in optimizer.param_groups for p in g["params"]]
    check(Counter(map(id, ordered)) == Counter(id(p) for p in model.parameters() if p.requires_grad), "optimizer")
    proof = dict(reference=digest(ref.named_parameters()), initial=digest(model.named_parameters()),
                 trainable=sum(p.numel() for p in ordered), rng=stream, maximum={}, calls={})
    try:
        # Index the dataset directly so the first shuffled batch remains untouched.
        batch = move_batch(torch.utils.data.default_collate([run.datasets["train"][25]]), run.device)
        proof.update(day_type=int(batch["day_type"][0]), slot=int(batch["target_slot"][0]))
        tensors = {}
        for name, subject in (("E", ref), ("run", model)):
            seen = Counter()
            captured = {}
            def hook(key):
                def save(module, args, result):
                    seen[key] += 1
                    captured[key] = result
                return save

            handles = [m.register_forward_hook(hook(k)) for k, m in subject.named_modules()
                       if k in {"embedding", "adaptive", "blocks.0", "blocks.1", "head", "stock_head",
                                "projection.mlp", "blocks.0.temporal", "blocks.0.spatial",
                                "blocks.1.temporal", "blocks.1.spatial"}]
            try:
                subject.eval()
                with torch.no_grad():
                    out = predict_with_aux(subject, batch, amp="none", device=run.device)
            finally:
                for handle in handles:
                    handle.remove()
            expected = {"embedding", "adaptive", "blocks.0", "head", "projection.mlp",
                        "blocks.0.temporal", "blocks.0.spatial"}
            if subject.parallel_tsf:
                expected.update(("blocks.1", "stock_head"))
                if not subject.shared_attention:
                    expected.update(("blocks.1.temporal", "blocks.1.spatial"))
                check(torch.equal(torch.cat((captured["head"], captured["stock_head"]), -1),
                                  out["raw_pred"][:, 0]), "channel order")
            check(set(seen) == expected and set(seen.values()) == {1}, seen)
            proof["calls"][name] = dict(seen)
            tensors[name] = {**{k: v for k, v in captured.items() if k not in ("head", "stock_head")}, **out}
        for k, v in tensors["run"].items():
            expected = tensors["E"][k.replace("blocks.1", "blocks.0")]
            proof["maximum"][k] = float((v-expected).abs().max())
            atol = 1e-4 if k == "raw_conservation_residual" else 1e-6
            torch.testing.assert_close(v, expected, rtol=1e-5, atol=atol, msg=k)
        check(out["raw_pred"].shape == (1, 1, 1406, 4) and
              captured["adaptive"].shape == (1, 12, 1406, 96), "geometry")
        # Independent output leaves isolate direct supervision from spatial message passing.
        leaves = {k: out[k].detach().requires_grad_(True) for k in ("final_pred", "raw_pred")}
        loss, _ = conservation_objective(run.criterion, leaves, batch["y_raw"], run.config)
        gradients = torch.autograd.grad(loss, list(leaves.values()))
        mask = torch.ones(1406, dtype=torch.bool, device=run.device)
        if run.criterion.supervised_nodes is not None:
            mask.zero_()
            mask[run.criterion.supervised_nodes] = True
        for g, weight in zip(gradients, (1., .5)):
            check(not g[..., ~mask, :].count_nonzero() and g[..., mask, :].count_nonzero(), "direct gradient")
            scale = run.criterion.std * weight / (int(mask.sum())*4)
            torch.testing.assert_close(g.abs().amax(dim=(0, 1, 2)), scale, rtol=1e-5, atol=1e-8)
        proof.update(excluded_nonzero=[int(g[..., ~mask, :].count_nonzero()) for g in gradients],
                     elements=int(mask.sum())*4, objective=float(loss.detach()))
        path = run.run_dir / "initial.pt"
        if path.is_file():
            old = torch.load(path, map_location=run.device, weights_only=True)
            check(all(torch.equal(old[k], t) for k, t in model.state_dict().items()), "resume initialization")
        else:
            torch.save(model.state_dict(), path)
    finally:
        model.train(previous)
        _restore_rng(state, loader)
    check(stream == _training_stream(loader, run.device), "initial RNG")
    path = run.run_dir / "initial.json"
    if path.exists():
        previous = json.loads(path.read_text())
        check(all(previous[k] == proof[k] for k in ("reference", "initial", "rng", "calls")), "resume signatures")
    else:
        atomic_write_json(path, proof)
