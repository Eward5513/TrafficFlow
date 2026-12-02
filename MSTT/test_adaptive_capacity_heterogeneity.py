"""CPU checks for adaptive capacity widths and the train-only inflow statistics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from MSTT.adaptive_capacity import GROUPS, adaptive_parameter_count, build_jobs, unauthorized_changes
from MSTT.config import LEGACY_DEFAULTS, default_config, finalize_monitor, model_config_from_saved, validate_config
from MSTT.data.inflow_statistics import (
    compute_raw_statistics,
    hour_of_slot,
    load_statistics,
    load_train_inflow,
    normalize_feature_table,
)
from MSTT.model.adaptive_spectrum import summarize_adaptive_table
from MSTT.model.embedding import resolve_embedding_dims
from MSTT.model.graph import build_spatial_graph
from MSTT.model.inflow_statistics_embedding import InflowStatisticsEmbedding
from MSTT.model.mstt import MSTT, MSTTConfig
from MSTT.monitoring import _logical_module
from MSTT.trainer import build_optimizer


def _graph(nodes: int):
    return build_spatial_graph(np.zeros((nodes, nodes), dtype=np.int64), "bidirectional")


def _config(nodes: int, **overrides) -> MSTTConfig:
    payload = {
        "num_nodes": nodes,
        "in_channels": 6,
        "out_channels": 4,
        "d_model": 128,
        "num_heads": 4,
        "num_layers": 1,
        "input_window": 12,
        "ffn_hidden_dim": 176,
        "embedding_fusion": "concat",
        "value_embedding_mode": "state_aux_gate",
        "value_embedding_dim": 32,
        "node_embedding_dim": 16,
        "tod_embedding_dim": 8,
        "dow_embedding_dim": 8,
        "use_adaptive_embedding": True,
        "base_embedding_dim": 64,
        "adaptive_embedding_dim": 64,
        "adaptive_embedding_fusion": "concat",
        "attention_layout": "factorized_ts",
        "attention_order": "TS",
        "ffn_placement": "after_spatial",
        "head_type": "flatten",
        "spatial_attention": "global",
        "use_edge_type_bias": False,
        "conservation_mode": "projected",
        "embedding_dropout_scope": "base",
    }
    payload.update(overrides)
    return MSTTConfig.from_mapping(payload)


def _model(config: MSTTConfig, statistics=None) -> MSTT:
    return MSTT(
        config,
        _graph(config.num_nodes),
        target_mean=np.zeros(4, dtype=np.float32),
        target_std=np.ones(4, dtype=np.float32),
        inflow_statistics=statistics,
    )


class CapacityTests(unittest.TestCase):
    def test_initial_spectrum_broadcasts_the_position_effect(self) -> None:
        table = np.arange(12 * 5 * 4, dtype=np.float64).reshape(12, 5, 4)
        summary = summarize_adaptive_table(table)
        self.assertLess(summary["energy_gap_anova"], 1e-6)
        self.assertEqual(summary["shape"], [12, 5, 4])

    def test_legacy_width_resolution_is_unchanged(self) -> None:
        self.assertEqual(resolve_embedding_dims(128, 64, 64, adaptive=True, fusion="concat"), (64, 64))
        self.assertEqual(resolve_embedding_dims(64, None, None, adaptive=False, fusion="add"), (64, 64))
        self.assertEqual(resolve_embedding_dims(96, 64, 32, adaptive=True, fusion="concat"), (64, 32))

    def test_statistics_width_is_explicit(self) -> None:
        self.assertEqual(
            resolve_embedding_dims(128, 64, 32, adaptive=True, fusion="concat", extra_concat_dim=32),
            (64, 32),
        )
        with self.assertRaises(ValueError):
            resolve_embedding_dims(96, 64, 32, adaptive=False, fusion="concat", extra_concat_dim=32)

    def test_queue_has_twenty_four_jobs_in_research_order(self) -> None:
        jobs = build_jobs()
        self.assertEqual(len(jobs), 24)
        self.assertEqual([job["group"] for job in jobs[:4]], ["F", "F", "F", "F"])
        self.assertEqual([job["frequency"] for job in jobs[:4]], ["30min", "1h", "2h", "day"])
        self.assertEqual([job["group"] for job in jobs].count("B"), 4)

    def test_adaptive_parameter_formula(self) -> None:
        expected = {"A": 0, "B": 134976, "C": 269952, "D": 539904, "E": 2159616, "F": 539904}
        for group, count in expected.items():
            self.assertEqual(adaptive_parameter_count(group), count)
            self.assertEqual(GROUPS[group]["expected_adaptive_params"], count)

    def test_full_models_have_the_adaptive_widths(self) -> None:
        nodes = 1406
        for group, spec in GROUPS.items():
            statistics = None
            if group == "F":
                statistics = {
                    "daily_normalized": np.zeros((nodes, 2), dtype=np.float32),
                    "hourly_normalized": np.zeros((nodes, 24, 2), dtype=np.float32),
                }
            model = _model(
                _config(
                    nodes,
                    d_model=spec["d_model"],
                    use_adaptive_embedding=spec["use_adaptive_embedding"],
                    adaptive_embedding_dim=spec["adaptive_dim"],
                    use_inflow_statistics_embedding=group == "F",
                    daily_statistics_embedding_dim=spec["daily_dim"],
                    hourly_statistics_embedding_dim=spec["hourly_dim"],
                ),
                statistics,
            )
            adaptive = 0 if model.adaptive is None else int(model.adaptive.adaptive_embedding.numel())
            self.assertEqual(adaptive, spec["expected_adaptive_params"], group)
            self.assertEqual(model.blocks[0].ffn.w_gate.out_features, 176, group)
            self.assertEqual(model.blocks[0].temporal.head_dim, spec["d_model"] // 4, group)
            if group == "A":
                self.assertIsNone(model.adaptive)
                self.assertFalse(any(name.startswith("adaptive.") for name, _param in model.named_parameters()))
                self.assertEqual(model.embedding_summary()["adaptive"]["status"], "disabled")
            if group == "F":
                counts = model.inflow_statistics.parameter_count()
                self.assertEqual(counts["daily_mlp"], 320)
                self.assertEqual(counts["hourly_mlp"], 320)
                self.assertGreater(model.parameter_count(), adaptive + counts["total"])
            else:
                self.assertIsNone(model.inflow_statistics)
            self.assertEqual(model.parameter_count(), sum(param.numel() for param in model.parameters() if param.requires_grad))

    def test_forward_backward_checkpoint_and_frozen_statistics(self) -> None:
        nodes = 8
        torch.manual_seed(42)
        statistics = {
            "daily_normalized": torch.randn(nodes, 2),
            "hourly_normalized": torch.randn(nodes, 24, 2),
        }
        model = _model(
            _config(
                nodes,
                d_model=128,
                adaptive_embedding_dim=32,
                use_inflow_statistics_embedding=True,
                daily_statistics_embedding_dim=16,
                hourly_statistics_embedding_dim=16,
            ),
            statistics,
        )
        optimizer = build_optimizer(
            model,
            {"learning_rate": 1e-3, "weight_decay": 1e-4},
        )
        parameter_ids = {id(param) for group in optimizer.param_groups for param in group["params"]}
        self.assertNotIn(id(model.inflow_statistics.daily_stats), parameter_ids)
        self.assertNotIn(id(model.inflow_statistics.hourly_stats), parameter_ids)
        daily_before = model.inflow_statistics.daily_stats.detach().clone()
        hourly_before = model.inflow_statistics.hourly_stats.detach().clone()
        batch, steps = 2, 12
        values = torch.randn(batch, steps, nodes, 6)
        tod = torch.arange(90, 102).view(1, steps).expand(batch, steps)
        dow = torch.zeros(batch, steps, dtype=torch.long)
        model.train()
        prediction = model(values, tod, dow)
        self.assertEqual(tuple(prediction.shape), (batch, nodes, 4))
        self.assertTrue(torch.isfinite(prediction).all())
        prediction.sum().backward()
        self.assertTrue(all(torch.isfinite(param.grad).all() for param in model.inflow_statistics.parameters()))
        self.assertTrue(all(param.grad is not None and float(param.grad.abs().sum()) > 0 for param in model.inflow_statistics.parameters()))
        optimizer.step()
        self.assertTrue(torch.equal(model.inflow_statistics.daily_stats, daily_before))
        self.assertTrue(torch.equal(model.inflow_statistics.hourly_stats, hourly_before))
        model.eval()
        with torch.no_grad():
            first = model(values, tod, dow)
        payload = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        restored = _model(
            model.config,
            {
                "daily_normalized": statistics["daily_normalized"].clone(),
                "hourly_normalized": statistics["hourly_normalized"].clone(),
            },
        )
        restored.load_state_dict(payload, strict=True)
        restored.eval()
        with torch.no_grad():
            second = restored(values, tod, dow)
        self.assertTrue(torch.allclose(first, second))

    def test_each_token_uses_its_own_hour(self) -> None:
        for slot, hour in ((0, 0), (11, 0), (12, 1), (95, 7), (96, 8), (287, 23)):
            self.assertEqual(hour_of_slot(slot), hour)
        nodes = 3
        hourly = torch.zeros(nodes, 24, 2)
        hourly[:, 7, 0] = 5
        hourly[:, 8, 0] = -2
        module = InflowStatisticsEmbedding(torch.zeros(nodes, 2), hourly)
        with torch.no_grad():
            module.hourly_mlp[0].weight.zero_()
            module.hourly_mlp[0].bias.zero_()
            module.hourly_mlp[0].weight[:, 0] = 1
            module.hourly_mlp[2].weight.copy_(torch.eye(16))
            module.hourly_mlp[2].bias.zero_()
        tod = torch.arange(90, 102).view(1, 12)
        _daily, hourly_embedding = module(tod, batch=1, steps=12)
        self.assertTrue(torch.allclose(hourly_embedding[0, :6], hourly_embedding[0, :1].expand_as(hourly_embedding[0, :6])))
        self.assertTrue(torch.allclose(hourly_embedding[0, 6:], hourly_embedding[0, 6:7].expand_as(hourly_embedding[0, 6:])))
        self.assertGreater(float((hourly_embedding[0, 0] - hourly_embedding[0, -1]).abs().sum()), 0.1)

    def test_statistics_math_normalization_and_split_isolation(self) -> None:
        cube = np.arange(2 * 288 * 4, dtype=np.float64).reshape(2, 288, 4)
        raw = compute_raw_statistics(cube)
        self.assertEqual(tuple(raw["daily_raw"].shape), (4, 2))
        self.assertEqual(tuple(raw["hourly_raw"].shape), (4, 24, 2))
        self.assertTrue(np.allclose(raw["daily_raw"][:, 0], cube.mean(axis=(0, 1))))
        hourly = cube.reshape(2, 24, 12, 4).mean(axis=(0, 2))
        self.assertTrue(np.allclose(raw["hourly_raw"][:, :, 0], hourly.T))
        constant = np.ones((3, 2), dtype=np.float64)
        normalized = normalize_feature_table(constant)
        self.assertEqual([bool(item) for item in normalized["scale_fallback"]], [True, True])
        self.assertTrue(np.allclose(normalized["normalized"], 0))
        with tempfile.TemporaryDirectory() as temporary:
            root = self._write_fixture(Path(temporary))
            loaded = load_train_inflow(root, expected_nodes=3, expected_train_days=2, datasets=())
            self.assertEqual(loaded["train_inflow"].shape, (2, 288, 3))
            self.assertEqual(loaded["train_days"], ["day_a", "day_b"])
            arrays = compute_raw_statistics(loaded["train_inflow"])
            from MSTT.data.inflow_statistics import normalize_statistics, save_statistics

            normalized_tables = normalize_statistics(arrays["daily_raw"], arrays["hourly_raw"])
            manifest = {
                "schema_version": "daily_hourly_inflow_stats_v1",
                "source_split": "train",
                "train_dates": loaded["train_days"],
            }
            written = save_statistics(
                {**arrays, **normalized_tables, "road_ids": loaded["road_ids"]},
                manifest,
                root / "shared" / "inflow_statistics",
            )
            reloaded = load_statistics(written["npz"], expected_sha256=written["sha256"])
            self.assertEqual(reloaded["sha256"], written["sha256"])
            self.assertEqual(reloaded["road_ids"], ["r0", "r1", "r2"])

    def test_old_model_identity_leaves_statistics_off(self) -> None:
        complete = _config(4).to_dict()
        nested = {
            key: value
            for key, value in complete.items()
            if key not in {
                "use_inflow_statistics_embedding",
                "daily_statistics_embedding_dim",
                "hourly_statistics_embedding_dim",
            }
        }
        saved = {**nested, "model_config": nested}
        identity = model_config_from_saved(saved)
        self.assertFalse(identity["use_inflow_statistics_embedding"])
        self.assertEqual(identity["daily_statistics_embedding_dim"], LEGACY_DEFAULTS["daily_statistics_embedding_dim"])
        model = _model(MSTTConfig.from_mapping(identity))
        self.assertIsNone(model.inflow_statistics)
        self.assertFalse(any("inflow_statistics" in name for name in model.state_dict()))

    def test_statistics_modules_are_separate(self) -> None:
        self.assertEqual(_logical_module("inflow_statistics.daily_mlp.0.weight"), "inflow_statistics.daily_mlp")
        self.assertEqual(_logical_module("inflow_statistics.hourly_mlp.2.bias"), "inflow_statistics.hourly_mlp")
        self.assertNotEqual(
            _logical_module("inflow_statistics.daily_mlp.0.weight"),
            _logical_module("inflow_statistics.hourly_mlp.0.weight"),
        )

    def test_group_a_reference_diff_stays_inside_the_authorized_keys(self) -> None:
        from MSTT.adaptive_capacity import REFERENCE_CONFIG, build_group_config

        reference = json.loads(REFERENCE_CONFIG.read_text(encoding="utf-8"))
        config = build_group_config("A")
        self.assertEqual(unauthorized_changes(reference, config), {})
        self.assertFalse(config["use_adaptive_embedding"])
        self.assertIsNone(config["adaptive_embedding_dim"])
        resolved = default_config()
        resolved.update(config)
        finalize_monitor(resolved, {"monitor_enabled": True})
        validate_config(resolved)

    def _write_fixture(self, root: Path) -> Path:
        shared = root / "shared"
        sequence = shared / "sequence_targets_12step"
        (sequence / "train").mkdir(parents=True)
        (sequence / "validation").mkdir()
        (sequence / "test").mkdir()
        (root / "graph").mkdir()
        roads = ["r0", "r1", "r2"]
        (shared / "split_manifest.json").write_text(
            json.dumps({"train": ["day_a", "day_b"], "validation": ["day_v"], "test": ["day_t"]}),
            encoding="utf-8",
        )
        (shared / "physical_definition.json").write_text(
            json.dumps({"physical_definition_version": "fixture"}),
            encoding="utf-8",
        )
        (shared / "node_mapping.csv").write_text("edge_id\n" + "\n".join(roads) + "\n", encoding="utf-8")
        (sequence / "sequence_manifest.json").write_text("{}", encoding="utf-8")
        np.savez(root / "graph" / "r_graph.npz", edge_ids=np.asarray(roads))
        for day, offset in (("day_a", 0.0), ("day_b", 1.0)):
            cube = np.full((288, 3, 4), offset, dtype=np.float32)
            cube[:, :, 0] += np.arange(288, dtype=np.float32)[:, None]
            np.savez(
                sequence / "train" / f"{day}.npz",
                full_raw=cube,
                edge_ids=np.asarray(roads),
                channels=np.asarray(["inflow", "outflow", "accumulation_start", "accumulation_end"]),
                time_bin=np.arange(288),
                date=np.asarray(day),
                split=np.asarray("train"),
            )
        (sequence / "validation" / "day_v.npz").write_bytes(b"not a statistics source")
        (sequence / "test" / "day_t.npz").write_bytes(b"not a statistics source")
        return root


if __name__ == "__main__":
    unittest.main()
