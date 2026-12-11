"""Unit tests for moisture_probe residual reconciliation, five-mode parity, and O(N) benchmark."""

from __future__ import annotations

import unittest

from fgd_gypsum_bal.dewater_accum.contracts import RidgeHyperParams, RidgeModelState
from fgd_gypsum_bal.dewater_accum.service import DewaterRidgeAccumulator
from fgd_gypsum_bal.limestone_norm.service import LimestoneFeatureNormalizer
from fgd_gypsum_bal.moisture_probe.service import MoistureParityProbe


class TestMoistureProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = MoistureParityProbe()
        self.profile = LimestoneFeatureNormalizer.default_profile_from_config()

    def test_five_mode_parity_strict_zero_drift_with_faults_and_masks(self) -> None:
        samples = self.probe.generate_synthetic_cakes(count=36, seed=1413, include_faults=True)
        report = self.probe.verify_five_mode_parity(
            samples=samples,
            profile=self.profile,
            micro_batch_size=5,
            seed=99,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.digests_identical)
        self.assertEqual(report.max_moment_diff, 0.0)
        self.assertEqual(report.max_param_diff, 0.0)
        self.assertEqual(
            sorted(report.modes.keys()),
            ["merged_full", "micro_batch", "shuffled_order", "single_record", "tower_sharded"],
        )

    def test_reconcile_residuals_improves_after_ridge_step(self) -> None:
        samples = self.probe.generate_synthetic_cakes(count=28, seed=77, include_faults=False)
        scaled, _ = self.probe.normalizer.transform_batch(samples, self.profile)
        hyper = RidgeHyperParams(learning_rate=0.12, l2_lambda=0.01, max_grad_norm=8.0, initial_bias=13.5)
        acc = DewaterRidgeAccumulator(rule_version=self.profile.rule_version, hyper=hyper)
        pre_state = acc.snapshot()
        acc.accumulate_micro_batch(scaled)
        step = acc.apply_step()
        report = self.probe.reconcile_residuals(scaled, pre_state=pre_state, post_state=step.new_state)

        self.assertEqual(report.active_count, 28)
        self.assertGreater(report.total_weight, 0.0)
        self.assertGreater(report.mae_improvement, 0.0)
        self.assertLess(report.post_weighted_mae, report.pre_weighted_mae)
        self.assertLess(report.post_weighted_rmse, report.pre_weighted_rmse)

    def test_reconcile_residuals_empty_batch_returns_zero_metrics(self) -> None:
        state = RidgeModelState("fgd-r1", (0.0,) * 6, 9.6, 0, 0, 0.0)
        report = self.probe.reconcile_residuals([], pre_state=state, post_state=state)
        self.assertEqual(report.active_count, 0)
        self.assertEqual(report.total_weight, 0.0)
        self.assertEqual(report.pre_weighted_mae, 0.0)
        self.assertEqual(report.post_weighted_rmse, 0.0)

    def test_benchmark_reports_throughput_p95_and_linear_memory(self) -> None:
        metrics = self.probe.run_benchmark(cakes=64, batch_size=8, seed=1413)
        self.assertEqual(metrics.cakes, 64)
        self.assertEqual(metrics.batch_size, 8)
        self.assertGreater(metrics.throughput_cakes_per_s, 100.0)
        self.assertGreaterEqual(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_kb, 0.0)
        self.assertLess(metrics.memory_growth_ratio, 3.5)

    def test_synthetic_generator_emits_multi_tower_and_high_sulfur_records(self) -> None:
        samples = self.probe.generate_synthetic_cakes(count=40, seed=55, include_faults=True)
        towers = {s.tower_id for s in samples}
        self.assertEqual(towers, {"ABS-1A", "ABS-1B", "ABS-2A", "ABS-2B"})
        self.assertTrue(any(s.is_padding for s in samples))
        self.assertTrue(any(s.is_empty_zone for s in samples))
        self.assertTrue(any(s.so2_inlet_mg >= 3500.0 for s in samples))

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.run_benchmark(cakes=0, batch_size=8)
        with self.assertRaises(ValueError):
            self.probe.run_benchmark(cakes=20, batch_size=0)


if __name__ == "__main__":
    unittest.main()
