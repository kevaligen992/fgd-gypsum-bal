"""Unit tests for dewater_accum version-locked gradient accumulation, state flush, and clipping."""

from __future__ import annotations

import math
import random
import unittest

from fgd_gypsum_bal.dewater_accum.contracts import RidgeHyperParams
from fgd_gypsum_bal.dewater_accum.service import DewaterRidgeAccumulator
from fgd_gypsum_bal.limestone_norm.contracts import ScaledCakeRecord


def _rec(
    sid: str,
    feats: tuple[float, ...],
    moisture: float,
    weight: float = 1.0,
    rule_version: str = "fgd-r1",
    valid_bit: int = 1,
) -> ScaledCakeRecord:
    return ScaledCakeRecord(
        sample_id=sid,
        tower_id="ABS-1A",
        belt_id="VBD-01",
        cycle_ts_ms=1000,
        rule_version=rule_version,
        scaled_features=feats,
        missing_flags=(0, 0, 0, 0, 0, 0),
        cake_moisture_pct=moisture,
        base_weight=weight,
        valid_bit=valid_bit,
    )


class TestDewaterAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.hyper = RidgeHyperParams(learning_rate=0.08, l2_lambda=0.05, max_grad_norm=4.0, initial_bias=9.6)
        self.records = [
            _rec(
                sid=f"k-{i:02d}",
                feats=(0.2 * i - 0.6, -0.1 * i, 0.3 * (i % 3), 0.15, -0.25 * (i % 2), 0.1 * i),
                moisture=10.5 - 0.12 * i,
                weight=1.0 + 0.3 * (i % 3),
            )
            for i in range(10)
        ]

    def test_micro_batch_single_and_shuffled_gradient_accumulation_identical(self) -> None:
        a_full = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        a_full.accumulate_micro_batch(self.records)
        step_full = a_full.apply_step()

        a_single = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        for rec in self.records:
            a_single.accumulate_micro_batch([rec])
        step_single = a_single.apply_step()

        a_micro = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        shuffled = list(self.records)
        random.Random(7).shuffle(shuffled)
        for i in range(0, len(shuffled), 3):
            a_micro.accumulate_micro_batch(shuffled[i : i + 3])
        step_micro = a_micro.apply_step()

        self.assertEqual(step_single.grad_weights, step_full.grad_weights)
        self.assertEqual(step_single.grad_bias, step_full.grad_bias)
        self.assertEqual(step_single.new_state.weights, step_full.new_state.weights)
        self.assertEqual(step_single.new_state.bias, step_full.new_state.bias)

        self.assertEqual(step_micro.grad_weights, step_full.grad_weights)
        self.assertEqual(step_micro.new_state.weights, step_full.new_state.weights)
        self.assertEqual(step_micro.new_state.bias, step_full.new_state.bias)

    def test_rule_version_switch_flushes_stale_buffers_and_resets_weights(self) -> None:
        acc = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        acc.accumulate_micro_batch(self.records[:4])
        acc.apply_step()
        # Buffer additional v1 records without stepping yet
        acc.accumulate_micro_batch(self.records[4:7])
        self.assertEqual(acc.snapshot().buffered_samples, 3)
        self.assertEqual(acc.snapshot().step_count, 1)

        # Now feed a v2 micro-batch; stale v1 buffer and v1 weights MUST be flushed
        v2_recs = [
            _rec("v2-1", (0.5, -0.2, 0.1, 0.3, -0.1, 0.4), moisture=11.0, rule_version="fgd-r2"),
            _rec("v2-2", (-0.3, 0.4, -0.2, 0.1, 0.2, -0.1), moisture=8.8, rule_version="fgd-r2"),
        ]
        event = acc.accumulate_micro_batch(v2_recs)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.previous_version, "fgd-r1")
        self.assertEqual(event.new_version, "fgd-r2")
        self.assertEqual(event.discarded_buffered_samples, 3)
        self.assertEqual(event.previous_step_count, 1)

        step_v2 = acc.apply_step()
        # Compare against a brand-new v2 accumulator that never saw v1
        fresh_v2 = DewaterRidgeAccumulator(rule_version="fgd-r2", hyper=self.hyper)
        fresh_v2.accumulate_micro_batch(v2_recs)
        fresh_step = fresh_v2.apply_step()
        self.assertEqual(step_v2.new_state.weights, fresh_step.new_state.weights)
        self.assertEqual(step_v2.new_state.bias, fresh_step.new_state.bias)
        self.assertEqual(step_v2.new_state.step_count, 1)

    def test_mixed_versions_in_single_micro_batch_rejected(self) -> None:
        acc = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        mixed = [
            _rec("m1", (0.1, 0, 0, 0, 0, 0), 9.5, rule_version="fgd-r1"),
            _rec("m2", (0.2, 0, 0, 0, 0, 0), 9.8, rule_version="fgd-r2"),
        ]
        with self.assertRaises(ValueError):
            acc.accumulate_micro_batch(mixed)

    def test_extreme_gradient_clipping_immune_to_overflow_and_underflow(self) -> None:
        acc = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        clipped_w, clipped_b, raw_n, clip_n, was_clipped = acc.clip_gradient_vector(
            [3.0e120, 4.0e120, 0.0, 0.0, 0.0, 0.0],
            0.0,
        )
        self.assertTrue(was_clipped)
        self.assertTrue(math.isfinite(raw_n))
        self.assertAlmostEqual(clip_n, self.hyper.max_grad_norm, places=9)
        self.assertAlmostEqual(clipped_w[0], 2.4, places=9)
        self.assertAlmostEqual(clipped_w[1], 3.2, places=9)
        self.assertEqual(clipped_b, 0.0)

        # Tiny gradients should pass through untouched without underflowing norm to NaN
        cw2, _, raw_n2, clip_n2, was_clipped2 = acc.clip_gradient_vector(
            [3.0e-120, 4.0e-120, 0.0, 0.0, 0.0, 0.0],
            0.0,
        )
        self.assertFalse(was_clipped2)
        self.assertAlmostEqual(raw_n2 / 1e-120, 5.0, places=9)
        self.assertEqual(cw2[0], 3.0e-120)
        self.assertEqual(clip_n2, raw_n2)

    def test_empty_or_masked_step_is_safe_noop(self) -> None:
        acc = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        acc.accumulate_micro_batch([_rec("m0", (1, 1, 1, 1, 1, 1), 12.0, valid_bit=0)])
        step = acc.apply_step()
        self.assertFalse(step.applied)
        self.assertEqual(step.samples_used, 0)
        self.assertEqual(step.new_state.step_count, 0)
        self.assertEqual(step.new_state.bias, self.hyper.initial_bias)

    def test_l2_ridge_regularization_shrinks_weights(self) -> None:
        acc = DewaterRidgeAccumulator(
            rule_version="fgd-r1",
            hyper=RidgeHyperParams(learning_rate=0.1, l2_lambda=0.5, max_grad_norm=10.0, initial_bias=10.0),
            initial_weights=[2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            initial_bias=10.0,
        )
        # Zero data error record: x=(0,...,0), y=10.0 -> pure L2 decay on weight[0]
        acc.accumulate_micro_batch([_rec("z", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 10.0)])
        step = acc.apply_step()
        self.assertTrue(step.applied)
        self.assertAlmostEqual(step.new_state.weights[0], 1.9, places=9)

    def test_strict_lock_rejects_version_mismatch_when_switch_disallowed(self) -> None:
        acc = DewaterRidgeAccumulator(rule_version="fgd-r1", hyper=self.hyper)
        with self.assertRaises(ValueError):
            acc.accumulate_micro_batch(
                [_rec("x", (0, 0, 0, 0, 0, 0), 9.5, rule_version="fgd-r2")],
                allow_version_switch=False,
            )


if __name__ == "__main__":
    unittest.main()
