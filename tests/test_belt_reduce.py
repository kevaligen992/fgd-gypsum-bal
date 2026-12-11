"""Unit tests for belt_reduce deterministic five-mode reduction and high-offset precision."""

from __future__ import annotations

import random
import unittest

from fgd_gypsum_bal.belt_reduce.contracts import ExactMomentState
from fgd_gypsum_bal.belt_reduce.service import BeltShardReducer
from fgd_gypsum_bal.limestone_norm.contracts import ScaledCakeRecord
from fgd_gypsum_bal.scrubber_veto.contracts import VetoedCakeWeight


def _scaled_rec(
    sid: str,
    tower: str,
    ts_ms: int,
    feats: tuple[float, ...],
    moisture: float,
    weight: float = 1.0,
    rule_version: str = "fgd-r1",
    valid_bit: int = 1,
) -> ScaledCakeRecord:
    return ScaledCakeRecord(
        sample_id=sid,
        tower_id=tower,
        belt_id="VBD-01",
        cycle_ts_ms=ts_ms,
        rule_version=rule_version,
        scaled_features=feats,
        missing_flags=(0, 0, 0, 0, 0, 0),
        cake_moisture_pct=moisture,
        base_weight=weight,
        valid_bit=valid_bit,
    )


class TestBeltReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = BeltShardReducer(feature_dim=6)
        self.records = [
            _scaled_rec(
                sid=f"r-{i:02d}",
                tower=f"ABS-{(i % 3) + 1}A",
                ts_ms=1000 + i * 100,
                feats=(
                    0.1 * i - 0.5,
                    -0.2 * i + 0.4,
                    0.15 * (i % 4),
                    -0.05 * i,
                    0.3 * ((i + 1) % 3),
                    0.25 * (i % 5) - 0.2,
                ),
                moisture=9.2 + 0.17 * i + (0.03 * (i % 3)),
                weight=0.75 + 0.25 * (i % 4),
            )
            for i in range(18)
        ]

    def test_five_topologies_produce_bit_identical_moments_and_digest(self) -> None:
        full = self.reducer.reduce_records(self.records, rule_version="fgd-r1", shard_id="full")

        # Single-record streaming merge
        singles = [
            self.reducer.reduce_records([rec], rule_version="fgd-r1", shard_id=rec.sample_id)
            for rec in self.records
        ]
        merged_single = self.reducer.merge_summaries(singles, rule_version="fgd-r1", merged_id="single")

        # Micro-batch merge (chunks of 4)
        micros = [
            self.reducer.reduce_records(self.records[i : i + 4], rule_version="fgd-r1", shard_id=f"mb-{i}")
            for i in range(0, len(self.records), 4)
        ]
        merged_micro = self.reducer.merge_summaries(micros, rule_version="fgd-r1", merged_id="micro")

        # Shuffled arrival order
        shuffled = list(self.records)
        random.Random(99).shuffle(shuffled)
        shuf_summary = self.reducer.reduce_records(shuffled, rule_version="fgd-r1", shard_id="shuffled")

        # Per-tower sharded reduction + merge
        by_tower = self.reducer.reduce_by_tower(shuffled, rule_version="fgd-r1").merged_summary

        for other in (merged_single, merged_micro, shuf_summary, by_tower):
            self.assertEqual(other.digest, full.digest)
            self.assertEqual(other.valid_count, full.valid_count)
            self.assertEqual(other.moisture_mean, full.moisture_mean)
            self.assertEqual(other.moisture_variance, full.moisture_variance)
            self.assertEqual(other.feature_means, full.feature_means)
            self.assertEqual(other.feature_variances, full.feature_variances)
            self.assertEqual(other.feature_moisture_cov, full.feature_moisture_cov)

    def test_high_offset_1e9_plus_delta_zero_catastrophic_cancellation(self) -> None:
        base = 1.0e9
        # Exact in IEEE-754 float64, while (1e9)^2 = 1e18 exceeds 53-bit mantissa and breaks naive E[x^2]-E[x]^2
        vals = [base + 1.0, base + 2.0, base + 3.0, base + 4.0]
        mean_v, var_v = self.reducer.exact_scalar_mean_variance(vals)
        self.assertAlmostEqual(mean_v - base, 2.5, places=12)
        self.assertAlmostEqual(var_v, 1.25, places=12)

    def test_high_offset_feature_and_target_merge_across_two_shards(self) -> None:
        base = 1.0e9
        shard_a = [
            _scaled_rec("h1", "ABS-1A", 1, (base + 1.0, 0, 0, 0, 0, 0), base + 2.0),
            _scaled_rec("h2", "ABS-1A", 2, (base + 3.0, 0, 0, 0, 0, 0), base + 4.0),
        ]
        shard_b = [
            _scaled_rec("h3", "ABS-2A", 3, (base + 5.0, 0, 0, 0, 0, 0), base + 6.0),
            _scaled_rec("h4", "ABS-2A", 4, (base + 7.0, 0, 0, 0, 0, 0), base + 8.0),
        ]
        s_all = self.reducer.reduce_records(shard_a + shard_b, rule_version="fgd-r1")
        s_a = self.reducer.reduce_records(shard_a, rule_version="fgd-r1")
        s_b = self.reducer.reduce_records(shard_b, rule_version="fgd-r1")
        s_merged = self.reducer.merge_summaries([s_b, s_a], rule_version="fgd-r1")

        self.assertEqual(s_merged.digest, s_all.digest)
        # Population variance of [1, 3, 5, 7] is 5.0; covariance with [2, 4, 6, 8] is 5.0
        self.assertAlmostEqual(s_merged.feature_variances[0], 5.0, places=12)
        self.assertAlmostEqual(s_merged.moisture_variance, 5.0, places=12)
        self.assertAlmostEqual(s_merged.feature_moisture_cov[0], 5.0, places=12)

    def test_empty_and_all_masked_records_reduce_without_div_by_zero(self) -> None:
        masked = [_scaled_rec("m1", "ABS-1A", 1, (0, 0, 0, 0, 0, 0), 10.0, valid_bit=0)]
        res_empty = self.reducer.reduce_records([], rule_version="fgd-r1")
        res_masked = self.reducer.reduce_records(masked, rule_version="fgd-r1")
        self.assertEqual(res_empty.valid_count, 0)
        self.assertEqual(res_empty.moisture_mean, 0.0)
        self.assertEqual(res_masked.valid_count, 0)
        self.assertEqual(res_empty.digest, res_masked.digest)

        merged_with_empty = self.reducer.merge_summaries(
            [res_empty, self.reducer.reduce_records(self.records[:3], rule_version="fgd-r1")],
            rule_version="fgd-r1",
        )
        direct = self.reducer.reduce_records(self.records[:3], rule_version="fgd-r1")
        self.assertEqual(merged_with_empty.digest, direct.digest)

    def test_veto_weights_zero_out_isolated_records(self) -> None:
        veto = {
            "r-00": VetoedCakeWeight("r-00", "ABS-1A", 1.0, 0.0, 0.0, "isolated", "tower_fault", True),
        }
        with_veto = self.reducer.reduce_records(self.records[:4], rule_version="fgd-r1", veto_weights=veto)
        without_r0 = self.reducer.reduce_records(self.records[1:4], rule_version="fgd-r1")
        self.assertEqual(with_veto.digest, without_r0.digest)
        self.assertEqual(with_veto.valid_count, 3)

    def test_cross_version_reduction_and_merge_rejected(self) -> None:
        v2_rec = _scaled_rec("v2", "ABS-1A", 1, (0, 0, 0, 0, 0, 0), 9.5, rule_version="fgd-r2")
        with self.assertRaises(ValueError):
            self.reducer.reduce_records([v2_rec], rule_version="fgd-r1")
        s1 = self.reducer.reduce_records(self.records[:2], rule_version="fgd-r1")
        s2 = self.reducer.reduce_records([v2_rec], rule_version="fgd-r2")
        with self.assertRaises(ValueError):
            self.reducer.merge_summaries([s1, s2], rule_version="fgd-r1")

    def test_empty_exact_moment_state_identity(self) -> None:
        empty = ExactMomentState.empty(6)
        self.assertTrue(empty.is_empty)
        s = self.reducer.reduce_records(self.records[:2], rule_version="fgd-r1")
        self.assertEqual(self.reducer.merge_exact_states(empty, s.exact_state), s.exact_state)
        self.assertEqual(self.reducer.merge_exact_states(s.exact_state, empty), s.exact_state)


if __name__ == "__main__":
    unittest.main()
