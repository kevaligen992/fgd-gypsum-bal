"""Unit tests for limestone_norm sentinel isolation, extreme-scale rescaling, and zero-variance guards."""

from __future__ import annotations

import math
import unittest

from fgd_gypsum_bal.absorber_feed.contracts import FEATURE_NAMES, SlurryCakeSample
from fgd_gypsum_bal.limestone_norm.contracts import NormRuleProfile
from fgd_gypsum_bal.limestone_norm.service import LimestoneFeatureNormalizer


def _cake(
    sid: str,
    ph: float = 5.35,
    lg: float = 16.5,
    vac: float = 56.0,
    speed: float = 8.2,
    ox: float = 19500.0,
    so2: float = 2650.0,
    moisture: float = 9.8,
) -> SlurryCakeSample:
    return SlurryCakeSample(
        sample_id=sid,
        tower_id="ABS-1A",
        belt_id="VBD-01",
        cycle_ts_ms=1_700_000_000_000,
        slurry_ph=ph,
        lg_ratio=lg,
        vacuum_kpa=vac,
        cloth_speed_mpm=speed,
        ox_air_nm3h=ox,
        so2_inlet_mg=so2,
        cake_moisture_pct=moisture,
        sample_weight=1.0,
    )


class TestLimestoneNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = LimestoneFeatureNormalizer()
        self.default_profile = LimestoneFeatureNormalizer.default_profile_from_config()

    def test_missing_sentinels_and_non_finite_isolated_from_fit_and_transform(self) -> None:
        samples = [
            _cake("s1", ph=5.0, vac=50.0),
            _cake("s2", ph=5.5, vac=60.0),
            _cake("s3", ph=-999.0, vac=-9999.0),
            _cake("s4", ph=math.nan, vac=math.inf),
        ]
        profile = self.normalizer.fit_profile(samples, rule_version="fgd-clean-v1")
        self.assertAlmostEqual(profile.feature_means["slurry_ph"], 5.25, places=9)
        self.assertAlmostEqual(profile.feature_stds["slurry_ph"], 0.25, places=9)
        self.assertAlmostEqual(profile.feature_means["vacuum_kpa"], 55.0, places=9)

        scaled, audit = self.normalizer.transform_batch(samples, profile)
        self.assertEqual(audit.sentinel_hits_by_feature["slurry_ph"], 2)
        self.assertEqual(audit.sentinel_hits_by_feature["vacuum_kpa"], 2)
        # Missing slots emit neutral 0.0 and raise missing_flags bit=1
        self.assertEqual(scaled[2].scaled_features[0], 0.0)
        self.assertEqual(scaled[2].missing_flags[0], 1)
        self.assertEqual(scaled[3].scaled_features[2], 0.0)
        self.assertEqual(scaled[3].missing_flags[2], 1)

    def test_extreme_large_magnitude_1e120_no_overflow(self) -> None:
        values = [1.0e120, 2.0e120, 3.0e120]
        mean_v, std_v, is_zero, scnt = self.normalizer.safe_series_stats(values)
        self.assertFalse(is_zero)
        self.assertEqual(scnt, 0)
        self.assertTrue(math.isfinite(mean_v))
        self.assertTrue(math.isfinite(std_v))
        self.assertAlmostEqual(mean_v / 1e120, 2.0, places=9)
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(std_v / 1e120, expected_std, places=9)

        z_lo, guarded = self.normalizer.safe_zscore(1.0e120, mean_v, std_v, is_zero_var=False)
        z_hi, _ = self.normalizer.safe_zscore(3.0e120, mean_v, std_v, is_zero_var=False)
        self.assertTrue(guarded)
        self.assertAlmostEqual(z_lo, -1.0 / expected_std, places=9)
        self.assertAlmostEqual(z_hi, 1.0 / expected_std, places=9)

    def test_extreme_tiny_magnitude_1e_minus_120_no_underflow(self) -> None:
        values = [1.0e-120, 2.0e-120, 3.0e-120]
        mean_v, std_v, is_zero, _ = self.normalizer.safe_series_stats(values)
        self.assertFalse(is_zero)
        self.assertGreater(std_v, 0.0)
        self.assertAlmostEqual(mean_v / 1e-120, 2.0, places=9)
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(std_v / 1e-120, expected_std, places=9)

        z_lo, guarded = self.normalizer.safe_zscore(1.0e-120, mean_v, std_v, is_zero_var=False)
        self.assertTrue(guarded)
        self.assertAlmostEqual(z_lo, -1.0 / expected_std, places=9)

    def test_zero_variance_constant_feature_protected(self) -> None:
        samples = [
            _cake("c1", ph=5.35, vac=50.0),
            _cake("c2", ph=5.35, vac=60.0),
            _cake("c3", ph=5.35, vac=70.0),
        ]
        profile = self.normalizer.fit_profile(samples, rule_version="fgd-const-v1")
        self.assertIn("slurry_ph", profile.zero_var_features)
        scaled, audit = self.normalizer.transform_batch(samples, profile)
        self.assertIn("slurry_ph", audit.zero_variance_features)
        for rec in scaled:
            self.assertEqual(rec.scaled_features[0], 0.0)
            self.assertTrue(all(math.isfinite(x) for x in rec.scaled_features))

    def test_safe_vector_norm_across_extreme_scales(self) -> None:
        big_norm = self.normalizer.safe_vector_norm([3.0e120, 4.0e120])
        tiny_norm = self.normalizer.safe_vector_norm([3.0e-120, 4.0e-120])
        self.assertTrue(math.isfinite(big_norm))
        self.assertAlmostEqual(big_norm / 1e120, 5.0, places=9)
        self.assertAlmostEqual(tiny_norm / 1e-120, 5.0, places=9)

    def test_version_tag_preserved_and_profile_validation(self) -> None:
        scaled, audit = self.normalizer.transform_batch([_cake("v1")], self.default_profile)
        self.assertEqual(scaled[0].rule_version, self.default_profile.rule_version)
        self.assertEqual(audit.rule_version, self.default_profile.rule_version)
        self.assertEqual(len(scaled[0].scaled_features), len(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            NormRuleProfile(
                rule_version="",
                feature_means=self.default_profile.feature_means,
                feature_stds=self.default_profile.feature_stds,
            )


if __name__ == "__main__":
    unittest.main()
