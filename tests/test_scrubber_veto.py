"""Unit tests for scrubber_veto outlier isolation, physical bounds, and high-sulfur preservation."""

from __future__ import annotations

import unittest

from fgd_gypsum_bal.absorber_feed.contracts import SlurryCakeSample
from fgd_gypsum_bal.scrubber_veto.service import ScrubberVetoGuard


def _sample(
    sid: str,
    tower_id: str = "ABS-1A",
    ph: float = 5.35,
    lg: float = 16.5,
    vac: float = 56.0,
    speed: float = 8.2,
    ox: float = 19500.0,
    so2: float = 2650.0,
    moisture: float = 9.8,
    weight: float = 2.0,
    foam: bool = False,
    cav: bool = False,
) -> SlurryCakeSample:
    return SlurryCakeSample(
        sample_id=sid,
        tower_id=tower_id,
        belt_id="VBD-01",
        cycle_ts_ms=1_700_000_000_000,
        slurry_ph=ph,
        lg_ratio=lg,
        vacuum_kpa=vac,
        cloth_speed_mpm=speed,
        ox_air_nm3h=ox,
        so2_inlet_mg=so2,
        cake_moisture_pct=moisture,
        sample_weight=weight,
        foam_alarm=foam,
        vac_cavitation=cav,
    )


class TestScrubberVeto(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = ScrubberVetoGuard.from_config()

    def test_foaming_and_vacuum_cavitation_downweighted_and_dual_fault_isolated(self) -> None:
        foam = self.guard.decide_sample_weight(_sample("f1", foam=True))
        cav = self.guard.decide_sample_weight(_sample("c1", cav=True))
        dual = self.guard.decide_sample_weight(_sample("d1", foam=True, cav=True))

        self.assertEqual(foam.verdict, "foam_overflow_attenuated")
        self.assertAlmostEqual(foam.attenuation_factor, 0.15, places=9)
        self.assertEqual(cav.verdict, "vacuum_cavitation_attenuated")
        self.assertAlmostEqual(cav.attenuation_factor, 0.10, places=9)
        self.assertEqual(dual.verdict, "dual_fault_isolated")
        self.assertEqual(dual.effective_weight, 0.0)
        self.assertTrue(dual.is_isolated)

    def test_physical_bound_breach_vetoed_to_zero(self) -> None:
        bad_moisture = self.guard.decide_sample_weight(_sample("m-high", moisture=41.0))
        bad_ph = self.guard.decide_sample_weight(_sample("ph-low", ph=1.2))
        bad_vac = self.guard.decide_sample_weight(_sample("vac-high", vac=110.0))

        self.assertEqual(bad_moisture.effective_weight, 0.0)
        self.assertTrue(bad_moisture.verdict.startswith("physical_bound_veto:cake_moisture_pct"))
        self.assertEqual(bad_ph.effective_weight, 0.0)
        self.assertTrue(bad_ph.verdict.startswith("physical_bound_veto:slurry_ph"))
        self.assertEqual(bad_vac.effective_weight, 0.0)
        self.assertTrue(bad_vac.verdict.startswith("physical_bound_veto:vacuum_kpa"))

    def test_high_sulfur_coal_high_oxidation_air_long_tail_preserved_full_weight(self) -> None:
        high_sulfur = _sample(
            "hs-1",
            tower_id="ABS-1A",
            lg=21.5,
            ox=36500.0,
            so2=5800.0,
            moisture=13.4,
            weight=2.5,
        )
        verdict = self.guard.decide_sample_weight(high_sulfur)
        self.assertEqual(verdict.regime, "high_sulfur_long_tail")
        self.assertEqual(verdict.verdict, "high_sulfur_preserved")
        self.assertEqual(verdict.attenuation_factor, 1.0)
        self.assertAlmostEqual(verdict.effective_weight, 2.5, places=9)
        self.assertFalse(verdict.is_isolated)

    def test_high_sulfur_with_foam_alarm_still_attenuated(self) -> None:
        hs_foam = _sample(
            "hs-foam",
            lg=21.0,
            ox=35000.0,
            so2=5500.0,
            moisture=14.0,
            foam=True,
        )
        verdict = self.guard.decide_sample_weight(hs_foam)
        self.assertEqual(verdict.verdict, "foam_overflow_attenuated")
        self.assertLess(verdict.attenuation_factor, 0.2)

    def test_corrupted_tower_shard_isolated_while_healthy_tower_preserved(self) -> None:
        batch = [
            _sample("ok-1", tower_id="ABS-1A", moisture=9.5, weight=2.0),
            _sample("ok-2", tower_id="ABS-1A", lg=20.0, ox=32000.0, so2=5200.0, moisture=12.1, weight=2.0),
            _sample("bad-1", tower_id="ABS-2B", moisture=22.0, weight=2.0, foam=True),
            _sample("bad-2", tower_id="ABS-2B", moisture=23.0, weight=2.0, cav=True),
            _sample("bad-3", tower_id="ABS-2B", moisture=10.2, weight=2.0),
        ]
        veto_map, summary = self.guard.evaluate_batch(batch, apply_shard_isolation=True)
        self.assertEqual(summary.isolated_towers, ("ABS-2B",))
        self.assertEqual(summary.high_sulfur_preserved, 1)
        self.assertFalse(summary.shard_verdicts["ABS-1A"].shard_isolated)
        self.assertTrue(summary.shard_verdicts["ABS-2B"].shard_isolated)
        # Even the superficially normal sample in the overflowing tower is shard-isolated
        self.assertTrue(veto_map["bad-3"].is_isolated)
        self.assertLess(veto_map["bad-3"].attenuation_factor, 0.1)
        self.assertEqual(veto_map["ok-2"].attenuation_factor, 1.0)

    def test_missing_sentinel_in_feature_does_not_trigger_false_physical_breach(self) -> None:
        sentinel_rec = _sample("sent-1", ph=-999.0, moisture=9.7, weight=1.5)
        verdict = self.guard.decide_sample_weight(sentinel_rec)
        self.assertEqual(verdict.verdict, "nominal_accepted")
        self.assertAlmostEqual(verdict.effective_weight, 1.5, places=9)

    def test_soft_moisture_excursion_attenuated_without_hard_isolation(self) -> None:
        excursion = _sample("soft-1", moisture=20.2, weight=2.0)
        verdict = self.guard.decide_sample_weight(excursion)
        self.assertEqual(verdict.verdict, "soft_moisture_attenuated")
        self.assertAlmostEqual(verdict.attenuation_factor, 0.25, places=9)
        self.assertFalse(verdict.is_isolated)


if __name__ == "__main__":
    unittest.main()
