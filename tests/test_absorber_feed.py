"""Unit tests for absorber_feed ingestion, window boundary clipping, and slot masking."""

from __future__ import annotations

import math
import unittest

from fgd_gypsum_bal.absorber_feed.contracts import CycleWindowSpec, SlurryCakeSample
from fgd_gypsum_bal.absorber_feed.service import AbsorberFeedIngestor


def _make_sample(
    sample_id: str,
    tower_id: str = "ABS-1A",
    belt_id: str = "VBD-01",
    ts_ms: int = 1_700_000_010_000,
    moisture: float = 9.8,
    weight: float = 1.5,
    is_padding: bool = False,
    is_empty_zone: bool = False,
) -> SlurryCakeSample:
    return SlurryCakeSample(
        sample_id=sample_id,
        tower_id=tower_id,
        belt_id=belt_id,
        cycle_ts_ms=ts_ms,
        slurry_ph=5.35,
        lg_ratio=16.5,
        vacuum_kpa=56.0,
        cloth_speed_mpm=8.2,
        ox_air_nm3h=19500.0,
        so2_inlet_mg=2650.0,
        cake_moisture_pct=moisture,
        sample_weight=weight,
        is_padding=is_padding,
        is_empty_zone=is_empty_zone,
    )


class TestAbsorberFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = AbsorberFeedIngestor.from_config()

    def test_half_open_cycle_window_prevents_boundary_double_count(self) -> None:
        windows = self.ingestor.build_adjacent_windows(origin_ts_ms=1000, cycle_count=2, window_ms=500)
        boundary_sample = _make_sample("s-boundary", ts_ms=1500)
        early_sample = _make_sample("s-early", ts_ms=999)
        start_sample = _make_sample("s-start", ts_ms=1000)
        late_sample = _make_sample("s-late", ts_ms=2000)

        plan_w0 = self.ingestor.ingest([early_sample, start_sample, boundary_sample, late_sample], window=windows[0])
        plan_w1 = self.ingestor.ingest([early_sample, start_sample, boundary_sample, late_sample], window=windows[1])

        ids_w0 = {s.sample_id for mb in plan_w0.micro_batches for s in mb.samples}
        ids_w1 = {s.sample_id for mb in plan_w1.micro_batches for s in mb.samples}
        self.assertEqual(ids_w0, {"s-start"})
        self.assertEqual(ids_w1, {"s-boundary"})
        self.assertTrue(ids_w0.isdisjoint(ids_w1))
        self.assertEqual(plan_w0.clipped_early_count, 1)
        self.assertEqual(plan_w0.clipped_late_count, 2)

    def test_padding_empty_zone_and_non_positive_weight_masked_out(self) -> None:
        samples = [
            _make_sample("s-ok", weight=2.0),
            _make_sample("s-pad", weight=3.0, is_padding=True),
            _make_sample("s-empty", weight=4.0, is_empty_zone=True),
            _make_sample("s-zero-w", weight=0.0),
            _make_sample("s-neg-w", weight=-1.0),
            _make_sample("s-nan-y", moisture=math.nan, weight=1.0),
        ]
        plan = self.ingestor.ingest(samples, batch_size=6)
        self.assertEqual(plan.active_count, 1)
        self.assertEqual(plan.masked_slot_count, 5)
        self.assertEqual(len(plan.micro_batches), 1)
        mb = plan.micro_batches[0]
        self.assertAlmostEqual(mb.effective_weight, 2.0, places=9)
        self.assertIn("padding_slot", mb.masked_reasons)
        self.assertIn("empty_cloth_zone", mb.masked_reasons)
        self.assertIn("non_positive_weight", mb.masked_reasons)
        self.assertIn("non_finite_moisture", mb.masked_reasons)

    def test_all_masked_micro_batch_reports_empty_effective_safely(self) -> None:
        samples = [
            _make_sample("p1", is_padding=True),
            _make_sample("p2", is_empty_zone=True),
            _make_sample("p3", weight=0.0),
        ]
        plan = self.ingestor.ingest(samples, batch_size=3)
        self.assertEqual(plan.active_count, 0)
        self.assertEqual(plan.masked_slot_count, 3)
        self.assertTrue(plan.micro_batches[0].is_empty_effective)
        self.assertEqual(plan.tower_shards, {})

    def test_canonical_key_sorting_and_duplicate_id_dedup(self) -> None:
        samples = [
            _make_sample("s-2", tower_id="ABS-2A", ts_ms=2000),
            _make_sample("s-1", tower_id="ABS-1A", ts_ms=3000),
            _make_sample("s-1", tower_id="ABS-1A", ts_ms=3000),
            _make_sample("s-0", tower_id="ABS-1A", ts_ms=1000),
        ]
        plan = self.ingestor.ingest(samples, batch_size=2)
        ordered_ids = [s.sample_id for mb in plan.micro_batches for s in mb.samples]
        self.assertEqual(ordered_ids, ["s-0", "s-1", "s-2"])
        self.assertEqual(plan.duplicate_id_dropped, 1)
        self.assertEqual(len(plan.micro_batches), 2)

    def test_partition_by_tower_excludes_masked_slots(self) -> None:
        samples = [
            _make_sample("a1", tower_id="ABS-1A"),
            _make_sample("a2", tower_id="ABS-1A", is_empty_zone=True),
            _make_sample("b1", tower_id="ABS-2B"),
        ]
        plan = self.ingestor.ingest(samples, batch_size=4)
        self.assertEqual(sorted(plan.tower_shards.keys()), ["ABS-1A", "ABS-2B"])
        self.assertEqual(len(plan.tower_shards["ABS-1A"]), 1)
        self.assertEqual(plan.tower_shards["ABS-1A"][0].sample_id, "a1")

    def test_invalid_window_and_missing_dict_fields_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            CycleWindowSpec(window_start_ms=5000, window_end_ms=5000)
        with self.assertRaises(ValueError):
            SlurryCakeSample.from_dict({"sample_id": "only-id"})
        sample = _make_sample("roundtrip")
        rebuilt = SlurryCakeSample.from_dict(sample.to_dict())
        self.assertEqual(rebuilt, sample)


if __name__ == "__main__":
    unittest.main()
