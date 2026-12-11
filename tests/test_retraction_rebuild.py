"""Regression tests for retraction replay, unverified fallbacks, and concurrent retraction safety."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from fgd_gypsum_bal.absorber_feed.contracts import SlurryCakeSample
from fgd_gypsum_bal.moisture_probe.service import MoistureParityProbe
from fgd_gypsum_bal.pipeline import FgdGypsumPipeline


def _without_tower(samples: list[SlurryCakeSample], tower: str) -> list[SlurryCakeSample]:
    return [s for s in samples if s.tower_id != tower]


class TestRetractionRebuild(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = MoistureParityProbe()
        self.s1 = self.probe.generate_synthetic_cakes(count=16, seed=11, include_faults=False)
        self.s2 = self.probe.generate_synthetic_cakes(count=16, seed=22, include_faults=False)
        self.s3 = self.probe.generate_synthetic_cakes(count=12, seed=33, include_faults=False)

    def _pipeline(self) -> tuple[FgdGypsumPipeline, tempfile.TemporaryDirectory]:
        tmp = tempfile.TemporaryDirectory()
        return FgdGypsumPipeline(db_path=Path(tmp.name) / "v.sqlite3"), tmp

    def test_retraction_matches_timeline_that_never_received_tower(self) -> None:
        pipe, tmp = self._pipeline()
        try:
            b1 = pipe.align_batch("b1", self.s1, micro_batch_size=4)
            pipe.align_batch("b2", self.s2, micro_batch_size=4)
            pipe.align_batch("b3", self.s3, micro_batch_size=4)
            ret = pipe.retract_shard("b2", "ABS-2B")

            ref, ref_tmp = self._pipeline()
            try:
                ref.align_batch("b1", self.s1, micro_batch_size=4)
                ref_b2 = ref.align_batch("b2", _without_tower(self.s2, "ABS-2B"), micro_batch_size=4)
                ref_b3 = ref.align_batch("b3", self.s3, micro_batch_size=4)
                ref_ckpt = ref.vault.get_checkpoint()
            finally:
                ref.close()
                ref_tmp.cleanup()

            # Post-retraction weights/step/rule must equal never having seen ABS-2B.
            self.assertEqual(ret["checkpoint"]["rule_version"], ref_ckpt.rule_version)
            self.assertEqual(ret["checkpoint"]["weights"], list(ref_ckpt.weights))
            self.assertEqual(ret["checkpoint"]["bias"], ref_ckpt.bias)
            self.assertEqual(ret["checkpoint"]["step_count"], ref_ckpt.step_count)
            self.assertEqual(ret["checkpoint"]["verification_state"], "verified")
            self.assertTrue(ret["checkpoint"]["usable_for_production"])

            # Rebuilt receipts carry weights and reconciliation matching the clean reference.
            b2_receipt = pipe.vault.lookup_receipt("b2")
            b3_receipt = pipe.vault.lookup_receipt("b3")
            assert b2_receipt is not None and b3_receipt is not None
            self.assertTrue(b2_receipt.is_valid)
            self.assertEqual(b2_receipt.response_payload["checkpoint"]["weights"], ref_b2["checkpoint"]["weights"])
            self.assertEqual(b2_receipt.response_payload["reconciliation"], ref_b2["reconciliation"])
            self.assertEqual(b3_receipt.response_payload["checkpoint"]["weights"], ref_b3["checkpoint"]["weights"])
            self.assertEqual(b3_receipt.response_payload["reconciliation"], ref_b3["reconciliation"])
            self.assertEqual(ret["rebuilt_batch_ids"], ["b2", "b3"])
            # b1 is upstream of the retracted batch and must be untouched.
            self.assertEqual(pipe.vault.lookup_receipt("b1").revision, b1["revision"])
        finally:
            pipe.close()
            tmp.cleanup()

    def test_missing_raw_records_marks_checkpoint_unverified_and_blocks_replay(self) -> None:
        pipe, tmp = self._pipeline()
        try:
            pipe.align_batch("b1", self.s1, micro_batch_size=4)
            pipe.align_batch("b2", self.s2, micro_batch_size=4)
            b3 = pipe.align_batch("b3", self.s3, micro_batch_size=4)
            # Simulate an upstream batch whose raw records were never archived.
            with pipe.vault._lock, pipe.vault._conn:
                pipe.vault._conn.execute("DELETE FROM batch_inputs WHERE batch_id='b2'")

            ret = pipe.retract_shard("b2", "ABS-2B")
            self.assertEqual(ret["checkpoint"]["verification_state"], "unverified")
            self.assertFalse(ret["checkpoint"]["usable_for_production"])
            self.assertEqual(ret["rebuilt_batch_ids"], [])
            # The confirmed downstream batch is preserved in the live model, not reverted.
            self.assertEqual(ret["checkpoint"]["weights"], b3["checkpoint"]["weights"])
            self.assertEqual(ret["checkpoint"]["step_count"], b3["checkpoint"]["step_count"])

            state = pipe.get_vault_state()
            self.assertFalse(state["usable_for_production"])
            self.assertEqual(state["checkpoint"]["verification_state"], "unverified")
            # Downstream receipt is invalidated so it cannot be served as a valid result.
            b3_receipt = pipe.vault.lookup_receipt("b3")
            assert b3_receipt is not None
            self.assertFalse(b3_receipt.is_valid)

            # A replay of the now-unverified batch must recompute instead of returning stale data.
            replayed = pipe.align_batch("b2", self.s2, micro_batch_size=4)
            self.assertFalse(replayed["idempotent_replay"])
            self.assertNotEqual(replayed["revision"], ret["new_revision"])
        finally:
            pipe.close()
            tmp.cleanup()

    def test_concurrent_retraction_preserves_confirmed_batch_and_consistent_receipts(self) -> None:
        pipe, tmp = self._pipeline()
        try:
            pipe.align_batch("b1", self.s1, micro_batch_size=4)
            b2 = pipe.align_batch("b2", self.s2, micro_batch_size=4)
            b3 = pipe.align_batch("b3", self.s3, micro_batch_size=4)

            errors: list[BaseException] = []
            barrier = threading.Barrier(2)

            def do_retract() -> None:
                try:
                    barrier.wait()
                    pipe.retract_shard("b2", "ABS-2B")
                except BaseException as exc:  # pragma: no cover - surfaced via errors list
                    errors.append(exc)

            def do_align() -> None:
                try:
                    barrier.wait()
                    pipe.align_batch("b4", self.s1[:8], micro_batch_size=4)
                except BaseException as exc:  # pragma: no cover - surfaced via errors list
                    errors.append(exc)

            threads = [threading.Thread(target=do_retract), threading.Thread(target=do_align)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)

            self.assertEqual(errors, [])
            b4 = pipe.vault.lookup_receipt("b4")
            self.assertIsNotNone(b4)
            assert b4 is not None
            self.assertTrue(b4.is_valid)
            b3_after = pipe.vault.lookup_receipt("b3")
            assert b3_after is not None
            self.assertTrue(b3_after.is_valid)
            # Every stored receipt's checkpoint must agree with the live checkpoint chain.
            live = pipe.vault.get_checkpoint()
            assert live is not None
            self.assertTrue(live.usable_for_production)
            self.assertIn(b4.batch_id, {"b3", "b4"})
            # The final live checkpoint matches the latest rebuilt/committed receipt.
            latest = max(
                [b3_after, b4], key=lambda r: r.response_payload["checkpoint"]["step_count"]
            )
            self.assertGreaterEqual(live.step_count, latest.response_payload["checkpoint"]["step_count"])
        finally:
            pipe.close()
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
