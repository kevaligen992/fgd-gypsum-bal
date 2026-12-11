"""Unit tests for gypsum_vault SQLite WAL persistence, idempotency, optimistic locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fgd_gypsum_bal.gypsum_vault.contracts import (
    BatchConflictError,
    OptimisticLockError,
    VaultCheckpoint,
)
from fgd_gypsum_bal.gypsum_vault.service import DEFAULT_SCOPE_KEY, GypsumVaultStore


def _ckpt(rule_version: str, weights: tuple[float, ...], bias: float, step: int) -> VaultCheckpoint:
    return VaultCheckpoint(
        scope_key=DEFAULT_SCOPE_KEY,
        revision=0,
        rule_version=rule_version,
        weights=weights,
        bias=bias,
        step_count=step,
        last_batch_id="",
        updated_at_ms=0,
    )


class TestGypsumVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "vault_test.sqlite3"
        self.store = GypsumVaultStore(db_path=self.db_path, feature_dim=6)
        self.store.register_rule(
            rule_version="fgd-r1",
            feature_means={"slurry_ph": 5.35, "lg_ratio": 16.5, "vacuum_kpa": 56.0, "cloth_speed_mpm": 8.2, "ox_air_nm3h": 19500.0, "so2_inlet_mg": 2650.0},
            feature_stds={"slurry_ph": 0.28, "lg_ratio": 2.4, "vacuum_kpa": 8.5, "cloth_speed_mpm": 1.9, "ox_air_nm3h": 4200.0, "so2_inlet_mg": 920.0},
            activate=True,
        )
        self.store.ensure_checkpoint("fgd-r1", initial_bias=9.6)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_wal_journal_mode_enabled_on_disk_sqlite(self) -> None:
        self.assertEqual(self.store.journal_mode, "wal")
        active = self.store.get_active_rule()
        self.assertIsNotNone(active)
        assert active is not None
        self.assertEqual(active.rule_version, "fgd-r1")

    def test_idempotent_batch_commit_returns_cached_receipt_without_double_increment(self) -> None:
        c1 = _ckpt("fgd-r1", (0.1, -0.2, 0.05, 0.0, 0.01, -0.02), 9.75, 1)
        r1 = self.store.commit_batch(
            batch_id="b-001",
            payload_digest="digest-aaa",
            expected_revision=0,
            new_checkpoint=c1,
            shard_summaries=[{"tower_id": "ABS-1A", "shard_weight": 5.0, "valid_count": 4}],
            response_payload={"batch_id": "b-001", "ok": True},
        )
        self.assertFalse(r1.idempotent_replay)
        self.assertEqual(r1.revision, 1)

        # Identical replay returns cached receipt and leaves revision at 1
        r2 = self.store.commit_batch(
            batch_id="b-001",
            payload_digest="digest-aaa",
            expected_revision=0,
            new_checkpoint=c1,
            shard_summaries=[{"tower_id": "ABS-1A", "shard_weight": 5.0, "valid_count": 4}],
            response_payload={"batch_id": "b-001", "ok": True},
        )
        self.assertTrue(r2.idempotent_replay)
        self.assertEqual(r2.revision, 1)
        ckpt = self.store.get_checkpoint()
        assert ckpt is not None
        self.assertEqual(ckpt.revision, 1)

    def test_batch_id_with_conflicting_payload_digest_rejected(self) -> None:
        c1 = _ckpt("fgd-r1", (0.1, 0, 0, 0, 0, 0), 9.7, 1)
        self.store.commit_batch(
            batch_id="b-conflict",
            payload_digest="digest-111",
            expected_revision=0,
            new_checkpoint=c1,
            shard_summaries=[{"tower_id": "ABS-1A", "shard_weight": 3.0, "valid_count": 2}],
            response_payload={"batch_id": "b-conflict"},
        )
        with self.assertRaises(BatchConflictError):
            self.store.commit_batch(
                batch_id="b-conflict",
                payload_digest="digest-222",
                expected_revision=1,
                new_checkpoint=c1,
                shard_summaries=[{"tower_id": "ABS-1A", "shard_weight": 3.0, "valid_count": 2}],
                response_payload={"batch_id": "b-conflict"},
            )

    def test_optimistic_lock_rejects_stale_concurrent_writer(self) -> None:
        c1 = _ckpt("fgd-r1", (0.2, 0, 0, 0, 0, 0), 9.8, 1)
        self.store.commit_batch(
            batch_id="b-writer-a",
            payload_digest="dig-a",
            expected_revision=0,
            new_checkpoint=c1,
            shard_summaries=[{"tower_id": "ABS-1A", "shard_weight": 2.0, "valid_count": 2}],
            response_payload={"batch_id": "b-writer-a"},
        )
        # Concurrent writer B still holds stale expected_revision=0
        c2 = _ckpt("fgd-r1", (0.9, 0, 0, 0, 0, 0), 10.5, 1)
        with self.assertRaises(OptimisticLockError) as ctx:
            self.store.commit_batch(
                batch_id="b-writer-b",
                payload_digest="dig-b",
                expected_revision=0,
                new_checkpoint=c2,
                shard_summaries=[{"tower_id": "ABS-2A", "shard_weight": 2.0, "valid_count": 2}],
                response_payload={"batch_id": "b-writer-b"},
            )
        self.assertEqual(ctx.exception.expected, 0)
        self.assertEqual(ctx.exception.actual, 1)

    def test_late_tower_shard_retraction_rolls_back_checkpoint_atomically(self) -> None:
        c1 = _ckpt("fgd-r1", (0.15, -0.1, 0, 0, 0, 0), 9.72, 1)
        self.store.commit_batch(
            batch_id="b-clean",
            payload_digest="dig-clean",
            expected_revision=0,
            new_checkpoint=c1,
            shard_summaries=[{"tower_id": "ABS-1A", "shard_weight": 4.0, "valid_count": 3}],
            response_payload={"batch_id": "b-clean"},
        )
        c2 = _ckpt("fgd-r1", (0.85, -0.6, 0.3, 0, 0, 0), 11.2, 2)
        self.store.commit_batch(
            batch_id="b-tainted",
            payload_digest="dig-tainted",
            expected_revision=1,
            new_checkpoint=c2,
            shard_summaries=[
                {"tower_id": "ABS-1A", "shard_weight": 2.0, "valid_count": 2},
                {"tower_id": "ABS-2B", "shard_weight": 3.0, "valid_count": 3},
            ],
            response_payload={"batch_id": "b-tainted"},
        )

        rec = self.store.retract_shard("b-tainted", "ABS-2B", reason="late_foam_report")
        self.assertEqual(rec.restored_from_revision, 2)
        self.assertEqual(rec.new_revision, 3)
        self.assertEqual(rec.checkpoint.weights, c1.weights)
        self.assertAlmostEqual(rec.checkpoint.bias, c1.bias, places=9)
        self.assertEqual(rec.checkpoint.step_count, 1)
        # Without replayable raw inputs the rollback cannot be re-derived, so it must be labeled
        # unverified and blocked from production rather than silently trusted.
        self.assertEqual(rec.checkpoint.verification_state, "unverified")
        self.assertFalse(rec.checkpoint.usable_for_production)
        live = self.store.get_checkpoint()
        assert live is not None
        self.assertEqual(live.verification_state, "unverified")

        # Duplicate retraction of the same shard must fail cleanly
        with self.assertRaises(ValueError):
            self.store.retract_shard("b-tainted", "ABS-2B", reason="repeat")

    def test_rule_version_activation_switches_single_active_flag(self) -> None:
        self.store.register_rule(
            rule_version="fgd-r2",
            feature_means={"slurry_ph": 5.4, "lg_ratio": 17.0, "vacuum_kpa": 58.0, "cloth_speed_mpm": 8.0, "ox_air_nm3h": 20000.0, "so2_inlet_mg": 2800.0},
            feature_stds={"slurry_ph": 0.25, "lg_ratio": 2.0, "vacuum_kpa": 8.0, "cloth_speed_mpm": 1.8, "ox_air_nm3h": 4000.0, "so2_inlet_mg": 900.0},
            activate=True,
        )
        active = self.store.get_active_rule()
        assert active is not None
        self.assertEqual(active.rule_version, "fgd-r2")
        all_rules = self.store.list_rules()
        self.assertEqual(len(all_rules), 2)
        self.assertEqual(sum(1 for r in all_rules if r.is_active), 1)

    def test_retract_unknown_shard_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.store.retract_shard("missing-batch", "ABS-9Z", reason="test")


if __name__ == "__main__":
    unittest.main()
