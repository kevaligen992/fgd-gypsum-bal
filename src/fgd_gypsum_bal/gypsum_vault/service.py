"""SQLite WAL vault service for checkpoints, rules, idempotency, and shard rollbacks."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from .contracts import (
    BatchConflictError,
    BatchInputRecord,
    BatchReceipt,
    OptimisticLockError,
    RetractionRecord,
    RuleVersionRecord,
    ShardLedgerEntry,
    VaultCheckpoint,
)

DEFAULT_SCOPE_KEY = "global_fgd"
_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_versions ("
    "rule_version TEXT PRIMARY KEY, feature_means_json TEXT NOT NULL, feature_stds_json TEXT NOT NULL,"
    "is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS vault_checkpoints ("
    "scope_key TEXT PRIMARY KEY, revision INTEGER NOT NULL, rule_version TEXT NOT NULL,"
    "weights_json TEXT NOT NULL, bias REAL NOT NULL, step_count INTEGER NOT NULL,"
    "last_batch_id TEXT NOT NULL, updated_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, rule_version TEXT NOT NULL,"
    "revision INTEGER NOT NULL, response_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS shard_ledger ("
    "batch_id TEXT NOT NULL, tower_id TEXT NOT NULL, status TEXT NOT NULL, shard_weight REAL NOT NULL,"
    "valid_count INTEGER NOT NULL, pre_checkpoint_json TEXT NOT NULL, post_checkpoint_json TEXT NOT NULL,"
    "recorded_at_ms INTEGER NOT NULL, PRIMARY KEY (batch_id, tower_id));"
    "CREATE TABLE IF NOT EXISTS retraction_log ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, tower_id TEXT NOT NULL,"
    "reason TEXT NOT NULL, restored_from_revision INTEGER NOT NULL, new_revision INTEGER NOT NULL,"
    "retracted_at_ms INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_inputs ("
    "input_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL UNIQUE, payload_digest TEXT NOT NULL,"
    "rule_version TEXT NOT NULL, expected_revision INTEGER NOT NULL, samples_json TEXT NOT NULL,"
    "window_start_ms INTEGER, window_end_ms INTEGER, micro_batch_size INTEGER,"
    "apply_shard_isolation INTEGER NOT NULL, response_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL,"
    "pre_checkpoint_json TEXT NOT NULL DEFAULT '', post_checkpoint_json TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS retracted_shards ("
    "batch_id TEXT NOT NULL, tower_id TEXT NOT NULL, reason TEXT NOT NULL, retracted_at_ms INTEGER NOT NULL,"
    "PRIMARY KEY (batch_id, tower_id));"
)
# Columns added to databases created before the rebuild-aware schema landed.
_MIGRATION_COLUMNS = (
    ("vault_checkpoints", "verification_state", "TEXT NOT NULL DEFAULT 'verified'"),
    ("vault_checkpoints", "verification_reason", "TEXT NOT NULL DEFAULT ''"),
    ("batch_receipts", "status", "TEXT NOT NULL DEFAULT 'valid'"),
    ("batch_receipts", "superseded_by", "TEXT NOT NULL DEFAULT ''"),
    ("retraction_log", "rebuilt_batch_ids", "TEXT NOT NULL DEFAULT ''"),
    ("retraction_log", "rebuilding_error", "TEXT NOT NULL DEFAULT ''"),
    ("batch_inputs", "pre_checkpoint_json", "TEXT NOT NULL DEFAULT ''"),
    ("batch_inputs", "post_checkpoint_json", "TEXT NOT NULL DEFAULT ''"),
)


def _now_ms() -> int:
    return int(time.time() * 1000)


class GypsumVaultStore:
    """Thread-safe SQLite WAL persistence for FGD gypsum model state and audit logs."""

    def __init__(self, db_path: str | Path = ":memory:", feature_dim: int = 6) -> None:
        self.db_path, self.feature_dim = str(db_path), int(feature_dim)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        for pragma in ("PRAGMA foreign_keys = ON;", "PRAGMA synchronous = NORMAL;", "PRAGMA busy_timeout = 5000;"):
            cur.execute(pragma)
        row = cur.execute("PRAGMA journal_mode = WAL;").fetchone()
        self.journal_mode = str(row[0]).lower() if row else "memory"
        self._conn.executescript(_SCHEMA_SQL)
        self._migrate_schema(cur)
        self._conn.commit()

    def _migrate_schema(self, cur: sqlite3.Cursor) -> None:
        for table, column, decl in _MIGRATION_COLUMNS:
            existing = {str(r["name"]) for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}
            if column not in existing:
                cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def register_rule(
        self, rule_version: str, feature_means: dict[str, float], feature_stds: dict[str, float], activate: bool = True
    ) -> RuleVersionRecord:
        now = _now_ms()
        with self._lock, self._conn:
            if activate:
                self._conn.execute("UPDATE rule_versions SET is_active = 0")
            self._conn.execute(
                "INSERT INTO rule_versions (rule_version, feature_means_json, feature_stds_json, is_active, created_at_ms) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(rule_version) DO UPDATE SET "
                "feature_means_json=excluded.feature_means_json, feature_stds_json=excluded.feature_stds_json, "
                "is_active=CASE WHEN excluded.is_active=1 THEN 1 ELSE rule_versions.is_active END",
                (rule_version, json.dumps(feature_means, sort_keys=True), json.dumps(feature_stds, sort_keys=True), int(activate), now),
            )
        rec = self.get_rule(rule_version)
        assert rec is not None
        return rec

    def get_rule(self, rule_version: str) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE rule_version = ?", (rule_version,)).fetchone()
        return self._row_to_rule(row) if row is not None else None

    def get_active_rule(self) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_versions WHERE is_active = 1 ORDER BY created_at_ms DESC LIMIT 1").fetchone()
        return self._row_to_rule(row) if row is not None else None

    def list_rules(self) -> list[RuleVersionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM rule_versions ORDER BY created_at_ms ASC, rule_version ASC").fetchall()
        return [self._row_to_rule(r) for r in rows]

    def ensure_checkpoint(self, rule_version: str, initial_bias: float = 9.6, scope_key: str = DEFAULT_SCOPE_KEY) -> VaultCheckpoint:
        with self._lock:
            existing = self.get_checkpoint(scope_key)
            if existing is not None:
                return existing
            with self._conn:
                self._conn.execute(
                    "INSERT OR IGNORE INTO vault_checkpoints "
                    "(scope_key, revision, rule_version, weights_json, bias, step_count, last_batch_id, updated_at_ms, "
                    "verification_state, verification_reason) "
                    "VALUES (?, 0, ?, ?, ?, 0, '', ?, 'verified', '')",
                    (scope_key, rule_version, json.dumps([0.0] * self.feature_dim), float(initial_bias), _now_ms()),
                )
            ckpt = self.get_checkpoint(scope_key)
            assert ckpt is not None
            return ckpt

    def get_checkpoint(self, scope_key: str = DEFAULT_SCOPE_KEY) -> VaultCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM vault_checkpoints WHERE scope_key = ?", (scope_key,)).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def lookup_receipt(self, batch_id: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            return None
        return BatchReceipt(
            str(row["batch_id"]), str(row["payload_digest"]), str(row["rule_version"]),
            int(row["revision"]), True, json.loads(str(row["response_json"])), int(row["committed_at_ms"]),
            str(row["status"]), str(row["superseded_by"]),
        )

    def commit_batch(
        self, batch_id: str, payload_digest: str, expected_revision: int, new_checkpoint: VaultCheckpoint,
        shard_summaries: Sequence[dict[str, Any]], response_payload: dict[str, Any], scope_key: str = DEFAULT_SCOPE_KEY,
        input_snapshot: dict[str, Any] | None = None,
    ) -> BatchReceipt:
        now = _now_ms()
        with self._lock:
            existing = self.lookup_receipt(batch_id)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise BatchConflictError(batch_id, existing.payload_digest, payload_digest)
                if existing.is_valid:
                    return existing
                # A superseded/unverified receipt must not be replayed as authoritative: the caller
                # recomputes from the (possibly rebuilt) live checkpoint and refreshes the receipt.
            current = self.get_checkpoint(scope_key) or self.ensure_checkpoint(new_checkpoint.rule_version, scope_key=scope_key)
            if current.revision != expected_revision:
                raise OptimisticLockError(scope_key, expected_revision, current.revision)
            next_rev = current.revision + 1
            committed = VaultCheckpoint(
                scope_key, next_rev, new_checkpoint.rule_version, new_checkpoint.weights,
                new_checkpoint.bias, new_checkpoint.step_count, batch_id, now,
                new_checkpoint.verification_state, new_checkpoint.verification_reason,
            )
            final_payload = dict(response_payload, revision=next_rev, checkpoint=committed.to_dict())
            pre_json, post_json = json.dumps(current.to_dict(), sort_keys=True), json.dumps(committed.to_dict(), sort_keys=True)
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE vault_checkpoints SET revision=?, rule_version=?, weights_json=?, bias=?, step_count=?, last_batch_id=?, updated_at_ms=?, verification_state=?, verification_reason=? WHERE scope_key=? AND revision=?",
                    (next_rev, committed.rule_version, json.dumps(list(committed.weights)), committed.bias, committed.step_count, batch_id, now, committed.verification_state, committed.verification_reason, scope_key, expected_revision),
                )
                if cur.rowcount != 1:
                    actual = self.get_checkpoint(scope_key)
                    raise OptimisticLockError(scope_key, expected_revision, actual.revision if actual else -1)
                self._conn.execute(
                    "INSERT INTO batch_receipts (batch_id, payload_digest, rule_version, revision, response_json, committed_at_ms, status, superseded_by) VALUES (?, ?, ?, ?, ?, ?, 'valid', '') "
                    "ON CONFLICT(batch_id) DO UPDATE SET payload_digest=excluded.payload_digest, rule_version=excluded.rule_version, revision=excluded.revision, response_json=excluded.response_json, committed_at_ms=excluded.committed_at_ms, status='valid', superseded_by=''",
                    (batch_id, payload_digest, committed.rule_version, next_rev, json.dumps(final_payload, sort_keys=True), now),
                )
                self._conn.executemany(
                    "INSERT INTO shard_ledger (batch_id, tower_id, status, shard_weight, valid_count, pre_checkpoint_json, post_checkpoint_json, recorded_at_ms) VALUES (?, ?, 'committed', ?, ?, ?, ?, ?) "
                    "ON CONFLICT(batch_id, tower_id) DO UPDATE SET status='committed', shard_weight=excluded.shard_weight, valid_count=excluded.valid_count, pre_checkpoint_json=excluded.pre_checkpoint_json, post_checkpoint_json=excluded.post_checkpoint_json, recorded_at_ms=excluded.recorded_at_ms",
                    [(batch_id, str(s["tower_id"]), float(s.get("shard_weight", 0.0)), int(s.get("valid_count", 0)), pre_json, post_json, now) for s in shard_summaries],
                )
                if input_snapshot is not None:
                    self._conn.execute(
                        "INSERT INTO batch_inputs (batch_id, payload_digest, rule_version, expected_revision, samples_json, "
                        "window_start_ms, window_end_ms, micro_batch_size, apply_shard_isolation, response_json, committed_at_ms, "
                        "pre_checkpoint_json, post_checkpoint_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT(batch_id) DO UPDATE SET payload_digest=excluded.payload_digest, rule_version=excluded.rule_version, "
                        "expected_revision=excluded.expected_revision, samples_json=excluded.samples_json, window_start_ms=excluded.window_start_ms, "
                        "window_end_ms=excluded.window_end_ms, micro_batch_size=excluded.micro_batch_size, "
                        "apply_shard_isolation=excluded.apply_shard_isolation, response_json=excluded.response_json, committed_at_ms=excluded.committed_at_ms, "
                        "pre_checkpoint_json=excluded.pre_checkpoint_json, post_checkpoint_json=excluded.post_checkpoint_json",
                        (
                            batch_id, payload_digest, committed.rule_version, int(expected_revision),
                            str(input_snapshot["samples_json"]),
                            input_snapshot.get("window_start_ms"), input_snapshot.get("window_end_ms"),
                            input_snapshot.get("micro_batch_size"), int(bool(input_snapshot.get("apply_shard_isolation", True))),
                            json.dumps(final_payload, sort_keys=True), now,
                            str(input_snapshot.get("pre_checkpoint_json", "")),
                            str(input_snapshot.get("post_checkpoint_json", "")),
                        ),
                    )
            return BatchReceipt(batch_id, payload_digest, committed.rule_version, next_rev, False, final_payload, now, "valid", "")

    # ------------------------------------------------------------------ rebuild primitives
    def timeline_origin(self) -> VaultCheckpoint:
        """Return the checkpoint that predates every tracked batch input.

        Replaying always starts here (not from an intermediate snapshot) so repeated retractions
        on different batches accumulate correctly instead of re-deriving from stale weights.
        """
        inputs = self.list_batch_inputs()
        live = self.get_checkpoint()
        if not inputs:
            if live is None:
                raise RuntimeError("No checkpoint and no tracked batches available for replay")
            return live
        first = inputs[0]
        base: VaultCheckpoint | None = None
        if first.pre_checkpoint_json:
            base = VaultCheckpoint.from_dict(json.loads(first.pre_checkpoint_json))
        if base is None:
            base = self.ledger_pre_checkpoint(first.batch_id)
        if base is None:
            if live is None:
                raise RuntimeError("Cannot determine replay origin")
            return live
        return VaultCheckpoint(
            DEFAULT_SCOPE_KEY, base.revision, base.rule_version, base.weights, base.bias,
            base.step_count, base.last_batch_id, base.updated_at_ms, "verified", "",
        )

    def list_batch_inputs(self) -> list[BatchInputRecord]:
        """Return all stored batch inputs in commit order, including already-retracted tower labels."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM batch_inputs ORDER BY input_id ASC").fetchall()
            retracted: dict[str, list[str]] = {}
            for r in self._conn.execute("SELECT batch_id, tower_id FROM retracted_shards ORDER BY tower_id ASC").fetchall():
                retracted.setdefault(str(r["batch_id"]), []).append(str(r["tower_id"]))
        return [
            BatchInputRecord(
                int(r["input_id"]), str(r["batch_id"]), str(r["payload_digest"]), str(r["rule_version"]),
                int(r["expected_revision"]), str(r["samples_json"]),
                None if r["window_start_ms"] is None else int(r["window_start_ms"]),
                None if r["window_end_ms"] is None else int(r["window_end_ms"]),
                None if r["micro_batch_size"] is None else int(r["micro_batch_size"]),
                bool(r["apply_shard_isolation"]), str(r["response_json"]), int(r["committed_at_ms"]),
                tuple(retracted.get(str(r["batch_id"]), ())),
                str(r["pre_checkpoint_json"]), str(r["post_checkpoint_json"]),
            )
            for r in rows
        ]

    def list_receipts(self) -> list[BatchReceipt]:
        """Return every receipt ordered by commit order for timeline reconstruction diagnostics."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM batch_receipts ORDER BY revision ASC, committed_at_ms ASC").fetchall()
        return [
            BatchReceipt(
                str(r["batch_id"]), str(r["payload_digest"]), str(r["rule_version"]), int(r["revision"]),
                True, json.loads(str(r["response_json"])), int(r["committed_at_ms"]), str(r["status"]), str(r["superseded_by"]),
            )
            for r in rows
        ]

    def ledger_pre_checkpoint(self, batch_id: str) -> VaultCheckpoint | None:
        """Return the checkpoint captured immediately before the batch's first shard committed."""
        with self._lock:
            row = self._conn.execute(
                "SELECT pre_checkpoint_json FROM shard_ledger WHERE batch_id=? ORDER BY tower_id ASC LIMIT 1", (batch_id,)
            ).fetchone()
        return VaultCheckpoint.from_dict(json.loads(str(row["pre_checkpoint_json"]))) if row is not None else None

    def prepare_retraction(
        self, batch_id: str, tower_id: str, scope_key: str = DEFAULT_SCOPE_KEY
    ) -> tuple[VaultCheckpoint | None, list[BatchInputRecord]]:
        """Validate a pending retraction and return the base checkpoint plus replayable timeline."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM shard_ledger WHERE batch_id=? AND tower_id=?", (batch_id, tower_id)).fetchone()
            if row is None:
                raise KeyError(f"Shard ({batch_id}, {tower_id}) not found in ledger")
            already = self._conn.execute(
                "SELECT 1 FROM retracted_shards WHERE batch_id=? AND tower_id=?", (batch_id, tower_id)
            ).fetchone()
            if already is not None or str(row["status"]) == "retracted":
                raise ValueError(f"Shard ({batch_id}, {tower_id}) was already retracted")
        return self.ledger_pre_checkpoint(batch_id), self.list_batch_inputs()

    def commit_retraction(
        self, batch_id: str, tower_id: str, reason: str, expected_revision: int,
        new_checkpoint: VaultCheckpoint, rebuilt_responses: dict[str, dict[str, Any]],
        invalidated_batch_ids: Sequence[str], rebuilt_batch_ids: Sequence[str],
        rebuilding_error: str = "", scope_key: str = DEFAULT_SCOPE_KEY,
        rebuilt_timeline: Sequence[tuple[str, str, str]] = (),
    ) -> RetractionRecord:
        """Atomically mark the shard retracted, refresh rebuilt receipts, and install the checkpoint.

        ``rebuilt_timeline`` carries ``(batch_id, pre_checkpoint_json, post_checkpoint_json)`` for
        every re-derived batch so later retractions replay from an accurate origin.
        """
        now = _now_ms()
        with self._lock:
            row = self._conn.execute("SELECT * FROM shard_ledger WHERE batch_id=? AND tower_id=?", (batch_id, tower_id)).fetchone()
            if row is None:
                raise KeyError(f"Shard ({batch_id}, {tower_id}) not found in ledger")
            already = self._conn.execute(
                "SELECT 1 FROM retracted_shards WHERE batch_id=? AND tower_id=?", (batch_id, tower_id)
            ).fetchone()
            if already is not None or str(row["status"]) == "retracted":
                raise ValueError(f"Shard ({batch_id}, {tower_id}) was already retracted")
            current = self.get_checkpoint(scope_key)
            if current is None:
                raise RuntimeError(f"Checkpoint '{scope_key}' missing during retraction")
            if current.revision != expected_revision:
                # A concurrent batch committed after we prepared: abort so the caller replays the
                # enlarged timeline instead of silently dropping the confirmed batch.
                raise OptimisticLockError(scope_key, expected_revision, current.revision)
            new_rev = current.revision + 1
            rolled = VaultCheckpoint(
                scope_key, new_rev, new_checkpoint.rule_version, new_checkpoint.weights, new_checkpoint.bias,
                new_checkpoint.step_count, f"retract:{batch_id}:{tower_id}", now,
                new_checkpoint.verification_state, new_checkpoint.verification_reason,
            )
            with self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO retracted_shards (batch_id, tower_id, reason, retracted_at_ms) VALUES (?, ?, ?, ?)",
                    (batch_id, tower_id, reason, now),
                )
                self._conn.execute("UPDATE shard_ledger SET status='retracted' WHERE batch_id=? AND tower_id=?", (batch_id, tower_id))
                for bid, payload in rebuilt_responses.items():
                    self._conn.execute(
                        "UPDATE batch_receipts SET response_json=?, status='valid', superseded_by='' WHERE batch_id=?",
                        (json.dumps(payload, sort_keys=True), bid),
                    )
                for bid in invalidated_batch_ids:
                    self._conn.execute(
                        "UPDATE batch_receipts SET status='unverified', superseded_by=? WHERE batch_id=?",
                        (f"retract:{batch_id}:{tower_id}", bid),
                    )
                for bid, pre_cp, post_cp in rebuilt_timeline:
                    self._conn.execute(
                        "UPDATE batch_inputs SET pre_checkpoint_json=?, post_checkpoint_json=? WHERE batch_id=?",
                        (pre_cp, post_cp, bid),
                    )
                self._conn.execute(
                    "UPDATE vault_checkpoints SET revision=?, rule_version=?, weights_json=?, bias=?, step_count=?, last_batch_id=?, updated_at_ms=?, verification_state=?, verification_reason=? WHERE scope_key=?",
                    (new_rev, rolled.rule_version, json.dumps(list(rolled.weights)), rolled.bias, rolled.step_count, rolled.last_batch_id, now, rolled.verification_state, rolled.verification_reason, scope_key),
                )
                self._conn.execute(
                    "INSERT INTO retraction_log (batch_id, tower_id, reason, restored_from_revision, new_revision, retracted_at_ms, rebuilt_batch_ids, rebuilding_error) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (batch_id, tower_id, reason, current.revision, new_rev, now, json.dumps(list(rebuilt_batch_ids), sort_keys=True), rebuilding_error),
                )
            return RetractionRecord(
                batch_id, tower_id, reason, current.revision, new_rev, now, rolled,
                tuple(rebuilt_batch_ids), rebuilding_error,
            )

    def retract_shard(
        self, batch_id: str, tower_id: str, reason: str = "late_shard_fault", scope_key: str = DEFAULT_SCOPE_KEY
    ) -> RetractionRecord:
        """Legacy shard-only rollback kept for databases without replayable batch inputs."""
        now = _now_ms()
        with self._lock:
            row = self._conn.execute("SELECT * FROM shard_ledger WHERE batch_id=? AND tower_id=?", (batch_id, tower_id)).fetchone()
            if row is None:
                raise KeyError(f"Shard ({batch_id}, {tower_id}) not found in ledger")
            if str(row["status"]) == "retracted":
                raise ValueError(f"Shard ({batch_id}, {tower_id}) was already retracted")
            pre_ckpt = VaultCheckpoint.from_dict(json.loads(str(row["pre_checkpoint_json"])))
            current = self.get_checkpoint(scope_key)
            if current is None:
                raise RuntimeError(f"Checkpoint '{scope_key}' missing during retraction")
            new_rev = current.revision + 1
            rolled = VaultCheckpoint(
                scope_key, new_rev, pre_ckpt.rule_version, pre_ckpt.weights, pre_ckpt.bias,
                pre_ckpt.step_count, f"retract:{batch_id}:{tower_id}", now, "unverified",
                f"no replayable batch inputs for ({batch_id}, {tower_id})",
            )
            with self._conn:
                self._conn.execute("UPDATE shard_ledger SET status='retracted' WHERE batch_id=? AND tower_id=?", (batch_id, tower_id))
                self._conn.execute(
                    "INSERT OR REPLACE INTO retracted_shards (batch_id, tower_id, reason, retracted_at_ms) VALUES (?, ?, ?, ?)",
                    (batch_id, tower_id, reason, now),
                )
                self._conn.execute(
                    "UPDATE vault_checkpoints SET revision=?, rule_version=?, weights_json=?, bias=?, step_count=?, last_batch_id=?, updated_at_ms=?, verification_state=?, verification_reason=? WHERE scope_key=?",
                    (new_rev, rolled.rule_version, json.dumps(list(rolled.weights)), rolled.bias, rolled.step_count, rolled.last_batch_id, now, rolled.verification_state, rolled.verification_reason, scope_key),
                )
                self._conn.execute(
                    "INSERT INTO retraction_log (batch_id, tower_id, reason, restored_from_revision, new_revision, retracted_at_ms, rebuilt_batch_ids, rebuilding_error) VALUES (?, ?, ?, ?, ?, ?, '[]', ?)",
                    (batch_id, tower_id, reason, current.revision, new_rev, now, rolled.verification_reason),
                )
            return RetractionRecord(batch_id, tower_id, reason, current.revision, new_rev, now, rolled, (), rolled.verification_reason)

    def list_recent_batches(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT batch_id, payload_digest, rule_version, revision, committed_at_ms, status, superseded_by FROM batch_receipts ORDER BY revision DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    def list_retractions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT batch_id, tower_id, reason, restored_from_revision, new_revision, retracted_at_ms, rebuilt_batch_ids, rebuilding_error FROM retraction_log ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
        result = []
        for r in rows:
            item = dict(r)
            try:
                item["rebuilt_batch_ids"] = json.loads(str(item.get("rebuilt_batch_ids", "[]")))
            except (ValueError, TypeError):
                item["rebuilt_batch_ids"] = []
            result.append(item)
        return result

    def list_retracted_towers(self, batch_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT tower_id FROM retracted_shards WHERE batch_id=? ORDER BY tower_id ASC", (batch_id,)).fetchall()
        return [str(r["tower_id"]) for r in rows]

    def list_shards(self, batch_id: str | None = None) -> list[ShardLedgerEntry]:
        with self._lock:
            sql = "SELECT * FROM shard_ledger WHERE batch_id=? ORDER BY tower_id ASC" if batch_id else "SELECT * FROM shard_ledger ORDER BY recorded_at_ms DESC, tower_id ASC"
            rows = self._conn.execute(sql, (batch_id,) if batch_id else ()).fetchall()
        return [ShardLedgerEntry(str(r["batch_id"]), str(r["tower_id"]), str(r["status"]), float(r["shard_weight"]), int(r["valid_count"]), int(r["recorded_at_ms"])) for r in rows]

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleVersionRecord:
        return RuleVersionRecord(
            str(row["rule_version"]), {k: float(v) for k, v in json.loads(str(row["feature_means_json"])).items()},
            {k: float(v) for k, v in json.loads(str(row["feature_stds_json"])).items()}, bool(row["is_active"]), int(row["created_at_ms"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> VaultCheckpoint:
        return VaultCheckpoint(
            str(row["scope_key"]), int(row["revision"]), str(row["rule_version"]), tuple(float(v) for v in json.loads(str(row["weights_json"]))),
            float(row["bias"]), int(row["step_count"]), str(row["last_batch_id"]), int(row["updated_at_ms"]),
            str(row["verification_state"]), str(row["verification_reason"]),
        )
