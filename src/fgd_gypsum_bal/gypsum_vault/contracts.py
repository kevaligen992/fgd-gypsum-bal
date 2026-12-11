"""Contracts and error definitions for the gypsum vault persistence layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write encounters a stale optimistic revision."""

    def __init__(self, scope_key: str, expected: int, actual: int) -> None:
        self.scope_key, self.expected, self.actual = scope_key, expected, actual
        super().__init__(f"Optimistic lock conflict on '{scope_key}': expected revision {expected}, actual {actual}")


class BatchConflictError(ValueError):
    """Raised when an existing batch_id is replayed with a mismatched payload digest."""

    def __init__(self, batch_id: str, existing_digest: str, incoming_digest: str) -> None:
        self.batch_id, self.existing_digest, self.incoming_digest = batch_id, existing_digest, incoming_digest
        super().__init__(f"Batch '{batch_id}' digest mismatch: existing={existing_digest[:12]}, incoming={incoming_digest[:12]}")


@dataclass(frozen=True)
class RuleVersionRecord:
    """Persisted feature scaling rule version metadata."""

    rule_version: str
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    is_active: bool
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VaultCheckpoint:
    """Versioned ridge parameter checkpoint stored with optimistic locking."""

    scope_key: str
    revision: int
    rule_version: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    last_batch_id: str
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["weights"] = list(self.weights)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VaultCheckpoint":
        return cls(
            str(data["scope_key"]), int(data["revision"]), str(data["rule_version"]),
            tuple(float(v) for v in data["weights"]), float(data["bias"]),
            int(data["step_count"]), str(data.get("last_batch_id", "")), int(data.get("updated_at_ms", 0)),
        )


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotent commit receipt for an aligned gypsum moisture batch."""

    batch_id: str
    payload_digest: str
    rule_version: str
    revision: int
    idempotent_replay: bool
    response_payload: dict[str, Any]
    committed_at_ms: int


@dataclass(frozen=True)
class ShardLedgerEntry:
    """Audit entry linking a tower shard inside a batch to pre/post checkpoints."""

    batch_id: str
    tower_id: str
    status: str
    shard_weight: float
    valid_count: int
    recorded_at_ms: int


@dataclass(frozen=True)
class RetractionRecord:
    """Audit record emitted when a late or faulty absorber shard is retracted."""

    batch_id: str
    tower_id: str
    reason: str
    restored_from_revision: int
    new_revision: int
    retracted_at_ms: int
    checkpoint: VaultCheckpoint

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["checkpoint"] = self.checkpoint.to_dict()
        return d
