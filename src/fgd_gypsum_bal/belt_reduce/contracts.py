"""Data contracts for deterministic multi-tower belt shard reduction."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class ExactMomentState:
    """Exact rational shifted-anchor sufficient statistics for associative shard merging."""

    feature_dim: int
    valid_count: int
    total_weight: Fraction
    anchor_x: tuple[Fraction, ...]
    anchor_y: Fraction
    sum_wx_shift: tuple[Fraction, ...]
    sum_wxx_shift: tuple[Fraction, ...]
    sum_wy_shift: Fraction
    sum_wyy_shift: Fraction
    sum_wxy_shift: tuple[Fraction, ...]

    @classmethod
    def empty(cls, feature_dim: int = 6) -> "ExactMomentState":
        """Construct a zero-weight identity element for shard reduction."""
        z = Fraction(0)
        zeros = tuple(z for _ in range(feature_dim))
        return cls(
            feature_dim=feature_dim,
            valid_count=0,
            total_weight=z,
            anchor_x=zeros,
            anchor_y=z,
            sum_wx_shift=zeros,
            sum_wxx_shift=zeros,
            sum_wy_shift=z,
            sum_wyy_shift=z,
            sum_wxy_shift=zeros,
        )

    @property
    def is_empty(self) -> bool:
        """Return True when no positive-weight active samples are accumulated."""
        return self.valid_count == 0 or self.total_weight <= 0


@dataclass(frozen=True)
class ShardMomentSummary:
    """Reduced summary for a single tower shard or merged shard group."""

    shard_id: str
    rule_version: str
    valid_count: int
    total_weight: float
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    moisture_mean: float
    moisture_variance: float
    feature_moisture_cov: tuple[float, ...]
    exact_state: ExactMomentState
    digest: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize public summary fields to JSON-compatible dictionary."""
        return {
            "shard_id": self.shard_id,
            "rule_version": self.rule_version,
            "valid_count": self.valid_count,
            "total_weight": self.total_weight,
            "feature_means": list(self.feature_means),
            "feature_variances": list(self.feature_variances),
            "moisture_mean": self.moisture_mean,
            "moisture_variance": self.moisture_variance,
            "feature_moisture_cov": list(self.feature_moisture_cov),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class AlignedBeltAggregate:
    """Global aligned multi-tower reduction output along with per-tower shard summaries."""

    rule_version: str
    merged_summary: ShardMomentSummary
    tower_summaries: dict[str, ShardMomentSummary]
    skipped_empty_shards: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize global aggregate and per-tower breakdown."""
        return {
            "rule_version": self.rule_version,
            "merged_summary": self.merged_summary.to_dict(),
            "tower_summaries": {k: v.to_dict() for k, v in sorted(self.tower_summaries.items())},
            "skipped_empty_shards": self.skipped_empty_shards,
        }
