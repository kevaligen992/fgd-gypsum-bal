"""Data contracts for versioned slurry feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..absorber_feed.contracts import FEATURE_NAMES

DEFAULT_SENTINELS: tuple[float, ...] = (-999.0, -9999.0, 9999.0, 99999.0)


@dataclass(frozen=True)
class NormRuleProfile:
    """Immutable versioned scaling profile for the six FGD process features."""

    rule_version: str
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    sentinels: tuple[float, ...] = DEFAULT_SENTINELS
    variance_floor: float = 1e-12
    zero_var_features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.rule_version.strip():
            raise ValueError("rule_version must be non-empty")
        for feat in FEATURE_NAMES:
            if feat not in self.feature_means or feat not in self.feature_stds:
                raise ValueError(f"NormRuleProfile missing statistics for feature '{feat}'")
            if self.feature_stds[feat] < 0.0:
                raise ValueError(f"Standard deviation for '{feat}' cannot be negative")

    def to_dict(self) -> dict[str, Any]:
        """Serialize rule profile to a JSON-compatible dictionary."""
        return {
            "rule_version": self.rule_version,
            "feature_means": dict(self.feature_means),
            "feature_stds": dict(self.feature_stds),
            "sentinels": list(self.sentinels),
            "variance_floor": self.variance_floor,
            "zero_var_features": list(self.zero_var_features),
        }


@dataclass(frozen=True)
class ScaledCakeRecord:
    """Normalized filter-cake observation tagged with rule version and missing masks."""

    sample_id: str
    tower_id: str
    belt_id: str
    cycle_ts_ms: int
    rule_version: str
    scaled_features: tuple[float, ...]
    missing_flags: tuple[int, ...]
    cake_moisture_pct: float
    base_weight: float
    valid_bit: int
    foam_alarm: bool = False
    vac_cavitation: bool = False

    def canonical_key(self) -> tuple[str, str, int, str]:
        """Return canonical ordering key matching the raw cake sample."""
        return (self.tower_id, self.belt_id, int(self.cycle_ts_ms), self.sample_id)

    @property
    def missing_count(self) -> int:
        """Count how many process features were isolated as sentinel or non-finite."""
        return sum(self.missing_flags)


@dataclass(frozen=True)
class NormalizationAudit:
    """Summary of sentinel isolations, zero-variance guards, and scale protections."""

    rule_version: str
    total_records: int
    active_records: int
    sentinel_hits_by_feature: dict[str, int]
    zero_variance_features: tuple[str, ...]
    extreme_scale_guards: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalization audit summary."""
        return {
            "rule_version": self.rule_version,
            "total_records": self.total_records,
            "active_records": self.active_records,
            "sentinel_hits_by_feature": dict(self.sentinel_hits_by_feature),
            "zero_variance_features": list(self.zero_variance_features),
            "extreme_scale_guards": self.extreme_scale_guards,
        }
