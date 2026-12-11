"""Data contracts for absorber tower outlier veto and physical bound arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TowerVetoConfig:
    """Physical operating limits and attenuation factors for absorber tower veto."""

    physical_bounds: dict[str, tuple[float, float]]
    foam_weight_factor: float = 0.15
    cavitation_weight_factor: float = 0.10
    dual_fault_weight_factor: float = 0.0
    soft_moisture_weight_factor: float = 0.25
    shard_fault_ratio_isolate: float = 0.50
    shard_isolation_factor: float = 0.05
    soft_moisture_high_pct: float = 18.5
    soft_moisture_low_pct: float = 5.0
    high_sulfur_min_so2_mg: float = 3500.0
    high_sulfur_min_ox_air_nm3h: float = 24000.0
    high_sulfur_min_lg_ratio: float = 15.0
    high_sulfur_max_moisture_pct: float = 16.5
    high_sulfur_preserved_factor: float = 1.0


@dataclass(frozen=True)
class VetoedCakeWeight:
    """Per-sample effective weight verdict produced by ScrubberVetoGuard."""

    sample_id: str
    tower_id: str
    original_weight: float
    attenuation_factor: float
    effective_weight: float
    verdict: str
    regime: str
    is_isolated: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample weight verdict for diagnostics."""
        return {
            "sample_id": self.sample_id,
            "tower_id": self.tower_id,
            "original_weight": self.original_weight,
            "attenuation_factor": self.attenuation_factor,
            "effective_weight": self.effective_weight,
            "verdict": self.verdict,
            "regime": self.regime,
            "is_isolated": self.is_isolated,
        }


@dataclass(frozen=True)
class ShardQualityVerdict:
    """Tower-level shard quality diagnosis and isolation flag."""

    tower_id: str
    total_active: int
    fault_count: int
    physical_breach_count: int
    high_sulfur_preserved_count: int
    fault_ratio: float
    shard_isolated: bool
    retained_weight_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize shard quality verdict to JSON-compatible dict."""
        return {
            "tower_id": self.tower_id,
            "total_active": self.total_active,
            "fault_count": self.fault_count,
            "physical_breach_count": self.physical_breach_count,
            "high_sulfur_preserved_count": self.high_sulfur_preserved_count,
            "fault_ratio": round(self.fault_ratio, 6),
            "shard_isolated": self.shard_isolated,
            "retained_weight_ratio": round(self.retained_weight_ratio, 6),
        }


@dataclass(frozen=True)
class VetoSummary:
    """Aggregated veto audit across all towers in a batch."""

    total_evaluated: int
    isolated_samples: int
    attenuated_samples: int
    high_sulfur_preserved: int
    isolated_towers: tuple[str, ...]
    shard_verdicts: dict[str, ShardQualityVerdict]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full veto summary to JSON-compatible dict."""
        return {
            "total_evaluated": self.total_evaluated,
            "isolated_samples": self.isolated_samples,
            "attenuated_samples": self.attenuated_samples,
            "high_sulfur_preserved": self.high_sulfur_preserved,
            "isolated_towers": list(self.isolated_towers),
            "shard_verdicts": {k: v.to_dict() for k, v in sorted(self.shard_verdicts.items())},
        }
