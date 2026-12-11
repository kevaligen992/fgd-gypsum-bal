"""Data contracts for FGD absorber slurry and vacuum belt cake samples."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "slurry_ph",
    "lg_ratio",
    "vacuum_kpa",
    "cloth_speed_mpm",
    "ox_air_nm3h",
    "so2_inlet_mg",
)
_REQUIRED_SAMPLE_FIELDS = (
    "sample_id", "tower_id", "belt_id", "cycle_ts_ms", "slurry_ph", "lg_ratio",
    "vacuum_kpa", "cloth_speed_mpm", "ox_air_nm3h", "so2_inlet_mg", "cake_moisture_pct",
)


@dataclass(frozen=True)
class SlurryCakeSample:
    """Single vacuum-belt gypsum filter-cake measurement from an absorber tower."""

    sample_id: str
    tower_id: str
    belt_id: str
    cycle_ts_ms: int
    slurry_ph: float
    lg_ratio: float
    vacuum_kpa: float
    cloth_speed_mpm: float
    ox_air_nm3h: float
    so2_inlet_mg: float
    cake_moisture_pct: float
    sample_weight: float = 1.0
    is_padding: bool = False
    is_empty_zone: bool = False
    foam_alarm: bool = False
    vac_cavitation: bool = False

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.tower_id, self.belt_id, int(self.cycle_ts_ms), self.sample_id)

    def raw_feature_map(self) -> dict[str, float]:
        return {
            "slurry_ph": float(self.slurry_ph),
            "lg_ratio": float(self.lg_ratio),
            "vacuum_kpa": float(self.vacuum_kpa),
            "cloth_speed_mpm": float(self.cloth_speed_mpm),
            "ox_air_nm3h": float(self.ox_air_nm3h),
            "so2_inlet_mg": float(self.so2_inlet_mg),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SlurryCakeSample":
        missing = [k for k in _REQUIRED_SAMPLE_FIELDS if k not in payload]
        if missing:
            raise ValueError(f"Missing required cake sample fields: {', '.join(missing)}")
        sample_id = str(payload["sample_id"]).strip()
        tower_id = str(payload["tower_id"]).strip()
        belt_id = str(payload["belt_id"]).strip()
        if not sample_id or not tower_id or not belt_id:
            raise ValueError("sample_id, tower_id, and belt_id must be non-empty strings")
        return cls(
            sample_id=sample_id,
            tower_id=tower_id,
            belt_id=belt_id,
            cycle_ts_ms=int(payload["cycle_ts_ms"]),
            slurry_ph=float(payload["slurry_ph"]),
            lg_ratio=float(payload["lg_ratio"]),
            vacuum_kpa=float(payload["vacuum_kpa"]),
            cloth_speed_mpm=float(payload["cloth_speed_mpm"]),
            ox_air_nm3h=float(payload["ox_air_nm3h"]),
            so2_inlet_mg=float(payload["so2_inlet_mg"]),
            cake_moisture_pct=float(payload["cake_moisture_pct"]),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            is_padding=bool(payload.get("is_padding", False)),
            is_empty_zone=bool(payload.get("is_empty_zone", False)),
            foam_alarm=bool(payload.get("foam_alarm", False)),
            vac_cavitation=bool(payload.get("vac_cavitation", False)),
        )


@dataclass(frozen=True)
class CycleWindowSpec:
    """Half-open filter-cake cycle time window [window_start_ms, window_end_ms)."""

    window_start_ms: int
    window_end_ms: int

    def __post_init__(self) -> None:
        if self.window_end_ms <= self.window_start_ms:
            raise ValueError(f"Invalid cycle window: end ({self.window_end_ms}) <= start ({self.window_start_ms})")

    def contains(self, ts_ms: int) -> bool:
        return self.window_start_ms <= ts_ms < self.window_end_ms


@dataclass(frozen=True)
class MaskedMicroBatch:
    """Single deterministic micro-batch with explicit per-slot validity masks."""

    batch_index: int
    samples: tuple[SlurryCakeSample, ...]
    valid_mask: tuple[int, ...]
    masked_reasons: tuple[str, ...]
    active_count: int
    masked_count: int
    effective_weight: float

    @property
    def is_empty_effective(self) -> bool:
        return self.active_count == 0


@dataclass(frozen=True)
class FeedPartitionPlan:
    """Output of feed ingestion: clipped records, masked micro-batches, and shard map."""

    total_received: int
    in_window_count: int
    clipped_early_count: int
    clipped_late_count: int
    duplicate_id_dropped: int
    active_count: int
    masked_slot_count: int
    micro_batches: tuple[MaskedMicroBatch, ...]
    tower_shards: dict[str, tuple[SlurryCakeSample, ...]]
