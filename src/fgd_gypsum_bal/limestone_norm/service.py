"""Versioned slurry feature normalizer with sentinel isolation and extreme-scale guards."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ..absorber_feed.contracts import FEATURE_NAMES, SlurryCakeSample
from .contracts import DEFAULT_SENTINELS, NormalizationAudit, NormRuleProfile, ScaledCakeRecord

_FALLBACK_MEANS = {
    "slurry_ph": 5.35, "lg_ratio": 16.5, "vacuum_kpa": 56.0,
    "cloth_speed_mpm": 8.2, "ox_air_nm3h": 19500.0, "so2_inlet_mg": 2650.0,
}
_FALLBACK_STDS = {
    "slurry_ph": 0.28, "lg_ratio": 2.4, "vacuum_kpa": 8.5,
    "cloth_speed_mpm": 1.9, "ox_air_nm3h": 4200.0, "so2_inlet_mg": 920.0,
}


class LimestoneFeatureNormalizer:
    """Scales absorber slurry process variables safely across extreme scales and sentinels."""

    def __init__(
        self,
        sentinels: Sequence[float] = DEFAULT_SENTINELS,
        variance_floor: float = 1e-12,
        relative_var_eps: float = 1e-24,
    ) -> None:
        self.sentinels = tuple(float(s) for s in sentinels)
        self.variance_floor = float(variance_floor)
        self.relative_var_eps = float(relative_var_eps)

    @classmethod
    def default_profile_from_config(cls, config_path: Path | str | None = None) -> NormRuleProfile:
        target = Path(config_path) if config_path else Path(__file__).resolve().parents[3] / "config" / "scrubber_spec.json"
        if not target.is_file():
            return NormRuleProfile("fgd-r1", dict(_FALLBACK_MEANS), dict(_FALLBACK_STDS))
        data = json.loads(target.read_text(encoding="utf-8"))
        stats = data.get("default_feature_stats", {})
        means = {feat: float(stats[feat]["mean"]) for feat in FEATURE_NAMES}
        stds = {feat: float(stats[feat]["std"]) for feat in FEATURE_NAMES}
        sentinels = tuple(float(v) for v in data.get("missing_sentinels", DEFAULT_SENTINELS))
        return NormRuleProfile(
            rule_version=str(data.get("default_rule_version", "fgd-r1")),
            feature_means=means,
            feature_stds=stds,
            sentinels=sentinels,
            variance_floor=float(data.get("variance_floor", 1e-12)),
        )

    def is_sentinel_or_invalid(self, value: float, sentinels: Sequence[float] | None = None) -> bool:
        if not math.isfinite(value):
            return True
        markers = self.sentinels if sentinels is None else sentinels
        return any(math.isclose(value, m, rel_tol=0.0, abs_tol=1e-9) for m in markers)

    def safe_series_stats(
        self,
        values: Sequence[float],
        sentinels: Sequence[float] | None = None,
    ) -> tuple[float, float, bool, int]:
        clean: list[float] = []
        sentinel_count = 0
        for raw in values:
            val = float(raw)
            if self.is_sentinel_or_invalid(val, sentinels):
                sentinel_count += 1
            else:
                clean.append(val)
        if not clean:
            return 0.0, 1.0, True, sentinel_count
        max_abs = max(abs(v) for v in clean)
        if max_abs == 0.0:
            return 0.0, 1.0, True, sentinel_count

        # Common-factor pre-scaling prevents square overflow at 1e120 and underflow at 1e-120
        scaled = [v / max_abs for v in clean]
        n = len(scaled)
        mean_u = math.fsum(scaled) / n
        var_u = math.fsum((u - mean_u) * (u - mean_u) for u in scaled) / n
        mean_val = mean_u * max_abs
        if var_u <= self.relative_var_eps:
            return mean_val, 1.0, True, sentinel_count
        std_val = math.sqrt(var_u) * max_abs
        if std_val == 0.0 or not math.isfinite(std_val):
            return mean_val, 1.0, True, sentinel_count
        return mean_val, std_val, False, sentinel_count

    def safe_vector_norm(self, vector: Sequence[float]) -> float:
        finite_vals = [abs(float(v)) for v in vector if math.isfinite(v)]
        if not finite_vals:
            return 0.0
        peak = max(finite_vals)
        if peak == 0.0:
            return 0.0
        return peak * math.sqrt(math.fsum((v / peak) * (v / peak) for v in finite_vals))

    def safe_zscore(self, value: float, mean: float, std: float, is_zero_var: bool) -> tuple[float, bool]:
        if is_zero_var or std <= 0.0:
            return 0.0, False
        peak = max(abs(value), abs(mean), abs(std))
        if peak == 0.0:
            return 0.0, False
        extreme_guarded = peak >= 1e50 or peak <= 1e-50
        s_s = std / peak
        if s_s == 0.0:
            return 0.0, extreme_guarded
        z = (value / peak - mean / peak) / s_s
        return (z, extreme_guarded) if math.isfinite(z) else (0.0, True)

    def fit_profile(
        self,
        samples: Sequence[SlurryCakeSample],
        rule_version: str,
        valid_mask: Sequence[int] | None = None,
    ) -> NormRuleProfile:
        active = [
            s for idx, s in enumerate(samples)
            if (valid_mask is None or valid_mask[idx] != 0)
            and not s.is_padding and not s.is_empty_zone and s.sample_weight > 0.0
        ]
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        zero_vars: list[str] = []
        for feat in FEATURE_NAMES:
            mean_v, std_v, is_zero, _ = self.safe_series_stats([r.raw_feature_map()[feat] for r in active], self.sentinels)
            means[feat], stds[feat] = mean_v, std_v
            if is_zero:
                zero_vars.append(feat)
        return NormRuleProfile(rule_version, means, stds, self.sentinels, self.variance_floor, tuple(zero_vars))

    def transform_batch(
        self,
        samples: Sequence[SlurryCakeSample],
        profile: NormRuleProfile,
        valid_mask: Sequence[int] | None = None,
    ) -> tuple[tuple[ScaledCakeRecord, ...], NormalizationAudit]:
        sentinel_hits = {feat: 0 for feat in FEATURE_NAMES}
        zero_var_set = set(profile.zero_var_features) | {f for f in FEATURE_NAMES if profile.feature_stds[f] <= 0.0}
        extreme_guards = 0
        scaled_records: list[ScaledCakeRecord] = []
        active_records = 0

        for idx, sample in enumerate(samples):
            bit = 1 if valid_mask is None else int(valid_mask[idx])
            if sample.is_padding or sample.is_empty_zone or sample.sample_weight <= 0.0 or not math.isfinite(sample.cake_moisture_pct):
                bit = 0
            active_records += bit
            raw_map = sample.raw_feature_map()
            feat_vec: list[float] = []
            miss_vec: list[int] = []
            for feat in FEATURE_NAMES:
                raw_val = raw_map[feat]
                if self.is_sentinel_or_invalid(raw_val, profile.sentinels):
                    if bit == 1:
                        sentinel_hits[feat] += 1
                    feat_vec.append(0.0)
                    miss_vec.append(1)
                else:
                    z_val, guarded = self.safe_zscore(
                        raw_val, profile.feature_means[feat], profile.feature_stds[feat], feat in zero_var_set
                    )
                    extreme_guards += int(guarded)
                    feat_vec.append(z_val)
                    miss_vec.append(0)
            scaled_records.append(
                ScaledCakeRecord(
                    sample.sample_id, sample.tower_id, sample.belt_id, sample.cycle_ts_ms,
                    profile.rule_version, tuple(feat_vec), tuple(miss_vec),
                    float(sample.cake_moisture_pct) if bit == 1 else 0.0,
                    float(sample.sample_weight) if bit == 1 else 0.0,
                    bit, sample.foam_alarm, sample.vac_cavitation,
                )
            )
        audit = NormalizationAudit(
            profile.rule_version, len(samples), active_records, sentinel_hits, tuple(sorted(zero_var_set)), extreme_guards
        )
        return tuple(scaled_records), audit
