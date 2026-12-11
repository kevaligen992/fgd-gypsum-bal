"""Absorber tower foaming/cavitation veto guard and high-sulfur long-tail preservation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ..absorber_feed.contracts import SlurryCakeSample
from .contracts import ShardQualityVerdict, TowerVetoConfig, VetoedCakeWeight, VetoSummary

_KNOWN_SENTINELS = (-999.0, -9999.0, 9999.0, 99999.0)
_DEFAULT_BOUNDS = {
    "slurry_ph": (2.0, 9.0), "lg_ratio": (4.0, 40.0), "vacuum_kpa": (5.0, 98.0),
    "cloth_speed_mpm": (0.5, 25.0), "ox_air_nm3h": (2000.0, 65000.0),
    "so2_inlet_mg": (100.0, 12000.0), "cake_moisture_pct": (3.5, 32.0),
}


class ScrubberVetoGuard:
    """Arbitrates physical bounds, isolates foaming/cavitating shards, preserves high-sulfur long tail."""

    def __init__(self, config: TowerVetoConfig | None = None) -> None:
        self.config = config if config is not None else TowerVetoConfig(physical_bounds=dict(_DEFAULT_BOUNDS))

    @classmethod
    def from_config(cls, config_path: Path | str | None = None) -> "ScrubberVetoGuard":
        target = Path(config_path) if config_path else Path(__file__).resolve().parents[3] / "config" / "belt_limits.json"
        if not target.is_file():
            return cls()
        raw = json.loads(target.read_text(encoding="utf-8"))
        bounds = {k: (float(p[0]), float(p[1])) for k, p in raw.get("physical_bounds", {}).items()}
        veto = raw.get("outlier_veto", {})
        hs = raw.get("high_sulfur_long_tail", {})
        return cls(
            TowerVetoConfig(
                physical_bounds=bounds or dict(_DEFAULT_BOUNDS),
                foam_weight_factor=float(veto.get("foam_weight_factor", 0.15)),
                cavitation_weight_factor=float(veto.get("cavitation_weight_factor", 0.10)),
                dual_fault_weight_factor=float(veto.get("dual_fault_weight_factor", 0.0)),
                shard_fault_ratio_isolate=float(veto.get("shard_fault_ratio_isolate", 0.50)),
                soft_moisture_high_pct=float(veto.get("soft_moisture_high_pct", 18.5)),
                soft_moisture_low_pct=float(veto.get("soft_moisture_low_pct", 5.0)),
                high_sulfur_min_so2_mg=float(hs.get("min_so2_inlet_mg", 3500.0)),
                high_sulfur_min_ox_air_nm3h=float(hs.get("min_ox_air_nm3h", 24000.0)),
                high_sulfur_min_lg_ratio=float(hs.get("min_lg_ratio", 15.0)),
                high_sulfur_max_moisture_pct=float(hs.get("max_moisture_pct", 16.5)),
                high_sulfur_preserved_factor=float(hs.get("preserved_weight_factor", 1.0)),
            )
        )

    @staticmethod
    def _is_missing_sentinel(val: float) -> bool:
        return (not math.isfinite(val)) or any(math.isclose(val, s, rel_tol=0.0, abs_tol=1e-9) for s in _KNOWN_SENTINELS)

    def check_physical_bounds(self, sample: SlurryCakeSample) -> str | None:
        m_lo, m_hi = self.config.physical_bounds.get("cake_moisture_pct", (3.5, 32.0))
        if not math.isfinite(sample.cake_moisture_pct) or not (m_lo <= sample.cake_moisture_pct <= m_hi):
            return "cake_moisture_pct"
        raw_map = sample.raw_feature_map()
        for feat, (lo, hi) in self.config.physical_bounds.items():
            if feat == "cake_moisture_pct" or feat not in raw_map:
                continue
            val = raw_map[feat]
            if not self._is_missing_sentinel(val) and not (lo <= val <= hi):
                return feat
        return None

    def is_high_sulfur_long_tail(self, sample: SlurryCakeSample) -> bool:
        if sample.foam_alarm or sample.vac_cavitation:
            return False
        if any(self._is_missing_sentinel(v) for v in (sample.so2_inlet_mg, sample.ox_air_nm3h, sample.lg_ratio)):
            return False
        return (
            sample.so2_inlet_mg >= self.config.high_sulfur_min_so2_mg
            and sample.ox_air_nm3h >= self.config.high_sulfur_min_ox_air_nm3h
            and sample.lg_ratio >= self.config.high_sulfur_min_lg_ratio
            and self.config.soft_moisture_low_pct <= sample.cake_moisture_pct <= self.config.high_sulfur_max_moisture_pct
        )

    def _verdict(
        self, sample: SlurryCakeSample, orig_w: float, factor: float, verdict: str, regime: str, isolated: bool
    ) -> VetoedCakeWeight:
        return VetoedCakeWeight(sample.sample_id, sample.tower_id, orig_w, factor, orig_w * factor, verdict, regime, isolated)

    def decide_sample_weight(self, sample: SlurryCakeSample) -> VetoedCakeWeight:
        if sample.is_padding or sample.is_empty_zone or sample.sample_weight <= 0.0:
            return self._verdict(sample, 0.0, 0.0, "masked_slot", "inactive", True)
        orig_w = float(sample.sample_weight)
        breach = self.check_physical_bounds(sample)
        if breach is not None:
            return self._verdict(sample, orig_w, 0.0, f"physical_bound_veto:{breach}", "physical_breach", True)
        if sample.foam_alarm and sample.vac_cavitation:
            f = self.config.dual_fault_weight_factor
            return self._verdict(sample, orig_w, f, "dual_fault_isolated", "tower_fault", f == 0.0)
        if sample.foam_alarm:
            return self._verdict(sample, orig_w, self.config.foam_weight_factor, "foam_overflow_attenuated", "tower_fault", False)
        if sample.vac_cavitation:
            return self._verdict(sample, orig_w, self.config.cavitation_weight_factor, "vacuum_cavitation_attenuated", "tower_fault", False)
        if self.is_high_sulfur_long_tail(sample):
            return self._verdict(sample, orig_w, self.config.high_sulfur_preserved_factor, "high_sulfur_preserved", "high_sulfur_long_tail", False)
        if sample.cake_moisture_pct > self.config.soft_moisture_high_pct or sample.cake_moisture_pct < self.config.soft_moisture_low_pct:
            return self._verdict(sample, orig_w, self.config.soft_moisture_weight_factor, "soft_moisture_attenuated", "moisture_excursion", False)
        return self._verdict(sample, orig_w, 1.0, "nominal_accepted", "nominal", False)

    def evaluate_batch(
        self,
        samples: Sequence[SlurryCakeSample],
        apply_shard_isolation: bool = True,
    ) -> tuple[dict[str, VetoedCakeWeight], VetoSummary]:
        local_verdicts = [self.decide_sample_weight(s) for s in samples]
        by_tower: dict[str, list[VetoedCakeWeight]] = {}
        for v in local_verdicts:
            if v.verdict != "masked_slot":
                by_tower.setdefault(v.tower_id, []).append(v)

        shard_verdicts: dict[str, ShardQualityVerdict] = {}
        isolated_towers: list[str] = []
        for tower_id, items in sorted(by_tower.items()):
            total = len(items)
            fault_cnt = sum(1 for item in items if item.regime in {"tower_fault", "physical_breach"})
            breach_cnt = sum(1 for item in items if item.regime == "physical_breach")
            hs_cnt = sum(1 for item in items if item.regime == "high_sulfur_long_tail")
            fault_ratio = fault_cnt / total if total > 0 else 0.0
            should_iso = apply_shard_isolation and total >= 2 and fault_ratio >= self.config.shard_fault_ratio_isolate
            if should_iso:
                isolated_towers.append(tower_id)
            orig_sum = sum(i.original_weight for i in items)
            eff_sum = sum(i.effective_weight * (self.config.shard_isolation_factor if should_iso else 1.0) for i in items)
            shard_verdicts[tower_id] = ShardQualityVerdict(
                tower_id, total, fault_cnt, breach_cnt, hs_cnt, fault_ratio, should_iso, (eff_sum / orig_sum) if orig_sum > 0 else 0.0
            )

        isolated_set = set(isolated_towers)
        final_map: dict[str, VetoedCakeWeight] = {}
        isolated_samples = attenuated_samples = hs_preserved = 0
        for item in local_verdicts:
            if item.tower_id in isolated_set and item.verdict != "masked_slot" and item.effective_weight > 0.0:
                nf = item.attenuation_factor * self.config.shard_isolation_factor
                updated = VetoedCakeWeight(
                    item.sample_id, item.tower_id, item.original_weight, nf, item.original_weight * nf,
                    f"shard_isolated:{item.verdict}", item.regime, True,
                )
            else:
                updated = item
            final_map[updated.sample_id] = updated
            if updated.verdict != "masked_slot":
                if updated.is_isolated:
                    isolated_samples += 1
                elif updated.attenuation_factor < 1.0:
                    attenuated_samples += 1
                if updated.regime == "high_sulfur_long_tail":
                    hs_preserved += 1

        summary = VetoSummary(
            sum(v.total_active for v in shard_verdicts.values()),
            isolated_samples, attenuated_samples, hs_preserved, tuple(isolated_towers), shard_verdicts,
        )
        return final_map, summary
