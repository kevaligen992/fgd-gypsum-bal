"""Deterministic shard reducer guaranteeing five-mode numerical equivalence."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Mapping, Sequence

from ..limestone_norm.contracts import ScaledCakeRecord
from ..scrubber_veto.contracts import VetoedCakeWeight
from .contracts import AlignedBeltAggregate, ExactMomentState, ShardMomentSummary


def _to_exact(value: float) -> Fraction:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value cannot enter exact reduction: {value}")
    return Fraction(value)


class BeltShardReducer:
    """Reduces scaled cake records across absorber towers via exact rational shifted moments."""

    def __init__(self, feature_dim: int = 6) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.feature_dim = int(feature_dim)

    def merge_exact_states(self, left: ExactMomentState, right: ExactMomentState) -> ExactMomentState:
        if left.feature_dim != right.feature_dim:
            raise ValueError("Cannot merge moment states with differing feature dimensions")
        if left.is_empty:
            return right
        if right.is_empty:
            return left

        dim = left.feature_dim
        w_r = right.total_weight
        w_tot = left.total_weight + w_r
        ax, ay = left.anchor_x, left.anchor_y
        dy = right.anchor_y - ay

        sum_wy_r = right.sum_wy_shift + w_r * dy
        sum_wyy_r = right.sum_wyy_shift + 2 * dy * right.sum_wy_shift + w_r * dy * dy

        sum_wx_out: list[Fraction] = []
        sum_wxx_out: list[Fraction] = []
        sum_wxy_out: list[Fraction] = []
        for k in range(dim):
            dx = right.anchor_x[k] - ax[k]
            sx_r, sxx_r, sxy_r = right.sum_wx_shift[k], right.sum_wxx_shift[k], right.sum_wxy_shift[k]
            sum_wx_out.append(left.sum_wx_shift[k] + sx_r + w_r * dx)
            sum_wxx_out.append(left.sum_wxx_shift[k] + sxx_r + 2 * dx * sx_r + w_r * dx * dx)
            sum_wxy_out.append(left.sum_wxy_shift[k] + sxy_r + dy * sx_r + dx * right.sum_wy_shift + w_r * dx * dy)

        return ExactMomentState(
            dim, left.valid_count + right.valid_count, w_tot, ax, ay,
            tuple(sum_wx_out), tuple(sum_wxx_out), left.sum_wy_shift + sum_wy_r,
            left.sum_wyy_shift + sum_wyy_r, tuple(sum_wxy_out),
        )

    def summarize_state(self, state: ExactMomentState, shard_id: str, rule_version: str) -> ShardMomentSummary:
        dim = state.feature_dim
        if state.is_empty:
            zeros = tuple(0.0 for _ in range(dim))
            digest = hashlib.sha256(f"empty|{rule_version}|{dim}".encode("utf-8")).hexdigest()[:16]
            return ShardMomentSummary(shard_id, rule_version, 0, 0.0, zeros, zeros, 0.0, 0.0, zeros, state, digest)

        w = state.total_weight
        sy = state.sum_wy_shift
        y_mean_q = state.anchor_y + sy / w
        y_m2_q = state.sum_wyy_shift - (sy * sy) / w
        y_var_q = y_m2_q / w if y_m2_q > 0 else Fraction(0)

        means_q: list[Fraction] = []
        vars_q: list[Fraction] = []
        covs_q: list[Fraction] = []
        for k in range(dim):
            sx = state.sum_wx_shift[k]
            xm2_q = state.sum_wxx_shift[k] - (sx * sx) / w
            means_q.append(state.anchor_x[k] + sx / w)
            vars_q.append(xm2_q / w if xm2_q > 0 else Fraction(0))
            covs_q.append((state.sum_wxy_shift[k] - (sx * sy) / w) / w)

        parts = [rule_version, str(state.valid_count), f"{w.numerator}/{w.denominator}",
                 f"{y_mean_q.numerator}/{y_mean_q.denominator}", f"{y_var_q.numerator}/{y_var_q.denominator}"]
        for k in range(dim):
            parts.extend([
                f"{means_q[k].numerator}/{means_q[k].denominator}",
                f"{vars_q[k].numerator}/{vars_q[k].denominator}",
                f"{covs_q[k].numerator}/{covs_q[k].denominator}",
            ])
        digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
        return ShardMomentSummary(
            shard_id, rule_version, state.valid_count, float(w),
            tuple(float(v) for v in means_q), tuple(float(v) for v in vars_q),
            float(y_mean_q), float(y_var_q), tuple(float(v) for v in covs_q), state, digest,
        )

    def reduce_records(
        self,
        records: Sequence[ScaledCakeRecord],
        rule_version: str,
        shard_id: str = "global",
        veto_weights: Mapping[str, VetoedCakeWeight] | None = None,
    ) -> ShardMomentSummary:
        active_items: list[tuple[ScaledCakeRecord, Fraction]] = []
        for rec in sorted(records, key=lambda r: r.canonical_key()):
            if rec.valid_bit == 0:
                continue
            if rec.rule_version != rule_version:
                raise ValueError(f"Rule version mismatch: expected '{rule_version}', got '{rec.rule_version}'")
            if len(rec.scaled_features) != self.feature_dim:
                raise ValueError(f"Feature dimension mismatch: expected {self.feature_dim}, got {len(rec.scaled_features)}")
            eff_w = veto_weights[rec.sample_id].effective_weight if (veto_weights and rec.sample_id in veto_weights) else rec.base_weight
            if math.isfinite(eff_w) and eff_w > 0.0:
                active_items.append((rec, _to_exact(eff_w)))

        if not active_items:
            return self.summarize_state(ExactMomentState.empty(self.feature_dim), shard_id, rule_version)

        first_rec = active_items[0][0]
        anchor_x = tuple(_to_exact(v) for v in first_rec.scaled_features)
        anchor_y = _to_exact(first_rec.cake_moisture_pct)
        z = Fraction(0)
        total_w = sum_wy = sum_wyy = z
        sum_wx, sum_wxx, sum_wxy = [z] * self.feature_dim, [z] * self.feature_dim, [z] * self.feature_dim

        for rec, w_q in active_items:
            dy = _to_exact(rec.cake_moisture_pct) - anchor_y
            total_w += w_q
            sum_wy += w_q * dy
            sum_wyy += w_q * dy * dy
            for k in range(self.feature_dim):
                dx = _to_exact(rec.scaled_features[k]) - anchor_x[k]
                sum_wx[k] += w_q * dx
                sum_wxx[k] += w_q * dx * dx
                sum_wxy[k] += w_q * dx * dy

        state = ExactMomentState(
            self.feature_dim, len(active_items), total_w, anchor_x, anchor_y,
            tuple(sum_wx), tuple(sum_wxx), sum_wy, sum_wyy, tuple(sum_wxy),
        )
        return self.summarize_state(state, shard_id=shard_id, rule_version=rule_version)

    def merge_summaries(
        self,
        summaries: Sequence[ShardMomentSummary],
        rule_version: str,
        merged_id: str = "global",
    ) -> ShardMomentSummary:
        acc = ExactMomentState.empty(self.feature_dim)
        for item in summaries:
            if item.rule_version != rule_version:
                raise ValueError(f"Cannot merge across rule versions: '{rule_version}' vs '{item.rule_version}'")
            acc = self.merge_exact_states(acc, item.exact_state)
        return self.summarize_state(acc, shard_id=merged_id, rule_version=rule_version)

    def reduce_by_tower(
        self,
        records: Sequence[ScaledCakeRecord],
        rule_version: str,
        veto_weights: Mapping[str, VetoedCakeWeight] | None = None,
    ) -> AlignedBeltAggregate:
        grouped: dict[str, list[ScaledCakeRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.tower_id, []).append(rec)
        tower_summaries: dict[str, ShardMomentSummary] = {}
        skipped_empty = 0
        for tower_id in sorted(grouped):
            summary = self.reduce_records(grouped[tower_id], rule_version, shard_id=tower_id, veto_weights=veto_weights)
            skipped_empty += int(summary.valid_count == 0)
            tower_summaries[tower_id] = summary
        merged = self.merge_summaries(list(tower_summaries.values()), rule_version, merged_id="global")
        return AlignedBeltAggregate(rule_version, merged, tower_summaries, skipped_empty)

    def exact_scalar_mean_variance(
        self,
        values: Sequence[float],
        weights: Sequence[float] | None = None,
    ) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        w_list = [1.0] * len(values) if weights is None else list(weights)
        if len(w_list) != len(values):
            raise ValueError("values and weights must have equal length")
        pairs = [(_to_exact(v), _to_exact(w)) for v, w in zip(values, w_list) if w > 0.0]
        if not pairs:
            return 0.0, 0.0
        anchor = pairs[0][0]
        total_w = s1 = s2 = Fraction(0)
        for x_q, w_q in pairs:
            d = x_q - anchor
            total_w += w_q
            s1 += w_q * d
            s2 += w_q * d * d
        mean_q = anchor + s1 / total_w
        var_q = (s2 - (s1 * s1) / total_w) / total_w
        return float(mean_q), float(var_q if var_q > 0 else Fraction(0))
