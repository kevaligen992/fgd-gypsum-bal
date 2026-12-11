"""Version-locked exact micro-batch gradient accumulator for gypsum moisture ridge regression."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Mapping, Sequence

from ..belt_reduce.contracts import ShardMomentSummary
from ..limestone_norm.contracts import ScaledCakeRecord
from .contracts import MicroBatchGradStep, RidgeHyperParams, RidgeModelState, VersionSwitchEvent


def _safe_l2_norm(values: Sequence[float]) -> float:
    finite = [abs(float(v)) for v in values if math.isfinite(v)]
    if not finite:
        return 0.0
    peak = max(finite)
    if peak == 0.0:
        return 0.0
    return peak * math.sqrt(math.fsum((v / peak) * (v / peak) for v in finite))


class DewaterRidgeAccumulator:
    """Accumulates weighted ridge gradients across micro-batches with strict rule-version isolation."""

    def __init__(
        self,
        rule_version: str = "fgd-r1",
        feature_dim: int = 6,
        hyper: RidgeHyperParams | None = None,
        initial_weights: Sequence[float] | None = None,
        initial_bias: float | None = None,
        step_count: int = 0,
    ) -> None:
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self.feature_dim = int(feature_dim)
        self.hyper = hyper if hyper is not None else RidgeHyperParams()
        self._rule_version = str(rule_version)
        if initial_weights is not None:
            if len(initial_weights) != self.feature_dim:
                raise ValueError(f"initial_weights length must equal {self.feature_dim}")
            self._weights = [float(w) for w in initial_weights]
        else:
            self._weights = [0.0] * self.feature_dim
        self._bias = float(self.hyper.initial_bias if initial_bias is None else initial_bias)
        self._step_count = int(step_count)
        self._buf_grad_w: list[Fraction] = [Fraction(0)] * self.feature_dim
        self._buf_grad_b: Fraction = Fraction(0)
        self._buf_weight: Fraction = Fraction(0)
        self._buf_count: int = 0
        self._switch_events: list[VersionSwitchEvent] = []

    @property
    def rule_version(self) -> str:
        return self._rule_version

    @property
    def switch_events(self) -> tuple[VersionSwitchEvent, ...]:
        return tuple(self._switch_events)

    def snapshot(self) -> RidgeModelState:
        return RidgeModelState(
            self._rule_version, tuple(self._weights), self._bias,
            self._step_count, self._buf_count, float(self._buf_weight),
        )

    def load_state(self, rule_version: str, weights: Sequence[float], bias: float, step_count: int) -> None:
        if len(weights) != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} weights, received {len(weights)}")
        self._rule_version = str(rule_version)
        self._weights = [float(w) for w in weights]
        self._bias = float(bias)
        self._step_count = int(step_count)
        self.clear_buffers()

    def clear_buffers(self) -> None:
        self._buf_grad_w = [Fraction(0)] * self.feature_dim
        self._buf_grad_b = Fraction(0)
        self._buf_weight = Fraction(0)
        self._buf_count = 0

    def ensure_rule_version(self, target_version: str, reset_bias: float | None = None) -> VersionSwitchEvent | None:
        if target_version == self._rule_version:
            return None
        event = VersionSwitchEvent(
            self._rule_version, target_version, self._buf_count, float(self._buf_weight), self._step_count
        )
        self._switch_events.append(event)
        self._rule_version = target_version
        self._weights = [0.0] * self.feature_dim
        self._bias = float(self.hyper.initial_bias if reset_bias is None else reset_bias)
        self._step_count = 0
        self.clear_buffers()
        return event

    def predict_moisture(self, scaled_features: Sequence[float]) -> float:
        if len(scaled_features) != self.feature_dim:
            raise ValueError(f"Expected {self.feature_dim} features, got {len(scaled_features)}")
        return math.fsum([self._bias] + [w * float(x) for w, x in zip(self._weights, scaled_features)])

    def accumulate_micro_batch(
        self,
        records: Sequence[ScaledCakeRecord],
        effective_weights: Mapping[str, float] | None = None,
        allow_version_switch: bool = True,
    ) -> VersionSwitchEvent | None:
        if not records:
            return None
        versions = {rec.rule_version for rec in records}
        if len(versions) > 1:
            raise ValueError(f"Mixed rule versions inside single micro-batch: {sorted(versions)}")
        batch_version = next(iter(versions))

        switch_event: VersionSwitchEvent | None = None
        if batch_version != self._rule_version:
            if not allow_version_switch:
                raise ValueError(f"Rule version lock violation: {self._rule_version} vs {batch_version}")
            switch_event = self.ensure_rule_version(batch_version)

        w_q_params = [Fraction(w) for w in self._weights]
        b_q = Fraction(self._bias)
        for rec in sorted(records, key=lambda r: r.canonical_key()):
            if rec.valid_bit == 0:
                continue
            if len(rec.scaled_features) != self.feature_dim:
                raise ValueError(f"Expected {self.feature_dim} features, got {len(rec.scaled_features)}")
            eff_w = float(effective_weights[rec.sample_id]) if (effective_weights and rec.sample_id in effective_weights) else rec.base_weight
            if not math.isfinite(eff_w) or eff_w <= 0.0:
                continue
            weight_q = Fraction(eff_w)
            x_q = [Fraction(float(v)) for v in rec.scaled_features]
            pred_q = b_q
            for k in range(self.feature_dim):
                pred_q += w_q_params[k] * x_q[k]
            err_q = pred_q - Fraction(float(rec.cake_moisture_pct))
            for k in range(self.feature_dim):
                self._buf_grad_w[k] += weight_q * err_q * x_q[k]
            self._buf_grad_b += weight_q * err_q
            self._buf_weight += weight_q
            self._buf_count += 1
        return switch_event

    def clip_gradient_vector(
        self, grad_weights: Sequence[float], grad_bias: float
    ) -> tuple[tuple[float, ...], float, float, float, bool]:
        combined = [float(g) for g in grad_weights] + [float(grad_bias)]
        raw_norm = _safe_l2_norm(combined)
        max_norm = self.hyper.max_grad_norm
        if raw_norm == 0.0 or raw_norm <= max_norm:
            return tuple(combined[:-1]), combined[-1], raw_norm, raw_norm, False
        scale = max_norm / raw_norm
        clipped = [v * scale for v in combined]
        return tuple(clipped[:-1]), clipped[-1], raw_norm, _safe_l2_norm(clipped), True

    def apply_step(self, summary_guard: ShardMomentSummary | None = None) -> MicroBatchGradStep:
        if summary_guard is not None and summary_guard.rule_version != self._rule_version:
            raise ValueError(f"Summary rule_version '{summary_guard.rule_version}' mismatches '{self._rule_version}'")
        if self._buf_count == 0 or self._buf_weight <= 0:
            zeros = tuple(0.0 for _ in range(self.feature_dim))
            return MicroBatchGradStep(self._rule_version, False, 0, 0.0, 0.0, 0.0, False, zeros, 0.0, self.snapshot())

        w_tot = self._buf_weight
        lam_q = Fraction(self.hyper.l2_lambda)
        raw_gw = [float((self._buf_grad_w[k] / w_tot) + lam_q * Fraction(self._weights[k])) for k in range(self.feature_dim)]
        raw_gb = float(self._buf_grad_b / w_tot)
        clipped_gw, clipped_gb, raw_norm, clipped_norm, was_clipped = self.clip_gradient_vector(raw_gw, raw_gb)

        lr = self.hyper.learning_rate
        for k in range(self.feature_dim):
            self._weights[k] -= lr * clipped_gw[k]
        self._bias -= lr * clipped_gb
        self._step_count += 1
        used_samples, used_weight = self._buf_count, float(w_tot)
        self.clear_buffers()
        return MicroBatchGradStep(
            self._rule_version, True, used_samples, used_weight, raw_norm, clipped_norm,
            was_clipped, clipped_gw, clipped_gb, self.snapshot(),
        )
