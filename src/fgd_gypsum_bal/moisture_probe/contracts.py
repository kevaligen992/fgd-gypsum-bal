"""Data contracts for moisture residual reconciliation, five-mode parity, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualReconReport:
    """Pre-step versus post-step weighted moisture residual reconciliation."""

    active_count: int
    total_weight: float
    pre_weighted_mae: float
    post_weighted_mae: float
    pre_weighted_rmse: float
    post_weighted_rmse: float
    pre_weighted_bias: float
    post_weighted_bias: float
    max_abs_post_residual: float
    mae_improvement: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count,
            "total_weight": round(self.total_weight, 6),
            "pre_weighted_mae": round(self.pre_weighted_mae, 6),
            "post_weighted_mae": round(self.post_weighted_mae, 6),
            "pre_weighted_rmse": round(self.pre_weighted_rmse, 6),
            "post_weighted_rmse": round(self.post_weighted_rmse, 6),
            "pre_weighted_bias": round(self.pre_weighted_bias, 6),
            "post_weighted_bias": round(self.post_weighted_bias, 6),
            "max_abs_post_residual": round(self.max_abs_post_residual, 6),
            "mae_improvement": round(self.mae_improvement, 6),
        }


@dataclass(frozen=True)
class ModeSnapshot:
    """Numerical signature recorded for one execution topology."""

    mode: str
    valid_count: int
    digest: str
    moisture_mean: float
    moisture_variance: float
    post_bias: float
    post_weights: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "valid_count": self.valid_count, "digest": self.digest,
            "moisture_mean": self.moisture_mean, "moisture_variance": self.moisture_variance,
            "post_bias": self.post_bias, "post_weights": list(self.post_weights),
        }


@dataclass(frozen=True)
class FiveModeParityReport:
    """Verification report across single, micro-batch, merged, shuffled, and tower-sharded modes."""

    rule_version: str
    passed: bool
    digests_identical: bool
    max_moment_diff: float
    max_param_diff: float
    modes: dict[str, ModeSnapshot]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version, "passed": self.passed,
            "digests_identical": self.digests_identical, "max_moment_diff": self.max_moment_diff,
            "max_param_diff": self.max_param_diff,
            "modes": {k: v.to_dict() for k, v in sorted(self.modes.items())},
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, latency P95, and tracemalloc memory metrics for O(N) performance verification."""

    cakes: int
    batch_size: int
    batches_executed: int
    elapsed_ms: float
    throughput_cakes_per_s: float
    p95_ms: float
    peak_kb: float
    half_scale_peak_kb: float
    memory_growth_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cakes": self.cakes, "batch_size": self.batch_size, "batches_executed": self.batches_executed,
            "elapsed_ms": round(self.elapsed_ms, 3), "throughput_cakes_per_s": round(self.throughput_cakes_per_s, 2),
            "p95_ms": round(self.p95_ms, 4), "peak_kb": round(self.peak_kb, 2),
            "half_scale_peak_kb": round(self.half_scale_peak_kb, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
        }
