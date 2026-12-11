"""Data contracts for version-locked weighted ridge gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RidgeHyperParams:
    """Hyperparameters governing weighted ridge regression steps and clipping."""

    learning_rate: float = 0.05
    l2_lambda: float = 0.02
    max_grad_norm: float = 5.0
    initial_bias: float = 9.6

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.l2_lambda < 0.0:
            raise ValueError("l2_lambda cannot be negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")


@dataclass(frozen=True)
class RidgeModelState:
    """Immutable snapshot of the version-locked gypsum moisture ridge model."""

    rule_version: str
    weights: tuple[float, ...]
    bias: float
    step_count: int
    buffered_samples: int
    buffered_weight: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize model state to a JSON-compatible dictionary."""
        return {
            "rule_version": self.rule_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "step_count": self.step_count,
            "buffered_samples": self.buffered_samples,
            "buffered_weight": self.buffered_weight,
        }


@dataclass(frozen=True)
class VersionSwitchEvent:
    """Audit event emitted when a rule version transition flushes stale accumulator state."""

    previous_version: str
    new_version: str
    discarded_buffered_samples: int
    discarded_buffered_weight: float
    previous_step_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize version switch audit event."""
        return {
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "discarded_buffered_samples": self.discarded_buffered_samples,
            "discarded_buffered_weight": self.discarded_buffered_weight,
            "previous_step_count": self.previous_step_count,
        }


@dataclass(frozen=True)
class MicroBatchGradStep:
    """Result of executing a clipped weighted ridge gradient step."""

    rule_version: str
    applied: bool
    samples_used: int
    total_weight: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    grad_weights: tuple[float, ...]
    grad_bias: float
    new_state: RidgeModelState

    def to_dict(self) -> dict[str, Any]:
        """Serialize step telemetry to JSON-compatible dictionary."""
        return {
            "rule_version": self.rule_version,
            "applied": self.applied,
            "samples_used": self.samples_used,
            "total_weight": self.total_weight,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "grad_weights": list(self.grad_weights),
            "grad_bias": self.grad_bias,
            "new_state": self.new_state.to_dict(),
        }
