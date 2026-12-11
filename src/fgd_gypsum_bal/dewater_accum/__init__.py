"""Rule-version-locked weighted ridge regression gradient accumulator for gypsum dewatering."""

from .contracts import (
    MicroBatchGradStep,
    RidgeHyperParams,
    RidgeModelState,
    VersionSwitchEvent,
)
from .service import DewaterRidgeAccumulator

__all__ = [
    "MicroBatchGradStep",
    "RidgeHyperParams",
    "RidgeModelState",
    "VersionSwitchEvent",
    "DewaterRidgeAccumulator",
]
