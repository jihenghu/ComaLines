"""Shared radiative-transfer result types and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from ..comae import Comae


@dataclass(frozen=True)
class RadiativeTransferResult:
    """Output from a radiative-transfer calculation."""

    coma: Comae
    line: Any
    geometry: Any
    mean_intensity: np.ndarray
    TA: np.ndarray | float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class MeanIntensityBackend(Protocol):
    """Protocol implemented by concrete transfer schemes."""

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Return a radiative-transfer result for the supplied state."""


def validate_mean_intensity(values: Any, ncell: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(ncell, float(array), dtype=np.float64)
    if array.shape != (ncell,):
        raise ValueError(f"mean_intensity must have shape {(ncell,)}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("mean_intensity must contain only finite values")
    if np.any(array < 0.0):
        raise ValueError("mean_intensity must be nonnegative")
    return np.ascontiguousarray(array)
