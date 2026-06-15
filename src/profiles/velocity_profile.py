"""Velocity profile models for cometary comae."""

from __future__ import annotations

import numpy as np


def velocity_tanh(
    r: float | np.ndarray | list[float],
    *,
    v0: float = 750.0,
    c: float = 1.5e5,
) -> float | np.ndarray:
    """Return a smooth radial outflow profile using a hyperbolic tangent law."""

    if not np.isfinite(v0) or v0 < 0.0:
        raise ValueError("v0 must be finite and nonnegative")
    if not np.isfinite(c) or c <= 0.0:
        raise ValueError("c must be finite and positive")

    radius = np.atleast_1d(np.asarray(r, dtype=np.float64))
    if not np.all(np.isfinite(radius)):
        raise ValueError("r must contain only finite values")
    if np.any(radius < 0.0):
        raise ValueError("r must be nonnegative")

    values = v0 * np.tanh(radius / c)
    return float(values[0]) if np.isscalar(r) else values
