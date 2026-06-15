"""Temperature profile models for cometary comae."""

from __future__ import annotations

import numpy as np


def temperature_inverse_distance(
    r: float | np.ndarray | list[float],
    *,
    a: float = 1.0,
    b: float = 0.0,
    t0: float = 150.0,
    r0: float = 2.0e3,
    temperature: float | np.ndarray | list[float] | None = None,
) -> float | np.ndarray:
    """Return an inverse-distance temperature law."""

    if not np.isfinite(a):
        raise ValueError("a must be finite")
    if not np.isfinite(b):
        raise ValueError("b must be finite")
    if not np.isfinite(t0) or t0 <= 0.0:
        raise ValueError("t0 must be finite and positive")
    if not np.isfinite(r0) or r0 <= 0.0:
        raise ValueError("r0 must be finite and positive")

    radius = np.atleast_1d(np.asarray(r, dtype=np.float64))
    if not np.all(np.isfinite(radius)):
        raise ValueError("r must contain only finite values")
    if np.any(radius <= 0.0):
        raise ValueError("r must be positive")

    if temperature is not None:
        # if scalar, return [temerature]*ncell, else check shape and return as is.
        values = np.asarray(temperature, dtype=np.float64) * np.ones_like(radius)
    else:
        values = t0 * (a * r0 / radius + b)
    return float(values[0]) if np.isscalar(r) else values
