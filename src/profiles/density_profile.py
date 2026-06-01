"""Density profile models for cometary coma outbursts."""

from __future__ import annotations

import numpy as np


def _as_float64_array(name: str, values: float | np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def isotropic_outburst_density(
    r: float | np.ndarray | list[float],
    q: float,
    v: float | np.ndarray | list[float],
    *,
    r_h: float = 1.0,
    model_type: str = "isotropic",
    photo_dissociation: bool = True,
    beta: float = 1.042e-5,
) -> np.ndarray:
    """Return an isotropic outburst number-density profile.

    Parameters
    ----------
    r:
        Radius from nucleus in m.
    q:
        Production rate in s^-1.
    v:
        Outflow velocity in m s^-1. May be scalar or broadcastable to `r`.
    r_h:
        Heliocentric distance in au, used by the photodissociation factor.
    model_type:
        Currently only ``"isotropic"`` is supported.
    photo_dissociation:
        Apply the exponential photodissociation loss term when true.
    beta:
        Photodissociation rate at 1 au in s^-1.
    """

    if model_type != "isotropic":
        raise ValueError("model_type must be 'isotropic'")
    if not np.isfinite(q) or q < 0.0:
        raise ValueError("q must be finite and nonnegative")
    if not np.isfinite(r_h) or r_h <= 0.0:
        raise ValueError("r_h must be finite and positive")
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be finite and nonnegative")

    radius = _as_float64_array("r", r)
    velocity = _as_float64_array("v", v)
    if np.any(radius <= 0.0):
        raise ValueError("r must be positive")
    if np.any(velocity <= 0.0):
        raise ValueError("v must be positive")

    try:
        n0 = q / (4.0 * np.pi * radius**2 * velocity)
        if photo_dissociation:
            return n0 * np.exp(-(beta / r_h**2) * radius / velocity)
        return n0
    except ValueError as exc:
        raise ValueError("r and v must be broadcastable to a common shape") from exc
