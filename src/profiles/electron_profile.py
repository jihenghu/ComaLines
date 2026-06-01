"""Electron density and temperature profile models."""

from __future__ import annotations

import numpy as np


def electron_biver_1997(
    q: float,
    *,
    r_h: float,
    r: np.ndarray | list[float],
    v: np.ndarray | list[float],
    t_kin: np.ndarray | list[float],
    t_emax: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return electron density and temperature following a Biver-style fit."""

    if not np.isfinite(r_h) or r_h <= 0.0:
        raise ValueError("r_h must be finite and positive")
    if not np.isfinite(q) or q < 0.0:
        raise ValueError("q must be finite and nonnegative")
    if not np.isfinite(t_emax) or t_emax <= 0.0:
        raise ValueError("t_emax must be finite and positive")

    radius = np.asarray(r, dtype=np.float64)
    velocity = np.asarray(v, dtype=np.float64)
    kinetic_temperature = np.asarray(t_kin, dtype=np.float64)

    if radius.shape != velocity.shape or radius.shape != kinetic_temperature.shape:
        raise ValueError("r, v, and t_kin must have matching shapes")
    if not np.all(np.isfinite(radius)):
        raise ValueError("r must contain only finite values")
    if not np.all(np.isfinite(velocity)):
        raise ValueError("v must contain only finite values")
    if not np.all(np.isfinite(kinetic_temperature)):
        raise ValueError("t_kin must contain only finite values")
    if np.any(radius <= 0.0):
        raise ValueError("r must be positive")
    if np.any(velocity <= 0.0):
        raise ValueError("v must be positive")
    if np.any(kinetic_temperature < 0.0):
        raise ValueError("t_kin must be nonnegative")

    q29 = 1.0e-29 * q
    r_cs = 1.125e6 * q29**0.75
    r_rec = 3.2e6 * q29**0.5

    t_e = np.zeros_like(radius, dtype=np.float64)
    mask_inner = radius < r_cs
    mask_mid = (radius >= r_cs) & (radius < 2.0 * r_cs)
    mask_outer = radius >= 2.0 * r_cs

    t_e[mask_inner] = kinetic_temperature[mask_inner]
    t_e[mask_mid] = kinetic_temperature[mask_mid] + (
        (t_emax - kinetic_temperature[mask_mid]) * (radius[mask_mid] - r_cs) / r_cs
    )
    t_e[mask_outer] = t_emax

    k_ion = 4.1e-7 * r_h**-2
    k_rec = 7.0e-13 * (300.0 / t_e) ** 0.5

    term1 = q * k_ion / (velocity * k_rec * r_h**2)
    term2 = t_e / 300.0
    term3 = r_rec / radius**2
    term4 = 1.0 - np.exp(-radius / r_rec)
    term5 = 5.0e6 * r_h**-2

    n_e = np.sqrt(term1) * term2**0.15 * term3 * term4 + term5
    return n_e, t_e
