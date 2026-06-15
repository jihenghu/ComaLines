"""Construct coma objects from explicit cell centers and velocities."""

from __future__ import annotations

from typing import Literal

import numpy as np

from profiles.density_profile import isotropic_outburst_density
from profiles.electron_profile import electron_biver_1997
from profiles.temperature_profile import temperature_inverse_distance

from ..comae import Comae
from .make_coma import _as_float64_1d

BoundSpacing = Literal["linear", "geometric"]


def _infer_bounds_from_centers(xcell: np.ndarray, spacing: BoundSpacing) -> np.ndarray:
    direction = 1.0 if xcell.size == 1 or xcell[-1] > xcell[0] else -1.0
    centers = xcell if direction > 0.0 else xcell[::-1]

    if spacing == "geometric":
        if centers.size == 1:
            bounds = np.array(
                [centers[0] / np.sqrt(2.0), centers[0] * np.sqrt(2.0)]
            )
        else:
            log_centers = np.log(centers)
            log_bounds = _midpoint_bounds(log_centers)
            bounds = np.exp(log_bounds)
    elif spacing == "linear":
        bounds = _midpoint_bounds(centers)
    else:
        raise ValueError("bound_spacing must be 'linear' or 'geometric'")

    if bounds[0] <= 0.0:
        raise ValueError("inferred inner boundary must be positive")
    return np.ascontiguousarray(bounds if direction > 0.0 else bounds[::-1])


def _midpoint_bounds(centers: np.ndarray) -> np.ndarray:
    if centers.size == 1:
        lower = 0.5 * centers[0]
        upper = 1.5 * centers[0]
        return np.array([lower, upper], dtype=np.float64)

    bounds = np.empty(centers.size + 1, dtype=np.float64)
    bounds[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    bounds[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    bounds[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return bounds


def make_come1(
    xcell: np.ndarray | list[float],
    vel: np.ndarray | list[float],
    *,
    bound_spacing: BoundSpacing = "geometric",
    nlevel: int = 2,
    r_h: float = 2.5,
    q: float = 3.7e26,
    t0: float = 9.0,
    temperature_a: float = 10.0,
    temperature_b: float = 1.0,
    temperature_r0: float = 2.0e3,
    model_type: str = "isotropic",
    photo_dissociation: bool = True,
    beta: float = 1.042e-5,
    t_emax: float = 10000.0,
    level_fractions: np.ndarray | list[list[float]] | None = None,
    temperature: float | np.ndarray | list[float] | None = None,
) -> Comae:
    """Build a layered coma from parsed ``xcell[]`` and ``vel[]`` arrays."""

    radius = _as_float64_1d("xcell", xcell)
    velocity = _as_float64_1d("vel", vel)
    if radius.size != velocity.size:
        raise ValueError("xcell and vel must have matching lengths")
    if radius.size < 1:
        raise ValueError("xcell must contain at least one cell center")
    if np.any(radius <= 0.0):
        raise ValueError("xcell must be positive")
    if np.any(velocity <= 0.0):
        raise ValueError("vel must be positive")
    if radius.size > 1:
        diff = np.diff(radius)
        if not (np.all(diff > 0.0) or np.all(diff < 0.0)):
            raise ValueError("xcell must be strictly monotonic")

    bounds = _infer_bounds_from_centers(radius, bound_spacing)
    coma = Comae(
        xcell=radius,
        xbound=bounds,
        nlevel=nlevel,
        heliocentric_distance=r_h,
        production_rate=q,
    )

    if temperature is None:
        kinetic_temperature = temperature_inverse_distance(
            radius,
            a=temperature_a,
            b=temperature_b,
            t0=t0,
            r0=temperature_r0,
        )
    else:
        kinetic_temperature = np.asarray(temperature, dtype=np.float64) * np.ones_like(
            radius
        )

    total_density = isotropic_outburst_density(
        radius,
        q,
        velocity,
        r_h=r_h,
        model_type=model_type,
        photo_dissociation=photo_dissociation,
        beta=beta,
    )
    electron_density, electron_temperature = electron_biver_1997(
        q,
        r_h=r_h,
        r=radius,
        v=velocity,
        t_kin=kinetic_temperature,
        t_emax=t_emax,
    )

    coma.set_physical_profiles(
        temperature=kinetic_temperature,
        total_density=total_density,
        velocity=velocity,
        electron_density=electron_density,
        electron_temperature=electron_temperature,
    )
    if level_fractions is not None:
        coma.set_level_fractions(level_fractions)
    return coma
