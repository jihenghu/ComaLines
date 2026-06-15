"""User-friendly constructors for cometary coma state objects."""

from __future__ import annotations

from typing import Literal

import numpy as np

from profiles.density_profile import isotropic_outburst_density
from profiles.electron_profile import electron_biver_1997
from profiles.temperature_profile import temperature_inverse_distance
from profiles.velocity_profile import velocity_tanh

from ..comae import Comae

GridKind = Literal["geomspace", "linspace"]
GridOrder = Literal["inner_to_outer", "outer_to_inner"]


def _as_float64_1d(name: str, values: np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array)


def _build_bounds(
    *,
    ncell: int,
    r_inner: float,
    r_outer: float,
    grid: GridKind,
    order: GridOrder,
) -> np.ndarray:
    if not isinstance(ncell, int) or ncell < 1:
        raise ValueError("ncell must be a positive integer")
    if not np.isfinite(r_inner) or r_inner <= 0.0:
        raise ValueError("r_inner must be finite and positive")
    if not np.isfinite(r_outer) or r_outer <= r_inner:
        raise ValueError("r_outer must be finite and greater than r_inner")

    if grid == "geomspace":
        bounds = np.geomspace(r_inner, r_outer, ncell + 1)
    elif grid == "linspace":
        bounds = np.linspace(r_inner, r_outer, ncell + 1)
    else:
        raise ValueError("grid must be 'geomspace' or 'linspace'")

    if order == "inner_to_outer":
        return bounds
    if order == "outer_to_inner":
        return bounds[::-1].copy()
    raise ValueError("order must be 'inner_to_outer' or 'outer_to_inner'")


def make_coma(
    *,
    ncell: int = 41,
    xbound: np.ndarray | list[float] | None = None,
    r_inner: float = 1.0e3,
    r_outer: float = 1.0e9,
    grid: GridKind = "geomspace",
    order: GridOrder = "inner_to_outer",
    nlevel: int = 2,
    r_h: float = 2.5,
    q: float = 3.0e26,
    v0: float = 720.0,
    c_scale: float = 3.5e3,
    t0: float = 10.0,
    temperature_a: float = 10.0,
    temperature_b: float = 1.0,
    temperature_r0: float = 2.0e3,
    model_type: str = "isotropic",
    photo_dissociation: bool = True,
    beta: float = 1.042e-5,
    t_emax: float = 10000.0,
    level_fractions: np.ndarray | list[list[float]] | None = None,
    velocity: float | np.ndarray | None = None,
    temperature: float | np.ndarray | None = None,
) -> Comae:
    """Build a ready-to-use layered coma.

    The defaults reproduce the simple 41-layer H2O coma examples: a geometric
    grid from 1e3 m to 1e9 m, tanh velocity, inverse-distance kinetic
    temperature, isotropic neutral density with photodissociation, and a
    Biver-style electron profile.
    """

    if xbound is None:
        bounds = _build_bounds(
            ncell=ncell,
            r_inner=r_inner,
            r_outer=r_outer,
            grid=grid,
            order=order,
        )
    else:
        bounds = _as_float64_1d("xbound", xbound)
        if bounds.size < 2:
            raise ValueError("xbound must contain at least two boundaries")
        if bounds.size != ncell + 1:
            raise ValueError("xbound length must equal ncell + 1")

    coma = Comae.from_bounds(
        bounds,
        nlevel=nlevel,
        heliocentric_distance=r_h,
        production_rate=q,
    )
    radius = coma.xcell
    if velocity is None:
        velocity = velocity_tanh(radius, v0=v0, c=c_scale)
    
    if temperature is None:
        temperature = temperature_inverse_distance(
            radius,
            a=temperature_a,
            b=temperature_b,
            t0=t0,
            r0=temperature_r0,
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
        t_kin=temperature,
        t_emax=t_emax,
    )

    coma.set_physical_profiles(
        temperature=temperature,
        total_density=total_density,
        velocity=velocity,
        electron_density=electron_density,
        electron_temperature=electron_temperature,
    )
    if level_fractions is not None:
        coma.set_level_fractions(level_fractions)
    return coma
