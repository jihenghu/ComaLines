"""Frequency-bin construction and normalized line-profile weights."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf
from typing import Any

import numpy as np

from .comae import Comae
from .constants import ITEMP, IVEL, constants
from .line_profiles import GaussianLineProfile
from .lines import LineTransition


def _as_float64_1d(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array)


@dataclass(frozen=True)
class FrequencyGrid:
    """Observer-frame frequency bins used for profile-averaged transfer."""

    frequency_hz: np.ndarray
    frequency_edges_hz: np.ndarray
    bin_width_hz: np.ndarray
    line_center_hz: np.ndarray
    sigma_hz: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FrequencyGridSpec:
    """Configuration for line-centered Gaussian frequency bins."""

    sigma_span: float = 8.0
    samples_per_sigma: float = 10.0
    frequency_edges_hz: np.ndarray | list[float] | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.sigma_span) or self.sigma_span <= 0.0:
            raise ValueError("sigma_span must be finite and positive")
        if not np.isfinite(self.samples_per_sigma) or self.samples_per_sigma <= 0.0:
            raise ValueError("samples_per_sigma must be finite and positive")
        if self.frequency_edges_hz is not None:
            edges = _as_float64_1d("frequency_edges_hz", self.frequency_edges_hz)
            if edges.size < 2:
                raise ValueError("frequency_edges_hz must contain at least two edges")
            if np.any(edges <= 0.0):
                raise ValueError("frequency_edges_hz must be positive")
            if not np.all(np.diff(edges) > 0.0):
                raise ValueError("frequency_edges_hz must be strictly increasing")
            object.__setattr__(self, "frequency_edges_hz", edges)


def shifted_gaussian_centers_and_sigmas(
    *,
    coma: Comae,
    line: LineTransition,
) -> tuple[np.ndarray, np.ndarray]:
    """Return local Doppler-shifted centers and thermal Gaussian widths."""

    velocity = _as_float64_1d("velocity", coma.props[IVEL])
    temperature = _as_float64_1d("temperature", coma.props[ITEMP])
    if velocity.shape != (coma.ncell,) or temperature.shape != (coma.ncell,):
        raise ValueError("coma velocity and temperature must have shape (ncell,)")
    if np.any(temperature <= 0.0):
        raise ValueError("temperature must be positive")
    if not np.isfinite(line.frequency_hz) or line.frequency_hz <= 0.0:
        raise ValueError("line.frequency_hz must be finite and positive")
    if not np.isfinite(line.mass) or line.mass <= 0.0:
        raise ValueError("line.mass must be finite and positive")

    center = line.frequency_hz * (1.0 - velocity / constants.c)
    sigma = line.frequency_hz / constants.c * np.sqrt(constants.k * temperature / line.mass)
    if np.any(center <= 0.0):
        raise ValueError("Doppler-shifted line centers must be positive")
    if np.any(sigma <= 0.0):
        raise ValueError("thermal line widths must be positive")
    return np.ascontiguousarray(center), np.ascontiguousarray(sigma)


def build_frequency_grid(
    *,
    coma: Comae,
    line: LineTransition,
    spec: FrequencyGridSpec | None = None,
) -> FrequencyGrid:
    """Build a global observer-frame frequency grid covering all layers."""

    active_spec = FrequencyGridSpec() if spec is None else spec
    center, sigma = shifted_gaussian_centers_and_sigmas(coma=coma, line=line)

    if active_spec.frequency_edges_hz is None:
        sigma_max = float(np.max(sigma))
        sigma_min = float(np.min(sigma))
        lower = float(np.min(center) - active_spec.sigma_span * sigma_max)
        upper = float(np.max(center) + active_spec.sigma_span * sigma_max)
        step = sigma_min / active_spec.samples_per_sigma
        if lower <= 0.0:
            raise ValueError("frequency grid lower edge must be positive")
        nbin = max(1, int(np.ceil((upper - lower) / step)))
        edges = lower + step * np.arange(nbin + 1, dtype=np.float64)
        if edges[-1] < upper:
            edges = np.append(edges, edges[-1] + step)
        metadata = {
            "grid": "doppler_shifted_gaussian",
            "sigma_span": float(active_spec.sigma_span),
            "samples_per_sigma": float(active_spec.samples_per_sigma),
            "spacing_reference": "min_sigma",
        }
    else:
        edges = np.asarray(active_spec.frequency_edges_hz, dtype=np.float64)
        metadata = {"grid": "explicit_edges"}

    width = np.diff(edges)
    frequency = 0.5 * (edges[:-1] + edges[1:])
    return FrequencyGrid(
        frequency_hz=np.ascontiguousarray(frequency),
        frequency_edges_hz=np.ascontiguousarray(edges),
        bin_width_hz=np.ascontiguousarray(width),
        line_center_hz=center,
        sigma_hz=sigma,
        metadata=metadata,
    )


def normalized_profile_weights(
    *,
    coma: Comae,
    line: LineTransition,
    grid: FrequencyGrid,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized bin weights and bin-averaged profile values.

    ``profile_weight[i, k]`` is the integral of the layer profile across bin
    ``k`` after renormalizing over the finite grid. ``phi_bin_avg`` is the
    corresponding bin-averaged profile with units Hz^-1.
    """

    if isinstance(line.line_profile, GaussianLineProfile):
        weights = _gaussian_bin_weights(
            frequency_edges_hz=grid.frequency_edges_hz,
            center_hz=grid.line_center_hz,
            sigma_hz=grid.sigma_hz,
        )
    else:
        phi = line.line_profile.phi(
            velocity=coma.props[IVEL],
            temperature=coma.props[ITEMP],
            line_frequency_hz=line.frequency_hz,
            molecular_mass=line.mass,
            frequency_hz=grid.frequency_hz,
        )
        weights = np.asarray(phi, dtype=np.float64) * grid.bin_width_hz[np.newaxis, :]

    if weights.shape != (coma.ncell, grid.frequency_hz.size):
        raise ValueError("profile weights must have shape (ncell, nfreq)")
    if not np.all(np.isfinite(weights)):
        raise ValueError("profile weights must contain only finite values")
    if np.any(weights < 0.0):
        raise ValueError("profile weights must be nonnegative")

    norm = np.sum(weights, axis=1)
    if np.any(norm <= 0.0):
        raise ValueError("frequency grid captures zero line-profile area in at least one layer")
    weights = weights / norm[:, np.newaxis]
    phi_bin_avg = weights / grid.bin_width_hz[np.newaxis, :]
    return np.ascontiguousarray(weights), np.ascontiguousarray(phi_bin_avg)


def _gaussian_bin_weights(
    *,
    frequency_edges_hz: np.ndarray,
    center_hz: np.ndarray,
    sigma_hz: np.ndarray,
) -> np.ndarray:
    edges = _as_float64_1d("frequency_edges_hz", frequency_edges_hz)
    center = _as_float64_1d("center_hz", center_hz)
    sigma = _as_float64_1d("sigma_hz", sigma_hz)
    if center.shape != sigma.shape:
        raise ValueError("center_hz and sigma_hz must have the same shape")
    if np.any(sigma <= 0.0):
        raise ValueError("sigma_hz must be positive")

    z = (edges[np.newaxis, :] - center[:, np.newaxis]) / (np.sqrt(2.0) * sigma[:, np.newaxis])
    erf_vec = np.vectorize(erf, otypes=[np.float64])
    cdf = 0.5 * (1.0 + erf_vec(z))
    weights = np.diff(cdf, axis=1)
    return np.maximum(weights, 0.0)
