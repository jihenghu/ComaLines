"""Coupled line-coma optical quantities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .comae import Comae
from .constants import ITEMP, IVEL, constants
from .frequency_grid import FrequencyGrid, FrequencyGridSpec, build_frequency_grid, normalized_profile_weights
from .lines import LineTransition


def _as_float64(name: str, value: float | np.ndarray | list[float]) -> np.ndarray:
    """Convert numerical input to float64 and reject non-finite values."""

    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


@dataclass(frozen=True)
class LineOpticsResult:
    """Cached optical quantities for one line in one coma state."""

    coma: Comae
    line: LineTransition
    frequency_hz: float
    phi: np.ndarray
    alpha: np.ndarray
    tau: np.ndarray
    source_function: np.ndarray
    Tex: np.ndarray
    lower_level: int
    upper_level: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LineGridOpticsResult:
    """Cached binned optical quantities for one line in one coma state."""

    coma: Comae
    line: LineTransition
    grid: FrequencyGrid
    frequency_hz: np.ndarray
    frequency_edges_hz: np.ndarray
    bin_width_hz: np.ndarray
    profile_weight: np.ndarray
    phi: np.ndarray
    alpha: np.ndarray
    tau: np.ndarray
    source_function: np.ndarray
    Tex: np.ndarray
    lower_level: int
    upper_level: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LineOptics:
    """Evaluate optical quantities that require both a coma and a line."""

    coma: Comae
    line: LineTransition
    lower_level: int = 0
    upper_level: int = 1
    frequency_hz: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.lower_level < self.coma.nlevel:
            raise ValueError("lower_level is out of bounds")
        if not 0 <= self.upper_level < self.coma.nlevel:
            raise ValueError("upper_level is out of bounds")
        if self.lower_level == self.upper_level:
            raise ValueError("lower_level and upper_level must be different")
        if self.frequency_hz is not None:
            frequency = _as_float64("frequency_hz", self.frequency_hz)
            if frequency.ndim != 0:
                raise ValueError("LineOptics evaluates one scalar frequency only")
            if np.any(frequency <= 0.0):
                raise ValueError("frequency_hz must be positive")
            self.frequency_hz = float(frequency)

    def evaluate(self) -> LineOpticsResult:
        """Compute phi, opacity, optical depth, source function, and Tex."""

        phi = self.phi()
        alpha = self.alpha(phi=phi)
        tau = self.tau(alpha=alpha)
        source_function = self.source_function(phi=phi)
        tex = self.Tex()
        return LineOpticsResult(
            coma=self.coma,
            line=self.line,
            frequency_hz=self._frequency_hz(),
            phi=phi,
            alpha=alpha,
            tau=tau,
            source_function=source_function,
            Tex=tex,
            lower_level=self.lower_level,
            upper_level=self.upper_level,
            metadata={"tau_origin": "outmost_layer"},
        )

    def phi(self) -> np.ndarray:
        """Return nominal-frequency line-profile values for each coma layer."""

        return self.line.line_profile.phi(
            velocity=self.coma.props[IVEL],
            temperature=self.coma.props[ITEMP],
            line_frequency_hz=self.line.frequency_hz,
            molecular_mass=self.line.mass,
            frequency_hz=self._frequency_hz(),
        )

    def alpha(self, *, phi: float | np.ndarray | None = None) -> np.ndarray:
        """Return monochromatic opacity for the configured line and coma."""

        profile = self.phi() if phi is None else phi
        vel = self.coma.props[IVEL] 
        return self._opacity_nu(
            velocity=vel,
            n_lower=self._n_lower(),
            n_upper=self._n_upper(),
            phi=profile,
        )

    def source_function(self, *, phi: float | np.ndarray | None = None) -> np.ndarray:
        """Return source function for the configured line and coma."""

        n_upper = self._n_upper()
        denominator = self._n_lower() * self.line.B12 - n_upper * self.line.B21
        if np.any(denominator == 0.0):
            raise ValueError("source function is singular where net opacity coefficient is zero")
        source = n_upper * self.line.A21 / denominator
        if phi is None:
            return source
        profile = _as_float64("phi", phi)
        if np.any(profile < 0.0):
            raise ValueError("phi must be nonnegative")
        source = self._broadcast_density_to_profile(source, profile)
        return source + np.zeros_like(profile)

    def Tex(self) -> np.ndarray:
        """Return excitation temperature from the coma level populations."""

        n_lower = _as_float64("n_lower", self.coma.density[:, self.lower_level])
        n_upper = _as_float64("n_upper", self.coma.density[:, self.upper_level])
        if np.any(n_lower <= 0.0):
            raise ValueError("n_lower must be positive")
        if np.any(n_upper <= 0.0):
            raise ValueError("n_upper must be positive")

        ratio = n_lower * self.line.g_upper / (n_upper * self.line.g_lower)
        if np.any(ratio <= 0.0):
            raise ValueError("population ratio must be positive")
        denominator = np.log(ratio)
        if np.any(denominator == 0.0):
            raise ValueError("excitation temperature is singular for the given populations")
        return constants.h * self.line.frequency_hz / (constants.k * denominator)

    def tau(self, *, alpha: float | np.ndarray | None = None) -> np.ndarray:
        """Return cumulative optical depth with tau=0 at the outmost layer."""

        opacity = np.asarray(self.alpha() if alpha is None else alpha, dtype=np.float64)
        cell_width = np.abs(np.diff(self.coma.xbound))
        outer_to_inner = np.argsort(self.coma.xcell)[::-1]

        if opacity.shape == (self.coma.ncell,):
            tau_ordered = np.cumsum(opacity[outer_to_inner] * cell_width[outer_to_inner])
        elif opacity.ndim >= 2 and opacity.shape[0] == self.coma.ncell:
            reshape = (self.coma.ncell,) + (1,) * (opacity.ndim - 1)
            tau_ordered = np.cumsum(
                opacity[outer_to_inner, ...] * cell_width[outer_to_inner].reshape(reshape),
                axis=0,
            )
        else:
            raise ValueError("alpha must have ncell as its first dimension")

        tau = np.empty_like(tau_ordered)
        tau[outer_to_inner, ...] = tau_ordered
        return tau

    def _emissivity_nu(self, 
                       *, 
                       velocity: np.ndarray,
                       n_upper: np.ndarray, 
                       phi: float | np.ndarray) -> np.ndarray:
        """Return spontaneous-emission volume emissivity per steradian."""

        upper_density = _as_float64("n_upper", n_upper)
        profile = _as_float64("phi", phi)
        if np.any(upper_density < 0.0):
            raise ValueError("n_upper must be nonnegative")
        if np.any(profile < 0.0):
            raise ValueError("phi must be nonnegative")
        upper_density = self._broadcast_density_to_profile(upper_density, profile)
        return (
            constants.h
            * self.line.frequency_hz* (1.- velocity / constants.c)
            / (4.0 * np.pi)
            * upper_density
            * self.line.A21
            * profile
        )

    def _opacity_nu(
        self,
        *,
        velocity: np.ndarray,
        n_lower: np.ndarray,
        n_upper: np.ndarray,
        phi: float | np.ndarray,
    ) -> np.ndarray:
        """Return absorption minus stimulated-emission opacity."""

        lower_density = _as_float64("n_lower", n_lower)
        upper_density = _as_float64("n_upper", n_upper)
        profile = _as_float64("phi", phi)
        if np.any(lower_density < 0.0):
            raise ValueError("n_lower must be nonnegative")
        if np.any(upper_density < 0.0):
            raise ValueError("n_upper must be nonnegative")
        if np.any(profile < 0.0):
            raise ValueError("phi must be nonnegative")
        lower_density = self._broadcast_density_to_profile(lower_density, profile)
        upper_density = self._broadcast_density_to_profile(upper_density, profile)
        return (
            constants.h
            * self.line.frequency_hz* (1.- velocity / constants.c)
            / (4.0 * np.pi)
            * (lower_density * self.line.B12 - upper_density * self.line.B21)
            * profile
        )

    def _n_lower(self) -> np.ndarray:
        """Return lower-level density."""

        return self.coma.density[:, self.lower_level]

    def _n_upper(self) -> np.ndarray:
        """Return upper-level density."""

        return self.coma.density[:, self.upper_level]

    def _frequency_hz(self) -> float:
        """Return the scalar frequency used for this optics calculation."""

        if self.frequency_hz is not None:
            return self.frequency_hz
        return float(self.line.frequency_hz)

    def _broadcast_density_to_profile(self, density: np.ndarray, profile: np.ndarray) -> np.ndarray:
        """Broadcast layer density over any trailing spectral axes."""

        if profile.shape == (self.coma.ncell,):
            return density
        if profile.ndim >= 2 and profile.shape[0] == self.coma.ncell:
            shape = (self.coma.ncell,) + (1,) * (profile.ndim - 1)
            return density.reshape(shape)
        return density


@dataclass(slots=True)
class LineGridOptics:
    """Evaluate line optical quantities on a normalized frequency-bin grid."""

    coma: Comae
    line: LineTransition
    grid_spec: FrequencyGridSpec | None = None
    lower_level: int = 0
    upper_level: int = 1

    def evaluate(self) -> LineGridOpticsResult:
        """Compute binned phi, opacity, optical depth, source function, and Tex."""

        base = LineOptics(
            coma=self.coma,
            line=self.line,
            lower_level=self.lower_level,
            upper_level=self.upper_level,
        )
        grid = build_frequency_grid(coma=self.coma, line=self.line, spec=self.grid_spec)
        profile_weight, phi = normalized_profile_weights(
            coma=self.coma,
            line=self.line,
            grid=grid,
        )
        alpha = base.alpha(phi=phi)
        tau = base.tau(alpha=alpha)
        source_function = base.source_function()
        tex = base.Tex()

        nfreq = grid.frequency_hz.size
        if alpha.shape != (self.coma.ncell, nfreq) or tau.shape != (self.coma.ncell, nfreq):
            raise ValueError("binned optical quantities must have shape (ncell, nfreq)")

        return LineGridOpticsResult(
            coma=self.coma,
            line=self.line,
            grid=grid,
            frequency_hz=grid.frequency_hz,
            frequency_edges_hz=grid.frequency_edges_hz,
            bin_width_hz=grid.bin_width_hz,
            profile_weight=profile_weight,
            phi=phi,
            alpha=alpha,
            tau=tau,
            source_function=source_function,
            Tex=tex,
            lower_level=self.lower_level,
            upper_level=self.upper_level,
            metadata={
                "tau_origin": "outmost_layer",
                "profile_normalization": "sum_k profile_weight[i,k] = 1",
                **grid.metadata,
            },
        )
