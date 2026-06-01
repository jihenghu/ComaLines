"""Transition-rate calculations for two-level coma line models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import IDEN, IELE, ITEL, ITEMP, constants
from .helpers import K0


@dataclass(frozen=True)
class CollisionRates:
    """Excitation and de-excitation rates for a two-level transition."""

    C12: np.ndarray | float
    C21: np.ndarray | float


@dataclass(frozen=True)
class SolarPumpingRates:
    """Solar pumping rates for a two-level transition."""

    G12: float
    G21: float


@dataclass(frozen=True)
class TwoLevelTransitionRates:
    """Computed transition rates for a two-level coma and line context."""

    molecule: CollisionRates
    electron: CollisionRates
    solar: SolarPumpingRates

    @property
    def Cm12(self) -> np.ndarray | float:
        return self.molecule.C12

    @property
    def Cm21(self) -> np.ndarray | float:
        return self.molecule.C21

    @property
    def Ce12(self) -> np.ndarray | float:
        return self.electron.C12

    @property
    def Ce21(self) -> np.ndarray | float:
        return self.electron.C21

    @property
    def G12(self) -> float:
        return self.solar.G12

    @property
    def G21(self) -> float:
        return self.solar.G21


def _as_float64(name: str, value: float | np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _maybe_scalar(value: np.ndarray, scalar_inputs: tuple[object, ...]) -> float | np.ndarray:
    return float(value) if all(np.isscalar(item) for item in scalar_inputs) else value


def molecule_thermal_velocity(
    T_kin: float | np.ndarray | list[float],
    *,
    reduced_mass: float = constants.m_h2o / 2.0,
) -> float | np.ndarray:
    """Return molecule-molecule mean thermal speed in m s^-1."""

    temperature = _as_float64("T_kin", T_kin)
    if not np.isfinite(reduced_mass) or reduced_mass <= 0.0:
        raise ValueError("reduced_mass must be finite and positive")
    if np.any(temperature < 0.0):
        raise ValueError("T_kin must be nonnegative")

    value = np.sqrt(8.0 * constants.k * temperature / (np.pi * reduced_mass))
    return _maybe_scalar(value, (T_kin,))


def molecule_collision_rates(
    n: float | np.ndarray | list[float],
    T_kin: float | np.ndarray | list[float],
    E1: float,
    E2: float,
    g1: float,
    g2: float,
    *,
    sigma21_m: float = 2.924e-18,
    reduced_mass: float = constants.m_h2o / 2.0,
) -> CollisionRates:
    """Return molecule-molecule collision-induced rates C12 and C21."""

    density = _as_float64("n", n)
    temperature = _as_float64("T_kin", T_kin)
    if np.any(density < 0.0):
        raise ValueError("n must be nonnegative")
    if np.any(temperature <= 0.0):
        raise ValueError("T_kin must be positive")
    if not np.isfinite(sigma21_m) or sigma21_m < 0.0:
        raise ValueError("sigma21_m must be finite and nonnegative")
    if not np.isfinite(E1) or not np.isfinite(E2) or E2 <= E1:
        raise ValueError("E2 must be finite and greater than E1")
    if not np.isfinite(g1) or g1 <= 0.0:
        raise ValueError("g1 must be finite and positive")
    if not np.isfinite(g2) or g2 <= 0.0:
        raise ValueError("g2 must be finite and positive")

    try:
        v_th = molecule_thermal_velocity(temperature, reduced_mass=reduced_mass)
        C21 = density * v_th * sigma21_m
        C12 = C21 * (g2 / g1) * np.exp(-(E2 - E1) / (constants.k * temperature))
    except ValueError as exc:
        raise ValueError("n and T_kin must be broadcastable to a common shape") from exc
    return CollisionRates(
        C12=_maybe_scalar(np.asarray(C12, dtype=np.float64), (n, T_kin)),
        C21=_maybe_scalar(np.asarray(C21, dtype=np.float64), (n, T_kin)),
    )


def molecule_collision_rates_for(
    *,
    coma,
    line,
    sigma21_m: float = 2.924e-18,
    reduced_mass: float = constants.m_h2o / 2.0,
) -> CollisionRates:
    """Return molecule-molecule rates from a coma and line context."""

    return molecule_collision_rates(
        coma.props[IDEN],
        coma.props[ITEMP],
        line.E_lower,
        line.E_upper,
        line.g_lower,
        line.g_upper,
        sigma21_m=sigma21_m,
        reduced_mass=reduced_mass,
    )


def electron_mean_velocity(T_e: float | np.ndarray | list[float]) -> float | np.ndarray:
    """Return electron mean thermal speed in m s^-1."""

    temperature = _as_float64("T_e", T_e)
    if np.any(temperature < 0.0):
        raise ValueError("T_e must be nonnegative")

    value = np.sqrt(8.0 * constants.k * temperature / (np.pi * constants.m_e))
    return _maybe_scalar(value, (T_e,))


def electron_cross_section(A21: float, nu: float) -> float:
    """Return Itikawa electron-impact de-excitation cross-section in m^2."""

    if not np.isfinite(A21) or A21 < 0.0:
        raise ValueError("A21 must be finite and nonnegative")
    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError("nu must be finite and positive")

    return (
        constants.m_e
        * constants.e**2
        * constants.c**3
        * A21
        / (16.0 * np.pi**2 * constants.epsilon0 * constants.h**2 * nu**4)
    )


def electron_collision_rates(
    n_e: float | np.ndarray | list[float],
    T_e: float | np.ndarray | list[float],
    A21: float,
    nu: float,
    g1: float,
    g2: float,
) -> CollisionRates:
    """Return molecule-electron collision-induced rates C12 and C21."""

    electron_density = _as_float64("n_e", n_e)
    temperature = _as_float64("T_e", T_e)
    if np.any(electron_density < 0.0):
        raise ValueError("n_e must be nonnegative")
    if np.any(temperature <= 0.0):
        raise ValueError("T_e must be positive")
    if not np.isfinite(g1) or g1 <= 0.0:
        raise ValueError("g1 must be finite and positive")
    if not np.isfinite(g2) or g2 <= 0.0:
        raise ValueError("g2 must be finite and positive")

    try:
        mean_velocity = electron_mean_velocity(temperature)
        sigma21_e = electron_cross_section(A21, nu)
        a21 = constants.h * nu / (2.0 * constants.k * temperature)
        k0 = K0(a21)
        C21 = 2.0 * electron_density * mean_velocity * sigma21_e * a21 * np.exp(a21) * k0
        C12 = (
            2.0
            * electron_density
            * (g2 / g1)
            * mean_velocity
            * sigma21_e
            * a21
            * np.exp(-a21)
            * k0
        )
    except ValueError as exc:
        raise ValueError("n_e and T_e must be broadcastable to a common shape") from exc
    return CollisionRates(
        C12=_maybe_scalar(np.asarray(C12, dtype=np.float64), (n_e, T_e)),
        C21=_maybe_scalar(np.asarray(C21, dtype=np.float64), (n_e, T_e)),
    )


def electron_collision_rates_for(*, coma, line) -> CollisionRates:
    """Return molecule-electron rates from a coma and line context."""

    return electron_collision_rates(
        coma.props[IELE],
        coma.props[ITEL],
        line.A21,
        line.frequency_hz,
        line.g_lower,
        line.g_upper,
    )


def solar_pumping_rates(
    r_h: float,
    *,
    G21_1au: float = 1.423e-5,
    G12_1au: float = 1.654e-5,
) -> SolarPumpingRates:
    """Return solar pumping rates scaled by inverse heliocentric distance squared."""

    if not np.isfinite(r_h) or r_h <= 0.0:
        raise ValueError("r_h must be finite and positive")
    if not np.isfinite(G21_1au) or G21_1au < 0.0:
        raise ValueError("G21_1au must be finite and nonnegative")
    if not np.isfinite(G12_1au) or G12_1au < 0.0:
        raise ValueError("G12_1au must be finite and nonnegative")

    scale = r_h**-2
    return SolarPumpingRates(G12=G12_1au * scale, G21=G21_1au * scale)


def solar_pumping_rates_for(
    *,
    line,
    coma=None,
    r_h: float | None = None,
    G21_1au: float = 1.423e-5,
    G12_1au: float = 1.654e-5,
) -> SolarPumpingRates:
    """Return solar pumping rates from a coma context and line context.

    ``r_h`` is accepted as an explicit override. Normal model calls should let
    the rate builder read ``coma.heliocentric_distance``.
    """

    del line
    if r_h is None:
        if coma is None or getattr(coma, "heliocentric_distance", None) is None:
            raise ValueError("r_h must be supplied or coma.heliocentric_distance must be set")
        r_h = coma.heliocentric_distance
    return solar_pumping_rates(float(r_h), G21_1au=G21_1au, G12_1au=G12_1au)


def transition_rates_for(
    *,
    coma,
    line,
    r_h: float | None = None,
    sigma21_m: float = 2.924e-18,
    reduced_mass: float = constants.m_h2o / 2.0,
    G21_1au: float = 1.423e-5,
    G12_1au: float = 1.654e-5,
) -> TwoLevelTransitionRates:
    """Return all two-level transition rates from coma and line contexts."""

    molecule = molecule_collision_rates_for(
        coma=coma,
        line=line,
        sigma21_m=sigma21_m,
        reduced_mass=reduced_mass,
    )
    electron = electron_collision_rates_for(coma=coma, line=line)
    solar = solar_pumping_rates_for(
        line=line,
        coma=coma,
        r_h=r_h,
        G21_1au=G21_1au,
        G12_1au=G12_1au,
    )
    return TwoLevelTransitionRates(molecule=molecule, electron=electron, solar=solar)
