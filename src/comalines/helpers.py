"""Radiative-transfer helper functions."""

from __future__ import annotations

import numpy as np

from .constants import constants


def _as_float64(name: str, value: float | np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _maybe_scalar(value: np.ndarray, scalar_inputs: tuple[object, ...]) -> float | np.ndarray:
    return float(value) if all(np.isscalar(item) for item in scalar_inputs) else value


def _i0(x: np.ndarray) -> np.ndarray:
    """Approximate modified Bessel function I0 using Cephes coefficients."""

    ax = np.abs(x)
    value = np.empty_like(ax, dtype=np.float64)

    small = ax < 3.75
    y = (ax[small] / 3.75) ** 2
    value[small] = 1.0 + y * (
        3.5156229
        + y * (
            3.0899424
            + y * (1.2067492 + y * (0.2659732 + y * (0.0360768 + y * 0.0045813)))
        )
    )

    y = 3.75 / ax[~small]
    value[~small] = (
        np.exp(ax[~small])
        / np.sqrt(ax[~small])
        * (
            0.39894228
            + y
            * (
                0.01328592
                + y
                * (
                    0.00225319
                    + y
                    * (
                        -0.00157565
                        + y
                        * (
                            0.00916281
                            + y
                            * (
                                -0.02057706
                                + y * (0.02635537 + y * (-0.01647633 + y * 0.00392377))
                            )
                        )
                    )
                )
            )
        )
    )
    return value


def K0(x: float | np.ndarray | list[float]) -> float | np.ndarray:
    """Approximate modified Bessel function K0 for positive real arguments."""

    argument = _as_float64("x", x)
    if np.any(argument <= 0.0):
        raise ValueError("x must be positive")

    value = np.empty_like(argument, dtype=np.float64)
    small = argument <= 2.0

    y = argument[small] ** 2 / 4.0
    value[small] = -np.log(argument[small] / 2.0) * _i0(argument[small]) + (
        -0.57721566
        + y
        * (
            0.42278420
            + y
            * (
                0.23069756
                + y
                * (
                    0.03488590
                    + y * (0.00262698 + y * (0.00010750 + y * 0.00000740))
                )
            )
        )
    )

    y = 2.0 / argument[~small]
    value[~small] = (
        np.exp(-argument[~small])
        / np.sqrt(argument[~small])
        * (
            1.25331414
            + y
            * (
                -0.07832358
                + y
                * (
                    0.02189568
                    + y
                    * (
                        -0.01062446
                        + y * (0.00587872 + y * (-0.00251540 + y * 0.00053208))
                    )
                )
            )
        )
    )
    return _maybe_scalar(value, (x,))


def nu0(
    E_up: float | np.ndarray | list[float],
    E_low: float | np.ndarray | list[float],
) -> float | np.ndarray:
    """Return transition frequency in Hz from upper and lower level energies in J."""

    upper_energy = _as_float64("E_up", E_up)
    lower_energy = _as_float64("E_low", E_low)
    try:
        frequency = (upper_energy - lower_energy) / constants.h
    except ValueError as exc:
        raise ValueError("E_up and E_low must be broadcastable to a common shape") from exc
    if np.any(frequency <= 0.0):
        raise ValueError("E_up must be greater than E_low")
    return _maybe_scalar(np.asarray(frequency, dtype=np.float64), (E_up, E_low))


def B21(A21: float, nu: float | np.ndarray | list[float]) -> float | np.ndarray:
    """Return the Einstein B21 coefficient from A21 and transition frequency."""

    if not np.isfinite(A21) or A21 < 0.0:
        raise ValueError("A21 must be finite and nonnegative")
    frequency = _as_float64("nu", nu)
    if np.any(frequency <= 0.0):
        raise ValueError("nu must be positive")

    value = constants.c**2 / (2.0 * constants.h * frequency**3) * A21
    return _maybe_scalar(value, (nu,))


def B12(
    A21: float,
    nu: float | np.ndarray | list[float],
    g1: float,
    g2: float,
) -> float | np.ndarray:
    """Return the Einstein B12 coefficient from A21, frequency, and degeneracies."""

    if not np.isfinite(g1) or g1 <= 0.0:
        raise ValueError("g1 must be finite and positive")
    if not np.isfinite(g2) or g2 <= 0.0:
        raise ValueError("g2 must be finite and positive")

    value = (g2 / g1) * B21(A21=A21, nu=nu)
    return _maybe_scalar(np.asarray(value, dtype=np.float64), (nu,))


def B_nu(
    nu: float | np.ndarray | list[float],
    T: float | np.ndarray | list[float],
) -> float | np.ndarray:
    r"""Return the Planck black-body function in W m^-2 Hz^-1 sr^-1."""

    frequency = _as_float64("nu", nu)
    temperature = _as_float64("T", T)
    if np.any(frequency <= 0.0):
        raise ValueError("nu must be positive")
    if np.any(temperature <= 0.0):
        raise ValueError("T must be positive")

    try:
        exponent = constants.h * frequency / (constants.k * temperature)
        value = (
            2.0
            * constants.h
            * frequency**3
            / constants.c**2
            * (np.exp(exponent) - 1.0) ** -1
        )
    except ValueError as exc:
        raise ValueError("nu and T must be broadcastable to a common shape") from exc
    return _maybe_scalar(np.asarray(value, dtype=np.float64), (nu, T))


def Tex(
    nu: float,
    n1: float | np.ndarray | list[float],
    n2: float | np.ndarray | list[float],
    g1: float,
    g2: float,
) -> float | np.ndarray:
    """Return two-level excitation temperature in K.

    Level 1 is the lower state and level 2 is the upper state, so
    ``n2 / n1 = (g2 / g1) * exp(-h nu / k Tex)``.
    """

    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError("nu must be finite and positive")
    if not np.isfinite(g1) or g1 <= 0.0:
        raise ValueError("g1 must be finite and positive")
    if not np.isfinite(g2) or g2 <= 0.0:
        raise ValueError("g2 must be finite and positive")

    lower_density = _as_float64("n1", n1)
    upper_density = _as_float64("n2", n2)
    if np.any(lower_density <= 0.0):
        raise ValueError("n1 must be positive")
    if np.any(upper_density <= 0.0):
        raise ValueError("n2 must be positive")

    try:
        ratio = lower_density * g2 / (upper_density * g1)
        if np.any(ratio <= 0.0):
            raise ValueError("population ratio must be positive")
        denominator = np.log(ratio)
        if np.any(denominator == 0.0):
            raise ValueError("excitation temperature is singular for the given populations")
        value = constants.h * nu / (constants.k * denominator)
    except ValueError as exc:
        if str(exc):
            raise
        raise ValueError("n1 and n2 must be broadcastable to a common shape") from exc
    return _maybe_scalar(np.asarray(value, dtype=np.float64), (n1, n2))


def Tau(
    A21: float,
    nu: float,
    g1: float,
    g2: float,
    n1: float | np.ndarray | list[float],
    n2: float | np.ndarray | list[float],
    phi_nu: float | np.ndarray | list[float],
    ds: float | np.ndarray | list[float],
) -> float | np.ndarray:
    """Return optical depth for a two-level transition along a path length.

    Uses ``tau = h nu / (4 pi) * (n1 B12 - n2 B21) * phi_nu * ds``.
    """

    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError("nu must be finite and positive")

    lower_density = _as_float64("n1", n1)
    upper_density = _as_float64("n2", n2)
    profile = _as_float64("phi_nu", phi_nu)
    path_length = _as_float64("ds", ds)
    if np.any(lower_density < 0.0):
        raise ValueError("n1 must be nonnegative")
    if np.any(upper_density < 0.0):
        raise ValueError("n2 must be nonnegative")
    if np.any(profile < 0.0):
        raise ValueError("phi_nu must be nonnegative")
    if np.any(path_length < 0.0):
        raise ValueError("ds must be nonnegative")

    try:
        value = (
            constants.h
            * nu
            / (4.0 * np.pi)
            * (lower_density * B12(A21=A21, nu=nu, g1=g1, g2=g2) - upper_density * B21(A21, nu))
            * profile
            * path_length
        )
    except ValueError as exc:
        raise ValueError("n1, n2, phi_nu, and ds must be broadcastable") from exc
    return _maybe_scalar(np.asarray(value, dtype=np.float64), (n1, n2, phi_nu, ds))
