"""Line-profile models for spectral line-shape calculations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .constants import constants


def _as_float64(name: str, value: float | np.ndarray | list[float]) -> np.ndarray:
    """Convert numerical input to float64 and reject non-finite values."""

    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _maybe_scalar(value: np.ndarray, scalar_inputs: tuple[object, ...]) -> float | np.ndarray:
    """Preserve scalar output when every user input was scalar."""

    return float(value) if all(np.isscalar(item) for item in scalar_inputs) else value


@dataclass(frozen=True)
class LineProfile(ABC):
    """Base class for line-shape models."""

    @abstractmethod
    def phi(
        self,
        velocity: float | np.ndarray | list[float],
        temperature: float | np.ndarray | list[float],
        line_frequency_hz: float,
        molecular_mass: float,
        frequency_hz: float | np.ndarray | list[float] | None = None,
    ) -> float | np.ndarray:
        """Return normalized profile values in Hz^-1."""


@dataclass(frozen=True)
class GaussianLineProfile(LineProfile):
    """Thermal Gaussian line profile with a first-order Doppler shift.

    Positive velocity shifts the line center to lower observed frequency with
    ``nu_center = nu0 * (1 - velocity / c)``. ``frequency_hz`` is the evaluation
    grid and may be scalar or one-dimensional. If omitted, the profile is
    evaluated at ``nu0``.
    """

    frequency_hz: float | np.ndarray | list[float] | None = None
    molecular_mass: float = constants.m_h2o

    def __post_init__(self) -> None:
        """Validate stored spectral sampling and molecular mass."""

        if self.frequency_hz is not None:
            frequency = _as_float64("frequency_hz", self.frequency_hz)
            if np.any(frequency <= 0.0):
                raise ValueError("frequency_hz must be positive")
            object.__setattr__(self, "frequency_hz", np.ascontiguousarray(frequency))
        if not np.isfinite(self.molecular_mass) or self.molecular_mass <= 0.0:
            raise ValueError("molecular_mass must be finite and positive")

    def phi(
        self,
        velocity: float | np.ndarray | list[float],
        temperature: float | np.ndarray | list[float],
        line_frequency_hz: float,
        molecular_mass: float,
        frequency_hz: float | np.ndarray | list[float] | None = None,
    ) -> float | np.ndarray:
        """Return Gaussian profile values including Doppler shift and thermal width."""

        if not np.isfinite(line_frequency_hz) or line_frequency_hz <= 0.0:
            raise ValueError("line_frequency_hz must be finite and positive")
        if not np.isfinite(molecular_mass) or molecular_mass <= 0.0:
            raise ValueError("molecular_mass must be finite and positive")

        flow_velocity = _as_float64("velocity", velocity)
        kinetic_temperature = _as_float64("temperature", temperature)
        if np.any(kinetic_temperature <= 0.0):
            raise ValueError("temperature must be positive")

        frequency_input = frequency_hz
        if frequency_input is None:
            frequency_input = line_frequency_hz if self.frequency_hz is None else self.frequency_hz
        frequency = np.asarray(frequency_input, dtype=np.float64)
        if np.any(frequency <= 0.0):
            raise ValueError("frequency_hz must be positive")

        # Doppler-shift the line center and set the thermal Gaussian width.
        center = line_frequency_hz * (1.0 - flow_velocity / constants.c)
        sigma = line_frequency_hz / constants.c * np.sqrt(constants.k * kinetic_temperature / molecular_mass)

        if np.any(sigma <= 0.0):
            raise ValueError("thermal line width must be positive")

        # Layer-by-frequency output is the common transfer-solver shape.
        if flow_velocity.ndim == 1 and frequency.ndim == 1:
            center = center[:, np.newaxis]
            sigma = sigma[:, np.newaxis]
            frequency = frequency[np.newaxis, :]

        try:
            value = (
                np.exp(-0.5 * ((frequency - center) / sigma) ** 2)
                / (np.sqrt(2.0 * np.pi) * sigma)
            )
        except ValueError as exc:
            raise ValueError(
                "velocity, temperature, and frequency_hz must be broadcastable"
            ) from exc
        # print("GaussianLineProfile.sigma_velocity =", sigma[0]/line_frequency_hz * constants.c)
        return _maybe_scalar(np.asarray(value, dtype=np.float64), (velocity, temperature, frequency_input))


@dataclass(frozen=True)
class LeeLineProfile(LineProfile):
    """Thermal Gaussian line profile with a first-order Doppler shift.

    Positive velocity shifts the line center to lower observed frequency with
    ``nu_center = nu0 * (1 - velocity / c)``. ``frequency_hz`` is the evaluation
    grid and may be scalar or one-dimensional. If omitted, the profile is
    evaluated at ``nu0``.
    """

    frequency_hz: float | np.ndarray | list[float] | None = None
    molecular_mass: float = constants.m_h2o

    def __post_init__(self) -> None:
        """Validate stored spectral sampling and molecular mass."""

        if self.frequency_hz is not None:
            frequency = _as_float64("frequency_hz", self.frequency_hz)
            if np.any(frequency <= 0.0):
                raise ValueError("frequency_hz must be positive")
            object.__setattr__(self, "frequency_hz", np.ascontiguousarray(frequency))
        if not np.isfinite(self.molecular_mass) or self.molecular_mass <= 0.0:
            raise ValueError("molecular_mass must be finite and positive")

    def phi(
        self,
        velocity: float | np.ndarray | list[float],
        temperature: float | np.ndarray | list[float],
        line_frequency_hz: float,
        molecular_mass: float,
        frequency_hz: float | np.ndarray | list[float] | None = None,
    ) -> float | np.ndarray:
        """Return Gaussian profile values including Doppler shift and thermal width."""

        if not np.isfinite(line_frequency_hz) or line_frequency_hz <= 0.0:
            raise ValueError("line_frequency_hz must be finite and positive")
        if not np.isfinite(molecular_mass) or molecular_mass <= 0.0:
            raise ValueError("molecular_mass must be finite and positive")

        flow_velocity = _as_float64("velocity", velocity)
        kinetic_temperature = _as_float64("temperature", temperature)
        if np.any(kinetic_temperature <= 0.0):
            raise ValueError("temperature must be positive")

        frequency_input = frequency_hz
        if frequency_input is None:
            frequency_input = line_frequency_hz if self.frequency_hz is None else self.frequency_hz
        frequency = np.asarray(frequency_input, dtype=np.float64)
        if np.any(frequency <= 0.0):
            raise ValueError("frequency_hz must be positive")

        # Doppler-shift the line center and set the thermal Gaussian width.
        nu_kl = line_frequency_hz * (1.0 - flow_velocity / constants.c)
        
        u_th = np.sqrt(np.pi * constants.k * kinetic_temperature / molecular_mass)
        exp_factor = np.exp(- (constants.c * (frequency - nu_kl) / (u_th * nu_kl))**2)
        phi_kl = constants.c / (u_th * nu_kl) * exp_factor


        return _maybe_scalar(np.asarray(phi_kl, dtype=np.float64), (velocity, temperature, frequency_input))


@dataclass(frozen=True)
class VoigtLineProfile(LineProfile):
    """Placeholder for a future normalized Voigt profile."""

    frequency_hz: float | np.ndarray | list[float] | None = None
    gamma_hz: float = 1.0e3

    def __post_init__(self) -> None:
        """Validate stored spectral sampling and Lorentzian width."""

        if self.frequency_hz is not None:
            frequency = _as_float64("frequency_hz", self.frequency_hz)
            if np.any(frequency <= 0.0):
                raise ValueError("frequency_hz must be positive")
            object.__setattr__(self, "frequency_hz", np.ascontiguousarray(frequency))
        if not np.isfinite(self.gamma_hz) or self.gamma_hz <= 0.0:
            raise ValueError("gamma_hz must be finite and positive")

    def phi(
        self,
        velocity: float | np.ndarray | list[float],
        temperature: float | np.ndarray | list[float],
        line_frequency_hz: float,
        molecular_mass: float,
        frequency_hz: float | np.ndarray | list[float] | None = None,
    ) -> float | np.ndarray:
        """Raise until the Voigt normalization and broadening model are finalized."""

        raise NotImplementedError(
            "VoigtLineProfile is reserved for a future normalized Voigt implementation."
        )


@dataclass(frozen=True)
class RectangleLineProfile(LineProfile):
    """Placeholder for a future normalized rectangular profile."""

    frequency_hz: float | np.ndarray | list[float] | None = None
    width_hz: float | None = None
    width_sigma: float = 2.0

    def __post_init__(self) -> None:
        """Validate stored spectral sampling and rectangle width controls."""

        if self.frequency_hz is not None:
            frequency = _as_float64("frequency_hz", self.frequency_hz)
            if np.any(frequency <= 0.0):
                raise ValueError("frequency_hz must be positive")
            object.__setattr__(self, "frequency_hz", np.ascontiguousarray(frequency))
        if self.width_hz is not None and (not np.isfinite(self.width_hz) or self.width_hz <= 0.0):
            raise ValueError("width_hz must be finite and positive")
        if not np.isfinite(self.width_sigma) or self.width_sigma <= 0.0:
            raise ValueError("width_sigma must be finite and positive")

    def phi(
        self,
        velocity: float | np.ndarray | list[float],
        temperature: float | np.ndarray | list[float],
        line_frequency_hz: float,
        molecular_mass: float,
        frequency_hz: float | np.ndarray | list[float] | None = None,
    ) -> float | np.ndarray:
        """Raise until the rectangle width convention and normalization are finalized."""

        raise NotImplementedError(
            "RectangleLineProfile is reserved for a future normalized rectangle implementation."
        )
