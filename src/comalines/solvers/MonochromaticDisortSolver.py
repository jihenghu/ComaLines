"""PYDISORT-based radiative-transfer solver for one monochromatic coma line."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import numpy as np

from ..comae import Comae
from ..constants import constants
from ..optics import LineOptics, LineOpticsResult
from ._transfer_common import RadiativeTransferResult, validate_mean_intensity


DEFAULT_DISORT_FLAGS = "lamber,planck,usrang,usrtau"
DEFAULT_BACKGROUND_TEMPERATURE_K = 2.73
DEFAULT_SURFACE_ALBEDO = 0.0
DEFAULT_TOP_EMISSIVITY = 0.0
DEFAULT_TOP_ISOTROPIC_ILLUMINATION = 0.0


def gaussian_quadrature_streams(nstreams: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre stream cosines and weights on ``[-1, 1]``."""

    if nstreams < 2:
        raise ValueError("nstreams must be at least 2")

    mu, weights = np.polynomial.legendre.leggauss(int(nstreams))
    return (
        np.asarray(mu, dtype=np.float64),
        np.asarray(weights, dtype=np.float64),
    )


def layer_boundary_temperatures(layer_temperatures_K: np.ndarray) -> np.ndarray:
    """Interpolate layer-centered temperatures onto layer boundaries."""

    temperatures = np.asarray(layer_temperatures_K, dtype=np.float64)
    if temperatures.ndim != 1:
        raise ValueError("layer_temperatures_K must be a 1D array")
    if temperatures.size == 0:
        raise ValueError("layer_temperatures_K must not be empty")

    boundaries = np.empty(temperatures.size + 1, dtype=np.float64)
    boundaries[0] = temperatures[0]
    boundaries[-1] = temperatures[-1]
    if temperatures.size > 1:
        boundaries[1:-1] = 0.5 * (temperatures[:-1] + temperatures[1:])
    return boundaries


def _layer_boundary_temperatures(layer_temperatures_K: np.ndarray) -> np.ndarray:
    """Compatibility wrapper for the reference helper name."""

    return layer_boundary_temperatures(layer_temperatures_K)


def cumulative_user_tau(layer_tau: np.ndarray) -> np.ndarray:
    """Build monotonically increasing user optical-depth boundary locations."""

    tau = np.asarray(layer_tau, dtype=np.float64)
    if tau.ndim != 1:
        raise ValueError("layer_tau must be a 1D array")
    if np.any(tau < 0.0):
        raise ValueError(
            "DISORT requires non-negative layer optical depths; "
            "the current tau profile contains negative values."
        )

    cumulative_tau = np.empty(tau.size + 1, dtype=np.float64)
    cumulative_tau[0] = 0.0
    cumulative_tau[1:] = np.cumsum(tau)
    return cumulative_tau


def _cumulative_user_tau(layer_tau: np.ndarray) -> np.ndarray:
    """Compatibility wrapper for the reference helper name."""

    return cumulative_user_tau(layer_tau)


@dataclass(slots=True)
class MonochromaticDisortSolver:
    """PyDISORT backend using LineOptics tau, Tex Planck emission, and zero beam flux."""

    n_streams: int = 16
    frequency_hz: float | None = None
    flags: str = DEFAULT_DISORT_FLAGS
    allow_negative_opacity: bool = False
    allow_fallback: bool = True
    mean_intensity_floor: float | np.ndarray = 0.0
    background_temperature_K: float = DEFAULT_BACKGROUND_TEMPERATURE_K
    top_temperature: float | None = None
    top_emissivity: float = DEFAULT_TOP_EMISSIVITY
    top_isotropic_illumination: float = DEFAULT_TOP_ISOTROPIC_ILLUMINATION
    surface_albedo: float = DEFAULT_SURFACE_ALBEDO
    pydisort_module: Any | None = field(default=None, repr=False)
    torch_module: Any | None = field(default=None, repr=False)

    def run(
        self,
        *,
        coma: Comae,
        line: Any,
        geometry: Any = None,
        frequency_hz: float | None = None,
    ) -> RadiativeTransferResult:
        try:
            mean_intensity, metadata = self.run_pydisort(
                coma=coma,
                line=line,
                frequency_hz=frequency_hz,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    "MonochromaticDisortSolver requires pydisort and torch. "
                    "Install the PyDISORT backend or set allow_fallback=True."
                ) from exc
            mean_intensity = validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
            metadata = {
                "scheme": "monochromatic_disort",
                "backend": "pydisort",
                "status": "fallback",
                "reason": f"{type(exc).__name__}: {exc}",
            }

        mean_intensity = np.maximum(
            validate_mean_intensity(mean_intensity, coma.ncell),
            validate_mean_intensity(self.mean_intensity_floor, coma.ncell),
        )
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata=metadata,
        )

    def run_pydisort(
        self,
        *,
        coma: Comae,
        line: Any,
        frequency_hz: float | None = None,
        optics: LineOpticsResult | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Solve one monochromatic transfer problem with PYDISORT."""

        self._validate_configuration()
        pydisort = self.pydisort_module if self.pydisort_module is not None else import_module("pydisort")
        torch = self.torch_module if self.torch_module is not None else import_module("torch")

        frequency = self._resolve_frequency(line=line, frequency_hz=frequency_hz, optics=optics)
        if optics is None:
            optics = LineOptics(coma=coma, line=line, frequency_hz=frequency).evaluate()

        tau_profile, tex_profile, original_from_outer_order = self._extract_profiles(
            coma=coma,
            optics=optics,
        )

        mu, weights = gaussian_quadrature_streams(nstreams=self.n_streams)
        user_tau = cumulative_user_tau(tau_profile)
        options = self._build_disort_options(
            pydisort=pydisort,
            nlayer=coma.ncell,
            user_tau=user_tau,
            user_mu=mu,
            nu_hz=frequency,
        )

        solver = pydisort.Disort(options)
        properties = self._build_optical_properties(
            pydisort=pydisort,
            tau_profile=tau_profile,
            nmom=mu.size,
        )
        temf = layer_boundary_temperatures(tex_profile).reshape(1, coma.ncell + 1)

        solver.forward(
            self._torch_tensor(torch, properties),
            temf=self._torch_tensor(torch, temf),
            umu0=self._torch_tensor(torch, [1.0]),
            phi0=self._torch_tensor(torch, [0.0]),
            fbeam=self._torch_tensor(torch, [[0.0]]),
            albedo=self._torch_tensor(torch, [[self.surface_albedo]]),
            fluor=self._torch_tensor(torch, [[0.0]]),
            fisot=self._torch_tensor(torch, [[self.top_isotropic_illumination]]),
            temis=self._torch_tensor(torch, [[self.top_emissivity]]),
            ttemp=self._torch_tensor(torch, [self._background_temperature()]),
            btemp=self._torch_tensor(torch, [self._background_temperature()]),
        )

        intensity_levels = self._gather_intensity_levels(solver)
        if intensity_levels.shape != (coma.ncell + 1, mu.size):
            raise ValueError(
                "pydisort gather_rad() returned incompatible shape "
                f"{intensity_levels.shape}; expected {(coma.ncell + 1, mu.size)}"
            )
        intensity_layers = 0.5 * (intensity_levels[:-1, :] + intensity_levels[1:, :])
        stream_average = 0.5 * np.sum(intensity_layers * weights[np.newaxis, :], axis=1)
        mean_outer_order = stream_average / (constants.c * 100.0)
        mean_intensity = mean_outer_order[original_from_outer_order]

        metadata = {
            "scheme": "monochromatic_disort",
            "backend": "pydisort",
            "status": "ok",
            "flags": self.flags,
            "nstreams": int(mu.size),
            "stream_mu": np.array(mu, copy=True),
            "stream_weights": np.array(weights, copy=True),
            "frequency_hz": frequency,
            "wavenumber_cm^-1": frequency / (constants.c * 100.0),
            "tau_source": "LineOptics.alpha * layer_width",
            "tau_order": "outmost_to_inner",
            "tau_profile": np.array(tau_profile, copy=True),
            "user_tau": np.array(user_tau, copy=True),
            "excitation_temperature_K": np.array(tex_profile, copy=True),
            "source": "planck_tex",
            "source_temperature": "Tex",
            "beam": "zero",
            "surface_albedo": float(self.surface_albedo),
            "background_temperature_K": float(self._background_temperature()),
            "temis": float(self.top_emissivity),
            "fisot": float(self.top_isotropic_illumination),
            "angular_average": "16_point_gauss_legendre" if mu.size == 16 else "gauss_legendre",
            "radiance_conversion": "I_nu = I_(cm^-1) / (c * 100)",
            "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
        }
        return np.ascontiguousarray(mean_intensity, dtype=np.float64), metadata

    def _validate_configuration(self) -> None:
        if self.n_streams < 2:
            raise ValueError("n_streams must be at least 2")
        if not 0.0 <= float(self.surface_albedo) <= 1.0:
            raise ValueError("surface_albedo must lie in [0, 1]")
        if float(self._background_temperature()) < 0.0:
            raise ValueError("background_temperature_K must be non-negative")
        if float(self.top_emissivity) < 0.0:
            raise ValueError("top_emissivity must be non-negative")
        if float(self.top_isotropic_illumination) < 0.0:
            raise ValueError("top_isotropic_illumination must be non-negative")

    def _background_temperature(self) -> float:
        if self.top_temperature is not None:
            return float(self.top_temperature)
        return float(self.background_temperature_K)

    def _resolve_frequency(
        self,
        *,
        line: Any,
        frequency_hz: float | None,
        optics: LineOpticsResult | None,
    ) -> float:
        value = frequency_hz
        if value is None:
            value = self.frequency_hz
        if value is None and optics is not None:
            value = optics.frequency_hz
        if value is None:
            value = getattr(line, "frequency_hz")

        frequency = float(value)
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ValueError("frequency_hz must be finite and positive")
        return frequency

    def _extract_profiles(
        self,
        *,
        coma: Comae,
        optics: LineOpticsResult,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        alpha = np.asarray(optics.alpha, dtype=np.float64)
        tex = np.asarray(optics.Tex, dtype=np.float64)
        if alpha.shape != (coma.ncell,) or tex.shape != (coma.ncell,):
            raise ValueError("optics.alpha and optics.Tex must each have shape (ncell,)")
        if not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(tex)):
            raise ValueError("optics.alpha and optics.Tex must contain only finite values")
        if np.any(tex < 0.0):
            raise ValueError("DISORT Planck source requires non-negative excitation temperatures")

        layer_width = np.abs(np.diff(coma.xbound))
        layer_tau = alpha * layer_width
        if np.any(layer_tau < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("DISORT requires non-negative layer optical depths")
            layer_tau = np.maximum(layer_tau, 0.0)

        outer_to_inner = np.argsort(coma.xcell)[::-1]
        original_from_outer_order = np.empty(coma.ncell, dtype=np.int64)
        original_from_outer_order[outer_to_inner] = np.arange(coma.ncell)
        return (
            np.ascontiguousarray(layer_tau[outer_to_inner], dtype=np.float64),
            np.ascontiguousarray(tex[outer_to_inner], dtype=np.float64),
            original_from_outer_order,
        )

    def _build_disort_options(
        self,
        *,
        pydisort: Any,
        nlayer: int,
        user_tau: np.ndarray,
        user_mu: np.ndarray,
        nu_hz: float,
    ) -> Any:
        wavenumber_cm_1 = float(nu_hz) / (constants.c * 100.0)

        options = pydisort.DisortOptions()
        header = getattr(options, "header", None)
        if callable(header):
            header("ComaLines monochromatic DISORT")
        options.flags(self.flags)
        self._call_option_if_available(options, "nwave", 1)
        self._call_option_if_available(options, "ncol", 1)
        self._call_option_if_available(options, "wave_lower", np.array([wavenumber_cm_1], dtype=np.float64))
        self._call_option_if_available(options, "wave_upper", np.array([wavenumber_cm_1], dtype=np.float64))

        state = options.ds()
        state.nlyr = int(nlayer)
        state.nstr = int(user_mu.size)
        state.nmom = int(user_mu.size)
        state.nphase = 1

        options.user_tau(np.asarray(user_tau, dtype=np.float64))
        options.user_mu(np.asarray(user_mu, dtype=np.float64))
        options.user_phi(np.array([0.0], dtype=np.float64))
        return options

    def _build_optical_properties(
        self,
        *,
        pydisort: Any,
        tau_profile: np.ndarray,
        nmom: int,
    ) -> np.ndarray:
        tau = np.asarray(tau_profile, dtype=np.float64)
        if tau.ndim != 1:
            raise ValueError("tau_profile must be a 1D array")
        if not np.all(np.isfinite(tau)):
            raise ValueError("tau_profile must contain only finite values")
        if np.any(tau < 0.0):
            raise ValueError("tau_profile must be non-negative")

        nprop = 2 + int(nmom)
        properties = np.zeros((1, 1, tau.size, nprop), dtype=np.float64)
        properties[0, 0, :, 0] = tau
        properties[0, 0, :, 1] = 0.0
        properties[0, 0, :, 2:] = self._tensor_to_numpy(
            pydisort.scattering_moments(int(nmom), "isotropic")
        ).reshape(1, int(nmom))
        return properties

    def _gather_intensity_levels(self, solver: Any) -> np.ndarray:
        if not hasattr(solver, "gather_rad"):
            raise RuntimeError("pydisort result object does not provide gather_rad()")

        intensity = self._tensor_to_numpy(solver.gather_rad())
        if intensity.ndim == 5:
            intensity = intensity[0, 0, 0, :, :]
        else:
            intensity = np.squeeze(intensity)
        if intensity.ndim != 2:
            raise ValueError(f"pydisort gather_rad() must reduce to 2D, got shape {intensity.shape}")
        return np.asarray(intensity, dtype=np.float64)

    @staticmethod
    def _call_option_if_available(options: Any, name: str, value: Any) -> None:
        method = getattr(options, name, None)
        if callable(method):
            method(value)

    @staticmethod
    def _tensor_to_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            return np.asarray(value.numpy(), dtype=np.float64)
        return np.asarray(value, dtype=np.float64)

    @staticmethod
    def _torch_tensor(torch: Any, value: Any) -> Any:
        dtype = getattr(torch, "float64", None)
        if hasattr(torch, "tensor"):
            return torch.tensor(value, dtype=dtype)
        return torch.as_tensor(value, dtype=dtype)
