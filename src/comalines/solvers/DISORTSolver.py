"""PyDISORT-backed monochromatic line transfer solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import numpy as np

from ..comae import Comae
from ..constants import constants
from ..optics import LineOptics
from ._transfer_common import RadiativeTransferResult, validate_mean_intensity


@dataclass(slots=True)
class DISORTSolver:
    """Real PyDISORT backend using Tex as the Planck source temperature."""

    n_streams: int = 16
    n_moments: int | None = None
    n_phase: int | None = None
    single_scattering_albedo: float = 0.0
    top_isotropic_intensity: float = 0.0
    top_beam_flux: float = 0.0
    beam_mu: float = 1.0
    surface_albedo: float = 0.0
    use_planck_source: bool = True
    top_temperature: float = 0.0
    top_emissivity: float = 0.0
    allow_negative_opacity: bool = False
    allow_fallback: bool = True
    mean_intensity_floor: float | np.ndarray = 0.0
    pydisort_module: Any | None = field(default=None, repr=False)
    torch_module: Any | None = field(default=None, repr=False)

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        try:
            mean_intensity, metadata = self._run_pydisort(coma=coma, line=line)
        except (ImportError, ModuleNotFoundError) as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    "DISORTSolver requires pydisort and torch. Install the PyDISORT backend "
                    "or set allow_fallback=True."
                ) from exc
            mean_intensity = validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
            metadata = {
                "scheme": "disort",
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

    def run_frequency_bin(
        self,
        *,
        coma: Comae,
        line: Any,
        frequency_hz: float,
        alpha: Any,
        tau: Any,
        tex: Any,
        spectral_bin_width_hz: float,
        geometry: Any = None,
    ) -> RadiativeTransferResult:
        """Run PyDISORT for one precomputed frequency bin."""

        try:
            mean_intensity, metadata = self._run_pydisort_bin(
                coma=coma,
                line=line,
                frequency_hz=frequency_hz,
                alpha=alpha,
                tau=tau,
                tex=tex,
                spectral_bin_width_hz=spectral_bin_width_hz,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    "DISORTSolver requires pydisort and torch. Install the PyDISORT backend "
                    "or set allow_fallback=True."
                ) from exc
            mean_intensity = validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
            metadata = {
                "scheme": "disort",
                "backend": "pydisort",
                "status": "fallback",
                "reason": f"{type(exc).__name__}: {exc}",
                "frequency_hz": float(frequency_hz),
                "spectral_bin_width_hz": float(spectral_bin_width_hz),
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

    def _run_pydisort(self, *, coma: Comae, line: Any) -> tuple[np.ndarray, dict[str, Any]]:
        self._validate_configuration()

        frequency = self._line_frequency(line)
        optics = LineOptics(coma=coma, line=line, frequency_hz=frequency).evaluate()
        alpha = np.asarray(optics.alpha, dtype=np.float64)
        tau = np.asarray(optics.tau, dtype=np.float64)
        tex = np.asarray(optics.Tex, dtype=np.float64)
        if alpha.shape != (coma.ncell,) or tau.shape != (coma.ncell,) or tex.shape != (coma.ncell,):
            raise ValueError("LineOptics must return one monochromatic value per cell")
        if not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(tau)) or not np.all(np.isfinite(tex)):
            raise ValueError("DISORTSolver optics must contain only finite values")
        if np.any(tau < 0.0):
            raise ValueError("tau must be nonnegative")
        if np.any(tex <= 0.0):
            raise ValueError("Tex must be positive for PyDISORT Planck source")
        if np.any(alpha < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("DISORTSolver requires nonnegative opacity")
            alpha = np.maximum(alpha, 0.0)

        pydisort = self.pydisort_module or import_module("pydisort")
        torch = self.torch_module or import_module("torch")

        outer_to_inner = np.argsort(coma.xcell)[::-1]
        inner_to_original = np.empty_like(outer_to_inner)
        inner_to_original[outer_to_inner] = np.arange(coma.ncell)
        # cell_width = np.abs(np.diff(coma.xbound))
        optical_depth = tau[outer_to_inner][np.newaxis, :]

        wave_lower, wave_upper, spectral_bin_width_hz = self._frequency_to_wavenumber_bounds(frequency)
        mu, _ = self.gaussian_quadrature_streams(nstreams=self.n_streams)
        user_tau = self._user_tau_from_optics_tau(tau[outer_to_inner])
        n_moments = self.n_moments or mu.size
        n_phase = self.n_phase or mu.size
        options = self._build_disort_options(
            pydisort=pydisort,
            nlayer=coma.ncell,
            user_tau=user_tau,
            user_mu=mu,
            wave_lower=wave_lower,
            wave_upper=wave_upper,
            nmom=n_moments,
            nphase=n_phase,
        )
        disort = pydisort.Disort(options)
        properties = self._build_optical_properties(
            pydisort=pydisort,
            tau_profile=optical_depth[0],
            nmom=n_moments,
        )
        properties = torch.as_tensor(properties, dtype=getattr(torch, "float64", None))
        temf = torch.as_tensor(
            self._layer_boundary_temperatures(tex[outer_to_inner]).reshape(1, coma.ncell + 1),
            dtype=getattr(torch, "float64", None),
        )
        fisot = self.top_isotropic_intensity * spectral_bin_width_hz
        background_temperature_K = self.top_temperature
        disort.forward(
            properties,
            temf=temf,
            umu0=self._torch_tensor(torch, [1.0]),
            phi0=self._torch_tensor(torch, [0.0]),
            fbeam=self._torch_tensor(torch, [[0.0]]),
            albedo=self._torch_tensor(torch, [[self.surface_albedo]]),
            fluor=self._torch_tensor(torch, [[0.0]]),
            fisot=self._torch_tensor(torch, [[fisot]]),
            temis=self._torch_tensor(torch, [[self.top_emissivity]]),
            ttemp=self._torch_tensor(torch, [background_temperature_K]),
            btemp=self._torch_tensor(torch, [background_temperature_K]),
        )
        layer_mean = self._layer_mean_intensity(disort=disort, n_layer=coma.ncell)
        layer_mean = layer_mean / spectral_bin_width_hz
        layer_mean = layer_mean[:, inner_to_original]
        mean_intensity = layer_mean[0]
        # mean_intensity = mean_intensity/100.0 * constants.c  # convert from W m^-2 cm sr^-1 to W m^-2 Hz^-1 sr^-1

        return np.asarray(mean_intensity, dtype=np.float64), {
            "scheme": "disort",
            "backend": "pydisort",
            "status": "ok",
            "n_streams": self.n_streams,
            "frequency_hz": frequency,
            "phi_frequency_hz": frequency,
            "wave_lower_cm^-1": wave_lower,
            "wave_upper_cm^-1": wave_upper,
            "spectral_bin_width_hz": float(spectral_bin_width_hz),
            "tau_order": "outmost_to_inner",
            "source": "planck_tex",
            "source_temperature": "Tex",
            "angular_average": "gather_rad gauss_legendre_streams",
            "surface_albedo": self.surface_albedo,
            "beam": "none" if self.top_beam_flux == 0.0 else "top_beam_flux",
            "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
        }

    def _run_pydisort_bin(
        self,
        *,
        coma: Comae,
        line: Any,
        frequency_hz: float,
        alpha: Any,
        tau: Any,
        tex: Any,
        spectral_bin_width_hz: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._validate_configuration()

        frequency = self._validate_frequency(frequency_hz)
        bin_width = self._validate_bin_width(spectral_bin_width_hz)
        opacity = np.asarray(alpha, dtype=np.float64)
        tau_array = np.asarray(tau, dtype=np.float64)
        tex_array = np.asarray(tex, dtype=np.float64)
        if opacity.shape != (coma.ncell,) or tau_array.shape != (coma.ncell,) or tex_array.shape != (coma.ncell,):
            raise ValueError("alpha, tau, and tex must each have shape (ncell,)")
        if not np.all(np.isfinite(opacity)) or not np.all(np.isfinite(tau_array)) or not np.all(np.isfinite(tex_array)):
            raise ValueError("DISORTSolver bin inputs must contain only finite values")
        if np.any(tau_array < 0.0):
            raise ValueError("tau must be nonnegative")
        if np.any(tex_array <= 0.0):
            raise ValueError("Tex must be positive for PyDISORT Planck source")
        if np.any(opacity < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("DISORTSolver requires nonnegative opacity")
            opacity = np.maximum(opacity, 0.0)

        pydisort = self.pydisort_module or import_module("pydisort")
        torch = self.torch_module or import_module("torch")

        outer_to_inner = np.argsort(coma.xcell)[::-1]
        inner_to_original = np.empty_like(outer_to_inner)
        inner_to_original[outer_to_inner] = np.arange(coma.ncell)
        cell_width = np.abs(np.diff(coma.xbound))
        optical_depth = tau_array[outer_to_inner][np.newaxis, :]
        user_tau = self._user_tau_from_optics_tau(tau_array[outer_to_inner])

        wave_lower, wave_upper, spectral_bin_width_hz = self._frequency_to_wavenumber_bounds(
            frequency,
            bin_width,
        )
        mu, _ = self.gaussian_quadrature_streams(nstreams=self.n_streams)
        n_moments = self.n_moments or mu.size
        n_phase = self.n_phase or mu.size
        options = self._build_disort_options(
            pydisort=pydisort,
            nlayer=coma.ncell,
            user_tau=user_tau,
            user_mu=mu,
            wave_lower=wave_lower,
            wave_upper=wave_upper,
            nmom=n_moments,
            nphase=n_phase,
        )
        disort = pydisort.Disort(options)
        properties = self._build_optical_properties(
            pydisort=pydisort,
            tau_profile=optical_depth[0],
            nmom=n_moments,
        )
        properties = torch.as_tensor(properties, dtype=getattr(torch, "float64", None))
        temf = torch.as_tensor(
            self._layer_boundary_temperatures(tex_array[outer_to_inner]).reshape(1, coma.ncell + 1),
            dtype=getattr(torch, "float64", None),
        )
        fisot = self.top_isotropic_intensity * spectral_bin_width_hz
        background_temperature_K = self.top_temperature
        disort.forward(
            properties,
            temf=temf,
            umu0=self._torch_tensor(torch, [1.0]),
            phi0=self._torch_tensor(torch, [0.0]),
            fbeam=self._torch_tensor(torch, [[0.0]]),
            albedo=self._torch_tensor(torch, [[self.surface_albedo]]),
            fluor=self._torch_tensor(torch, [[0.0]]),
            fisot=self._torch_tensor(torch, [[fisot]]),
            temis=self._torch_tensor(torch, [[self.top_emissivity]]),
            ttemp=self._torch_tensor(torch, [background_temperature_K]),
            btemp=self._torch_tensor(torch, [background_temperature_K]),
        )

        layer_mean = self._layer_mean_intensity(disort=disort, n_layer=coma.ncell)
        layer_mean = layer_mean / spectral_bin_width_hz
        layer_mean = layer_mean[:, inner_to_original]
        mean_intensity = layer_mean[0]

        return np.asarray(mean_intensity, dtype=np.float64), {
            "scheme": "disort",
            "backend": "pydisort",
            "status": "ok",
            "n_streams": self.n_streams,
            "frequency_hz": frequency,
            "wave_lower_cm^-1": wave_lower,
            "wave_upper_cm^-1": wave_upper,
            "spectral_bin_width_hz": float(spectral_bin_width_hz),
            "tau_order": "outmost_to_inner",
            "source": "planck_tex",
            "source_temperature": "Tex",
            "angular_average": "gather_rad gauss_legendre_streams",
            "surface_albedo": self.surface_albedo,
            "beam": "none" if self.top_beam_flux == 0.0 else "top_beam_flux",
            "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
            "input_opacity": "precomputed_frequency_bin",
        }

    def _validate_configuration(self) -> None:
        if self.n_streams < 2 or self.n_streams % 2 != 0:
            raise ValueError("n_streams must be an even integer greater than or equal to 2")
        if not 0.0 <= self.single_scattering_albedo <= 1.0:
            raise ValueError("single_scattering_albedo must be between 0 and 1")
        if not 0.0 <= self.surface_albedo <= 1.0:
            raise ValueError("surface_albedo must be between 0 and 1")
        if not -1.0 <= self.beam_mu <= 1.0 or self.beam_mu == 0.0:
            raise ValueError("beam_mu must be in [-1, 1] and nonzero")
        if self.top_isotropic_intensity < 0.0 or self.top_beam_flux < 0.0:
            raise ValueError("top boundary intensities must be nonnegative")
        if self.top_temperature < 0.0:
            raise ValueError("top_temperature must be nonnegative")
        if not 0.0 <= self.top_emissivity <= 1.0:
            raise ValueError("top_emissivity must be between 0 and 1")
        if not self.use_planck_source:
            raise ValueError("DISORTSolver uses PyDISORT Planck source from Tex; use_planck_source must be True")

    @staticmethod
    def _line_frequency(line: Any) -> float:
        frequency = float(getattr(line, "frequency_hz"))
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ValueError("line.frequency_hz must be finite and positive")
        return frequency

    @staticmethod
    def _validate_frequency(frequency: float) -> float:
        value = float(frequency)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("frequency_hz must be finite and positive")
        return value

    @staticmethod
    def _validate_bin_width(width: float) -> float:
        value = float(width)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError("spectral_bin_width_hz must be finite and positive")
        return value

    @staticmethod
    def _frequency_to_wavenumber_bounds(
        frequency: float,
        spectral_bin_width_hz: float | None = None,
    ) -> tuple[list[float], list[float], float]:
        if spectral_bin_width_hz is None:
            center = float(frequency) / constants.c / 100.0
            return [center], [center], float(constants.c * 100.0)

        bin_width = DISORTSolver._validate_bin_width(spectral_bin_width_hz)
        lower_frequency = float(frequency) - 0.5 * bin_width
        upper_frequency = float(frequency) + 0.5 * bin_width
        if lower_frequency <= 0.0:
            raise ValueError("frequency bin lower edge must be positive")
        return (
            [lower_frequency / constants.c / 100.0],
            [upper_frequency / constants.c / 100.0],
            bin_width,
        )

    @staticmethod
    def _layer_to_level_values(layer_values: np.ndarray) -> np.ndarray:
        values = np.asarray(layer_values, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError("layer_values must be one-dimensional")
        if values.size == 0:
            raise ValueError("layer_values must not be empty")
        levels = np.empty(values.size + 1, dtype=np.float64)
        levels[0] = values[0]
        levels[-1] = values[-1]
        if values.size > 1:
            levels[1:-1] = 0.5 * (values[:-1] + values[1:])
        return levels

    @staticmethod
    def gaussian_quadrature_streams(*, nstreams: int) -> tuple[np.ndarray, np.ndarray]:
        if int(nstreams) != nstreams or nstreams < 1:
            raise ValueError("nstreams must be a positive integer")
        mu, weights = np.polynomial.legendre.leggauss(int(nstreams))
        return np.ascontiguousarray(mu), np.ascontiguousarray(weights)

    @staticmethod
    def _user_tau_from_optics_tau(tau_profile: Any) -> np.ndarray:
        """Return the already-cumulative optics tau as the DISORT user grid."""

        tau = np.asarray(tau_profile, dtype=np.float64)
        if tau.ndim != 1:
            raise ValueError("optics.tau must be one-dimensional for one DISORT solve")
        if tau.size == 0:
            raise ValueError("optics.tau must not be empty")
        if not np.all(np.isfinite(tau)):
            raise ValueError("optics.tau must contain only finite values")
        if np.any(tau < 0.0):
            raise ValueError("optics.tau must be nonnegative")
        return np.ascontiguousarray(tau)

    @staticmethod
    def _layer_boundary_temperatures(layer_values: np.ndarray) -> np.ndarray:
        return DISORTSolver._layer_to_level_values(layer_values)

    def _build_disort_options(
        self,
        *,
        pydisort: Any,
        nlayer: int,
        user_tau: np.ndarray,
        user_mu: np.ndarray,
        wave_lower: list[float],
        wave_upper: list[float],
        nmom: int,
        nphase: int,
    ) -> Any:
        options = pydisort.DisortOptions().header("ComaLines DISORT")
        options.flags("lamber,quiet,planck,usrtau,usrang")

        self._call_option_if_available(options, "nwave", 1)
        self._call_option_if_available(options, "ncol", 1)
        self._call_option_if_available(options, "wave_lower", wave_lower)
        self._call_option_if_available(options, "wave_upper", wave_upper)

        ds = options.ds()
        ds.nlyr = int(nlayer)
        ds.nstr = int(user_mu.size)
        ds.nmom = int(nmom)
        ds.nphase = int(nphase)

        options.user_tau(np.asarray(user_tau, dtype=np.float64))
        options.user_mu(np.asarray(user_mu, dtype=np.float64))
        options.user_phi(np.array([0.0], dtype=np.float64))

        return options

    def _build_optical_properties(self, *, pydisort: Any, tau_profile: np.ndarray, nmom: int) -> np.ndarray:
        tau = np.asarray(tau_profile, dtype=np.float64)
        if tau.ndim != 1:
            raise ValueError("DISORT layer optical-depth profile must be one-dimensional")
        if not np.all(np.isfinite(tau)) or np.any(tau < 0.0):
            raise ValueError("DISORT layer optical-depth profile must be finite and nonnegative")

        properties = np.zeros((1, 1, tau.size, 2 + int(nmom)), dtype=np.float64)
        properties[0, 0, :, 0] = tau
        properties[0, 0, :, 1] = 0.
        if nmom > 0:
            moments = self._tensor_to_numpy(pydisort.scattering_moments(int(nmom), "isotropic"))
            properties[0, 0, :, 2:] = moments.reshape(1, int(nmom))
        return properties

    @staticmethod
    def _call_option_if_available(options: Any, name: str, value: Any) -> None:
        method = getattr(options, name, None)
        if callable(method):
            method(value)

    @staticmethod
    def _set_option_grid(options: Any, names: tuple[str, ...], value: np.ndarray) -> None:
        for name in names:
            method = getattr(options, name, None)
            if callable(method):
                method(value)
                return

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

    def _level_mean_intensity(self, *, disort: Any, n_level: int) -> np.ndarray:
        return self._mean_intensity_from_gather_rad(disort=disort, n_layer=n_level)

    def _layer_mean_intensity(self, *, disort: Any, n_layer: int) -> np.ndarray:
        return self._mean_intensity_from_gather_rad(disort=disort, n_layer=n_layer)

    def _mean_intensity_from_gather_rad(self, *, disort: Any, n_layer: int) -> np.ndarray:
        intensity = self._tensor_to_numpy(disort.gather_rad())
        print(f"gather_rad output shape: {intensity.shape}")
        while intensity.ndim > 2:
            intensity = intensity[0]
        if intensity.ndim != 2:
            raise ValueError(f"pydisort gather_rad must reduce to 2D, got shape {intensity.shape}")

        if intensity.shape[0] == n_layer + 1:
            intensity = 0.5 * (intensity[:-1, :] + intensity[1:, :])
        elif intensity.shape[0] != n_layer and intensity.shape[1] in (n_layer, n_layer + 1):
            intensity = intensity.T
            if intensity.shape[0] == n_layer + 1:
                intensity = 0.5 * (intensity[:-1, :] + intensity[1:, :])
        if intensity.shape[0] != n_layer:
            raise ValueError(f"pydisort gather_rad has shape {intensity.shape}, expected {n_layer} layers")

        _, weights = np.polynomial.legendre.leggauss(intensity.shape[1])
        return (intensity @ weights / 2.0)[np.newaxis, :]

    @staticmethod
    def _find_axis(shape: tuple[int, ...], size: int, label: str) -> int:
        for axis in range(len(shape) - 1, -1, -1):
            if shape[axis] == size:
                return axis
        raise ValueError(f"pydisort gather_rad returned no {label} axis of length {size}")

    @staticmethod
    def _has_axis(shape: tuple[int, ...], size: int) -> bool:
        return any(axis_size == size for axis_size in shape)
