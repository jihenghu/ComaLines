"""Radiative-transfer solver interfaces.

This module is intentionally small at this stage: it defines a stable result
object and a switchable backend interface that non-LTE iterations can call to
obtain the layer-averaged mean intensity ``J_nu``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Protocol

import numpy as np

from ..comae import Comae
from ..constants import constants
from ..optics import LineOptics


@dataclass(frozen=True)
class RadiativeTransferResult:
    """Output from a radiative-transfer calculation."""

    coma: Comae
    line: Any
    geometry: Any
    mean_intensity: np.ndarray
    TA: np.ndarray | float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class MeanIntensityBackend(Protocol):
    """Protocol implemented by concrete transfer schemes."""

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Return a radiative-transfer result for the supplied state."""


def _validate_mean_intensity(values: Any, ncell: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(ncell, float(array), dtype=np.float64)
    if array.shape != (ncell,):
        raise ValueError(f"mean_intensity must have shape {(ncell,)}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("mean_intensity must contain only finite values")
    if np.any(array < 0.0):
        raise ValueError("mean_intensity must be nonnegative")
    return np.ascontiguousarray(array)


@dataclass(slots=True)
class RTSolver:
    """General radiative-transfer wrapper for fixed level populations."""

    transfer: MeanIntensityBackend | None = None
    default_mean_intensity: float | np.ndarray = 0.0

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Run the configured transfer backend and return ``RadiativeTransferResult``."""

        if self.transfer is not None:
            result = self.transfer.run(coma=coma, line=line, geometry=geometry)
            if not isinstance(result, RadiativeTransferResult):
                raise TypeError("transfer backend must return RadiativeTransferResult")
            mean_intensity = _validate_mean_intensity(result.mean_intensity, coma.ncell)
            return RadiativeTransferResult(
                coma=result.coma,
                line=result.line,
                geometry=result.geometry,
                mean_intensity=mean_intensity,
                TA=result.TA,
                metadata=dict(result.metadata),
            )

        mean_intensity = _validate_mean_intensity(self.default_mean_intensity, coma.ncell)
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata={"scheme": "constant_mean_intensity"},
        )


@dataclass(slots=True)
class EscapeProbabilitySolver:
    """Draft escape-probability backend.

    The current implementation supplies a configurable local ``J_nu`` floor and
    reserves the class shape for future optical-depth and escape-probability
    physics.
    """

    mean_intensity_floor: float | np.ndarray = 0.0

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        mean_intensity = _validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata={"scheme": "escape_probability", "status": "draft"},
        )


@dataclass(slots=True)
class DISORTSolver:
    """PyDISORT-backed discrete-ordinate transfer solver.

    The solver builds optical depths from ``LineOptics`` and uses pydisort for
    top-to-bottom multi-stream transport at the transition line frequency. The
    returned mean intensity is mapped back to the original ``Comae`` cell order
    for statistical equilibrium.
    """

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
    top_emissivity: float = 1.0
    allow_negative_opacity: bool = False
    allow_fallback: bool = True
    mean_intensity_floor: float | np.ndarray = 0.0
    pydisort_module: Any | None = field(default=None, repr=False)
    torch_module: Any | None = field(default=None, repr=False)

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Run pydisort and return the line-frequency mean intensity."""

        try:
            mean_intensity, metadata = self._run_pydisort(coma=coma, line=line)
        except (ImportError, ModuleNotFoundError) as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    "DISORTSolver requires pydisort and torch. Install the DISORT "
                    "requirements or set allow_fallback=True."
                ) from exc
            mean_intensity = _validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
            metadata = {
                "scheme": "disort",
                "backend": "pydisort",
                "status": "fallback",
                "reason": f"{type(exc).__name__}: {exc}",
            }

        floor = _validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
        mean_intensity = np.maximum(_validate_mean_intensity(mean_intensity, coma.ncell), floor)
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata=metadata,
        )

    def _run_pydisort(self, *, coma: Comae, line: Any) -> tuple[np.ndarray, dict[str, Any]]:
        """Build pydisort inputs, execute DISORT, and compute line-frequency ``J_nu``."""

        if self.n_streams < 2 or self.n_streams % 2 != 0:
            raise ValueError("n_streams must be an even integer greater than or equal to 2")
        if not 0.0 <= self.single_scattering_albedo <= 1.0:
            raise ValueError("single_scattering_albedo must be between 0 and 1")
        if not -1.0 <= self.beam_mu <= 1.0 or self.beam_mu == 0.0:
            raise ValueError("beam_mu must be in [-1, 1] and nonzero")
        if self.top_temperature < 0.0:
            raise ValueError("top_temperature must be nonnegative")
        if not 0.0 <= self.top_emissivity <= 1.0:
            raise ValueError("top_emissivity must be between 0 and 1")

        pydisort = self.pydisort_module or import_module("pydisort")
        torch = self.torch_module or import_module("torch")

        frequency = self._line_frequency(line)
        optics = LineOptics(coma=coma, line=line).evaluate()
        alpha = np.asarray(optics.alpha, dtype=np.float64)
        if alpha.shape != (coma.ncell,):
            raise ValueError("LineOptics alpha must have ncell as the first dimension")
        if np.any(alpha < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("DISORTSolver requires nonnegative opacity")
            alpha = np.maximum(alpha, 0.0)

        outer_to_inner = np.argsort(coma.xcell)[::-1]
        inner_to_original = np.empty_like(outer_to_inner)
        inner_to_original[outer_to_inner] = np.arange(coma.ncell)
        cell_width = np.abs(np.diff(coma.xbound))
        optical_depth = (alpha * cell_width)[outer_to_inner][np.newaxis, :]

        n_moments = self.n_moments or self.n_streams
        n_phase = self.n_phase or self.n_streams
        options = pydisort.DisortOptions().header("ComaLines DISORT")
        flags = "onlyfl,lamber,quiet"
        if self.use_planck_source:
            flags += ",planck"
        options.flags(flags)
        if hasattr(options, "nwave"):
            options.nwave(1)
        if hasattr(options, "ncol"):
            options.ncol(1)
        if self.use_planck_source:
            wave_lower, wave_upper = self._frequency_to_wavenumber_bounds(frequency)
            if hasattr(options, "wave_lower"):
                options.wave_lower(wave_lower)
            if hasattr(options, "wave_upper"):
                options.wave_upper(wave_upper)
        options.ds().nlyr = coma.ncell
        options.ds().nstr = self.n_streams
        options.ds().nmom = n_moments
        options.ds().nphase = n_phase

        disort = pydisort.Disort(options)
        nprop = 2 + n_moments
        prop = np.zeros((1, 1, coma.ncell, nprop), dtype=np.float64)
        prop[..., 0] = optical_depth[:, np.newaxis, :]
        prop[..., 1] = self.single_scattering_albedo
        if n_moments:
            moments = pydisort.scattering_moments(n_moments, "isotropic")
            moments_np = self._tensor_to_numpy(moments)
            prop[..., 2:] = moments_np.reshape((1, 1, 1, n_moments))

        tensor = torch.as_tensor(prop, dtype=getattr(torch, "float64", None))
        boundary = {
            "umu0": torch.as_tensor([abs(self.beam_mu)], dtype=getattr(torch, "float64", None)),
            "phi0": torch.as_tensor([0.0], dtype=getattr(torch, "float64", None)),
            "albedo": torch.as_tensor([[self.surface_albedo]], dtype=getattr(torch, "float64", None)),
            "fluor": torch.as_tensor([[0.0]], dtype=getattr(torch, "float64", None)),
            "fisot": torch.as_tensor([[self.top_isotropic_intensity]], dtype=getattr(torch, "float64", None)),
            "fbeam": torch.as_tensor([[self.top_beam_flux]], dtype=getattr(torch, "float64", None)),
        }
        temf = None
        if self.use_planck_source:
            tex_layers = np.asarray(optics.Tex, dtype=np.float64)
            if np.any(~np.isfinite(tex_layers)) or np.any(tex_layers <= 0.0):
                raise ValueError("Tex must be finite and positive for DISORT Planck source")
            tex_levels = self._layer_to_level_values(tex_layers[outer_to_inner])
            temf = torch.as_tensor(tex_levels[np.newaxis, :], dtype=getattr(torch, "float64", None))
            boundary.update(
                {
                    "btemp": torch.as_tensor([tex_levels[-1]], dtype=getattr(torch, "float64", None)),
                    "ttemp": torch.as_tensor([self.top_temperature], dtype=getattr(torch, "float64", None)),
                    "temis": torch.as_tensor([[self.top_emissivity]], dtype=getattr(torch, "float64", None)),
                }
            )

        if temf is None:
            disort.forward(tensor, **boundary)
        else:
            disort.forward(tensor, temf=temf, **boundary)
        level_mean = self._level_mean_intensity(disort=disort, pydisort=pydisort)
        layer_mean = 0.5 * (level_mean[:, :-1] + level_mean[:, 1:])
        layer_mean = layer_mean[:, inner_to_original]
        mean_intensity = layer_mean[0]

        metadata = {
            "scheme": "disort",
            "backend": "pydisort",
            "status": "ok",
            "n_streams": self.n_streams,
            "frequency_hz": float(frequency),
            "tau_order": "outmost_to_inner",
            "source": "planck_tex" if self.use_planck_source else "boundary_only",
        }
        return np.asarray(mean_intensity, dtype=np.float64), metadata

    @staticmethod
    def _line_frequency(line: Any) -> float:
        """Return the transition frequency used by DISORT."""

        frequency = float(getattr(line, "frequency_hz"))
        if not np.isfinite(frequency) or frequency <= 0.0:
            raise ValueError("line.frequency_hz must be finite and positive")
        return frequency

    @staticmethod
    def _layer_to_level_values(layer_values: np.ndarray) -> np.ndarray:
        """Convert layer-centered values to DISORT level values."""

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
    def _frequency_to_wavenumber_bounds(frequency: float) -> tuple[list[float], list[float]]:
        """Convert the line frequency in Hz to one pydisort wavenumber bin."""

        half_width = max(float(frequency) * 1.0e-6, 1.0)
        edges = np.array([frequency - half_width, frequency + half_width], dtype=np.float64)
        if np.any(edges <= 0.0):
            raise ValueError("line-frequency bin must remain positive")
        wavenumber_edges = edges / constants.c / 100.0
        return wavenumber_edges[:-1].tolist(), wavenumber_edges[1:].tolist()

    @staticmethod
    def _tensor_to_numpy(value: Any) -> np.ndarray:
        """Convert torch-like tensors to NumPy arrays."""

        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            return np.asarray(value.numpy(), dtype=np.float64)
        return np.asarray(value, dtype=np.float64)

    def _level_mean_intensity(self, *, disort: Any, pydisort: Any) -> np.ndarray:
        """Read level mean intensity from pydisort flux outputs."""

        flux = self._tensor_to_numpy(disort.gather_flx())
        if flux.ndim < 4:
            raise ValueError("pydisort gather_flx returned an unexpected shape")
        index = getattr(pydisort, "kIUAVG", 4)
        mean = flux[..., index]
        return np.asarray(mean.reshape(mean.shape[0], mean.shape[-1]), dtype=np.float64)
