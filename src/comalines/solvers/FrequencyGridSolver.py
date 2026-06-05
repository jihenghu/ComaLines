"""Frequency-grid profile-averaged line-transfer backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..comae import Comae
from ..frequency_grid import FrequencyGridSpec
from ..optics import LineGridOptics
from ._transfer_common import RadiativeTransferResult, validate_mean_intensity


@dataclass(slots=True)
class FrequencyGridSolver:
    """Compute profile-averaged ``Jbar`` from per-frequency transfer solves."""

    transfer: Any = None
    grid_spec: FrequencyGridSpec = field(default_factory=FrequencyGridSpec)
    lower_level: int = 0
    upper_level: int = 1
    mean_intensity_floor: float | np.ndarray = 0.0
    store_spectrum: bool = False

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Return ``Jbar[ncell]`` integrated over the normalized line profile."""

        optics = LineGridOptics(
            coma=coma,
            line=line,
            grid_spec=self.grid_spec,
            lower_level=self.lower_level,
            upper_level=self.upper_level,
        ).evaluate()
        transfer = self._transfer_solver()
        nfreq = optics.frequency_hz.size
        j_nu = np.empty((coma.ncell, nfreq), dtype=np.float64)
        bin_status: list[str] = []

        for index, frequency in enumerate(optics.frequency_hz):
            result = self._run_frequency_bin(
                transfer=transfer,
                coma=coma,
                line=line,
                geometry=geometry,
                frequency_hz=float(frequency),
                alpha=optics.alpha[:, index],
                tau=optics.tau[:, index],
                tex=optics.Tex,
                spectral_bin_width_hz=float(optics.bin_width_hz[index]),
            )
            j_nu[:, index] = validate_mean_intensity(result.mean_intensity, coma.ncell)
            bin_status.append(str(result.metadata.get("status", "unknown")))

        jbar = np.sum(j_nu * optics.profile_weight, axis=1)
        jbar = np.maximum(
            validate_mean_intensity(jbar, coma.ncell),
            validate_mean_intensity(self.mean_intensity_floor, coma.ncell),
        )

        status_set = set(bin_status)
        if status_set == {"ok"}:
            status = "ok"
        elif status_set == {"fallback"}:
            status = "fallback"
        else:
            status = "partial"

        metadata: dict[str, Any] = {
            "scheme": "frequency_grid",
            "status": status,
            "quantity": "profile_averaged_mean_intensity",
            "mean_intensity_symbol": "Jbar",
            "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
            "integration": "sum_k J_nu[i,k] * profile_weight[i,k]",
            "nfreq": int(nfreq),
            "frequency_min_hz": float(optics.frequency_edges_hz[0]),
            "frequency_max_hz": float(optics.frequency_edges_hz[-1]),
            "profile_normalization": "sum_k profile_weight[i,k] = 1",
            "transfer_backend": type(transfer).__name__,
            "bin_status": bin_status,
            **optics.metadata,
        }
        if self.store_spectrum:
            metadata["frequency_hz"] = optics.frequency_hz.copy()
            metadata["frequency_edges_hz"] = optics.frequency_edges_hz.copy()
            metadata["bin_width_hz"] = optics.bin_width_hz.copy()
            metadata["profile_weight"] = optics.profile_weight.copy()
            metadata["J_nu"] = j_nu.copy()

        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=jbar,
            metadata=metadata,
        )

    def _transfer_solver(self) -> Any:
        if self.transfer is not None:
            return self.transfer
        from .DISORTSolver import DISORTSolver

        return DISORTSolver()

    @staticmethod
    def _run_frequency_bin(
        *,
        transfer: Any,
        coma: Comae,
        line: Any,
        geometry: Any,
        frequency_hz: float,
        alpha: np.ndarray,
        tau: np.ndarray,
        tex: np.ndarray,
        spectral_bin_width_hz: float,
    ) -> RadiativeTransferResult:
        if not hasattr(transfer, "run_frequency_bin"):
            raise TypeError("frequency-grid transfer backend must implement run_frequency_bin")
        result = transfer.run_frequency_bin(
            coma=coma,
            line=line,
            geometry=geometry,
            frequency_hz=frequency_hz,
            alpha=alpha,
            tau=tau,
            tex=tex,
            spectral_bin_width_hz=spectral_bin_width_hz,
        )
        if not isinstance(result, RadiativeTransferResult):
            raise TypeError("run_frequency_bin must return RadiativeTransferResult")
        return result
