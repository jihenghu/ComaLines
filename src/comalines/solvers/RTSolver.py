"""Radiative-transfer solver interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..comae import Comae
from ._transfer_common import MeanIntensityBackend, RadiativeTransferResult, validate_mean_intensity


@dataclass(slots=True)
class RTSolver:
    """General radiative-transfer wrapper for fixed level populations."""

    transfer: MeanIntensityBackend | None = None
    default_mean_intensity: float | Any = 0.0

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        if self.transfer is not None:
            result = self.transfer.run(coma=coma, line=line, geometry=geometry)
            if not isinstance(result, RadiativeTransferResult):
                raise TypeError("transfer backend must return RadiativeTransferResult")
            mean_intensity = validate_mean_intensity(result.mean_intensity, coma.ncell)
            return RadiativeTransferResult(
                coma=result.coma,
                line=result.line,
                geometry=result.geometry,
                mean_intensity=mean_intensity,
                TA=result.TA,
                metadata=dict(result.metadata),
            )

        mean_intensity = validate_mean_intensity(self.default_mean_intensity, coma.ncell)
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata={"scheme": "constant_mean_intensity"},
        )


from .DISORTSolver import DISORTSolver  # noqa: E402
from .EscapeProbabilitySolver import EscapeProbabilitySolver  # noqa: E402
from .NLayerEscapeProbabilitySolver import NLayerEscapeProbabilitySolver  # noqa: E402
