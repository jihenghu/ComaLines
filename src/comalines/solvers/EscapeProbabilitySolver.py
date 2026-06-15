"""Escape-probability transfer backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..comae import Comae
from ..optics import LineOptics
from ._transfer_common import RadiativeTransferResult, validate_mean_intensity


def _beta_lvg_sphere(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    if not np.all(np.isfinite(tau)):
        raise ValueError("tau must contain only finite values")
    beta = np.empty_like(tau, dtype=np.float64)
    small = np.abs(tau) <= 0.05
    beta[small] = 1.0 - 0.5 * tau[small] + tau[small] ** 2 / 6.0 - tau[small] ** 3 / 24.0
    beta[~small] = -np.expm1(-tau[~small]) / tau[~small]
    return np.clip(beta, 0.0, 1.0)


def _beta_lvg_slab(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    if not np.all(np.isfinite(tau)):
        raise ValueError("tau must contain only finite values")
    beta = np.empty_like(tau, dtype=np.float64)
    small = np.abs(tau) <= 0.05
    beta[small] = 1.0 - 1.5 * tau[small] + 1.5 * tau[small] ** 2 - 1.125 * tau[small] ** 3
    beta[~small] = -np.expm1(-3.0 * tau[~small]) / (3.0 * tau[~small])
    return np.clip(beta, 0.0, 1.0)


def _beta_static_sphere(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    if not np.all(np.isfinite(tau)):
        raise ValueError("tau must contain only finite values")
    beta = np.empty_like(tau, dtype=np.float64)
    small = np.abs(tau) <= 0.1
    x = 0.5 * tau[small]
    beta[small] = 1.0 - 0.75 * x + x**2 / 2.5 - x**3 / 6.0 + x**4 / 17.5
    big = ~small
    tb = 0.5 * tau[big]
    beta[big] = 0.75 / tb * (1.0 - 1.0 / (2.0 * tb**2) + (1.0 / tb + 1.0 / (2.0 * tb**2)) * np.exp(-2.0 * tb))
    return np.clip(beta, 0.0, 1.0)


def _beta_lvg_sphere_radex(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=np.float64)
    if not np.all(np.isfinite(tau)):
        raise ValueError("tau must contain only finite values")
    beta = np.empty_like(tau, dtype=np.float64)
    tr = 0.5 * tau
    small = np.abs(tr) < 1.0e-3
    mid = (~small) & (np.abs(tr) < 7.0)
    large = ~small & ~mid
    beta[small] = 1.0
    beta[mid] = 2.0 * (1.0 - np.exp(-2.34 * tr[mid])) / (4.68 * tr[mid])
    beta[large] = 2.0 / (np.abs(tr[large]) * 4.0 * np.sqrt(np.log(np.abs(tr[large]) / np.sqrt(np.pi))))
    return np.clip(beta, 0.0, 1.0)


def _beta_from_model(tau: np.ndarray, model: str) -> np.ndarray:
    beta_fn = {
        "static sphere": _beta_static_sphere,
        "LVG sphere": _beta_lvg_sphere,
        "LVG slab": _beta_lvg_slab,
        "LVG sphere RADEX": _beta_lvg_sphere_radex,
    }[EscapeProbabilitySolver._canonical_model(model)]
    return beta_fn(tau)


@dataclass(slots=True)
class EscapeProbabilitySolver:
    """Escape-probability backend using local shell optical depth."""

    model: str = "LVG"
    background_mean_intensity: float | np.ndarray = 0.0
    mean_intensity_floor: float | np.ndarray = 0.0
    allow_negative_opacity: bool = False

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        optics = LineOptics(coma=coma, line=line).evaluate()
        dtau = np.asarray(optics.alpha, dtype=np.float64) * np.abs(np.diff(coma.xbound))
        tau = np.cumsum(dtau)
        source = np.asarray(optics.source_function, dtype=np.float64)
        if tau.shape != (coma.ncell,) or source.shape != (coma.ncell,):
            raise ValueError("LineOptics must return one value per cell")
        if not np.all(np.isfinite(tau)) or not np.all(np.isfinite(source)):
            raise ValueError("escape-probability inputs must contain only finite values")

        beta = self.escape_probability(tau=tau, model=self.model)
        # I_external = validate_mean_intensity(self.background_mean_intensity, coma.ncell)
        intensity= np.empty_like(source, dtype=np.float64)
        for icell in range(coma.ncell):

            beta_icell = beta[icell]
            source_icell = source[icell]
            emission_icell = source_icell * (1.0 - beta_icell)
            intensity[icell] =  emission_icell 

        mean_intensity = intensity
        # mean_intensity = (1.0 - beta) * source + beta * background
        # mean_intensity = np.maximum(mean_intensity, validate_mean_intensity(self.mean_intensity_floor, coma.ncell))

        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata={
                "scheme": "escape_probability",
                "status": "ok",
                "model": self._canonical_model(self.model),
                "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
                "closure": "J_nu=(1-beta)S_nu+beta J_bg",
            },
        )

    @classmethod
    def escape_probability(cls, *, tau: Any, model: str) -> np.ndarray:
        return np.ascontiguousarray(_beta_from_model(tau=np.asarray(tau, dtype=np.float64), model=model))

    @staticmethod
    def _canonical_model(model: str) -> str:
        canonical = str(model).strip().lower()
        aliases = {
            "lvg": "LVG sphere",
            "sobolev": "LVG sphere",
            "expanding": "LVG sphere",
            "expanding_sphere": "LVG sphere",
            "lvg sphere": "LVG sphere",
            "lvg_sphere": "LVG sphere",
            "lvg sphere radex": "LVG sphere RADEX",
            "lvg_sphere_radex": "LVG sphere RADEX",
            "spheric": "static sphere",
            "sphere": "static sphere",
            "static_sphere": "static sphere",
            "static sphere": "static sphere",
            "slab": "LVG slab",
            "plane_parallel": "LVG slab",
            "lvg slab": "LVG slab",
            "lvg_slab": "LVG slab",
        }
        if canonical not in aliases:
            raise ValueError(
                "model must be one of 'static sphere', 'LVG sphere', 'LVG slab', or 'LVG sphere RADEX'"
            )
        return aliases[canonical]
