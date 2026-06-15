"""Multi-layer escape-probability transfer backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..comae import Comae
from ..optics import LineOptics
from .EscapeProbabilitySolver import EscapeProbabilitySolver
from ._transfer_common import RadiativeTransferResult, validate_mean_intensity


@dataclass(slots=True)
class NLayerEscapeProbabilitySolver:
    """Escape-probability backend with Monte Carlo inter-layer coupling.

    The solver estimates the radiation field for fixed level populations. It is
    intended to be used as a transfer backend inside ``MCNonLTESolver``, which
    owns the outer level-population iteration.
    """

    model: str = "LVG sphere"
    n_rays: int = 2000
    max_iterations: int = 100
    tolerance: float = 0.01
    random_seed: int | None = None
    background_mean_intensity: float | np.ndarray = 0.0
    mean_intensity_floor: float | np.ndarray = 0.0
    allow_negative_opacity: bool = False

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Return layer mean intensities for the supplied fixed-population coma."""

        self._validate_configuration()
        optics = LineOptics(coma=coma, line=line).evaluate()
        source = np.asarray(optics.source_function, dtype=np.float64)
        opacity = np.asarray(optics.alpha, dtype=np.float64)
        cell_width = np.asarray(np.abs(np.diff(coma.xbound)), dtype=np.float64)
        if source.shape != (coma.ncell,) or opacity.shape != (coma.ncell,) or cell_width.shape != (coma.ncell,):
            raise ValueError("LineOptics and coma grid must return one value per cell")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(opacity)) or not np.all(np.isfinite(cell_width)):
            raise ValueError("NLayerEscapeProbabilitySolver inputs must contain only finite values")
        if np.any(cell_width <= 0.0):
            raise ValueError("coma cell widths must be positive")
        if np.any(opacity < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("NLayerEscapeProbabilitySolver requires nonnegative opacity")
            opacity = np.maximum(opacity, 0.0)

        dtau = np.ascontiguousarray(opacity * cell_width)
        beta = self.escape_probability(tau=dtau, model=self.model)
        background = validate_mean_intensity(self.background_mean_intensity, coma.ncell)
        floor = validate_mean_intensity(self.mean_intensity_floor, coma.ncell)

        local_intensity = (1.0 - beta) * source + beta * background
        intensity = np.maximum(validate_mean_intensity(local_intensity, coma.ncell), floor)

        if self.n_rays == 0:
            return self._result(
                coma=coma,
                line=line,
                geometry=geometry,
                mean_intensity=intensity,
                converged=True,
                iterations=1,
                max_relative_change=0.0,
            )

        transmission = self._path_transmission(coma=coma, dtau=dtau)
        samples = self._sample_external_sources(coma.ncell)

        converged = False
        max_relative_change = np.inf
        iterations_used = 0
        for iteration in range(1, self.max_iterations + 1):
            external = self._external_mean_intensity(
                intensity=intensity,
                background=background,
                transmission=transmission,
                samples=samples,
            )
            updated = source * (1.0 - beta) + beta * external
            updated = np.maximum(validate_mean_intensity(updated, coma.ncell), floor)

            scale = np.maximum.reduce(
                [
                    np.abs(intensity),
                    np.abs(floor),
                    np.full(coma.ncell, np.finfo(np.float64).tiny),
                ]
            )
            relative_change = np.abs(updated - intensity) / scale
            max_relative_change = float(np.max(relative_change))
            intensity = updated
            iterations_used = iteration
            if np.all(relative_change < self.tolerance):
                converged = True
                break

        return self._result(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=intensity,
            converged=converged,
            iterations=iterations_used,
            max_relative_change=max_relative_change,
        )

    @classmethod
    def escape_probability(cls, *, tau: Any, model: str) -> np.ndarray:
        return EscapeProbabilitySolver.escape_probability(tau=tau, model=model)

    def _validate_configuration(self) -> None:
        if int(self.n_rays) != self.n_rays or self.n_rays < 0:
            raise ValueError("n_rays must be a nonnegative integer")
        if int(self.max_iterations) != self.max_iterations or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")
        EscapeProbabilitySolver._canonical_model(self.model)

    def _sample_external_sources(self, ncell: int) -> np.ndarray:
        rng = np.random.default_rng(self.random_seed)
        samples = np.empty((ncell, self.n_rays), dtype=np.int64)
        all_sources = np.arange(ncell + 1, dtype=np.int64)
        for target in range(ncell):
            candidates = all_sources[all_sources != target]
            samples[target] = rng.choice(candidates, size=self.n_rays, replace=True)
        return samples

    def _path_transmission(self, *, coma: Comae, dtau: np.ndarray) -> np.ndarray:
        """Return transmission from every sampled source cell to every target."""

        ncell = coma.ncell
        inner_to_outer = np.argsort(coma.xcell)
        rank = np.empty(ncell, dtype=np.int64)
        rank[inner_to_outer] = np.arange(ncell)
        ordered_dtau = dtau[inner_to_outer]

        path_tau = np.zeros((ncell, ncell + 1), dtype=np.float64)
        for target in range(ncell):
            target_rank = rank[target]
            for source in range(ncell):
                source_rank = rank[source]
                if source_rank < target_rank:
                    tau = np.sum(ordered_dtau[source_rank + 1 : target_rank])
                elif source_rank > target_rank:
                    tau = np.sum(ordered_dtau[target_rank + 1 : source_rank])
                else:
                    tau = 0.0
                path_tau[target, source] = tau
            path_tau[target, ncell] = np.sum(ordered_dtau[target_rank + 1 :])

        return self.escape_probability(tau=path_tau, model=self.model)

    def _external_mean_intensity(
        self,
        *,
        intensity: np.ndarray,
        background: np.ndarray,
        transmission: np.ndarray,
        samples: np.ndarray,
    ) -> np.ndarray:
        ncell = intensity.size
        external = np.empty(ncell, dtype=np.float64)
        for target in range(ncell):
            sampled_sources = samples[target]
            sampled_values = np.empty(sampled_sources.size, dtype=np.float64)
            layer_mask = sampled_sources < ncell
            sampled_values[layer_mask] = intensity[sampled_sources[layer_mask]]
            sampled_values[~layer_mask] = background[target]
            sampled_values *= transmission[target, sampled_sources]
            external[target] = float(np.mean(sampled_values))
        return external

    def _result(
        self,
        *,
        coma: Comae,
        line: Any,
        geometry: Any,
        mean_intensity: np.ndarray,
        converged: bool,
        iterations: int,
        max_relative_change: float,
    ) -> RadiativeTransferResult:
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=validate_mean_intensity(mean_intensity, coma.ncell),
            metadata={
                "scheme": "nlayer_escape_probability",
                "status": "ok" if converged else "not_converged",
                "model": EscapeProbabilitySolver._canonical_model(self.model),
                "n_rays": int(self.n_rays),
                "max_iterations": int(self.max_iterations),
                "iterations": int(iterations),
                "tolerance": float(self.tolerance),
                "converged": bool(converged),
                "max_relative_change": float(max_relative_change),
                "random_seed": self.random_seed,
                "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
                "closure": "J_i=(1-beta_i)S_i+beta_i J_external,MC",
                "ray_sources": "layers_plus_outer_boundary_background",
            },
        )
