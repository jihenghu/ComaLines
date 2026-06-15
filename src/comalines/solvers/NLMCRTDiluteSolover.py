"""N-layer Monte Carlo transfer backend with spherical dilution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..comae import Comae
from ..optics import LineOptics
from ._transfer_common import RadiativeTransferResult, validate_mean_intensity


@dataclass(slots=True)
class NLMCRTDiluteSolver:
    """Monte Carlo layer-coupled transfer with transmission and spherical dilution.

    This backend follows ``NLMCRTSolver`` but multiplies sampled layer-source
    contributions by a shell-to-shell spherical dilution factor during Monte
    Carlo averaging. For two distinct shell radii ``r_i`` and ``r_j``:

    ``W_ij = 0.5 * (1 - sqrt(1 - (min(r_i, r_j) / max(r_i, r_j))**2))``.

    At large radius separation this approaches ``r_min**2 / (4*r_max**2)``.
    """

    n_rays: int = 2000
    max_iterations: int = 100
    tolerance: float = 0.01
    random_seed: int | None = None
    background_mean_intensity: float | np.ndarray = 0.0
    mean_intensity_floor: float | np.ndarray = 0.0
    allow_negative_opacity: bool = False

    def run(self, *, coma: Comae, line: Any, geometry: Any = None) -> RadiativeTransferResult:
        """Return layer mean intensities for fixed level populations."""

        self._validate_configuration()
        optics = LineOptics(coma=coma, line=line).evaluate()
        source = np.asarray(optics.source_function, dtype=np.float64)
        opacity = np.asarray(optics.alpha, dtype=np.float64)
        cell_width = np.asarray(np.abs(np.diff(coma.xbound)), dtype=np.float64)
        if source.shape != (coma.ncell,) or opacity.shape != (coma.ncell,) or cell_width.shape != (coma.ncell,):
            raise ValueError("LineOptics and coma grid must return one value per cell")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(opacity)) or not np.all(np.isfinite(cell_width)):
            raise ValueError("NLMCRTDiluteSolver inputs must contain only finite values")
        if np.any(cell_width <= 0.0):
            raise ValueError("coma cell widths must be positive")
        if np.any(opacity < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("NLMCRTDiluteSolver requires nonnegative opacity")
            opacity = np.maximum(opacity, 0.0)

        dtau = np.ascontiguousarray(opacity * cell_width)
        background = validate_mean_intensity(self.background_mean_intensity, coma.ncell)
        floor = validate_mean_intensity(self.mean_intensity_floor, coma.ncell)
        source_term = source * (-np.expm1(-dtau))
        local_term = source * (-np.expm1(-0.5 * dtau))

        transmission = self._path_transmission(coma=coma, dtau=dtau)
        dilution = self._spherical_dilution(coma=coma)
        if self.n_rays == 0:
            external = self._external_mean_intensity(
                source_term=source_term,
                background=background,
                transmission=transmission,
                dilution=dilution,
                samples=None,
            )
            intensity = np.maximum(validate_mean_intensity(local_term + external, coma.ncell), floor)
            return self._result(
                coma=coma,
                line=line,
                geometry=geometry,
                mean_intensity=intensity,
                converged=True,
                iterations=1,
                max_relative_change=0.0,
            )

        rng = np.random.default_rng(self.random_seed)
        running_sum = np.zeros(coma.ncell, dtype=np.float64)
        intensity = np.zeros(coma.ncell, dtype=np.float64)
        converged = False
        max_relative_change = np.inf
        iterations_used = 0
        for iteration in range(1, self.max_iterations + 1):
            samples = self._sample_external_sources(coma.ncell, rng=rng)
            external = self._external_mean_intensity(
                source_term=source_term,
                background=background,
                transmission=transmission,
                dilution=dilution,
                samples=samples,
            )
            batch_intensity = np.maximum(
                validate_mean_intensity(local_term + external, coma.ncell),
                floor,
            )
            previous = intensity
            running_sum += batch_intensity
            intensity = running_sum / iteration
            iterations_used = iteration
            if iteration == 1:
                continue

            scale = np.maximum.reduce(
                [
                    np.abs(previous),
                    np.abs(floor),
                    np.full(coma.ncell, np.finfo(np.float64).tiny),
                ]
            )
            relative_change = np.abs(intensity - previous) / scale
            max_relative_change = float(np.max(relative_change))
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

    def _validate_configuration(self) -> None:
        if int(self.n_rays) != self.n_rays or self.n_rays < 0:
            raise ValueError("n_rays must be a nonnegative integer")
        if int(self.max_iterations) != self.max_iterations or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not np.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError("tolerance must be finite and positive")

    def _sample_external_sources(self, ncell: int, *, rng: np.random.Generator) -> np.ndarray:
        samples = np.empty((ncell, self.n_rays), dtype=np.int64)
        all_sources = np.arange(ncell + 1, dtype=np.int64)
        for target in range(ncell):
            candidates = all_sources[all_sources != target]
            samples[target] = rng.choice(candidates, size=self.n_rays, replace=True)
        return samples

    def _path_transmission(self, *, coma: Comae, dtau: np.ndarray) -> np.ndarray:
        """Return exp(-tau_path) from every sampled source to every target."""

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

        return np.exp(-path_tau)

    def _spherical_dilution(self, *, coma: Comae) -> np.ndarray:
        """Return layer-source spherical dilution plus boundary column."""

        radius = np.asarray(coma.xcell, dtype=np.float64)
        if np.any(radius <= 0.0):
            raise ValueError("coma cell radii must be positive for spherical dilution")

        r_target = radius[:, np.newaxis]
        r_source = radius[np.newaxis, :]
        r_min = np.minimum(r_target, r_source)
        r_max = np.maximum(r_target, r_source)
        ratio = np.clip(r_min / r_max, 0.0, 1.0)
        layer_dilution = 0.5 * (1.0 - np.sqrt(np.maximum(0.0, 1.0 - ratio**2)))
        np.fill_diagonal(layer_dilution, 1.0)

        dilution = np.ones((coma.ncell, coma.ncell + 1), dtype=np.float64)
        dilution[:, : coma.ncell] = layer_dilution
        return dilution

    def _external_mean_intensity(
        self,
        *,
        source_term: np.ndarray,
        background: np.ndarray,
        transmission: np.ndarray,
        dilution: np.ndarray,
        samples: np.ndarray | None,
    ) -> np.ndarray:
        ncell = source_term.size
        external = np.empty(ncell, dtype=np.float64)
        for target in range(ncell):
            if samples is None:
                sampled_sources = np.arange(ncell + 1, dtype=np.int64)
                sampled_sources = sampled_sources[sampled_sources != target]
            else:
                sampled_sources = samples[target]
            sampled_values = np.empty(sampled_sources.size, dtype=np.float64)
            layer_mask = sampled_sources < ncell
            sampled_values[layer_mask] = source_term[sampled_sources[layer_mask]]
            sampled_values[~layer_mask] = background[target]
            sampled_values *= transmission[target, sampled_sources]
            sampled_values *= dilution[target, sampled_sources]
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
                "scheme": "nl_mcrt_spherical_dilution",
                "status": "ok" if converged else "not_converged",
                "interlayer_coupling": "exp(-tau_path)",
                "dilution": "0.5*(1-sqrt(1-(r_min/r_max)^2))",
                "n_rays_per_iteration": int(self.n_rays),
                "total_rays_per_layer": int(self.n_rays * iterations),
                "max_iterations": int(self.max_iterations),
                "iterations": int(iterations),
                "tolerance": float(self.tolerance),
                "converged": bool(converged),
                "max_relative_change": float(max_relative_change),
                "random_seed": self.random_seed,
                "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
                "closure": "J_i=S_i(1-exp(-dtau_i/2))+<W_ij S_j(1-exp(-dtau_j))exp(-tau_ij)>_MC",
                "ray_sources": "layers_plus_outer_boundary_background",
            },
        )
