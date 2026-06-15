"""Two-stage accelerated Monte Carlo non-LTE solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..comae import Comae
from ..optics import LineOptics
from .MCNonLTESolver import MCNonLTESolver, _broadcast_layer_parameter
from ._transfer_common import RadiativeTransferResult


@dataclass(frozen=True)
class Lee2StageMCSolution:
    """Result of a two-stage accelerated Monte Carlo non-LTE solve."""

    coma: Comae
    line: Any
    geometry: Any
    converged: bool
    iterations: int
    stage1_iterations: int
    stage2_iterations: int
    residual: np.ndarray
    mean_intensity: np.ndarray
    lower_level: int
    upper_level: int
    transfer_result: RadiativeTransferResult
    population_history: np.ndarray
    mean_intensity_history: np.ndarray
    ray_count_history: np.ndarray
    stage_history: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Lee2StageMCSolver:
    """Accelerated MC population solver with fixed-ray and randomized-ray stages.

    Stage 1 reuses one random ray/source set, so changes between iterations are
    driven by the coupled level-population and opacity/source-function update.
    Stage 2 redraws random rays every iteration and checks whether level
    populations remain stable over three randomized iterations. Cells that fail
    the three-iteration criterion receive doubled ray counts up to a cap.

    This implementation uses the project's current shell-based line-center
    optics. It does not yet sample line frequency or integrate curved ray
    segments with adaptive velocity sub-segmentation.
    """

    rates: Any = None
    initial_rays_per_cell: int = 128
    max_rays_per_cell: int = 4096
    stage1_max_iterations: int = 100
    stage1_tolerance: float = 1.0e-3
    stage2_max_iterations: int = 100
    stage2_tolerance: float = 0.01
    relaxation_fraction: float = 1.0
    random_seed: int | None = None
    background_mean_intensity: float | np.ndarray = 0.0
    mean_intensity_floor: float | np.ndarray = 0.0
    allow_negative_opacity: bool = False
    lower_level: int = 0
    upper_level: int = 1

    def run(
        self,
        *,
        coma: Comae,
        line: Any,
        geometry: Any = None,
        rates: Any = None,
    ) -> Lee2StageMCSolution:
        """Run the two-stage MC statistical-equilibrium iteration."""

        self._validate_configuration(coma)
        active_rates = rates if rates is not None else self.rates
        rate_arrays = MCNonLTESolver(rates=active_rates)._prepare_rates(active_rates, line, coma.ncell)

        lower = self.lower_level
        upper = self.upper_level
        n_l = np.array(coma.density[:, lower], dtype=np.float64, copy=True)
        n_u = np.array(coma.density[:, upper], dtype=np.float64, copy=True)
        n_total = n_l + n_u
        if np.any(n_total <= 0.0):
            raise ValueError("each cell must have positive total two-level density")

        rng = np.random.default_rng(self.random_seed)
        rays_per_cell = np.full(coma.ncell, self.initial_rays_per_cell, dtype=np.int64)
        fixed_samples = self._sample_external_sources(coma.ncell, rays_per_cell, rng=rng)

        population_history: list[np.ndarray] = []
        mean_intensity_history: list[np.ndarray] = []
        ray_count_history: list[np.ndarray] = []
        stage_history: list[str] = []
        residual = np.full(coma.ncell, np.inf, dtype=np.float64)
        mean_intensity = np.zeros(coma.ncell, dtype=np.float64)
        transfer_result = RadiativeTransferResult(coma, line, geometry, mean_intensity)

        stage1_converged = False
        stage1_iterations = 0
        previous_population = self._population_fraction(n_l=n_l, n_u=n_u)
        for iteration in range(1, self.stage1_max_iterations + 1):
            self._write_populations(coma=coma, lower=lower, upper=upper, n_l=n_l, n_u=n_u)
            transfer_result = self._transfer(
                coma=coma,
                line=line,
                geometry=geometry,
                samples=fixed_samples,
                rays_per_cell=rays_per_cell,
            )
            mean_intensity = _broadcast_layer_parameter(
                transfer_result.mean_intensity,
                coma.ncell,
                "mean_intensity",
            )
            n_l, n_u, residual = self._updated_populations(
                rate_arrays=rate_arrays,
                mean_intensity=mean_intensity,
                n_l=n_l,
                n_u=n_u,
                n_total=n_total,
            )
            current_population = self._population_fraction(n_l=n_l, n_u=n_u)

            population_history.append(current_population.copy())
            mean_intensity_history.append(mean_intensity.copy())
            ray_count_history.append(rays_per_cell.copy())
            stage_history.append("fixed_rays")

            stage1_iterations = iteration
            change = self._consecutive_population_change(previous_population, current_population)
            previous_population = current_population
            if change < self.stage1_tolerance:
                stage1_converged = True
                break

        stage2_converged = False
        stage2_iterations = 0
        stage2_population_history: list[np.ndarray] = []
        for iteration in range(1, self.stage2_max_iterations + 1):
            samples = self._sample_external_sources(coma.ncell, rays_per_cell, rng=rng)
            self._write_populations(coma=coma, lower=lower, upper=upper, n_l=n_l, n_u=n_u)
            transfer_result = self._transfer(
                coma=coma,
                line=line,
                geometry=geometry,
                samples=samples,
                rays_per_cell=rays_per_cell,
            )
            mean_intensity = _broadcast_layer_parameter(
                transfer_result.mean_intensity,
                coma.ncell,
                "mean_intensity",
            )
            n_l, n_u, residual = self._updated_populations(
                rate_arrays=rate_arrays,
                mean_intensity=mean_intensity,
                n_l=n_l,
                n_u=n_u,
                n_total=n_total,
            )
            current_population = self._population_fraction(n_l=n_l, n_u=n_u)

            population_history.append(current_population.copy())
            mean_intensity_history.append(mean_intensity.copy())
            ray_count_history.append(rays_per_cell.copy())
            stage_history.append("randomized_rays")
            stage2_population_history.append(current_population.copy())

            stage2_iterations = iteration
            if len(stage2_population_history) >= 3:
                per_cell_change, global_change = self._three_iteration_population_change(
                    np.asarray(stage2_population_history[-3:], dtype=np.float64)
                )
                if global_change < self.stage2_tolerance:
                    stage2_converged = True
                    break
                failing = per_cell_change >= self.stage2_tolerance
                if np.any(failing):
                    rays_per_cell[failing] = np.minimum(
                        2 * rays_per_cell[failing],
                        self.max_rays_per_cell,
                    )

        self._write_populations(coma=coma, lower=lower, upper=upper, n_l=n_l, n_u=n_u)

        population_array = np.asarray(population_history, dtype=np.float64)
        mean_intensity_array = np.asarray(mean_intensity_history, dtype=np.float64)
        ray_count_array = np.asarray(ray_count_history, dtype=np.int64)
        return Lee2StageMCSolution(
            coma=coma,
            line=line,
            geometry=geometry,
            converged=stage1_converged and stage2_converged,
            iterations=stage1_iterations + stage2_iterations,
            stage1_iterations=stage1_iterations,
            stage2_iterations=stage2_iterations,
            residual=residual,
            mean_intensity=mean_intensity,
            lower_level=lower,
            upper_level=upper,
            transfer_result=transfer_result,
            population_history=population_array,
            mean_intensity_history=mean_intensity_array,
            ray_count_history=ray_count_array,
            stage_history=tuple(stage_history),
            metadata={
                "method": "lee_two_stage_accelerated_mc",
                "stage1_converged": bool(stage1_converged),
                "stage2_converged": bool(stage2_converged),
                "stage1_tolerance": float(self.stage1_tolerance),
                "stage2_tolerance": float(self.stage2_tolerance),
                "initial_rays_per_cell": int(self.initial_rays_per_cell),
                "max_rays_per_cell": int(self.max_rays_per_cell),
                "final_min_rays_per_cell": int(np.min(rays_per_cell)),
                "final_max_rays_per_cell": int(np.max(rays_per_cell)),
                "radiative_transfer": "line_center_shell_transmission",
                "omitted_physics": "random_frequency_sampling_and_adaptive_subcell_ray_segments",
            },
        )

    def _validate_configuration(self, coma: Comae) -> None:
        if coma.nlevel < 2:
            raise ValueError("coma must contain at least two levels")
        if not 0 <= self.lower_level < coma.nlevel:
            raise ValueError("lower_level is out of bounds")
        if not 0 <= self.upper_level < coma.nlevel:
            raise ValueError("upper_level is out of bounds")
        if self.lower_level == self.upper_level:
            raise ValueError("lower_level and upper_level must be different")
        if int(self.initial_rays_per_cell) != self.initial_rays_per_cell or self.initial_rays_per_cell < 1:
            raise ValueError("initial_rays_per_cell must be a positive integer")
        if int(self.max_rays_per_cell) != self.max_rays_per_cell or self.max_rays_per_cell < self.initial_rays_per_cell:
            raise ValueError("max_rays_per_cell must be an integer >= initial_rays_per_cell")
        if int(self.stage1_max_iterations) != self.stage1_max_iterations or self.stage1_max_iterations < 1:
            raise ValueError("stage1_max_iterations must be a positive integer")
        if int(self.stage2_max_iterations) != self.stage2_max_iterations or self.stage2_max_iterations < 1:
            raise ValueError("stage2_max_iterations must be a positive integer")
        if not np.isfinite(self.stage1_tolerance) or self.stage1_tolerance <= 0.0:
            raise ValueError("stage1_tolerance must be finite and positive")
        if not np.isfinite(self.stage2_tolerance) or self.stage2_tolerance <= 0.0:
            raise ValueError("stage2_tolerance must be finite and positive")
        if not np.isfinite(self.relaxation_fraction) or not 0.0 < self.relaxation_fraction <= 1.0:
            raise ValueError("relaxation_fraction must satisfy 0 < value <= 1")

    def _transfer(
        self,
        *,
        coma: Comae,
        line: Any,
        geometry: Any,
        samples: list[np.ndarray],
        rays_per_cell: np.ndarray,
    ) -> RadiativeTransferResult:
        optics = LineOptics(coma=coma, line=line).evaluate()
        source = np.asarray(optics.source_function, dtype=np.float64)
        opacity = np.asarray(optics.alpha, dtype=np.float64)
        cell_width = np.asarray(np.abs(np.diff(coma.xbound)), dtype=np.float64)
        if source.shape != (coma.ncell,) or opacity.shape != (coma.ncell,) or cell_width.shape != (coma.ncell,):
            raise ValueError("LineOptics and coma grid must return one value per cell")
        if not np.all(np.isfinite(source)) or not np.all(np.isfinite(opacity)) or not np.all(np.isfinite(cell_width)):
            raise ValueError("Lee2StageMCSolver transfer inputs must contain only finite values")
        if np.any(opacity < 0.0):
            if not self.allow_negative_opacity:
                raise ValueError("Lee2StageMCSolver requires nonnegative opacity")
            opacity = np.maximum(opacity, 0.0)

        dtau = np.ascontiguousarray(opacity * cell_width)
        transmission = self._path_transmission(coma=coma, dtau=dtau)
        background = self._broadcast_mean_intensity(self.background_mean_intensity, coma.ncell)
        floor = self._broadcast_mean_intensity(self.mean_intensity_floor, coma.ncell)
        source_term = source * (-np.expm1(-dtau))
        local_term = source * (-np.expm1(-0.5 * dtau))

        external = np.empty(coma.ncell, dtype=np.float64)
        for target in range(coma.ncell):
            sampled_sources = samples[target]
            sampled_values = np.empty(sampled_sources.size, dtype=np.float64)
            layer_mask = sampled_sources < coma.ncell
            sampled_values[layer_mask] = source_term[sampled_sources[layer_mask]]
            sampled_values[~layer_mask] = background[target]
            sampled_values *= transmission[target, sampled_sources]
            external[target] = float(np.mean(sampled_values))

        mean_intensity = np.maximum(local_term + external, floor)
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=mean_intensity,
            metadata={
                "scheme": "lee_two_stage_shell_transmission",
                "n_rays_min": int(np.min(rays_per_cell)),
                "n_rays_max": int(np.max(rays_per_cell)),
                "mean_intensity_units": "W m^-2 Hz^-1 sr^-1",
            },
        )

    def _updated_populations(
        self,
        *,
        rate_arrays: dict[str, np.ndarray],
        mean_intensity: np.ndarray,
        n_l: np.ndarray,
        n_u: np.ndarray,
        n_total: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        downward_rate = (
            rate_arrays["A21"]
            + rate_arrays["B21"] * mean_intensity
            + rate_arrays["Cm21"]
            + rate_arrays["Ce21"]
            + rate_arrays["G21"]
        )
        upward_rate = (
            rate_arrays["B12"] * mean_intensity
            + rate_arrays["Cm12"]
            + rate_arrays["Ce12"]
            + rate_arrays["G12"]
        )
        total_rate = downward_rate + upward_rate
        if np.any(total_rate <= 0.0):
            raise ValueError("Each layer must have a positive total transition rate")

        target_n_u = n_total * upward_rate / total_rate
        new_n_u = n_u + self.relaxation_fraction * (target_n_u - n_u)
        new_n_u = np.clip(new_n_u, 0.0, n_total)
        new_n_l = n_total - new_n_u
        residual = np.abs(new_n_u * downward_rate - new_n_l * upward_rate)
        return new_n_l, new_n_u, residual

    @staticmethod
    def _write_populations(
        *,
        coma: Comae,
        lower: int,
        upper: int,
        n_l: np.ndarray,
        n_u: np.ndarray,
    ) -> None:
        coma.density[:, lower] = n_l
        coma.density[:, upper] = n_u
        coma.conservative_to_primitive()

    @staticmethod
    def _population_fraction(*, n_l: np.ndarray, n_u: np.ndarray) -> np.ndarray:
        n_total = n_l + n_u
        return np.column_stack((n_l / n_total, n_u / n_total))

    @staticmethod
    def _consecutive_population_change(previous: np.ndarray, current: np.ndarray) -> float:
        scale = np.maximum(np.abs(previous), np.finfo(np.float64).tiny)
        return float(np.max(np.abs(current - previous) / scale))

    @staticmethod
    def _three_iteration_population_change(history: np.ndarray) -> tuple[np.ndarray, float]:
        average = np.mean(history, axis=0)
        scale = np.maximum(np.abs(average), np.finfo(np.float64).tiny)
        pairwise = np.stack(
            [
                np.abs(history[0] - history[1]) / scale,
                np.abs(history[0] - history[2]) / scale,
                np.abs(history[1] - history[2]) / scale,
            ],
            axis=0,
        )
        per_cell = np.max(pairwise, axis=(0, 2))
        return per_cell, float(np.max(per_cell))

    @staticmethod
    def _sample_external_sources(
        ncell: int,
        rays_per_cell: np.ndarray,
        *,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        all_sources = np.arange(ncell + 1, dtype=np.int64)
        samples = []
        for target in range(ncell):
            candidates = all_sources[all_sources != target]
            count = int(rays_per_cell[target])
            if count >= candidates.size:
                repeats = count // candidates.size
                remainder = count % candidates.size
                if remainder:
                    tail = rng.choice(candidates, size=remainder, replace=False)
                    samples.append(np.concatenate([np.tile(candidates, repeats), tail]))
                else:
                    samples.append(np.tile(candidates, repeats))
                continue
            samples.append(
                rng.choice(candidates, size=count, replace=True)
            )
        return samples

    @staticmethod
    def _path_transmission(*, coma: Comae, dtau: np.ndarray) -> np.ndarray:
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

    @staticmethod
    def _broadcast_mean_intensity(values: Any, ncell: int) -> np.ndarray:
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
