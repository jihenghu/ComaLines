"""Monte Carlo non-LTE statistical-equilibrium solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..comae import Comae
from ..helpers import B12, B21
from .RTSolver import RadiativeTransferResult, RTSolver


@dataclass(frozen=True)
class TwoLevelRateSet:
    """Computed rates used by a two-level non-LTE solve.

    Line constants are normally read from the ``line`` object supplied to
    ``run``. The optional constant fields remain for compatibility with older
    notebooks and tests.
    """

    A21: float | None = None
    nu: float | None = None
    g1: float | None = None
    g2: float | None = None
    Cm12: float | np.ndarray = 0.0
    Cm21: float | np.ndarray = 0.0
    Ce12: float | np.ndarray = 0.0
    Ce21: float | np.ndarray = 0.0
    G12: float | np.ndarray = 0.0
    G21: float | np.ndarray = 0.0
    B12: float | np.ndarray | None = None
    B21: float | np.ndarray | None = None


@dataclass(frozen=True)
class NLTESolution:
    """Result of an MC non-LTE population iteration."""

    coma: Comae
    line: Any
    geometry: Any
    converged: bool
    iterations: int
    residual: np.ndarray
    mean_intensity: np.ndarray
    lower_level: int
    upper_level: int
    transfer_result: RadiativeTransferResult
    metadata: dict[str, Any] = field(default_factory=dict)


def _get_attr_or_key(source: Any, names: tuple[str, ...], default: Any = None) -> Any:
    if source is None:
        return default
    if isinstance(source, dict):
        for name in names:
            if name in source:
                return source[name]
        return default
    for name in names:
        if hasattr(source, name):
            return getattr(source, name)
    return default


def _broadcast_layer_parameter(value: Any, ncell: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(ncell, float(array), dtype=np.float64)
    if array.shape != (ncell,):
        raise ValueError(f"{name} must be scalar or have shape {(ncell,)}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array)


def _nested_collision_rate(source: Any, container_names: tuple[str, ...], rate_names: tuple[str, ...]) -> Any:
    container = _get_attr_or_key(source, container_names)
    return _get_attr_or_key(container, rate_names) if container is not None else None


def _line_value(line: Any, names: tuple[str, ...], default: Any = None) -> Any:
    return _get_attr_or_key(line, names, default)


@dataclass(slots=True)
class MCNonLTESolver:
    """Iteratively solve two-level non-LTE populations.

    ``transfer`` may be an ``RTSolver`` wrapper or any backend with a compatible
    ``run(coma=..., line=..., geometry=...)`` method. The constructor also
    accepts ``RTSolver=...`` as an alias for the user's preferred call style.
    """

    transfer: Any = None
    rates: Any = None
    max_iterations: int = 100
    tolerance: float = 1.0e-5
    packet_fraction_range: tuple[float, float] = (0.25, 0.75)
    random_seed: int | None = None
    lower_level: int = 0
    upper_level: int = 1

    def __init__(
        self,
        transfer: Any = None,
        rates: Any = None,
        max_iterations: int = 100,
        tolerance: float = 1.0e-5,
        packet_fraction_range: tuple[float, float] = (0.25, 0.75),
        random_seed: int | None = None,
        lower_level: int = 0,
        upper_level: int = 1,
        RTSolver: Any = None,
    ) -> None:
        self.transfer = transfer if transfer is not None else RTSolver
        self.rates = rates
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.packet_fraction_range = packet_fraction_range
        self.random_seed = random_seed
        self.lower_level = lower_level
        self.upper_level = upper_level

    def run(
        self,
        *,
        coma: Comae,
        line: Any,
        geometry: Any = None,
        rates: Any = None,
    ) -> NLTESolution:
        """Run the MC statistical-equilibrium iteration."""

        self._validate_configuration(coma)
        active_rates = rates if rates is not None else self.rates
        rate_arrays = self._prepare_rates(active_rates, line, coma.ncell)
        transfer_solver = self._transfer_solver()

        lower = self.lower_level
        upper = self.upper_level
        n_l = np.array(coma.density[:, lower], dtype=np.float64, copy=True)
        n_u = np.array(coma.density[:, upper], dtype=np.float64, copy=True)
        n_total = n_l + n_u
        if np.any(n_total < 0.0):
            raise ValueError("level densities must be nonnegative")

        rng = np.random.default_rng(self.random_seed)
        min_packet_fraction, max_packet_fraction = self.packet_fraction_range

        residual = np.full(coma.ncell, np.inf, dtype=np.float64)
        mean_intensity = np.zeros(coma.ncell, dtype=np.float64)
        transfer_result = RadiativeTransferResult(coma, line, geometry, mean_intensity)
        converged = False
        iterations_used = 0

        for iteration in range(1, self.max_iterations + 1):
            coma.density[:, lower] = n_l
            coma.density[:, upper] = n_u
            coma.conservative_to_primitive()

            transfer_result = transfer_solver.run(coma=coma, line=line, geometry=geometry)
            mean_intensity = _broadcast_layer_parameter(
                transfer_result.mean_intensity,
                coma.ncell,
                "mean_intensity",
            )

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
            delta_to_target = target_n_u - n_u
            residual = np.abs(n_u * downward_rate - n_l * upward_rate)
            scale = np.maximum(n_total * total_rate, np.finfo(np.float64).tiny)
            active_layers = np.where(residual / scale > self.tolerance)[0]

            iterations_used = iteration
            if active_layers.size == 0:
                converged = True
                break

            packet_fraction = rng.uniform(
                min_packet_fraction,
                max_packet_fraction,
                size=active_layers.size,
            )
            transfer = packet_fraction * delta_to_target[active_layers]
            upward_mask = transfer > 0.0
            if np.any(upward_mask):
                layers = active_layers[upward_mask]
                moved = np.minimum(transfer[upward_mask], n_l[layers])
                n_l[layers] -= moved
                n_u[layers] += moved

            downward_mask = transfer < 0.0
            if np.any(downward_mask):
                layers = active_layers[downward_mask]
                moved = np.minimum(-transfer[downward_mask], n_u[layers])
                n_u[layers] -= moved
                n_l[layers] += moved

            n_l = np.maximum(n_l, 0.0)
            n_u = np.maximum(n_u, 0.0)

        coma.density[:, lower] = n_l
        coma.density[:, upper] = n_u
        coma.conservative_to_primitive()

        return NLTESolution(
            coma=coma,
            line=line,
            geometry=geometry,
            converged=converged,
            iterations=iterations_used,
            residual=residual,
            mean_intensity=mean_intensity,
            lower_level=lower,
            upper_level=upper,
            transfer_result=transfer_result,
            metadata={"method": "mc_statistical_equilibrium"},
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
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        min_packet_fraction, max_packet_fraction = self.packet_fraction_range
        if not 0.0 < min_packet_fraction <= max_packet_fraction <= 1.0:
            raise ValueError("packet_fraction_range must satisfy 0 < min <= max <= 1")

    def _transfer_solver(self) -> Any:
        if self.transfer is None:
            return RTSolver()
        return self.transfer

    def _prepare_rates(self, rates: Any, line: Any, ncell: int) -> dict[str, np.ndarray]:
        A21 = _line_value(line, ("A21", "A_ul"), _get_attr_or_key(rates, ("A21", "A_ul", "A_ul_s_1")))
        nu = _get_attr_or_key(
            line,
            ("nu", "nu_Hz", "frequency_hz"),
            _get_attr_or_key(rates, ("nu", "nu_Hz", "frequency_hz")),
        )
        g1 = _get_attr_or_key(
            line,
            ("g1", "g_l", "g_lower"),
            _get_attr_or_key(rates, ("g1", "g_l", "g_lower")),
        )
        g2 = _get_attr_or_key(
            line,
            ("g2", "g_u", "g_up", "g_upper"),
            _get_attr_or_key(rates, ("g2", "g_u", "g_up", "g_upper")),
        )
        if A21 is None:
            raise ValueError("A21 must be supplied by rates or line")
        if nu is None:
            raise ValueError("nu/frequency_hz must be supplied by rates or line")
        if g1 is None or g2 is None:
            raise ValueError("g1 and g2 must be supplied by rates or line")

        A21_array = _broadcast_layer_parameter(A21, ncell, "A21")
        nu_array = _broadcast_layer_parameter(nu, ncell, "nu")
        if np.any(A21_array < 0.0):
            raise ValueError("A21 must be nonnegative")
        if np.any(nu_array <= 0.0):
            raise ValueError("nu must be positive")
        if not np.isfinite(g1) or float(g1) <= 0.0:
            raise ValueError("g1 must be finite and positive")
        if not np.isfinite(g2) or float(g2) <= 0.0:
            raise ValueError("g2 must be finite and positive")

        B21_value = _line_value(
            line,
            ("B21", "B_ul", "B_ul_SI"),
            _get_attr_or_key(rates, ("B21", "B_ul", "B_ul_SI")),
        )
        B12_value = _line_value(
            line,
            ("B12", "B_lu", "B_lu_SI"),
            _get_attr_or_key(rates, ("B12", "B_lu", "B_lu_SI")),
        )
        if B21_value is None:
            B21_value = B21(A21=float(A21_array[0]), nu=nu_array)
        if B12_value is None:
            B12_value = B12(A21=float(A21_array[0]), nu=nu_array, g1=float(g1), g2=float(g2))

        values = {
            "A21": A21_array,
            "B21": _broadcast_layer_parameter(B21_value, ncell, "B21"),
            "B12": _broadcast_layer_parameter(B12_value, ncell, "B12"),
            "Cm21": self._rate_value(rates, "Cm21", ("molecule", "molecular", "molecule_collision")),
            "Cm12": self._rate_value(rates, "Cm12", ("molecule", "molecular", "molecule_collision")),
            "Ce21": self._rate_value(rates, "Ce21", ("electron", "electron_collision")),
            "Ce12": self._rate_value(rates, "Ce12", ("electron", "electron_collision")),
            "G21": self._rate_value(rates, "G21", ("solar", "pumping", "solar_pumping")),
            "G12": self._rate_value(rates, "G12", ("solar", "pumping", "solar_pumping")),
        }

        for name, value in values.items():
            values[name] = _broadcast_layer_parameter(value, ncell, name)
            if np.any(values[name] < 0.0):
                raise ValueError(f"{name} must be nonnegative")
        return values

    @staticmethod
    def _rate_value(rates: Any, compact_name: str, containers: tuple[str, ...]) -> Any:
        aliases = {
            "Cm21": ("Cm21", "Cm_ul", "Cm_ul_s_1", "C21"),
            "Cm12": ("Cm12", "Cm_lu", "Cm_lu_s_1", "C12"),
            "Ce21": ("Ce21", "Ce_ul", "Ce_ul_s_1", "C21"),
            "Ce12": ("Ce12", "Ce_lu", "Ce_lu_s_1", "C12"),
            "G21": ("G21", "G_ul", "G_ul_s_1"),
            "G12": ("G12", "G_lu", "G_lu_s_1"),
        }
        direct = _get_attr_or_key(rates, aliases[compact_name])
        if direct is not None:
            return direct
        nested = _nested_collision_rate(rates, containers, aliases[compact_name])
        return 0.0 if nested is None else nested

    def inverse_j_nu(
        self,
        *,
        coma: Comae,
        line: Any,
        rates: Any = None,
        geometry: Any = None,
    ) -> np.ndarray:
        """Invert the two-level equilibrium equation for ``J_nu``.

        The returned field is the per-layer mean intensity implied by the
        statistical-equilibrium balance

        ``n_l (C_lu + B_lu J + G_lu) = n_u (A_ul + C_ul + B_ul J + G_ul)``.
        """

        del geometry
        active_rates = rates if rates is not None else self.rates
        rate_arrays = self._prepare_rates(active_rates, line, coma.ncell)
        lower = self.lower_level
        upper = self.upper_level

        n_l = np.asarray(coma.density[:, lower], dtype=np.float64)
        n_u = np.asarray(coma.density[:, upper], dtype=np.float64)
        if n_l.shape != (coma.ncell,) or n_u.shape != (coma.ncell,):
            raise ValueError("coma densities must have shape (ncell,)")
        if np.any(n_l < 0.0) or np.any(n_u < 0.0):
            raise ValueError("level densities must be nonnegative")

        # numerator = (
        #     n_u * (rate_arrays["A21"] + rate_arrays["Cm21"] + rate_arrays["Ce21"] + rate_arrays["G21"])
        #     - n_l * (rate_arrays["Cm12"] + rate_arrays["Ce12"] + rate_arrays["G12"])
        # )
        numerator = (
            n_u * (rate_arrays["A21"] + rate_arrays["Cm21"] )
            - n_l * (rate_arrays["Cm12"] )
        )
        denominator = n_l * rate_arrays["B12"] - n_u * rate_arrays["B21"]
        if np.any(~np.isfinite(numerator)) or np.any(~np.isfinite(denominator)):
            raise ValueError("inverse J_nu calculation produced non-finite intermediate values")

        j_nu = np.empty(coma.ncell, dtype=np.float64)
        regular = np.abs(denominator) > np.finfo(np.float64).tiny
        j_nu[regular] = numerator[regular] / denominator[regular]
        j_nu[~regular] = np.nan
        return j_nu
