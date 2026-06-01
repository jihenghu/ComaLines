"""Layered coma state containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .constants import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS


def _as_float64_1d(name: str, values: np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array)


def _require_nonnegative(name: str, values: np.ndarray) -> None:
    if np.any(values < 0.0):
        raise ValueError(f"{name} must be nonnegative")


def _optional_positive(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _optional_nonnegative(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _monotonic_direction(name: str, values: np.ndarray) -> int:
    diff = np.diff(values)
    if diff.size == 0:
        return 0
    if np.all(diff > 0.0):
        return 1
    if np.all(diff < 0.0):
        return -1
    raise ValueError(f"{name} must be strictly monotonic")


@dataclass(slots=True)
class Comae:
    """One-dimensional layered coma with primitive and conservative states.

    `prim[cell, level]` stores fractional level populations. `density[cell,
    level]` stores the corresponding level number densities in m^-3.
    """

    xcell: np.ndarray
    xbound: np.ndarray
    nlevel: int = 2
    heliocentric_distance: float | None = None
    production_rate: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    ncell: int = field(init=False)
    nprops: int = field(init=False)
    prim: np.ndarray = field(init=False)
    density: np.ndarray = field(init=False)
    props: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.xcell = _as_float64_1d("xcell", self.xcell)
        self.xbound = _as_float64_1d("xbound", self.xbound)
        self.heliocentric_distance = _optional_positive(
            "heliocentric_distance",
            self.heliocentric_distance,
        )
        self.production_rate = _optional_nonnegative("production_rate", self.production_rate)

        if self.nlevel < 2:
            raise ValueError("nlevel must be at least 2")
        if self.xbound.size != self.xcell.size + 1:
            raise ValueError("xbound length must equal len(xcell) + 1")
        bound_direction = _monotonic_direction("xbound", self.xbound)
        cell_direction = _monotonic_direction("xcell", self.xcell)
        if cell_direction and bound_direction and cell_direction != bound_direction:
            raise ValueError("xcell and xbound must have the same monotonic order")

        lower_bounds = np.minimum(self.xbound[:-1], self.xbound[1:])
        upper_bounds = np.maximum(self.xbound[:-1], self.xbound[1:])
        if np.any(self.xcell <= lower_bounds) or np.any(self.xcell >= upper_bounds):
            raise ValueError("each xcell value must lie inside its cell boundaries")

        self.ncell = self.xcell.size
        self.nprops = NPROPS

        self.prim = np.empty((self.ncell, self.nlevel), dtype=np.float64, order="C")
        self.prim[:, :] = 0.0
        self.prim[:, 0] = 1.0

        self.density = np.empty((self.ncell, self.nlevel), dtype=np.float64, order="C")
        self.density[:, :] = 0.0

        self.props = np.empty((self.nprops, self.ncell), dtype=np.float64, order="C")
        self.props[:, :] = 0.0

    @classmethod
    def from_bounds(
        cls,
        xbound: np.ndarray | list[float],
        nlevel: int = 2,
        *,
        heliocentric_distance: float | None = None,
        production_rate: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "Comae":
        """Build a coma grid with cell centers at boundary midpoints."""

        bounds = _as_float64_1d("xbound", xbound)
        if bounds.size < 2:
            raise ValueError("xbound must contain at least two boundaries")
        xcell = 0.5 * (bounds[:-1] + bounds[1:])
        return cls(
            xcell=xcell,
            xbound=bounds,
            nlevel=nlevel,
            heliocentric_distance=heliocentric_distance,
            production_rate=production_rate,
            metadata={} if metadata is None else dict(metadata),
        )

    def set_level_fractions(self, fractions: np.ndarray | list[list[float]]) -> None:
        """Set primitive level fractions and update level densities."""

        array = np.asarray(fractions, dtype=np.float64)
        if array.shape != (self.ncell, self.nlevel):
            raise ValueError(
                f"fractions must have shape {(self.ncell, self.nlevel)}, got {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("fractions must contain only finite values")
        _require_nonnegative("fractions", array)

        level_sums = np.sum(array, axis=1)
        if not np.allclose(level_sums, 1.0, rtol=0.0, atol=1.0e-12):
            raise ValueError("level fractions must sum to unity in every cell")

        self.prim[:, :] = np.ascontiguousarray(array)
        self.primitive_to_conservation()

    def set_physical_profiles(
        self,
        temperature: np.ndarray | list[float],
        total_density: np.ndarray | list[float],
        velocity: np.ndarray | list[float],
        electron_density: np.ndarray | list[float],
        electron_temperature: np.ndarray | list[float],
    ) -> None:
        """Set gas and electron profiles for every coma cell."""

        profiles = {
            ITEMP: ("temperature", temperature, True),
            IDEN: ("total_density", total_density, True),
            IVEL: ("velocity", velocity, False),
            IELE: ("electron_density", electron_density, True),
            ITEL: ("electron_temperature", electron_temperature, True),
        }

        for index, (name, values, nonnegative) in profiles.items():
            array = _as_float64_1d(name, values)
            if array.size != self.ncell:
                raise ValueError(f"{name} length must equal ncell")
            if nonnegative:
                _require_nonnegative(name, array)
            self.props[index, :] = array

        self.primitive_to_conservation()

    def primitive_to_conservation(self) -> None:
        """Convert fractional level populations to level number densities."""

        total_density = self.props[IDEN, :]
        _require_nonnegative("total_density", total_density)
        self.density[:, :] = self.prim * total_density[:, np.newaxis]

    def conservative_to_primitive(self) -> None:
        """Convert level number densities back to fractional populations."""

        if self.density.shape != (self.ncell, self.nlevel):
            raise ValueError("density has an inconsistent shape")
        if not np.all(np.isfinite(self.density)):
            raise ValueError("density must contain only finite values")
        _require_nonnegative("density", self.density)

        total_density = np.sum(self.density, axis=1)
        if np.any(total_density <= 0.0):
            raise ValueError("cannot normalize cells with zero total level density")

        self.props[IDEN, :] = total_density
        self.prim[:, :] = self.density / total_density[:, np.newaxis]
