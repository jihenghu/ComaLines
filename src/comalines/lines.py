"""Line metadata for molecular transitions."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import constants
from .line_profiles import GaussianLineProfile, LineProfile, LeeLineProfile


@dataclass(frozen=True)
class LineTransition:
    """Minimal transition metadata for a two-level line model."""

    species: str
    label: str
    frequency_hz: float
    A21: float
    lower: str
    upper: str
    g_lower: float
    g_upper: float
    E_lower: float
    E_upper: float
    molecular_mass: float = constants.m_h2o
    # line_profile: LineProfile = field(default_factory=LeeLineProfile)
    line_profile: LineProfile = field(default_factory=GaussianLineProfile)

    def __post_init__(self) -> None:
        """Validate species-level molecular metadata."""

        if not np.isfinite(self.molecular_mass) or self.molecular_mass <= 0.0:
            raise ValueError("molecular_mass must be finite and positive")

    @property
    def nu(self) -> float:
        """Transition frequency in Hz."""

        return self.frequency_hz

    @property
    def A_ul(self) -> float:
        """Einstein spontaneous emission coefficient for upper to lower."""

        return self.A21

    @property
    def B21(self) -> float:
        """Einstein stimulated-emission coefficient for upper to lower."""

        return constants.c**2 / (2.0 * constants.h * self.frequency_hz**3) * self.A21

    @property
    def B12(self) -> float:
        """Einstein stimulated-absorption coefficient for lower to upper."""

        return self.g_upper / self.g_lower * self.B21

    @property
    def g1(self) -> float:
        """Lower-level degeneracy."""

        return self.g_lower

    @property
    def g2(self) -> float:
        """Upper-level degeneracy."""

        return self.g_upper

    @property
    def g_l(self) -> float:
        """Lower-level degeneracy alias."""

        return self.g_lower

    @property
    def g_u(self) -> float:
        """Upper-level degeneracy alias."""

        return self.g_upper

    @property
    def g_up(self) -> float:
        """Upper-level degeneracy alias."""

        return self.g_upper

    @property
    def E1(self) -> float:
        """Lower-level energy in J."""

        return self.E_lower

    @property
    def E2(self) -> float:
        """Upper-level energy in J."""

        return self.E_upper

    @property
    def mass(self) -> float:
        """Molecular mass in kg."""

        return self.molecular_mass


H2O_ORTHO_557_GHZ = LineTransition(
    species="ortho-H2O",
    label="1_10-1_01",
    frequency_hz=556.936002e9,
    A21=3.5e-3,
    lower="1_01",
    upper="1_10",
    g_lower=9.0,
    g_upper=9.0,
    E_lower=0.0,
    E_upper=constants.h * 556.936002e9,
)
