"""Shared array indices for coma state vectors."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalConstants:
    """SI physical constants used by ComaLines."""

    c: float = 299_792_458.0
    h: float = 6.626_070_15e-34
    k: float = 1.380_649e-23
    e: float = 1.602_176_634e-19
    epsilon0: float = 8.854_187_8128e-12
    m_e: float = 9.109_383_7139e-31
    atomic_mass_constant: float = 1.660_539_068_92e-27
    m_h2o: float = 18.015_28 * atomic_mass_constant


constants = PhysicalConstants()

ITEMP = 0
IDEN = 1
IVEL = 2
IELE = 3
ITEL = 4
ILEV0 = 0

NPROPS = 5

INDEX_MAP = {
    "temperature": ITEMP,
    "total_density": IDEN,
    "velocity": IVEL,
    "electron_density": IELE,
    "electron_temperature": ITEL,
    "level0": ILEV0,
}
