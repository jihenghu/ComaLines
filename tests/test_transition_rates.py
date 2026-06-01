import unittest

import numpy as np

from comalines import (
    Comae,
    H2O_ORTHO_557_GHZ,
    IDEN,
    IELE,
    ITEL,
    ITEMP,
    K0,
    electron_collision_rates,
    electron_collision_rates_for,
    electron_cross_section,
    electron_mean_velocity,
    molecule_collision_rates,
    molecule_collision_rates_for,
    molecule_thermal_velocity,
    solar_pumping_rates,
    solar_pumping_rates_for,
    transition_rates_for,
)
from comalines.constants import constants


class TransitionRatesTest(unittest.TestCase):
    def _coma(self):
        coma = Comae.from_bounds(
            np.array([1.0e3, 2.0e3, 4.0e3]),
            heliocentric_distance=2.5,
        )
        coma.set_physical_profiles(
            temperature=np.array([50.0, 80.0]),
            total_density=np.array([1.0e12, 2.0e12]),
            velocity=np.array([500.0, 600.0]),
            electron_density=np.array([1.0e6, 2.0e6]),
            electron_temperature=np.array([300.0, 1000.0]),
        )
        return coma

    def test_molecule_collision_rates_match_formula(self):
        n = np.array([1.0e12, 2.0e12])
        t_kin = np.array([50.0, 100.0])
        sigma = 1.0e-18
        e1 = 0.0
        e2 = constants.h * 556.936002e9
        g1 = 1.0
        g2 = 3.0

        rates = molecule_collision_rates(n, t_kin, e1, e2, g1, g2, sigma21_m=sigma)

        v_th = np.sqrt(8.0 * constants.k * t_kin / (np.pi * (constants.m_h2o / 2.0)))
        expected_c21 = n * v_th * sigma
        expected_c12 = expected_c21 * (g2 / g1) * np.exp(-(e2 - e1) / (constants.k * t_kin))
        np.testing.assert_allclose(rates.C21, expected_c21)
        np.testing.assert_allclose(rates.C12, expected_c12)
        np.testing.assert_allclose(molecule_thermal_velocity(t_kin), v_th)

    def test_electron_collision_rates_match_formula(self):
        n_e = np.array([1.0e6, 2.0e6])
        t_e = np.array([300.0, 1000.0])
        a21 = 3.5e-3
        nu = 556.936002e9
        g1 = 1.0
        g2 = 3.0

        rates = electron_collision_rates(n_e, t_e, a21, nu, g1, g2)

        mean_velocity = np.sqrt(8.0 * constants.k * t_e / (np.pi * constants.m_e))
        sigma = electron_cross_section(a21, nu)
        argument = constants.h * nu / (2.0 * constants.k * t_e)
        expected_c21 = 2.0 * n_e * mean_velocity * sigma * argument * np.exp(argument) * K0(argument)
        expected_c12 = (
            2.0
            * n_e
            * (g2 / g1)
            * mean_velocity
            * sigma
            * argument
            * np.exp(-argument)
            * K0(argument)
        )
        np.testing.assert_allclose(rates.C21, expected_c21)
        np.testing.assert_allclose(rates.C12, expected_c12)
        np.testing.assert_allclose(electron_mean_velocity(t_e), mean_velocity)

    def test_solar_pumping_rates_scale_with_heliocentric_distance(self):
        rates = solar_pumping_rates(2.5)

        self.assertAlmostEqual(rates.G21, 1.423e-5 / 2.5**2)
        self.assertAlmostEqual(rates.G12, 1.654e-5 / 2.5**2)

    def test_k0_known_values(self):
        self.assertAlmostEqual(K0(1.0), 0.42102442, places=7)
        self.assertAlmostEqual(K0(2.0), 0.11389387, places=7)

    def test_context_rate_builders_use_coma_and_line(self):
        coma = self._coma()
        line = H2O_ORTHO_557_GHZ

        molecule = molecule_collision_rates_for(coma=coma, line=line, sigma21_m=1.0e-18)
        expected_molecule = molecule_collision_rates(
            coma.props[IDEN],
            coma.props[ITEMP],
            line.E_lower,
            line.E_upper,
            line.g_lower,
            line.g_upper,
            sigma21_m=1.0e-18,
        )
        np.testing.assert_allclose(molecule.C12, expected_molecule.C12)
        np.testing.assert_allclose(molecule.C21, expected_molecule.C21)

        electron = electron_collision_rates_for(coma=coma, line=line)
        expected_electron = electron_collision_rates(
            coma.props[IELE],
            coma.props[ITEL],
            line.A21,
            line.frequency_hz,
            line.g_lower,
            line.g_upper,
        )
        np.testing.assert_allclose(electron.C12, expected_electron.C12)
        np.testing.assert_allclose(electron.C21, expected_electron.C21)

        solar = solar_pumping_rates_for(line=line, coma=coma)
        self.assertAlmostEqual(solar.G21, 1.423e-5 / 2.5**2)
        self.assertAlmostEqual(solar.G12, 1.654e-5 / 2.5**2)

        rates = transition_rates_for(coma=coma, line=line, sigma21_m=1.0e-18)
        np.testing.assert_allclose(rates.Cm12, molecule.C12)
        np.testing.assert_allclose(rates.Ce21, electron.C21)
        self.assertAlmostEqual(rates.G12, solar.G12)

        override_rates = transition_rates_for(coma=coma, line=line, r_h=1.0)
        self.assertAlmostEqual(override_rates.G12, 1.654e-5)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            molecule_collision_rates(-1.0, 100.0, 0.0, 1.0e-22, 1.0, 3.0)
        with self.assertRaises(ValueError):
            molecule_collision_rates(1.0, 0.0, 0.0, 1.0e-22, 1.0, 3.0)
        with self.assertRaises(ValueError):
            electron_collision_rates(1.0, 0.0, 1.0e-3, 1.0e9, 1.0, 3.0)
        with self.assertRaises(ValueError):
            electron_cross_section(1.0e-3, 0.0)
        with self.assertRaises(ValueError):
            solar_pumping_rates(0.0)
        with self.assertRaises(ValueError):
            K0(0.0)


if __name__ == "__main__":
    unittest.main()
