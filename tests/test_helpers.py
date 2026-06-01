import unittest

import numpy as np

from comalines import B12, B21, B_nu, Tau, Tex, nu0
from comalines.constants import constants


class HelpersTest(unittest.TestCase):
    def test_frequency_from_energy_difference(self):
        e_low = np.array([0.0, 1.0e-22])
        e_up = e_low + constants.h * np.array([556.936002e9, 557.0e9])

        frequency = nu0(e_up, e_low)

        np.testing.assert_allclose(frequency, [556.936002e9, 557.0e9])
        self.assertAlmostEqual(nu0(constants.h, 0.0), 1.0)

    def test_einstein_b_coefficients(self):
        a21 = 3.5e-3
        nu = 556.936002e9

        b21 = B21(a21, nu)
        b12 = B12(a21, nu, g1=1.0, g2=3.0)

        expected_b21 = constants.c**2 / (2.0 * constants.h * nu**3) * a21
        self.assertAlmostEqual(b21, expected_b21)
        self.assertAlmostEqual(b12, 3.0 * expected_b21)

    def test_planck_function_matches_formula(self):
        nu = np.array([556.936002e9, 557.0e9])
        temperature = np.array([30.0, 100.0])

        value = B_nu(nu, temperature)

        expected = (
            2.0
            * constants.h
            * nu**3
            / constants.c**2
            * (np.exp(constants.h * nu / (constants.k * temperature)) - 1.0) ** -1
        )
        np.testing.assert_allclose(value, expected)

    def test_excitation_temperature_matches_two_level_relation(self):
        nu = 556.936002e9
        g1 = 1.0
        g2 = 3.0
        tex = 45.0
        n1 = np.array([10.0, 20.0])
        n2 = n1 * (g2 / g1) * np.exp(-constants.h * nu / (constants.k * tex))

        value = Tex(nu, n1, n2, g1, g2)

        np.testing.assert_allclose(value, tex)

    def test_tau_matches_absorption_minus_stimulated_emission_formula(self):
        a21 = 3.5e-3
        nu = 556.936002e9
        g1 = 1.0
        g2 = 3.0
        n1 = np.array([1.0e8, 2.0e8])
        n2 = np.array([1.0e7, 2.0e7])
        phi_nu = np.array([1.0e-6, 2.0e-6])
        ds = 1.0e3

        tau = Tau(a21, nu, g1, g2, n1, n2, phi_nu, ds)

        expected = (
            constants.h
            * nu
            / (4.0 * np.pi)
            * (n1 * B12(a21, nu, g1, g2) - n2 * B21(a21, nu))
            * phi_nu
            * ds
        )
        np.testing.assert_allclose(tau, expected)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            B21(-1.0, 1.0)
        with self.assertRaises(ValueError):
            B12(1.0, 1.0, g1=0.0, g2=1.0)
        with self.assertRaises(ValueError):
            B_nu(1.0, 0.0)
        with self.assertRaises(ValueError):
            Tex(1.0, n1=1.0, n2=0.0, g1=1.0, g2=1.0)
        with self.assertRaises(ValueError):
            Tau(1.0, 1.0, 1.0, 1.0, n1=1.0, n2=1.0, phi_nu=-1.0, ds=1.0)
        with self.assertRaises(ValueError):
            nu0(1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
