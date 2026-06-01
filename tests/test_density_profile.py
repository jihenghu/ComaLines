import unittest

import numpy as np

from profiles import isotropic_outburst_density


class IsotropicOutburstDensityTest(unittest.TestCase):
    def test_isotropic_profile_matches_formula(self):
        r = np.array([1.0e3, 1.0e4, 1.0e5])
        v = np.array([500.0, 600.0, 700.0])
        q = 1.0e28
        beta = 1.042e-5

        density = isotropic_outburst_density(r, q, v, beta=beta)

        n0 = q / (4.0 * np.pi * r**2 * v)
        expected = n0 * np.exp(-beta * r / v)
        np.testing.assert_allclose(density, expected)

    def test_can_disable_photo_dissociation(self):
        r = np.array([1.0e3, 1.0e4])
        q = 2.0e27
        v = 800.0

        density = isotropic_outburst_density(r, q, v, photo_dissociation=False)

        expected = q / (4.0 * np.pi * r**2 * v)
        np.testing.assert_allclose(density, expected)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            isotropic_outburst_density([-1.0], 1.0e28, 800.0)
        with self.assertRaises(ValueError):
            isotropic_outburst_density([1.0], 1.0e28, 0.0)
        with self.assertRaises(ValueError):
            isotropic_outburst_density([1.0], 1.0e28, 800.0, r_h=0.0)
        with self.assertRaises(ValueError):
            isotropic_outburst_density([1.0], 1.0e28, 800.0, model_type="jet")


if __name__ == "__main__":
    unittest.main()
