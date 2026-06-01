import unittest

import numpy as np

from profiles import temperature_inverse_distance


class TemperatureInverseDistanceTest(unittest.TestCase):
    def test_inverse_distance_profile_matches_formula(self):
        r = np.array([2.0e3, 4.0e3, 8.0e3])

        temperature = temperature_inverse_distance(r, a=0.8, b=0.2, t0=150.0, r0=2.0e3)

        expected = 150.0 * (0.8 * 2.0e3 / r + 0.2)
        np.testing.assert_allclose(temperature, expected)

    def test_scalar_input_returns_scalar(self):
        temperature = temperature_inverse_distance(2.0e3)

        self.assertIsInstance(temperature, float)
        self.assertEqual(temperature, 150.0)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            temperature_inverse_distance([-1.0])
        with self.assertRaises(ValueError):
            temperature_inverse_distance([1.0], t0=0.0)
        with self.assertRaises(ValueError):
            temperature_inverse_distance([1.0], r0=0.0)
        with self.assertRaises(ValueError):
            temperature_inverse_distance([1.0], a=np.nan)


if __name__ == "__main__":
    unittest.main()
