import unittest

import numpy as np

from profiles import velocity_tanh


class VelocityTanhTest(unittest.TestCase):
    def test_tanh_profile_matches_formula(self):
        r = np.array([0.0, 1.0e5, 2.0e5])

        velocity = velocity_tanh(r, v0=900.0, c=1.5e5)

        expected = 900.0 * np.tanh(r / 1.5e5)
        np.testing.assert_allclose(velocity, expected)

    def test_scalar_input_returns_scalar(self):
        velocity = velocity_tanh(1.0e5)

        self.assertIsInstance(velocity, float)
        self.assertAlmostEqual(velocity, 800.0 * np.tanh(1.0))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            velocity_tanh([-1.0])
        with self.assertRaises(ValueError):
            velocity_tanh([1.0], v0=-1.0)
        with self.assertRaises(ValueError):
            velocity_tanh([1.0], c=0.0)
        with self.assertRaises(ValueError):
            velocity_tanh([np.nan])


if __name__ == "__main__":
    unittest.main()
