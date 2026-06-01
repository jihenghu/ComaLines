import unittest

import numpy as np

from comalines import Comae, IDEN, H2O_ORTHO_557_GHZ


class ComaeTest(unittest.TestCase):
    def test_from_bounds_initializes_two_level_state(self):
        coma = Comae.from_bounds([1.0, 2.0, 4.0])

        self.assertEqual(coma.ncell, 2)
        self.assertEqual(coma.nlevel, 2)
        self.assertTrue(coma.prim.flags.c_contiguous)
        np.testing.assert_allclose(coma.xcell, [1.5, 3.0])
        np.testing.assert_allclose(coma.prim, [[1.0, 0.0], [1.0, 0.0]])

    def test_from_bounds_preserves_source_context(self):
        coma = Comae.from_bounds(
            [1.0, 2.0, 4.0],
            heliocentric_distance=2.5,
            production_rate=3.0e26,
            metadata={"name": "test"},
        )

        self.assertEqual(coma.heliocentric_distance, 2.5)
        self.assertEqual(coma.production_rate, 3.0e26)
        self.assertEqual(coma.metadata, {"name": "test"})

    def test_from_bounds_accepts_outer_to_inner_order(self):
        coma = Comae.from_bounds([4.0, 2.0, 1.0])

        self.assertEqual(coma.ncell, 2)
        np.testing.assert_allclose(coma.xcell, [3.0, 1.5])
        np.testing.assert_allclose(coma.xbound, [4.0, 2.0, 1.0])

    def test_rejects_nonmonotonic_grid(self):
        with self.assertRaises(ValueError):
            Comae.from_bounds([1.0, 3.0, 2.0])

    def test_rejects_cell_centers_outside_descending_bounds(self):
        with self.assertRaises(ValueError):
            Comae(xbound=np.array([4.0, 2.0, 1.0]), xcell=np.array([4.5, 1.5]))

    def test_physical_profiles_and_level_fractions_update_densities(self):
        coma = Comae.from_bounds([1.0, 2.0, 4.0])
        coma.set_physical_profiles(
            temperature=[80.0, 70.0],
            total_density=[1.0e12, 2.0e11],
            velocity=[700.0, 710.0],
            electron_density=[1.0e8, 2.0e7],
            electron_temperature=[120.0, 110.0],
        )
        coma.set_level_fractions([[0.9, 0.1], [0.75, 0.25]])

        np.testing.assert_allclose(coma.density, [[9.0e11, 1.0e11], [1.5e11, 5.0e10]])
        np.testing.assert_allclose(coma.props[IDEN, :], [1.0e12, 2.0e11])

    def test_conservative_to_primitive_normalizes_density(self):
        coma = Comae.from_bounds([1.0, 2.0, 4.0])
        coma.density[:, :] = [[3.0, 1.0], [1.0, 1.0]]

        coma.conservative_to_primitive()

        np.testing.assert_allclose(coma.prim, [[0.75, 0.25], [0.5, 0.5]])
        np.testing.assert_allclose(coma.props[IDEN, :], [4.0, 2.0])

    def test_rejects_invalid_level_fractions(self):
        coma = Comae.from_bounds([1.0, 2.0, 4.0])

        with self.assertRaises(ValueError):
            coma.set_level_fractions([[0.5, 0.6], [0.75, 0.25]])

    def test_water_557_metadata(self):
        self.assertEqual(H2O_ORTHO_557_GHZ.species, "ortho-H2O")
        self.assertAlmostEqual(H2O_ORTHO_557_GHZ.frequency_hz, 556.936002e9)
        self.assertAlmostEqual(H2O_ORTHO_557_GHZ.nu, 556.936002e9)
        self.assertAlmostEqual(H2O_ORTHO_557_GHZ.A21, 3.5e-3)
        self.assertEqual(H2O_ORTHO_557_GHZ.g_lower, 9.0)
        self.assertEqual(H2O_ORTHO_557_GHZ.g_upper, 9.0)
        self.assertEqual(H2O_ORTHO_557_GHZ.g1, H2O_ORTHO_557_GHZ.g_lower)
        self.assertEqual(H2O_ORTHO_557_GHZ.g2, H2O_ORTHO_557_GHZ.g_upper)
        self.assertEqual(H2O_ORTHO_557_GHZ.g_up, H2O_ORTHO_557_GHZ.g_upper)
        self.assertEqual(H2O_ORTHO_557_GHZ.E_lower, 0.0)
        self.assertGreater(H2O_ORTHO_557_GHZ.E_upper, H2O_ORTHO_557_GHZ.E_lower)
        self.assertGreater(H2O_ORTHO_557_GHZ.B21, 0.0)
        self.assertGreater(H2O_ORTHO_557_GHZ.B12, 0.0)


if __name__ == "__main__":
    unittest.main()
