import unittest

import numpy as np

from comalines import IDEN, IELE, ITEL, ITEMP, IVEL, make_coma, make_come1


class MakeComaTest(unittest.TestCase):
    def test_make_coma_builds_default_example_context(self):
        coma = make_coma()

        self.assertEqual(coma.ncell, 41)
        self.assertEqual(coma.nlevel, 2)
        self.assertEqual(coma.heliocentric_distance, 2.5)
        self.assertEqual(coma.production_rate, 3.0e26)
        self.assertEqual(coma.xbound.size, 42)
        np.testing.assert_allclose(coma.xbound[[0, -1]], [1.0e3, 1.0e9])
        self.assertTrue(np.all(coma.props[ITEMP] > 0.0))
        self.assertTrue(np.all(coma.props[IDEN] >= 0.0))
        self.assertTrue(np.all(coma.props[IVEL] > 0.0))
        self.assertTrue(np.all(coma.props[IELE] >= 0.0))
        self.assertTrue(np.all(coma.props[ITEL] > 0.0))
        np.testing.assert_allclose(coma.prim[:, 0], np.ones(coma.ncell))
        np.testing.assert_allclose(coma.density[:, 0], coma.props[IDEN])

    def test_make_coma_accepts_outer_to_inner_order(self):
        coma = make_coma(ncell=3, r_inner=1.0e3, r_outer=1.0e6, order="outer_to_inner")

        self.assertTrue(np.all(np.diff(coma.xbound) < 0.0))
        self.assertTrue(np.all(np.diff(coma.xcell) < 0.0))
        np.testing.assert_allclose(coma.xbound[[0, -1]], [1.0e6, 1.0e3])

    def test_make_coma_accepts_level_fractions(self):
        fractions = np.array([[0.75, 0.25], [0.6, 0.4]])

        coma = make_coma(ncell=2, xbound=[1.0e3, 1.0e4, 1.0e5], level_fractions=fractions)

        np.testing.assert_allclose(coma.prim, fractions)
        np.testing.assert_allclose(coma.density, fractions * coma.props[IDEN, :, np.newaxis])

    def test_make_coma_rejects_mismatched_xbound_length(self):
        with self.assertRaises(ValueError):
            make_coma(ncell=3, xbound=[1.0e3, 1.0e4, 1.0e5])

    def test_make_come1_builds_from_cell_centers_and_velocity(self):
        xcell = np.array([1.0e3, 1.0e4, 1.0e5])
        vel = np.array([500.0, 650.0, 750.0])

        coma = make_come1(xcell, vel)

        self.assertEqual(coma.ncell, 3)
        np.testing.assert_allclose(coma.xcell, xcell)
        np.testing.assert_allclose(coma.props[IVEL], vel)
        self.assertEqual(coma.xbound.size, 4)
        self.assertTrue(np.all(np.diff(coma.xbound) > 0.0))
        self.assertTrue(np.all(coma.xbound[:-1] < coma.xcell))
        self.assertTrue(np.all(coma.xcell < coma.xbound[1:]))
        self.assertTrue(np.all(coma.props[ITEMP] > 0.0))
        self.assertTrue(np.all(coma.props[IDEN] >= 0.0))
        self.assertTrue(np.all(coma.props[IELE] >= 0.0))
        self.assertTrue(np.all(coma.props[ITEL] > 0.0))

    def test_make_come1_rejects_mismatched_center_velocity_lengths(self):
        with self.assertRaises(ValueError):
            make_come1([1.0e3, 1.0e4], [500.0])


if __name__ == "__main__":
    unittest.main()
