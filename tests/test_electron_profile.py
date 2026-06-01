import unittest

import numpy as np

from profiles import electron_biver_1997


class ElectronBiver1997Test(unittest.TestCase):
    def test_biver_profile_matches_reference_formula(self):
        q = 1.0e29
        r_h = 1.2
        r = np.array([5.0e5, 2.0e6, 5.0e6])
        v = np.array([700.0, 750.0, 800.0])
        t_kin = np.array([90.0, 100.0, 110.0])
        t_emax = 8000.0

        n_e, t_e = electron_biver_1997(q, r_h=r_h, r=r, v=v, t_kin=t_kin, t_emax=t_emax)

        q29 = 1.0e-29 * q
        r_cs = 1.125e6 * q29**0.75
        r_rec = 3.2e6 * q29**0.5
        expected_t_e = np.zeros_like(r)
        mask_inner = r < r_cs
        mask_mid = (r >= r_cs) & (r < 2.0 * r_cs)
        mask_outer = r >= 2.0 * r_cs
        expected_t_e[mask_inner] = t_kin[mask_inner]
        expected_t_e[mask_mid] = (
            t_kin[mask_mid] + (t_emax - t_kin[mask_mid]) * (r[mask_mid] - r_cs) / r_cs
        )
        expected_t_e[mask_outer] = t_emax

        k_ion = 4.1e-7 * r_h**-2
        k_rec = 7.0e-13 * (300.0 / expected_t_e) ** 0.5
        term1 = q * k_ion / (v * k_rec * r_h**2)
        term2 = expected_t_e / 300.0
        term3 = r_rec / r**2
        term4 = 1.0 - np.exp(-r / r_rec)
        term5 = 5.0e6 * r_h**-2
        expected_n_e = np.sqrt(term1) * term2**0.15 * term3 * term4 + term5

        np.testing.assert_allclose(t_e, expected_t_e)
        np.testing.assert_allclose(n_e, expected_n_e)

    def test_rejects_invalid_inputs(self):
        good = {
            "r_h": 1.0,
            "r": np.array([1.0e3]),
            "v": np.array([800.0]),
            "t_kin": np.array([100.0]),
        }

        with self.assertRaises(ValueError):
            electron_biver_1997(-1.0, **good)
        with self.assertRaises(ValueError):
            electron_biver_1997(1.0e28, **{**good, "r_h": 0.0})
        with self.assertRaises(ValueError):
            electron_biver_1997(1.0e28, **{**good, "r": np.array([0.0])})
        with self.assertRaises(ValueError):
            electron_biver_1997(1.0e28, **{**good, "v": np.array([0.0])})
        with self.assertRaises(ValueError):
            electron_biver_1997(1.0e28, **{**good, "t_kin": np.array([-1.0])})
        with self.assertRaises(ValueError):
            electron_biver_1997(1.0e28, **{**good, "t_emax": 0.0})
        with self.assertRaises(ValueError):
            electron_biver_1997(
                1.0e28,
                r_h=1.0,
                r=np.array([1.0e3, 2.0e3]),
                v=np.array([800.0]),
                t_kin=np.array([100.0, 90.0]),
            )


if __name__ == "__main__":
    unittest.main()
