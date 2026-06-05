import unittest
from dataclasses import replace

import numpy as np

from comalines import (
    FrequencyGridSpec,
    GaussianLineProfile,
    H2O_ORTHO_557_GHZ,
    ITEMP,
    IVEL,
    LineGridOptics,
    LineOptics,
)
from comalines.comae import Comae
from comalines.constants import constants


def _coma(descending=False):
    bounds = np.array([1.0e3, 2.0e3, 4.0e3])
    if descending:
        bounds = bounds[::-1]
    coma = Comae.from_bounds(bounds)
    coma.set_physical_profiles(
        temperature=np.array([80.0, 100.0]),
        total_density=np.array([1.0e10, 2.0e10]),
        velocity=np.array([100.0, 200.0]),
        electron_density=np.array([1.0e5, 2.0e5]),
        electron_temperature=np.array([300.0, 400.0]),
    )
    coma.set_level_fractions(np.array([[0.9, 0.1], [0.8, 0.2]]))
    return coma


class LineOpticsTest(unittest.TestCase):
    def test_evaluate_matches_optical_formulas(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        optics = LineOptics(coma=coma, line=line)

        result = optics.evaluate()

        n_lower = coma.density[:, 0]
        n_upper = coma.density[:, 1]
        expected_phi = line.line_profile.phi(
            velocity=coma.props[IVEL],
            temperature=coma.props[ITEMP],
            line_frequency_hz=line.frequency_hz,
            molecular_mass=line.mass,
        )
        expected_alpha = (
            constants.h
            * line.frequency_hz
            / (4.0 * np.pi)
            * (n_lower * line.B12 - n_upper * line.B21)
            * expected_phi
        )
        expected_source = n_upper * line.A21 / (n_lower * line.B12 - n_upper * line.B21)
        expected_tex = constants.h * line.frequency_hz / (
            constants.k * np.log(n_lower * line.g_upper / (n_upper * line.g_lower))
        )

        np.testing.assert_allclose(result.phi, expected_phi)
        np.testing.assert_allclose(result.alpha, expected_alpha)
        np.testing.assert_allclose(result.source_function, expected_source)
        np.testing.assert_allclose(result.Tex, expected_tex)

    def test_line_optics_uses_single_line_frequency(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        result = LineOptics(coma=coma, line=line).evaluate()

        self.assertEqual(result.frequency_hz, line.frequency_hz)
        self.assertEqual(result.phi.shape, (coma.ncell,))
        self.assertEqual(result.alpha.shape, (coma.ncell,))
        self.assertEqual(result.tau.shape, (coma.ncell,))
        self.assertEqual(result.source_function.shape, (coma.ncell,))
        self.assertEqual(result.Tex.shape, (coma.ncell,))

    def test_line_optics_rejects_constructor_frequency_grid(self):
        coma = _coma()
        frequency = np.linspace(
            H2O_ORTHO_557_GHZ.frequency_hz - 1.0e6,
            H2O_ORTHO_557_GHZ.frequency_hz + 1.0e6,
            9,
        )

        with self.assertRaises(ValueError):
            LineOptics(coma=coma, line=H2O_ORTHO_557_GHZ, frequency_hz=frequency)

    def test_line_optics_ignores_stored_profile_frequency_grid(self):
        coma = _coma()
        frequency = np.linspace(
            H2O_ORTHO_557_GHZ.frequency_hz - 1.0e6,
            H2O_ORTHO_557_GHZ.frequency_hz + 1.0e6,
            9,
        )
        line = replace(H2O_ORTHO_557_GHZ, line_profile=GaussianLineProfile(frequency_hz=frequency))

        result = LineOptics(coma=coma, line=line).evaluate()

        self.assertEqual(result.frequency_hz, H2O_ORTHO_557_GHZ.frequency_hz)
        self.assertEqual(result.phi.shape, (coma.ncell,))
        self.assertEqual(result.alpha.shape, (coma.ncell,))
        self.assertEqual(result.tau.shape, (coma.ncell,))
        self.assertEqual(result.source_function.shape, (coma.ncell,))

    def test_phi_uses_transition_molecular_mass(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        heavy_line = replace(line, molecular_mass=2.0 * line.molecular_mass)

        phi_default = LineOptics(coma=coma, line=line).phi()
        phi_heavy = LineOptics(coma=coma, line=heavy_line).phi()

        self.assertFalse(np.allclose(phi_default, phi_heavy))

    def test_tau_origin_is_outmost_for_increasing_grid(self):
        coma = _coma(descending=False)
        opacity = np.array([1.0, 2.0])

        tau = LineOptics(coma=coma, line=H2O_ORTHO_557_GHZ).tau(alpha=opacity)

        np.testing.assert_allclose(tau, [5000.0, 4000.0])

    def test_tau_origin_is_outmost_for_decreasing_grid(self):
        coma = _coma(descending=True)
        opacity = np.array([1.0, 2.0])

        tau = LineOptics(coma=coma, line=H2O_ORTHO_557_GHZ).tau(alpha=opacity)

        np.testing.assert_allclose(tau, [2000.0, 4000.0])

    def test_rejects_bad_level_indices(self):
        coma = _coma()
        with self.assertRaises(ValueError):
            LineOptics(coma=coma, line=H2O_ORTHO_557_GHZ, lower_level=0, upper_level=0)

    def test_rejects_zero_population_for_tex(self):
        coma = _coma()
        coma.density[0, 1] = 0.0

        with self.assertRaises(ValueError):
            LineOptics(coma=coma, line=H2O_ORTHO_557_GHZ).Tex()

    def test_line_grid_optics_normalizes_profile_bins(self):
        coma = _coma()
        spec = FrequencyGridSpec(sigma_span=4.0, samples_per_sigma=2.0)

        result = LineGridOptics(coma=coma, line=H2O_ORTHO_557_GHZ, grid_spec=spec).evaluate()

        nfreq = result.frequency_hz.size
        self.assertGreater(nfreq, 1)
        self.assertEqual(result.profile_weight.shape, (coma.ncell, nfreq))
        self.assertEqual(result.phi.shape, (coma.ncell, nfreq))
        self.assertEqual(result.alpha.shape, (coma.ncell, nfreq))
        self.assertEqual(result.tau.shape, (coma.ncell, nfreq))
        self.assertEqual(result.source_function.shape, (coma.ncell,))
        self.assertEqual(result.Tex.shape, (coma.ncell,))
        np.testing.assert_allclose(np.sum(result.profile_weight, axis=1), np.ones(coma.ncell))
        np.testing.assert_allclose(
            np.sum(result.phi * result.bin_width_hz[np.newaxis, :], axis=1),
            np.ones(coma.ncell),
        )


if __name__ == "__main__":
    unittest.main()
