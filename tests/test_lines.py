import unittest

import numpy as np

from comalines import (
    GaussianLineProfile,
    H2O_ORTHO_557_GHZ,
    LineTransition,
    RectangleLineProfile,
    VoigtLineProfile,
)
from comalines.constants import constants


class LineProfileTest(unittest.TestCase):
    def test_gaussian_profile_is_normalized_on_frequency_grid(self):
        nu0 = H2O_ORTHO_557_GHZ.frequency_hz
        temperature = 100.0
        sigma = nu0 / constants.c * np.sqrt(constants.k * temperature / constants.m_h2o)
        frequency = np.linspace(nu0 - 8.0 * sigma, nu0 + 8.0 * sigma, 2001)
        profile = GaussianLineProfile(frequency_hz=frequency)

        phi = profile.phi(
            velocity=0.0,
            temperature=temperature,
            line_frequency_hz=nu0,
            molecular_mass=constants.m_h2o,
        )

        self.assertEqual(phi.shape, frequency.shape)
        self.assertAlmostEqual(np.trapezoid(phi, frequency), 1.0, places=5)

    def test_gaussian_profile_broadcasts_layers_and_frequencies(self):
        nu0 = H2O_ORTHO_557_GHZ.frequency_hz
        frequency = np.linspace(nu0 - 1.0e6, nu0 + 1.0e6, 5)
        profile = GaussianLineProfile(frequency_hz=frequency)

        phi = profile.phi(
            velocity=np.array([0.0, 100.0]),
            temperature=np.array([50.0, 100.0]),
            line_frequency_hz=nu0,
            molecular_mass=constants.m_h2o,
        )

        self.assertEqual(phi.shape, (2, 5))
        self.assertTrue(np.all(phi >= 0.0))

    def test_voigt_profile_is_declared_but_not_implemented(self):
        nu0 = H2O_ORTHO_557_GHZ.frequency_hz
        profile = VoigtLineProfile(gamma_hz=1.0e4)

        with self.assertRaises(NotImplementedError):
            profile.phi(
                velocity=0.0,
                temperature=100.0,
                line_frequency_hz=nu0,
                molecular_mass=constants.m_h2o,
            )

    def test_rectangle_profile_is_declared_but_not_implemented(self):
        nu0 = H2O_ORTHO_557_GHZ.frequency_hz
        profile = RectangleLineProfile(width_hz=2.0e5)

        with self.assertRaises(NotImplementedError):
            profile.phi(
                velocity=0.0,
                temperature=100.0,
                line_frequency_hz=nu0,
                molecular_mass=constants.m_h2o,
            )

    def test_line_profiles_reject_invalid_widths(self):
        with self.assertRaises(ValueError):
            VoigtLineProfile(gamma_hz=0.0)
        with self.assertRaises(ValueError):
            RectangleLineProfile(width_hz=0.0)

    def test_line_transition_uses_profile_object(self):
        line = H2O_ORTHO_557_GHZ

        self.assertAlmostEqual(line.molecular_mass, constants.m_h2o)
        phi = line.line_profile.phi(
            velocity=0.0,
            temperature=100.0,
            line_frequency_hz=line.frequency_hz,
            molecular_mass=line.mass,
        )

        self.assertGreater(phi, 0.0)

    def test_custom_line_profile_can_be_attached_to_transition(self):
        profile = GaussianLineProfile(frequency_hz=H2O_ORTHO_557_GHZ.frequency_hz)
        line = LineTransition(
            species="test",
            label="test",
            frequency_hz=H2O_ORTHO_557_GHZ.frequency_hz,
            A21=H2O_ORTHO_557_GHZ.A21,
            lower="l",
            upper="u",
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
            E_upper=constants.h * H2O_ORTHO_557_GHZ.frequency_hz,
            molecular_mass=2.0 * constants.m_h2o,
            line_profile=profile,
        )

        self.assertIs(line.line_profile, profile)
        self.assertAlmostEqual(line.molecular_mass, 2.0 * constants.m_h2o)
        self.assertGreater(
            line.line_profile.phi(
                velocity=0.0,
                temperature=100.0,
                line_frequency_hz=line.frequency_hz,
                molecular_mass=line.mass,
            ),
            0.0,
        )

    def test_line_transition_rejects_invalid_molecular_mass(self):
        with self.assertRaises(ValueError):
            LineTransition(
                species="test",
                label="test",
                frequency_hz=H2O_ORTHO_557_GHZ.frequency_hz,
                A21=H2O_ORTHO_557_GHZ.A21,
                lower="l",
                upper="u",
                g_lower=1.0,
                g_upper=3.0,
                E_lower=0.0,
                E_upper=constants.h * H2O_ORTHO_557_GHZ.frequency_hz,
                molecular_mass=0.0,
            )


if __name__ == "__main__":
    unittest.main()
