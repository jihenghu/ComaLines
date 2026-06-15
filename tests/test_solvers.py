import unittest
from types import SimpleNamespace

import numpy as np

from comalines import (
    DISORTSolver,
    EscapeProbabilitySolver,
    FrequencyGridSolver,
    FrequencyGridSpec,
    H2O_ORTHO_557_GHZ,
    LineGridOptics,
    LineOptics,
    MCNonLTESolver,
    NLayerEscapeProbabilitySolver,
    RTSolver,
    TwoLevelRateSet,
)
from comalines.comae import Comae
from comalines.solvers.RTSolver import RadiativeTransferResult


def _coma():
    coma = Comae.from_bounds(np.array([1.0, 2.0, 3.0, 4.0]))
    coma.set_physical_profiles(
        temperature=np.full(3, 50.0),
        total_density=np.array([10.0, 20.0, 30.0]),
        velocity=np.full(3, 700.0),
        electron_density=np.full(3, 1.0),
        electron_temperature=np.full(3, 100.0),
    )
    coma.set_level_fractions(np.column_stack([np.full(3, 0.9), np.full(3, 0.1)]))
    return coma


class FixedTransfer:
    def __init__(self, j_nu):
        self.j_nu = j_nu
        self.calls = 0

    def run(self, *, coma, line, geometry=None):
        self.calls += 1
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=np.full(coma.ncell, self.j_nu),
            metadata={"scheme": "fixed"},
        )


class CountingFrequencyBinTransfer:
    def __init__(self):
        self.calls = 0
        self.alpha = []
        self.tex = []
        self.frequency_hz = []
        self.bin_width_hz = []

    def run_frequency_bin(
        self,
        *,
        coma,
        line,
        frequency_hz,
        alpha,
        tau,
        tex,
        spectral_bin_width_hz,
        geometry=None,
    ):
        self.calls += 1
        self.alpha.append(np.asarray(alpha, dtype=np.float64).copy())
        self.tex.append(np.asarray(tex, dtype=np.float64).copy())
        self.frequency_hz.append(float(frequency_hz))
        self.bin_width_hz.append(float(spectral_bin_width_hz))
        return RadiativeTransferResult(
            coma=coma,
            line=line,
            geometry=geometry,
            mean_intensity=np.full(coma.ncell, float(self.calls)),
            metadata={"scheme": "counting_bin", "status": "ok"},
        )


class _FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float64)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _FakeTorch:
    float64 = np.float64

    @staticmethod
    def as_tensor(value, dtype=None):
        return _FakeTensor(value)


class _FakeOptions:
    def __init__(self):
        self._state = SimpleNamespace(nlyr=0, nstr=0, nmom=0, nphase=0)
        self._nwave = 1
        self._ncol = 1
        self._wave_lower = None
        self._wave_upper = None

    def header(self, value):
        return self

    def flags(self, value):
        return self

    def nwave(self, value):
        self._nwave = value
        return self

    def ncol(self, value):
        self._ncol = value
        return self

    def wave_lower(self, value):
        self._wave_lower = value
        return self

    def wave_upper(self, value):
        self._wave_upper = value
        return self

    def ds(self):
        return self._state


class _FakeDisort:
    def __init__(self, options):
        self.options = options
        self._rad = None
        self.temf = None
        self.boundary = None

    def forward(self, prop, temf=None, **boundary):
        nfreq, _, nlyr, _ = prop.value.shape
        ntau = self.options._state.ntau
        numu = self.options._state.numu
        radiance = np.zeros((nfreq, 1, 1, ntau, numu), dtype=np.float64)
        for layer in range(ntau):
            radiance[:, 0, 0, layer, :] = 1.0 + layer
        self._rad = _FakeTensor(radiance)
        self.temf = temf
        self.boundary = boundary
        return _FakeTensor(radiance[..., :2])

    def gather_rad(self):
        return self._rad


class _FakeRadOnlyDisort:
    def __init__(self, radiance):
        self._rad = _FakeTensor(radiance)

    def gather_rad(self):
        return self._rad


class _FakePydisort:
    last_disort = None
    DisortOptions = _FakeOptions

    @staticmethod
    def Disort(options):
        _FakePydisort.last_disort = _FakeDisort(options)
        return _FakePydisort.last_disort

    @staticmethod
    def scattering_moments(nmom, kind):
        return _FakeTensor(np.zeros(nmom))


class SolverTest(unittest.TestCase):
    def test_rt_solver_wraps_backend(self):
        coma = _coma()
        line = SimpleNamespace(frequency_hz=1.0e9)
        backend = FixedTransfer(2.0e-15)

        result = RTSolver(transfer=backend).run(coma=coma, line=line, geometry={"beam": 1.0})

        self.assertEqual(backend.calls, 1)
        np.testing.assert_allclose(result.mean_intensity, np.full(coma.ncell, 2.0e-15))
        self.assertEqual(result.geometry, {"beam": 1.0})

    def test_mc_solver_conserves_density_and_updates_populations(self):
        coma = _coma()
        line = SimpleNamespace(frequency_hz=1.0e9, A21=1.0, g1=1.0, g2=1.0)
        rates = TwoLevelRateSet(
            A21=1.0,
            nu=1.0e9,
            g1=1.0,
            g2=1.0,
            Cm12=np.full(coma.ncell, 3.0),
            Cm21=np.full(coma.ncell, 1.0),
        )
        total_before = np.sum(coma.density, axis=1).copy()

        solution = MCNonLTESolver(
            RTSolver=FixedTransfer(0.0),
            rates=rates,
            max_iterations=80,
            tolerance=1.0e-5,
            packet_fraction_range=(0.7, 0.9),
            random_seed=3,
        ).run(coma=coma, line=line, geometry=None)

        self.assertTrue(solution.converged)
        np.testing.assert_allclose(np.sum(coma.density, axis=1), total_before)
        np.testing.assert_allclose(coma.prim[:, 1], np.full(coma.ncell, 0.6), rtol=0.0, atol=1.0e-4)

    def test_disort_solver_falls_back_without_optional_backend(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        result = DISORTSolver(mean_intensity_floor=2.0e-15).run(coma=coma, line=line)

        np.testing.assert_allclose(result.mean_intensity, np.full(coma.ncell, 2.0e-15))
        self.assertEqual(result.metadata["status"], "fallback")
        self.assertEqual(result.metadata["backend"], "pydisort")

    def test_disort_solver_uses_pydisort_with_tex_planck_source(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        result = DISORTSolver(
            n_streams=16,
            pydisort_module=_FakePydisort,
            torch_module=_FakeTorch,
            mean_intensity_floor=0.0,
        ).run(coma=coma, line=line)

        self.assertEqual(result.mean_intensity.shape, (coma.ncell,))
        self.assertEqual(result.metadata["backend"], "pydisort")
        self.assertEqual(result.metadata["status"], "ok")
        self.assertEqual(result.metadata["source"], "planck_tex")
        self.assertEqual(result.metadata["source_temperature"], "Tex")
        self.assertEqual(result.metadata["angular_average"], "gather_rad gauss_legendre_streams")
        self.assertEqual(result.metadata["mean_intensity_units"], "W m^-2 Hz^-1 sr^-1")
        self.assertGreater(result.metadata["spectral_bin_width_hz"], 1.0)
        self.assertEqual(result.metadata["frequency_hz"], line.frequency_hz)
        self.assertEqual(result.metadata["phi_frequency_hz"], line.frequency_hz)
        self.assertEqual(result.metadata["surface_albedo"], 0.0)
        self.assertEqual(result.metadata["beam"], "none")
        self.assertIsNotNone(_FakePydisort.last_disort.temf)
        self.assertEqual(_FakePydisort.last_disort.temf.value.shape, (1, coma.ncell + 1))
        self.assertIn("btemp", _FakePydisort.last_disort.boundary)
        self.assertEqual(_FakePydisort.last_disort.options._state.ntau, coma.ncell)
        self.assertEqual(_FakePydisort.last_disort.options._state.numu, 16)
        np.testing.assert_allclose(_FakePydisort.last_disort.boundary["umu0"].value, [1.0])
        np.testing.assert_allclose(_FakePydisort.last_disort.boundary["fbeam"].value, [[0.0]])
        np.testing.assert_allclose(_FakePydisort.last_disort.boundary["albedo"].value, [[0.0]])
        np.testing.assert_allclose(_FakePydisort.last_disort.boundary["ttemp"].value, [0.0])
        np.testing.assert_allclose(_FakePydisort.last_disort.boundary["btemp"].value, [0.0])
        expected = np.array([3.0, 2.0, 1.0]) / result.metadata["spectral_bin_width_hz"]
        np.testing.assert_allclose(result.mean_intensity, expected)

    def test_disort_solver_rejects_non_planck_mode(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        with self.assertRaises(ValueError):
            DISORTSolver(
                pydisort_module=_FakePydisort,
                torch_module=_FakeTorch,
                use_planck_source=False,
            ).run(coma=coma, line=line)

    def test_disort_level_mean_uses_gather_rad_direction_axis(self):
        solver = DISORTSolver(n_streams=16)
        radiance = np.zeros((1, 1, 1, 4, 8), dtype=np.float64)
        for level in range(4):
            radiance[0, 0, 0, level, :] = 1.0 + level

        result = solver._level_mean_intensity(
            disort=_FakeRadOnlyDisort(radiance),
            n_level=4,
        )

        np.testing.assert_allclose(result, [[1.0, 2.0, 3.0, 4.0]])

    def test_disort_layer_mean_accepts_layer_centered_gather_rad(self):
        solver = DISORTSolver(n_streams=16)
        radiance = np.zeros((1, 1, 1, 3, 8), dtype=np.float64)
        for layer in range(3):
            radiance[0, 0, 0, layer, :] = 10.0 + layer

        result = solver._layer_mean_intensity(
            disort=_FakeRadOnlyDisort(radiance),
            n_layer=3,
        )

        np.testing.assert_allclose(result, [[10.0, 11.0, 12.0]])

    def test_frequency_grid_solver_integrates_profile_weighted_jbar(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        spec = FrequencyGridSpec(sigma_span=4.0, samples_per_sigma=2.0)
        backend = CountingFrequencyBinTransfer()

        result = FrequencyGridSolver(
            transfer=backend,
            grid_spec=spec,
            store_spectrum=True,
        ).run(coma=coma, line=line, geometry={"beam": "test"})

        optics = LineGridOptics(coma=coma, line=line, grid_spec=spec).evaluate()
        values = np.arange(1, optics.frequency_hz.size + 1, dtype=np.float64)
        expected = np.sum(optics.profile_weight * values[np.newaxis, :], axis=1)

        self.assertEqual(backend.calls, optics.frequency_hz.size)
        self.assertEqual(result.geometry, {"beam": "test"})
        self.assertEqual(result.metadata["quantity"], "profile_averaged_mean_intensity")
        self.assertEqual(result.metadata["mean_intensity_symbol"], "Jbar")
        self.assertEqual(result.metadata["nfreq"], optics.frequency_hz.size)
        np.testing.assert_allclose(result.mean_intensity, expected)
        np.testing.assert_allclose(result.metadata["J_nu"], values[np.newaxis, :] + np.zeros((coma.ncell, 1)))
        np.testing.assert_allclose(
            result.metadata["profile_weight"],
            optics.profile_weight,
        )

    def test_frequency_grid_solver_requires_bin_backend(self):
        coma = _coma()

        with self.assertRaises(TypeError):
            FrequencyGridSolver(transfer=FixedTransfer(1.0)).run(
                coma=coma,
                line=H2O_ORTHO_557_GHZ,
            )

    def test_escape_probability_models(self):
        tau = np.array([0.0, 0.02, 0.1, 2.0, 200.0])

        lvg = EscapeProbabilitySolver.escape_probability(tau=tau, model="LVG")
        slab = EscapeProbabilitySolver.escape_probability(tau=tau, model="slab")
        sphere = EscapeProbabilitySolver.escape_probability(tau=tau, model="spheric")

        self.assertEqual(lvg[0], 1.0)
        expected_lvg = np.empty_like(tau)
        lvg_small = np.abs(tau) <= 0.05
        expected_lvg[lvg_small] = 1.0 - tau[lvg_small] / 2.0 + tau[lvg_small] ** 2 / 6.0 - tau[lvg_small] ** 3 / 24.0
        lvg_regular = ~lvg_small
        expected_lvg[lvg_regular] = -np.expm1(-tau[lvg_regular]) / tau[lvg_regular]
        np.testing.assert_allclose(lvg, expected_lvg)

        expected_slab = np.empty_like(tau)
        slab_small = np.abs(3.0 * tau) < 0.1
        slab_large = np.abs(3.0 * tau) > 50.0
        slab_regular = ~(slab_small | slab_large)
        expected_slab[slab_small] = (
            1.0
            - 1.5 * tau[slab_small]
            + 1.5 * tau[slab_small] ** 2
            - 1.125 * tau[slab_small] ** 3
        )
        expected_slab[slab_large] = 1.0 / (3.0 * tau[slab_large])
        expected_slab[slab_regular] = -np.expm1(-3.0 * tau[slab_regular]) / (
            3.0 * tau[slab_regular]
        )
        np.testing.assert_allclose(slab, expected_slab)

        taur = tau / 2.0
        expected_sphere = np.empty_like(tau)
        sphere_small = np.abs(taur) < 0.1
        sphere_regular = ~sphere_small
        expected_sphere[sphere_small] = (
            1.0
            - 0.75 * taur[sphere_small]
            + taur[sphere_small] ** 2 / 2.5
            - taur[sphere_small] ** 3 / 6.0
            + taur[sphere_small] ** 4 / 17.5
        )
        expected_sphere[sphere_regular] = 0.75 / taur[sphere_regular] * (
            1.0
            - 1.0 / (2.0 * taur[sphere_regular] ** 2)
            + (
                1.0 / taur[sphere_regular]
                + 1.0 / (2.0 * taur[sphere_regular] ** 2)
            )
            * np.exp(-2.0 * taur[sphere_regular])
        )
        np.testing.assert_allclose(sphere, expected_sphere)

    def test_escape_probability_solver_returns_local_mean_intensity(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        solver = EscapeProbabilitySolver(model="LVG", background_mean_intensity=1.0e-16)

        result = solver.run(coma=coma, line=line)
        optics = LineOptics(coma=coma, line=line).evaluate()
        cell_width = np.abs(np.diff(coma.xbound))
        beta = EscapeProbabilitySolver.escape_probability(tau=optics.alpha * cell_width, model="LVG")
        expected = (1.0 - beta) * optics.source_function + beta * 1.0e-16

        self.assertEqual(result.mean_intensity.shape, (coma.ncell,))
        self.assertEqual(result.metadata["status"], "ok")
        self.assertEqual(result.metadata["model"], "LVG sphere")
        self.assertEqual(result.metadata["mean_intensity_units"], "W m^-2 Hz^-1 sr^-1")
        self.assertTrue(np.all(np.isfinite(result.mean_intensity)))
        self.assertTrue(np.all(result.mean_intensity >= 0.0))
        np.testing.assert_allclose(result.mean_intensity, expected)

    def test_nlayer_escape_probability_solver_local_limit(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        solver = NLayerEscapeProbabilitySolver(
            model="LVG",
            n_rays=0,
            background_mean_intensity=1.0e-16,
        )

        result = solver.run(coma=coma, line=line, geometry={"beam": "test"})
        optics = LineOptics(coma=coma, line=line).evaluate()
        cell_width = np.abs(np.diff(coma.xbound))
        beta = NLayerEscapeProbabilitySolver.escape_probability(
            tau=optics.alpha * cell_width,
            model="LVG",
        )
        expected = (1.0 - beta) * optics.source_function + beta * 1.0e-16

        self.assertEqual(result.mean_intensity.shape, (coma.ncell,))
        self.assertEqual(result.geometry, {"beam": "test"})
        self.assertEqual(result.metadata["scheme"], "nlayer_escape_probability")
        self.assertEqual(result.metadata["status"], "ok")
        self.assertTrue(result.metadata["converged"])
        self.assertEqual(result.metadata["iterations"], 1)
        np.testing.assert_allclose(result.mean_intensity, expected)

    def test_nlayer_escape_probability_solver_is_seed_reproducible(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        kwargs = {
            "model": "LVG sphere",
            "n_rays": 64,
            "max_iterations": 60,
            "tolerance": 0.01,
            "random_seed": 5,
            "background_mean_intensity": 1.0e-18,
        }

        first = NLayerEscapeProbabilitySolver(**kwargs).run(coma=coma, line=line)
        second = NLayerEscapeProbabilitySolver(**kwargs).run(coma=coma, line=line)

        self.assertTrue(first.metadata["converged"])
        self.assertLess(first.metadata["max_relative_change"], kwargs["tolerance"])
        self.assertEqual(first.metadata["model"], "LVG sphere")
        self.assertEqual(first.metadata["n_rays"], kwargs["n_rays"])
        np.testing.assert_allclose(first.mean_intensity, second.mean_intensity)

    def test_nlayer_escape_probability_solver_reports_nonconvergence(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        result = NLayerEscapeProbabilitySolver(
            model="LVG sphere",
            n_rays=64,
            max_iterations=1,
            tolerance=1.0e-30,
            random_seed=3,
            background_mean_intensity=1.0e-16,
        ).run(coma=coma, line=line)

        self.assertEqual(result.metadata["status"], "not_converged")
        self.assertFalse(result.metadata["converged"])
        self.assertEqual(result.metadata["iterations"], 1)
        self.assertGreaterEqual(result.metadata["max_relative_change"], 0.0)

    def test_nlayer_escape_probability_solver_plugs_into_mc_nlte(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ
        rates = TwoLevelRateSet(
            A21=line.A21,
            nu=line.frequency_hz,
            g1=line.g1,
            g2=line.g2,
            Cm12=np.full(coma.ncell, 3.0),
            Cm21=np.full(coma.ncell, 1.0),
        )
        rt_solver = NLayerEscapeProbabilitySolver(
            model="LVG sphere",
            n_rays=32,
            max_iterations=30,
            tolerance=0.01,
            random_seed=1,
        )

        solution = MCNonLTESolver(
            RTSolver=rt_solver,
            rates=rates,
            max_iterations=1,
            tolerance=1.0e-5,
            random_seed=1,
        ).run(coma=coma, line=line)

        self.assertEqual(solution.mean_intensity.shape, (coma.ncell,))
        self.assertEqual(solution.transfer_result.metadata["scheme"], "nlayer_escape_probability")

    def test_mc_solver_accepts_nested_rate_objects(self):
        coma = _coma()
        line = SimpleNamespace(frequency_hz=1.0e9, A21=1.0, g1=1.0, g2=1.0)
        rates = {
            "A21": 1.0,
            "nu": 1.0e9,
            "g1": 1.0,
            "g2": 1.0,
            "molecule": SimpleNamespace(C12=1.0, C21=1.0),
        }

        solution = MCNonLTESolver(
            transfer=FixedTransfer(0.0),
            rates=rates,
            max_iterations=5,
            random_seed=1,
        ).run(coma=coma, line=line)

        self.assertEqual(solution.mean_intensity.shape, (coma.ncell,))

    def test_mc_solver_rejects_missing_rates(self):
        coma = _coma()
        line = SimpleNamespace(frequency_hz=1.0e9)

        with self.assertRaises(ValueError):
            MCNonLTESolver(rates={}).run(coma=coma, line=line)

    def test_mc_solver_inverse_j_nu_matches_equilibrium(self):
        coma = _coma()
        line = SimpleNamespace(frequency_hz=1.0e9, A21=2.0, g1=1.0, g2=3.0)
        coma.density[:, 0] = np.array([4.0, 5.0, 6.0])
        coma.density[:, 1] = np.array([1.0, 2.0, 3.0])
        coma.conservative_to_primitive()
        rates = TwoLevelRateSet(
            A21=2.0,
            nu=1.0e9,
            g1=1.0,
            g2=3.0,
            Cm12=np.array([1.0, 1.5, 2.0]),
            Cm21=np.array([0.4, 0.5, 0.6]),
            Ce12=np.array([0.2, 0.3, 0.4]),
            Ce21=np.array([0.1, 0.2, 0.3]),
            G12=np.array([0.05, 0.06, 0.07]),
            G21=np.array([0.01, 0.02, 0.03]),
        )

        solver = MCNonLTESolver(rates=rates)
        j_nu = solver.inverse_j_nu(coma=coma, line=line)

        n_l = coma.density[:, 0]
        n_u = coma.density[:, 1]
        numerator = n_u * (rates.A21 + rates.Cm21 + rates.Ce21 + rates.G21) - n_l * (
            rates.Cm12 + rates.Ce12 + rates.G12
        )
        # Recompute the actual Einstein coefficients using the same helper logic as the solver.
        b21 = solver._prepare_rates(rates, line, coma.ncell)["B21"]
        b12 = solver._prepare_rates(rates, line, coma.ncell)["B12"]
        expected = numerator / (n_l * b12 - n_u * b21)

        np.testing.assert_allclose(j_nu, expected)


if __name__ == "__main__":
    unittest.main()
