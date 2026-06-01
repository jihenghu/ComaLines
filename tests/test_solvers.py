import unittest
from types import SimpleNamespace

import numpy as np

from comalines import (
    DISORTSolver,
    H2O_ORTHO_557_GHZ,
    MCNonLTESolver,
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
        self._flux = None
        self.temf = None
        self.boundary = None

    def forward(self, prop, temf=None, **boundary):
        nfreq, _, nlyr, _ = prop.value.shape
        flux = np.zeros((nfreq, 1, nlyr + 1, 8), dtype=np.float64)
        for layer in range(nlyr + 1):
            flux[:, 0, layer, 4] = 1.0 + layer
        self._flux = _FakeTensor(flux)
        self.temf = temf
        self.boundary = boundary
        return _FakeTensor(flux[..., :2])

    def gather_flx(self):
        return self._flux


class _FakePydisort:
    kIUAVG = 4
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
            RTSolver=DISORTSolver(mean_intensity_floor=0.0),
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

    def test_disort_solver_uses_pydisort_backend(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        result = DISORTSolver(
            pydisort_module=_FakePydisort,
            torch_module=_FakeTorch,
            mean_intensity_floor=0.0,
        ).run(coma=coma, line=line)

        self.assertEqual(result.mean_intensity.shape, (coma.ncell,))
        self.assertEqual(result.metadata["backend"], "pydisort")
        self.assertEqual(result.metadata["status"], "ok")
        self.assertEqual(result.metadata["source"], "planck_tex")
        self.assertIsNotNone(_FakePydisort.last_disort.temf)
        self.assertEqual(_FakePydisort.last_disort.temf.value.shape, (1, coma.ncell + 1))
        self.assertIn("btemp", _FakePydisort.last_disort.boundary)

    def test_disort_solver_can_run_without_planck_source(self):
        coma = _coma()
        line = H2O_ORTHO_557_GHZ

        result = DISORTSolver(
            pydisort_module=_FakePydisort,
            torch_module=_FakeTorch,
            use_planck_source=False,
        ).run(coma=coma, line=line)

        self.assertEqual(result.metadata["source"], "boundary_only")
        self.assertIsNone(_FakePydisort.last_disort.temf)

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


if __name__ == "__main__":
    unittest.main()
